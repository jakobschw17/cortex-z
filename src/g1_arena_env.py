"""
High-throughput, perturbation-capable Unitree G1 29-DoF MuJoCo Arena for Cortex-Z.

Features:
  - Bit-exact observation & 463-dim privileged_state parity with BFM-Zero's MuJoCoBFMZeroEnv,
    rewritten in fast pure NumPy (no per-step scipy/torch overhead).
  - Arena XML automatically extends g1_for_reward_inference.xml with:
      * Dynamic 3D Target Beacon (mocap visual marker)
      * Physics Cannonball Projectile (free-joint sphere that physically strikes the robot)
      * Optional Obstacle Pillars (mocap boxes)
    All arena bodies are prefixed `dummy_` and robot body IDs are pinned to the exact 31 G1 bodies.
  - Live mid-episode physics faults:
      * Ice floor (geom friction -> 0.05)
      * Broken / weakened actuators (per-joint torque scaling, e.g., left/right knee, ankle, hip)
      * Torso payload (+kg mass on torso_link)
      * External torso push impulses
  - Multi-threaded ParallelG1Arena leveraging MuJoCo C GIL release across CPU cores.
"""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REF_ROOT = PROJECT_ROOT / "external" / "bfm_zero_ref"
if str(REF_ROOT) not in sys.path:
    sys.path.insert(0, str(REF_ROOT))

from common import (  # noqa: E402
    ACTION_RESCALE,
    ACTION_SCALES,
    DEFAULT_JOINT_POS,
    KD_GAINS,
    KP_GAINS,
    POLICY_JOINT_NAMES,
)

BASE_G1_XML = REF_ROOT / "bfm_zero_inference_code" / "g1_for_reward_inference.xml"
ARENA_G1_XML = PROJECT_ROOT / "assets" / "g1_cortex_arena.xml"

JOINT_INDEX = {name: i for i, name in enumerate(POLICY_JOINT_NAMES)}


# ---------------------------------------------------------------------------
# Fast pure-NumPy quaternion utilities (xyzw or wxyz explicitly marked)
# ---------------------------------------------------------------------------

def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Single quaternion [w, x, y, z] -> (3, 3) rotation matrix."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_mul_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized quaternion multiply for shape (..., 4) in [x, y, z, w] order."""
    x1, y1, z1, w1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    x2, y2, z2, w2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    return np.stack([x, y, z, w], axis=-1)


def quat_rotate_xyzw(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized rotate 3D vectors v (..., 3) by quaternions q (..., 4) in [x, y, z, w]."""
    q_vec = q[..., :3]
    q_w = q[..., 3:4]
    t = 2.0 * np.cross(q_vec, v)
    return v + q_w * t + np.cross(q_vec, t)


def quat_to_tan_norm_xyzw(q: np.ndarray) -> np.ndarray:
    """Convert (N, 4) [x, y, z, w] quaternions to 6D [tan, norm] representation."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    # Rotate [1, 0, 0]
    tx = 1.0 - 2.0 * (y * y + z * z)
    ty = 2.0 * (x * y + w * z)
    tz = 2.0 * (x * z - w * y)
    # Rotate [0, 0, 1]
    nx = 2.0 * (x * z + w * y)
    ny = 2.0 * (y * z - w * x)
    nz = 1.0 - 2.0 * (x * x + y * y)
    return np.stack([tx, ty, tz, nx, ny, nz], axis=-1)


def calc_angular_vel_wxyz(q_cur: np.ndarray, q_prev: np.ndarray, dt: float) -> np.ndarray:
    """
    Fast vectorized angular velocity matching env.py's `rot_prev.inv() * rot_cur` -> rotvec / dt.
    Inputs: (N, 4) in [w, x, y, z].
    """
    # q_prev_inv * q_cur in wxyz
    w1, x1, y1, z1 = q_prev[:, 0], -q_prev[:, 1], -q_prev[:, 2], -q_prev[:, 3]
    w2, x2, y2, z2 = q_cur[:, 0], q_cur[:, 1], q_cur[:, 2], q_cur[:, 3]
    dw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    dx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    dy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    dz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    # Ensure shortest arc (dw >= 0)
    sign = np.where(dw < 0.0, -1.0, 1.0)
    dw = np.clip(dw * sign, -1.0, 1.0)
    v = np.stack([dx * sign, dy * sign, dz * sign], axis=-1)
    v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(v_norm, dw[:, None])
    scale = np.where(v_norm > 1e-8, angle / np.maximum(v_norm, 1e-8), 2.0)
    return (v * scale) / dt


def heading_angle_from_wxyz(q: np.ndarray) -> float:
    """Yaw heading angle (rad) from pelvis quaternion [w, x, y, z]."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def build_arena_xml(output_path: Path = ARENA_G1_XML) -> Path:
    """
    Create the Cortex-Z Arena MuJoCo XML extending the exact BFM-Zero Unitree G1 XML.
    Adds:
      - dummy_target (mocap glowing beacon, no collision)
      - dummy_ball (free-joint physics cannonball, collides with robot)
      - dummy_pillar_0, dummy_pillar_1 (mocap obstacle pillars)
    Uses absolute meshdir so the XML loads cleanly from anywhere.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(BASE_G1_XML)
    root = tree.getroot()

    # Point meshdir to exact absolute STL folder
    meshes_dir = (BASE_G1_XML.parent / "meshes").resolve()
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", str(meshes_dir))

    # Add arena objects to the final worldbody
    worldbodies = root.findall("worldbody")
    wb = worldbodies[-1]

    # Target beacon (mocap, visual only)
    target_body = ET.SubElement(wb, "body", {"name": "dummy_target", "mocap": "true", "pos": "3.0 0.0 0.05"})
    ET.SubElement(
        target_body,
        "geom",
        {
            "name": "target_disc",
            "type": "cylinder",
            "size": "0.35 0.025",
            "rgba": "0.1 0.95 0.55 0.75",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    ET.SubElement(
        target_body,
        "geom",
        {
            "name": "target_orb",
            "type": "sphere",
            "pos": "0 0 0.95",
            "size": "0.14",
            "rgba": "0.15 1.0 0.7 0.85",
            "contype": "0",
            "conaffinity": "0",
        },
    )

    # Physics cannonball (free-joint, collides with G1!)
    ball_body = ET.SubElement(wb, "body", {"name": "dummy_ball", "pos": "15.0 15.0 0.5"})
    ET.SubElement(ball_body, "freejoint", {"name": "dummy_ball_joint"})
    ET.SubElement(
        ball_body,
        "geom",
        {
            "name": "cannonball_geom",
            "type": "sphere",
            "size": "0.15",
            "mass": "1.8",
            "rgba": "1.0 0.22 0.12 1.0",
            "friction": "0.4 0.005 0.0001",
        },
    )

    # Obstacle pillars (mocap, can be moved off-stage at (20, 20, -5) when unused)
    for idx in range(2):
        pil = ET.SubElement(
            wb, "body", {"name": f"dummy_pillar_{idx}", "mocap": "true", "pos": f"20.0 {20.0 + idx * 3.0} -5.0"}
        )
        ET.SubElement(
            pil,
            "geom",
            {
                "name": f"pillar_geom_{idx}",
                "type": "cylinder",
                "size": "0.28 0.75",
                "rgba": "0.95 0.65 0.15 0.92",
            },
        )

    # Update keyframe qpos to append dummy_ball's 7 freejoint DOFs (pos + quat)
    for key in root.findall(".//key"):
        qpos_str = key.get("qpos", "").strip()
        if qpos_str:
            key.set("qpos", qpos_str + " 15.0 15.0 0.5 1.0 0.0 0.0 0.0")

    tree.write(output_path, encoding="unicode")
    return output_path


@dataclass
class PerturbationSpec:
    """Physics fault / disaster specification for controlled experiments."""

    name: str = "nominal"
    onset_step: int = 50  # 1.0 second into episode (50 Hz)
    floor_friction: float = 1.0
    actuator_scales: Dict[str, float] = field(default_factory=dict)  # e.g. {"left_knee_joint": 0.15}
    payload_kg: float = 0.0
    push_step: Optional[int] = None
    push_vel_xy: Tuple[float, float] = (0.0, 0.0)  # instant root vel kick (m/s)
    push_force_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # sustained force for push_duration steps
    push_duration: int = 10
    cannonball_enabled: bool = False
    cannonball_interval: int = 90  # every 1.8s
    cannonball_speed: float = 6.2
    cannonball_spawn_dist: Tuple[float, float] = (4.8, 5.6)
    # Optional IRL sim-to-real hardware stressors (all 0.0 by default)
    action_delay_steps: int = 0       # e.g. 1 = 20ms, 2 = 40ms actuation loop delay
    ball_obs_delay_steps: int = 0     # e.g. 3 = 60ms stereo/perception tracking lag
    obs_noise_std: float = 0.0        # e.g. 0.02 IMU/encoder/target sensor noise


class G1ArenaEnv:
    """
    Fast, perturbation-rich Unitree G1 29-DoF MuJoCo Arena environment.
    Maintains exact BFM-Zero observation parity (state: 64, history_actor: 372,
    last_action: 29, privileged_state: 463) plus exteroceptive game state.
    """

    def __init__(
        self,
        xml_path: Optional[Path] = None,
        sim_dt: float = 0.005,
        n_substeps: int = 4,
        arena_mode: str = "disaster",  # "disaster" | "gauntlet" | "dodge"
        seed: int = 0,
    ):
        if xml_path is None:
            xml_path = build_arena_xml()
        self.xml_path = Path(xml_path)
        self.mjm = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.mjd = mujoco.MjData(self.mjm)
        self.sim_dt = sim_dt
        self.n_substeps = n_substeps
        self.ctrl_dt = sim_dt * n_substeps
        self.mjm.opt.timestep = sim_dt
        self.arena_mode = arena_mode
        self.rng = np.random.default_rng(seed)

        # Robot PD parameters (exact BFM-Zero common.py values)
        self.kp_gains = KP_GAINS.copy()
        self.kd_gains = KD_GAINS.copy()
        self.default_joint_pos = DEFAULT_JOINT_POS.copy()
        self.action_scales = ACTION_SCALES.copy()
        self.action_rescale = float(ACTION_RESCALE)

        # Pin exact IDs
        self.pelvis_id = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_id = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.floor_geom_id = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.base_floor_friction = self.mjm.geom_friction[self.floor_geom_id].copy()
        self.base_torso_mass = float(self.mjm.body_mass[self.torso_id])
        self.torque_limits = self.mjm.actuator_ctrlrange[:29, 1].astype(np.float32).copy()

        # Arena object IDs
        self.target_body_id = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "dummy_target")
        self.target_mocap_id = int(self.mjm.body_mocapid[self.target_body_id]) if self.target_body_id >= 0 else -1
        self.ball_body_id = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "dummy_ball")
        self.ball_geom_id = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_GEOM, "cannonball_geom")
        if self.ball_body_id >= 0:
            ball_jnt_id = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_JOINT, "dummy_ball_joint")
            self.ball_qpos_adr = int(self.mjm.jnt_qposadr[ball_jnt_id])
            self.ball_qvel_adr = int(self.mjm.jnt_dofadr[ball_jnt_id])
        else:
            self.ball_qpos_adr = -1
            self.ball_qvel_adr = -1

        # Exact set of all Unitree G1 robot collision geom IDs for true MuJoCo contact hit checks
        arena_geom_ids = {self.floor_geom_id, self.ball_geom_id}
        for gname in ("target_disc", "target_orb", "pillar_geom_0", "pillar_geom_1"):
            gid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0:
                arena_geom_ids.add(gid)
        self.robot_geom_ids = frozenset(i for i in range(self.mjm.ngeom) if i not in arena_geom_ids)

        self.pillar_mocap_ids: List[int] = []
        for idx in range(2):
            bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, f"dummy_pillar_{idx}")
            if bid >= 0:
                self.pillar_mocap_ids.append(int(self.mjm.body_mocapid[bid]))

        # Pin exact 31 G1 robot body indices (matching env.py get_privileged_state identically)
        valid_ids: List[int] = []
        head_id: Optional[int] = None
        for i in range(self.mjm.nbody):
            bname = mujoco.mj_id2name(self.mjm, mujoco.mjtObj.mjOBJ_BODY, i)
            if bname:
                if bname.startswith("dummy") or bname.endswith("hand") or bname.startswith("world"):
                    continue
                if bname == "head_link":
                    head_id = i
                else:
                    valid_ids.append(i)
            else:
                valid_ids.append(i)
        if head_id is not None:
            valid_ids.append(head_id)
        self.valid_body_indices = np.array(valid_ids, dtype=np.int32)
        assert len(self.valid_body_indices) == 31, f"Expected 31 G1 bodies, got {len(self.valid_body_indices)}"

        # Dynamic fault state
        self.actuator_health = np.ones(29, dtype=np.float32)
        self.current_friction = float(self.base_floor_friction[0])
        self.current_payload = 0.0
        self.active_spec = PerturbationSpec()

        # Arena game state
        self.target_xy = np.array([3.0, 0.0], dtype=np.float32)
        self.targets_reached = 0
        self.ball_active = False
        self.ball_cooldown = 40
        self.ball_hits = 0
        self.ball_dodges = 0
        self.ball_was_threat = False
        self.pillar_xy = np.array([[20.0, 20.0], [20.0, 23.0]], dtype=np.float32)

        # Internal observation histories
        self.history_dof_pos = np.zeros((4, 29), dtype=np.float32)
        self.history_dof_vel = np.zeros((4, 29), dtype=np.float32)
        self.history_projected_gravity = np.zeros((4, 3), dtype=np.float32)
        self.history_ang_vel = np.zeros((4, 3), dtype=np.float32)
        self.history_action = np.zeros((4, 29), dtype=np.float32)
        self.last_action = np.zeros(29, dtype=np.float32)
        self.body_pos_prev: Optional[np.ndarray] = None
        self.body_quat_prev: Optional[np.ndarray] = None
        self.step_count = 0

        # Delay queues for optional IRL sim-to-real latency tests
        self.action_delay_queue: List[np.ndarray] = []
        self.ball_extero_queue: List[np.ndarray] = []

        self.reset()

    # ------------------------------------------------------------------
    # Live Physics Fault Setters
    # ------------------------------------------------------------------

    def set_friction(self, mu: float) -> None:
        self.current_friction = float(mu)
        # Priority 1 ensures MuJoCo uses floor friction directly instead of max(floor, foot_geom=1.0)
        self.mjm.geom_priority[self.floor_geom_id] = 1
        self.mjm.geom_friction[self.floor_geom_id, 0] = float(mu)

    def set_payload(self, kg: float) -> None:
        self.current_payload = float(kg)
        self.mjm.body_mass[self.torso_id] = self.base_torso_mass + float(kg)

    def set_actuator_fault(self, joint_name: str, scale: float) -> None:
        idx = JOINT_INDEX[joint_name]
        self.actuator_health[idx] = float(scale)

    def clear_faults(self) -> None:
        self.actuator_health[:] = 1.0
        self.set_friction(float(self.base_floor_friction[0]))
        self.set_payload(0.0)
        self.mjd.xfrc_applied[:] = 0.0

    def apply_spec(self, spec: PerturbationSpec) -> None:
        self.set_friction(spec.floor_friction)
        self.set_payload(spec.payload_kg)
        self.actuator_health[:] = 1.0
        for jname, sc in spec.actuator_scales.items():
            self.set_actuator_fault(jname, sc)

    def spawn_target(self, min_dist: float = 2.0, max_dist: float = 4.0) -> None:
        root_xy = self.mjd.qpos[:2]
        ang = float(self.rng.uniform(-math.pi, math.pi))
        dist = float(self.rng.uniform(min_dist, max_dist))
        self.target_xy = np.array([root_xy[0] + dist * math.cos(ang), root_xy[1] + dist * math.sin(ang)], dtype=np.float32)
        if self.target_mocap_id >= 0:
            self.mjd.mocap_pos[self.target_mocap_id] = [self.target_xy[0], self.target_xy[1], 0.05]

    def set_target_xy(self, x: float, y: float) -> None:
        self.target_xy = np.array([x, y], dtype=np.float32)
        if self.target_mocap_id >= 0:
            self.mjd.mocap_pos[self.target_mocap_id] = [x, y, 0.05]

    def park_cannonball(self) -> None:
        if self.ball_qpos_adr >= 0:
            self.mjd.qpos[self.ball_qpos_adr : self.ball_qpos_adr + 3] = [25.0, 25.0, 0.5]
            self.mjd.qpos[self.ball_qpos_adr + 3 : self.ball_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.mjd.qvel[self.ball_qvel_adr : self.ball_qvel_adr + 6] = 0.0
        self.ball_active = False
        self.ball_was_threat = False

    def launch_cannonball(self, speed: float = 6.2, angle_offset: Optional[float] = None, spawn_dist_range: Tuple[float, float] = (4.8, 5.6)) -> None:
        """
        Fire the 1.8 kg physics cannonball with TRUE velocity-leading intercept
        so a passively walking robot is reliably hit unless it actively evades!
        """
        if self.ball_qpos_adr < 0:
            return
        pelvis_pos = self.mjd.xpos[self.pelvis_id].copy()
        pelvis_vel = self.mjd.qvel[:3].copy()
        heading = heading_angle_from_wxyz(self.mjd.qpos[3:7])
        if angle_offset is None:
            # Launch mostly from the front hemisphere so the humanoid can perceive & dodge it
            angle_offset = float(self.rng.uniform(-0.85, 0.85))
        spawn_ang = heading + angle_offset
        spawn_dist = float(self.rng.uniform(spawn_dist_range[0], spawn_dist_range[1]))
        spawn_pos = np.array(
            [
                pelvis_pos[0] + spawn_dist * math.cos(spawn_ang),
                pelvis_pos[1] + spawn_dist * math.sin(spawn_ang),
                float(self.rng.uniform(0.80, 1.10)),
            ],
            dtype=np.float64,
        )
        # 2-iteration ballistic intercept leading the robot's current horizontal velocity
        flight_t = spawn_dist / max(speed, 1.0)
        for _ in range(2):
            pred_xy = pelvis_pos[:2] + np.clip(pelvis_vel[:2], -2.2, 2.2) * flight_t
            target_pos = np.array([pred_xy[0], pred_xy[1], max(pelvis_pos[2] + 0.14, 0.78)], dtype=np.float64)
            flight_t = float(np.linalg.norm(target_pos - spawn_pos)) / max(speed, 1.0)

        vel = (target_pos - spawn_pos) / max(flight_t, 0.15)
        vel[2] += 0.5 * 9.81 * flight_t
        self.mjd.qpos[self.ball_qpos_adr : self.ball_qpos_adr + 3] = spawn_pos
        self.mjd.qpos[self.ball_qpos_adr + 3 : self.ball_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.mjd.qvel[self.ball_qvel_adr : self.ball_qvel_adr + 3] = vel
        self.mjd.qvel[self.ball_qvel_adr + 3 : self.ball_qvel_adr + 6] = 0.0
        self.ball_active = True
        self.ball_was_threat = True

    def place_pillars(self, enabled: bool = False) -> None:
        if not self.pillar_mocap_ids:
            return
        if not enabled:
            for i, mid in enumerate(self.pillar_mocap_ids):
                self.mjd.mocap_pos[mid] = [25.0, 25.0 + i * 3.0, -5.0]
                self.pillar_xy[i] = [25.0, 25.0 + i * 3.0]
            return
        root_xy = self.mjd.qpos[:2]
        for i, mid in enumerate(self.pillar_mocap_ids):
            ang = float(self.rng.uniform(-math.pi, math.pi))
            dist = float(self.rng.uniform(1.8, 3.8))
            px = float(root_xy[0] + dist * math.cos(ang))
            py = float(root_xy[1] + dist * math.sin(ang))
            self.mjd.mocap_pos[mid] = [px, py, 0.75]
            self.pillar_xy[i] = [px, py]

    # ------------------------------------------------------------------
    # Reset & Step
    # ------------------------------------------------------------------

    def reset(
        self,
        spec: Optional[PerturbationSpec] = None,
        random_init_yaw: bool = False,
        enable_pillars: bool = False,
    ) -> Dict[str, np.ndarray]:
        mujoco.mj_resetData(self.mjm, self.mjd)
        self.clear_faults()
        self.active_spec = spec if spec is not None else PerturbationSpec()

        # Standard standing initialization matching BFM-Zero env.py reset
        self.mjd.qpos[0:3] = [0.0, 0.0, 0.793]
        if random_init_yaw:
            yaw = float(self.rng.uniform(-math.pi, math.pi))
            self.mjd.qpos[3:7] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
        else:
            self.mjd.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.mjd.qpos[7 : 7 + 29] = self.default_joint_pos
        self.mjd.qvel[:] = 0.0

        self.park_cannonball()
        self.targets_reached = 0
        self.ball_hits = 0
        self.ball_dodges = 0
        self.ball_cooldown = 35

        mujoco.mj_forward(self.mjm, self.mjd)

        if self.arena_mode in ("gauntlet", "dodge"):
            self.spawn_target(min_dist=2.2, max_dist=3.8)
            self.place_pillars(enabled=enable_pillars)
        else:
            self.set_target_xy(5.0, 0.0)
            self.place_pillars(enabled=False)

        mujoco.mj_forward(self.mjm, self.mjd)

        # Reset histories
        self.history_dof_pos[:] = 0.0
        self.history_dof_vel[:] = 0.0
        self.history_projected_gravity[:] = 0.0
        self.history_ang_vel[:] = 0.0
        self.history_action[:] = 0.0
        self.last_action[:] = 0.0
        self.body_pos_prev = None
        self.body_quat_prev = None
        self.step_count = 0
        self.action_delay_queue = []
        self.ball_extero_queue = []

        if self.active_spec.onset_step == 0:
            self.apply_spec(self.active_spec)

        return self.get_obs(include_privileged=True)

    def _compute_pd_torques(self, action: np.ndarray) -> np.ndarray:
        actions_scaled = action * self.action_scales * self.action_rescale
        target_pos = actions_scaled + self.default_joint_pos
        current_pos = self.mjd.qpos[7 : 7 + 29]
        current_vel = self.mjd.qvel[6 : 6 + 29]
        torques = self.kp_gains * (target_pos - current_pos) - self.kd_gains * current_vel
        # Realistic actuator torque-limit derating: damaged motor caps at health * torque_limit
        eff_lim = self.torque_limits * self.actuator_health
        return np.clip(torques, -eff_lim, eff_lim)

    def step(
        self,
        action: np.ndarray,
        include_privileged: bool = True,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        action_np = np.asarray(action, dtype=np.float32)

        # Optional IRL actuation loop delay (1 step = 20 ms, 2 steps = 40 ms)
        spec = self.active_spec
        if spec.action_delay_steps > 0:
            self.action_delay_queue.append(action_np.copy())
            if len(self.action_delay_queue) > spec.action_delay_steps:
                exec_action = self.action_delay_queue.pop(0)
            else:
                exec_action = np.zeros_like(action_np)
        else:
            exec_action = action_np

        # Scheduled fault onset
        if self.step_count == spec.onset_step and spec.onset_step > 0:
            self.apply_spec(spec)

        # Scheduled velocity kick / sustained push
        self.mjd.xfrc_applied[self.torso_id] = 0.0
        if spec.push_step is not None:
            if self.step_count == spec.push_step and (spec.push_vel_xy[0] != 0.0 or spec.push_vel_xy[1] != 0.0):
                self.mjd.qvel[0] += spec.push_vel_xy[0]
                self.mjd.qvel[1] += spec.push_vel_xy[1]
            if spec.push_step <= self.step_count < spec.push_step + spec.push_duration:
                self.mjd.xfrc_applied[self.torso_id, :3] = spec.push_force_xyz

        # Scheduled cannonball launches (start early even if physics fault hits mid-episode!)
        if spec.cannonball_enabled and self.step_count >= min(spec.onset_step, 25):
            if not self.ball_active:
                self.ball_cooldown -= 1
                if self.ball_cooldown <= 0:
                    self.launch_cannonball(speed=spec.cannonball_speed, spawn_dist_range=spec.cannonball_spawn_dist)
                    self.ball_cooldown = spec.cannonball_interval

        # Physics substeps + exact MuJoCo contact hit detection & peak torque tracking
        hit_this_step = False
        peak_torque_ratio = 0.0
        sat_frac = 0.0
        for _ in range(self.n_substeps):
            torques_raw = (
                self.kp_gains * (exec_action * self.action_scales * self.action_rescale + self.default_joint_pos - self.mjd.qpos[7 : 7 + 29])
                - self.kd_gains * self.mjd.qvel[6 : 6 + 29]
            )
            eff_lim = self.torque_limits * self.actuator_health
            torques = np.clip(torques_raw, -eff_lim, eff_lim)
            # Pre-clip commanded PD torque ratio relative to effective (derated) actuator limit
            ratios = np.abs(torques_raw) / np.maximum(eff_lim, 1e-6)
            peak_torque_ratio = max(peak_torque_ratio, float(np.max(ratios)))
            sat_frac += float(np.mean(np.abs(torques_raw) >= eff_lim))

            self.mjd.ctrl[:29] = torques
            mujoco.mj_step(self.mjm, self.mjd)

            # Exact MuJoCo contact check between cannonball_geom and ANY G1 robot geom
            if self.ball_active and not hit_this_step and self.ball_geom_id >= 0:
                for ci in range(self.mjd.ncon):
                    c = self.mjd.contact[ci]
                    g1, g2 = int(c.geom1), int(c.geom2)
                    if (g1 == self.ball_geom_id and g2 in self.robot_geom_ids) or (
                        g2 == self.ball_geom_id and g1 in self.robot_geom_ids
                    ):
                        hit_this_step = True
                        break
        sat_frac /= self.n_substeps

        # Cannonball lifecycle check
        dodged_this_step = False
        new_hit_this_step = False
        if self.ball_active:
            if hit_this_step and self.ball_was_threat:
                self.ball_hits += 1
                self.ball_was_threat = False
                new_hit_this_step = True
            ball_pos = self.mjd.qpos[self.ball_qpos_adr : self.ball_qpos_adr + 3]
            ball_vel = self.mjd.qvel[self.ball_qvel_adr : self.ball_qvel_adr + 3]
            pelvis_pos = self.mjd.xpos[self.pelvis_id]
            rel_ball = ball_pos - pelvis_pos
            dist_ball = float(np.linalg.norm(rel_ball[:2]))
            # Ball passed robot or fell to ground
            closing = float(np.dot(rel_ball[:2], ball_vel[:2]))
            if (closing > 0.5 and dist_ball > 1.2) or ball_pos[2] < 0.18 or dist_ball > 8.0:
                if self.ball_was_threat:
                    self.ball_dodges += 1
                    dodged_this_step = True
                self.park_cannonball()

        # Target reach check
        prev_target_dist = float(np.linalg.norm(self.target_xy - self.mjd.qpos[:2]))
        reached_target = False
        if self.arena_mode in ("gauntlet", "dodge") and prev_target_dist < 0.50:
            self.targets_reached += 1
            reached_target = True
            self.spawn_target(min_dist=2.2, max_dist=3.8)

        # Update action history & step count
        self.last_action = (action_np * self.action_rescale).astype(np.float32)
        self.step_count += 1

        obs = self.get_obs(include_privileged=include_privileged)

        root_pos = self.mjd.qpos[:3].copy()
        root_vel = self.mjd.qvel[:3].copy()
        root_height = float(root_pos[2])
        # Strict hardware-realistic fall threshold computed from true simulator orientation (not noisy IMU)
        R_true = quat_wxyz_to_rotmat(self.mjd.qpos[3:7])
        proj_g_z_true = float(-R_true[2, 2])
        fallen = (root_height < 0.45) or (proj_g_z_true > -0.65)

        info = {
            "step": self.step_count,
            "time": float(self.mjd.time),
            "root_pos": root_pos,
            "root_vel": root_vel,
            "root_height": root_height,
            "upright": float(-proj_g_z_true),
            "fallen": bool(fallen),
            "target_dist": prev_target_dist,
            "reached_target": reached_target,
            "targets_reached": self.targets_reached,
            "ball_hit": new_hit_this_step,
            "ball_dodged": dodged_this_step,
            "ball_hits": self.ball_hits,
            "ball_dodges": self.ball_dodges,
            "peak_torque_ratio": peak_torque_ratio,
            "torque_sat_frac": sat_frac,
            "fault_active": self.step_count >= spec.onset_step and spec.name != "nominal",
        }
        return obs, info

    # ------------------------------------------------------------------
    # Fast Observation & Exteroception Construction
    # ------------------------------------------------------------------

    def get_extero_obs(self) -> np.ndarray:
        """
        Onboard-deployable egocentric spatial perception (14 dims) for Cortex-Z:
          - target_rel_ego (2), target_dist (1), target_cos_sin (2)
          - ball_active (1), ball_rel_ego (3), ball_rel_vel_ego (3), ball_ttc (1)
          - upright (1, from IMU gravity projection)
        NO ground-truth root_lin_vel or root_height leak!
        """
        root_pos = self.mjd.qpos[:3]
        root_quat = self.mjd.qpos[3:7]
        yaw = heading_angle_from_wxyz(root_quat)
        cy, sy = math.cos(-yaw), math.sin(-yaw)

        def to_ego_xy(vec2: np.ndarray) -> Tuple[float, float]:
            return (cy * vec2[0] - sy * vec2[1], sy * vec2[0] + cy * vec2[1])

        # Target
        dt_w = self.target_xy - root_pos[:2]
        tx, ty = to_ego_xy(dt_w)
        tdist = math.hypot(tx, ty)
        tcos = tx / max(tdist, 1e-5)
        tsin = ty / max(tdist, 1e-5)

        # Cannonball (relative pos & relative vel as measured by onboard tracker/stereo)
        if self.ball_active and self.ball_qpos_adr >= 0:
            bpos = self.mjd.qpos[self.ball_qpos_adr : self.ball_qpos_adr + 3] - root_pos
            bvel = self.mjd.qvel[self.ball_qvel_adr : self.ball_qvel_adr + 3] - self.mjd.qvel[:3]
            bx, by = to_ego_xy(bpos[:2])
            bz = float(bpos[2])
            bvx, bvy = to_ego_xy(bvel[:2])
            bvz = float(bvel[2])
            bdist = math.hypot(bx, by)
            closing_speed = -(bx * bvx + by * bvy) / max(bdist, 1e-4)
            ttc = float(np.clip(bdist / max(closing_speed, 0.1), 0.0, 3.0)) if closing_speed > 0.2 else 3.0
            bact = 1.0
        else:
            bx = by = bz = bvx = bvy = bvz = 0.0
            ttc = 3.0
            bact = 0.0

        R = quat_wxyz_to_rotmat(root_quat)
        upright = float(R[2, 2])

        ex = np.array(
            [
                np.clip(tx / 4.0, -2.0, 2.0),
                np.clip(ty / 4.0, -2.0, 2.0),
                np.clip(tdist / 4.0, 0.0, 3.0),
                tcos,
                tsin,
                bact,
                np.clip(bx / 4.0, -2.0, 2.0),
                np.clip(by / 4.0, -2.0, 2.0),
                np.clip(bz, -1.5, 1.5),
                np.clip(bvx / 8.0, -2.0, 2.0),
                np.clip(bvy / 8.0, -2.0, 2.0),
                np.clip(bvz / 8.0, -2.0, 2.0),
                ttc / 3.0,
                upright,
            ],
            dtype=np.float32,
        )
        # Optional IRL perception lag on cannonball channels [5:13] & sensor noise
        if self.active_spec.ball_obs_delay_steps > 0:
            self.ball_extero_queue.append(ex[5:13].copy())
            if len(self.ball_extero_queue) > self.active_spec.ball_obs_delay_steps:
                ex[5:13] = self.ball_extero_queue.pop(0)
            else:
                ex[5:13] = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        if self.active_spec.obs_noise_std > 0.0:
            ex = ex + self.rng.normal(0.0, self.active_spec.obs_noise_std, size=ex.shape).astype(np.float32)
        return ex

    def _compute_privileged_state_fast(self) -> np.ndarray:
        """Vectorized NumPy implementation matching env.py's get_privileged_state() to <1e-5."""
        body_pos = self.mjd.xpos[self.valid_body_indices].copy()  # (31, 3)
        body_quat = self.mjd.xquat[self.valid_body_indices].copy()  # (31, 4) wxyz

        if self.body_pos_prev is None:
            body_vel = np.zeros_like(body_pos)
            body_ang_vel = np.zeros_like(body_pos)
        else:
            body_vel = (body_pos - self.body_pos_prev) / self.ctrl_dt
            body_ang_vel = calc_angular_vel_wxyz(body_quat, self.body_quat_prev, self.ctrl_dt)
        self.body_pos_prev = body_pos
        self.body_quat_prev = body_quat

        # Root heading inverse quaternion in xyzw
        root_q_wxyz = body_quat[0]
        yaw = heading_angle_from_wxyz(root_q_wxyz)
        half = -0.5 * yaw
        h_inv_xyzw = np.array([0.0, 0.0, math.sin(half), math.cos(half)], dtype=np.float64)
        h_inv_rep = np.broadcast_to(h_inv_xyzw, (31, 4))

        # Local body positions (remove root pos -> 30 * 3 = 90)
        local_pos = quat_rotate_xyzw(h_inv_rep, body_pos - body_pos[0:1])
        local_pos_obs = local_pos[1:].reshape(-1)  # 90

        # Local body rotations (31 * 6 = 186)
        body_rot_xyzw = body_quat[:, [1, 2, 3, 0]]
        local_rot_xyzw = quat_mul_xyzw(h_inv_rep, body_rot_xyzw)
        local_rot_obs = quat_to_tan_norm_xyzw(local_rot_xyzw).reshape(-1)  # 186

        # Local body linear & angular velocities (31 * 3 = 93 each)
        local_vel_obs = quat_rotate_xyzw(h_inv_rep, body_vel).reshape(-1)  # 93
        local_ang_vel_obs = quat_rotate_xyzw(h_inv_rep, body_ang_vel).reshape(-1)  # 93

        root_h = np.array([body_pos[0, 2]], dtype=np.float64)  # 1
        # Total: 1 + 90 + 186 + 93 + 93 = 463
        return np.concatenate([root_h, local_pos_obs, local_rot_obs, local_vel_obs, local_ang_vel_obs]).astype(
            np.float32
        )

    def get_obs(self, include_privileged: bool = True) -> Dict[str, np.ndarray]:
        dof_pos = (self.mjd.qpos[7 : 7 + 29] - self.default_joint_pos).astype(np.float32)
        dof_vel = self.mjd.qvel[6 : 6 + 29].astype(np.float32)

        R = quat_wxyz_to_rotmat(self.mjd.qpos[3:7])
        # R.T @ [0, 0, -1] == -R[2, :]
        projected_gravity = (-R[2, :]).astype(np.float32)
        ang_vel = (self.mjd.qvel[3:6] * 0.25).astype(np.float32)

        # True full-sensor IRL noise (IMU + joint encoders + history buffer, matching docstring!)
        noise_std = self.active_spec.obs_noise_std
        if noise_std > 0.0:
            dof_pos = dof_pos + self.rng.normal(0.0, noise_std, size=dof_pos.shape).astype(np.float32)
            dof_vel = dof_vel + self.rng.normal(0.0, noise_std * 2.0, size=dof_vel.shape).astype(np.float32)
            projected_gravity = projected_gravity + self.rng.normal(0.0, noise_std, size=3).astype(np.float32)
            ang_vel = ang_vel + self.rng.normal(0.0, noise_std, size=3).astype(np.float32)

        state = np.concatenate([dof_pos, dof_vel, projected_gravity, ang_vel], axis=0)

        # Roll histories (most recent at index 0)
        if self.step_count > 0:
            self.history_dof_pos[1:] = self.history_dof_pos[:-1]
            self.history_dof_vel[1:] = self.history_dof_vel[:-1]
            self.history_projected_gravity[1:] = self.history_projected_gravity[:-1]
            self.history_ang_vel[1:] = self.history_ang_vel[:-1]
            self.history_action[1:] = self.history_action[:-1]

        self.history_dof_pos[0] = dof_pos
        self.history_dof_vel[0] = dof_vel
        self.history_projected_gravity[0] = projected_gravity
        self.history_ang_vel[0] = ang_vel
        self.history_action[0] = self.last_action

        history = np.concatenate(
            [
                self.history_action.reshape(-1),
                self.history_ang_vel.reshape(-1),
                self.history_dof_pos.reshape(-1),
                self.history_dof_vel.reshape(-1),
                self.history_projected_gravity.reshape(-1),
            ]
        ).astype(np.float32)

        if include_privileged:
            priv = self._compute_privileged_state_fast()
        else:
            priv = np.zeros(463, dtype=np.float32)

        return {
            "state": state,
            "history_actor": history,
            "last_action": self.last_action.copy(),
            "privileged_state": priv,
            "extero": self.get_extero_obs(),
        }


class ParallelG1Arena:
    """
    Multi-threaded parallel MuJoCo G1 Arena.
    Exploits MuJoCo C++ GIL release for high-throughput parallel rollouts with zero IPC overhead.
    """

    def __init__(
        self,
        num_envs: int = 32,
        arena_mode: str = "gauntlet",
        num_threads: int = 16,
        seed: int = 0,
    ):
        xml_path = build_arena_xml()
        self.num_envs = num_envs
        self.envs = [
            G1ArenaEnv(xml_path=xml_path, arena_mode=arena_mode, seed=seed + i * 1009)
            for i in range(num_envs)
        ]
        self.pool = ThreadPoolExecutor(max_workers=min(num_threads, num_envs))

    def _stack_obs(self, obs_list: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in obs_list[0].keys()}

    def reset_all(
        self,
        specs: Optional[Sequence[PerturbationSpec]] = None,
        random_init_yaw: bool = False,
        enable_pillars: bool = False,
    ) -> Dict[str, np.ndarray]:
        def _reset_one(i: int):
            sp = specs[i] if specs is not None else None
            return self.envs[i].reset(spec=sp, random_init_yaw=random_init_yaw, enable_pillars=enable_pillars)

        obs_list = list(self.pool.map(_reset_one, range(self.num_envs)))
        return self._stack_obs(obs_list)

    def step_all(
        self,
        actions: np.ndarray,
        include_privileged: bool = True,
    ) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
        def _step_one(i: int):
            return self.envs[i].step(actions[i], include_privileged=include_privileged)

        results = list(self.pool.map(_step_one, range(self.num_envs)))
        obs_list = [r[0] for r in results]
        infos = [r[1] for r in results]
        return self._stack_obs(obs_list), infos

    def reset_indices(
        self,
        indices: Sequence[int],
        specs: Optional[Sequence[PerturbationSpec]] = None,
        random_init_yaw: bool = False,
        enable_pillars: bool = False,
    ) -> Dict[int, Dict[str, np.ndarray]]:
        if not indices:
            return {}

        def _reset_one(idx_pos: int):
            env_i = indices[idx_pos]
            sp = specs[idx_pos] if specs is not None else None
            return env_i, self.envs[env_i].reset(spec=sp, random_init_yaw=random_init_yaw, enable_pillars=enable_pillars)

        out = list(self.pool.map(_reset_one, range(len(indices))))
        return dict(out)

    def close(self):
        self.pool.shutdown(wait=False)
