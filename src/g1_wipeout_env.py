"""
Cortex-Z 2.0: Official CPU STL MuJoCo 3D Whole-Body Wipeout Arena.

Real rigid-body 3D MuJoCo obstacle & combat-dodge arena for the Unitree G1 29-DoF humanoid:
  - 3 Solid 3D Vertical Pillars (`pillar_0..2`, r=0.30m, h=1.70m) forcing egocentric slalom weaving
  - 1 Static Low Overhead Limbo Gate (`beam_0`, z_bottom=1.10m, z_top=1.24m) + side posts
  - 1 Moving Sweeping Overhead Limbo Bar (`beam_1`, z_bottom=1.10m, z_top=1.24m, sweeps across arena)
  - 1 Rigid Knockdown Wrecking Ball / Cannonball (`cannonball`, mass=2.8kg, r=0.20m)
  - Real `head_col` sphere (density=0, zero mass/inertia change) on `head_link` so standing G1
    physically smacks overhead beams while duck-walking (`move-ego-low0.6`) glides cleanly underneath!
  - 100% Onboard Egocentric Dual-Ring 32-Ray LiDAR (`16` lower rays @ z=0.62m + `16` upper rays @ z=1.17m)
    across 2 frames (`64D` temporal depth perception — ZERO privileged obstacle or ball coordinates!)
  - NO episode death on fall: supports 4-orientation knockdown starts & mid-episode knockdowns
    so policies must autonomously recover off the floor via the Riemannian skill manifold and keep running!
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

from src.g1_arena_env import (
    ACTION_RESCALE,
    ACTION_SCALES,
    BASE_G1_XML,
    DEFAULT_JOINT_POS,
    JOINT_INDEX,
    KD_GAINS,
    KP_GAINS,
    PROJECT_ROOT,
    heading_angle_from_wxyz,
    quat_wxyz_to_rotmat,
)

NUM_DOFS = 29
HIST_STEPS = 4
SUBSTEPS = 4
REF_XML = BASE_G1_XML
WIPEOUT_G1_XML = PROJECT_ROOT / "assets" / "g1_wipeout_arena.xml"

# Exact shared obstacle constants (used identically in CPU STL & GPU MJWarp!)
NUM_PILLARS = 3
PILLAR_RADIUS = 0.30
PILLAR_HALF_H = 0.85  # z in [0.0, 1.70]

BEAM0_HALF_LEN = 1.65  # 3.30m wide static limbo gate
BEAM1_HALF_LEN = 2.00  # 4.00m wide sweeping limbo bar
BEAM_HALF_THICK = 0.085
BEAM_HALF_H = 0.065
BEAM_Z_CENTER = 1.13   # z_bottom = 1.065m (standing top=1.265m & semi-crouch 1.17m HIT; true duck <=1.05m CLEARS!)
POST_RADIUS = 0.09

BALL_RADIUS = 0.20
LIDAR_N_ANGLES = 16
LIDAR_MAX_RANGE = 5.0
LIDAR_Z_LOW = 0.62
LIDAR_Z_HIGH = 1.13


def ensure_wipeout_xml(out_path: Path = WIPEOUT_G1_XML) -> Path:
    """Build official CPU STL Unitree G1 XML augmented with real colliding Wipeout obstacles."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(REF_XML)
    root = tree.getroot()

    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", str((REF_XML.parent / "meshes").resolve()))

    # Add massless physical head collision sphere (density=0 -> ZERO mass/inertia alteration!)
    # Standing walk head_col top ~= 1.265m -> physically collides with beams (z_bottom=1.10m).
    # Duck-walk (`move-ego-low0.6`) head_col top ~= 1.045m -> clears beams cleanly!
    for body in root.iter("body"):
        if body.attrib.get("name") == "head_link":
            ET.SubElement(
                body,
                "geom",
                {
                    "name": "head_col",
                    "type": "sphere",
                    "pos": "0 0 0.04",
                    "size": "0.095",
                    "contype": "1",
                    "conaffinity": "1",
                    "density": "0",
                    "group": "3",
                    "rgba": "0.2 0.2 0.2 0.0",
                },
            )
            break

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "wipeout_grid",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.10 0.14 0.22",
            "rgb2": "0.14 0.20 0.30",
            "width": "512",
            "height": "512",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "wipeout_floor",
            "texture": "wipeout_grid",
            "texrepeat": "36 36",
            "reflectance": "0.18",
        },
    )

    worldbody = root.find("worldbody")
    assert worldbody is not None

    # Replace floor material with sleek Wipeout dark-slate grid (priority="1" so floor friction governs foot contacts!)
    for wb in root.findall("worldbody"):
        for g in wb.findall("geom"):
            if g.attrib.get("name") == "floor" or g.attrib.get("type") == "plane":
                g.set("name", "floor")
                g.set("material", "wipeout_floor")
                g.set("friction", "1.0 0.005 0.0001")
                g.set("priority", "1")

    # 3 Solid Vertical Pillars (mocap, real collisions)
    for k in range(NUM_PILLARS):
        pb = ET.SubElement(
            worldbody,
            "body",
            {"name": f"pillar_{k}", "mocap": "true", "pos": f"{12.0 + k*2.0} 12.0 {PILLAR_HALF_H}"},
        )
        ET.SubElement(
            pb,
            "geom",
            {
                "name": f"pillar_{k}_geom",
                "type": "cylinder",
                "size": f"{PILLAR_RADIUS} {PILLAR_HALF_H}",
                "contype": "1",
                "conaffinity": "1",
                "rgba": "0.14 0.48 0.96 1.0",
            },
        )
        # Subtle glowing top cap ring for crisp readability
        ET.SubElement(
            pb,
            "geom",
            {
                "name": f"pillar_{k}_cap",
                "type": "cylinder",
                "pos": f"0 0 {PILLAR_HALF_H - 0.03}",
                "size": f"{PILLAR_RADIUS + 0.02} 0.035",
                "contype": "0",
                "conaffinity": "0",
                "rgba": "0.35 0.78 1.0 1.0",
            },
        )

    # Beam 0: Static Low Overhead Limbo Gate (neon hazard orange-red + side posts)
    b0 = ET.SubElement(
        worldbody,
        "body",
        {"name": "beam_0", "mocap": "true", "pos": "15.0 -15.0 0.0"},
    )
    ET.SubElement(
        b0,
        "geom",
        {
            "name": "beam_0_bar",
            "type": "box",
            "pos": f"0 0 {BEAM_Z_CENTER}",
            "size": f"{BEAM0_HALF_LEN} {BEAM_HALF_THICK} {BEAM_HALF_H}",
            "contype": "1",
            "conaffinity": "1",
            "rgba": "0.98 0.26 0.14 1.0",
        },
    )
    for sgn, tag in ((-1.0, "L"), (1.0, "R")):
        ET.SubElement(
            b0,
            "geom",
            {
                "name": f"beam_0_post_{tag}",
                "type": "cylinder",
                "pos": f"{sgn * BEAM0_HALF_LEN:.3f} 0 {BEAM_Z_CENTER * 0.52:.3f}",
                "size": f"{POST_RADIUS} {BEAM_Z_CENTER * 0.52:.3f}",
                "contype": "1",
                "conaffinity": "1",
                "rgba": "0.28 0.32 0.40 1.0",
            },
        )

    # Beam 1: Sweeping Overhead Limbo Bar (glowing amber-gold + side posts)
    b1 = ET.SubElement(
        worldbody,
        "body",
        {"name": "beam_1", "mocap": "true", "pos": "-15.0 -15.0 0.0"},
    )
    ET.SubElement(
        b1,
        "geom",
        {
            "name": "beam_1_bar",
            "type": "box",
            "pos": f"0 0 {BEAM_Z_CENTER}",
            "size": f"{BEAM1_HALF_LEN} {BEAM_HALF_THICK} {BEAM_HALF_H}",
            "contype": "1",
            "conaffinity": "1",
            "rgba": "0.98 0.72 0.10 1.0",
        },
    )
    for sgn, tag in ((-1.0, "L"), (1.0, "R")):
        ET.SubElement(
            b1,
            "geom",
            {
                "name": f"beam_1_post_{tag}",
                "type": "cylinder",
                "pos": f"{sgn * BEAM1_HALF_LEN:.3f} 0 {BEAM_Z_CENTER * 0.52:.3f}",
                "size": f"{POST_RADIUS} {BEAM_Z_CENTER * 0.52:.3f}",
                "contype": "1",
                "conaffinity": "1",
                "rgba": "0.42 0.36 0.22 1.0",
            },
        )

    # Target Waypoint Beacon (mocap, non-colliding emerald pad + floating orb)
    tgt = ET.SubElement(worldbody, "body", {"name": "target_marker", "mocap": "true", "pos": "3.0 0.0 0.02"})
    ET.SubElement(
        tgt,
        "geom",
        {
            "name": "target_pad",
            "type": "cylinder",
            "size": "0.45 0.025",
            "contype": "0",
            "conaffinity": "0",
            "rgba": "0.08 0.95 0.54 0.85",
        },
    )
    ET.SubElement(
        tgt,
        "geom",
        {
            "name": "target_orb",
            "type": "sphere",
            "pos": "0 0 0.55",
            "size": "0.14",
            "contype": "0",
            "conaffinity": "0",
            "rgba": "0.14 1.0 0.68 0.92",
        },
    )

    # Heavy Physical Cannonball / Knockdown Wrecking Ball (free body, real rigid collision)
    ball = ET.SubElement(worldbody, "body", {"name": "cannonball", "pos": "20.0 20.0 1.0"})
    ET.SubElement(ball, "freejoint", {"name": "cannonball_free"})
    ET.SubElement(
        ball,
        "geom",
        {
            "name": "cannonball_geom",
            "type": "sphere",
            "size": f"{BALL_RADIUS}",
            "mass": "2.8",
            "contype": "1",
            "conaffinity": "1",
            "rgba": "0.96 0.16 0.20 1.0",
        },
    )

    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=False)
    return out_path


# ---------------------------------------------------------------------------
# Exact Analytic Dual-Ring 32-Ray Onboard LiDAR (100% Parity CPU <-> GPU!)
# ---------------------------------------------------------------------------

def _ray_circle_2d(
    ox: np.ndarray, oy: np.ndarray, dx: np.ndarray, dy: np.ndarray,
    cx: float, cy: float, r: float, max_r: float,
) -> np.ndarray:
    """Exact 2D ray-circle intersection distance for arrays of rays (N,)."""
    fx = ox - cx
    fy = oy - cy
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4.0 * c
    hit = disc >= 0.0
    t = np.full_like(dx, max_r, dtype=np.float32)
    if np.any(hit):
        sq = np.sqrt(np.maximum(disc[hit], 0.0))
        t1 = (-b[hit] - sq) * 0.5
        t2 = (-b[hit] + sq) * 0.5
        valid1 = t1 >= 0.02
        valid2 = (t1 < 0.02) & (t2 >= 0.02)
        th = np.full_like(t1, max_r)
        th = np.where(valid1, t1, np.where(valid2, 0.02, max_r))
        t[hit] = np.minimum(th, max_r)
    return t


def _ray_obb_2d(
    ox: np.ndarray, oy: np.ndarray, dx: np.ndarray, dy: np.ndarray,
    bx: float, by: float, byaw: float, hx: float, hy: float, max_r: float,
) -> np.ndarray:
    """Exact 2D ray-oriented-box intersection in beam local frame."""
    c = math.cos(byaw)
    s = math.sin(byaw)
    rx = ox - bx
    ry = oy - by
    # Transform ray origin & dir into box local coords
    lox = c * rx + s * ry
    loy = -s * rx + c * ry
    ldx = c * dx + s * dy
    ldy = -s * dx + c * dy

    inv_x = np.where(np.abs(ldx) > 1e-7, 1.0 / np.where(np.abs(ldx) > 1e-7, ldx, 1.0), 1e9)
    inv_y = np.where(np.abs(ldy) > 1e-7, 1.0 / np.where(np.abs(ldy) > 1e-7, ldy, 1.0), 1e9)

    tx1 = (-hx - lox) * inv_x
    tx2 = (hx - lox) * inv_x
    tmin_x = np.minimum(tx1, tx2)
    tmax_x = np.maximum(tx1, tx2)

    ty1 = (-hy - loy) * inv_y
    ty2 = (hy - loy) * inv_y
    tmin_y = np.minimum(ty1, ty2)
    tmax_y = np.maximum(ty1, ty2)

    # Handle rays parallel to axis cleanly
    par_x = np.abs(ldx) <= 1e-7
    tmin_x = np.where(par_x, np.where(np.abs(lox) <= hx, -1e9, 1e9), tmin_x)
    tmax_x = np.where(par_x, np.where(np.abs(lox) <= hx, 1e9, -1e9), tmax_x)

    par_y = np.abs(ldy) <= 1e-7
    tmin_y = np.where(par_y, np.where(np.abs(loy) <= hy, -1e9, 1e9), tmin_y)
    tmax_y = np.where(par_y, np.where(np.abs(loy) <= hy, 1e9, -1e9), tmax_y)

    t_enter = np.maximum(tmin_x, tmin_y)
    t_exit = np.minimum(tmax_x, tmax_y)
    hit = (t_exit >= np.maximum(t_enter, 0.02)) & (t_enter <= max_r)
    t_hit = np.where(t_enter >= 0.02, t_enter, 0.02)
    return np.where(hit, np.minimum(t_hit, max_r), max_r).astype(np.float32)


def compute_dual_ring_lidar_np(
    robot_xy: np.ndarray,
    robot_yaw: float,
    pillars_xy: np.ndarray,           # (3, 2)
    beam0_xy_yaw: Tuple[float, float, float],
    beam1_xy_yaw: Tuple[float, float, float],
    ball_xyz: np.ndarray,             # (3,)
    ball_active: bool,
    max_r: float = LIDAR_MAX_RANGE,
) -> np.ndarray:
    """
    Returns (32,) float32 normalized ranges in [0, 1]:
      [0:16]  = lower chest/waist ring @ z=0.62m (pillars, beam posts, low cannonball)
      [16:32] = upper head/overhead ring @ z=1.17m (pillars, BOTH overhead beams + posts, high cannonball)
    """
    angles = robot_yaw + np.linspace(0.0, 2.0 * math.pi, LIDAR_N_ANGLES, endpoint=False, dtype=np.float32)
    dx = np.cos(angles)
    dy = np.sin(angles)
    ox = np.full(LIDAR_N_ANGLES, float(robot_xy[0]), dtype=np.float32)
    oy = np.full(LIDAR_N_ANGLES, float(robot_xy[1]), dtype=np.float32)

    low_d = np.full(LIDAR_N_ANGLES, max_r, dtype=np.float32)
    high_d = np.full(LIDAR_N_ANGLES, max_r, dtype=np.float32)

    # 1. Pillars hit BOTH lower and upper rings (z in [0, 1.70])
    for k in range(pillars_xy.shape[0]):
        d = _ray_circle_2d(ox, oy, dx, dy, float(pillars_xy[k, 0]), float(pillars_xy[k, 1]), PILLAR_RADIUS, max_r)
        low_d = np.minimum(low_d, d)
        high_d = np.minimum(high_d, d)

    # 2. Beams: side posts hit BOTH rings; overhead horizontal bar hits ONLY upper ring!
    for (bx, by, byaw), hlen in ((beam0_xy_yaw, BEAM0_HALF_LEN), (beam1_xy_yaw, BEAM1_HALF_LEN)):
        cb, sb = math.cos(byaw), math.sin(byaw)
        for sgn in (-1.0, 1.0):
            px = bx + sgn * hlen * cb
            py = by + sgn * hlen * sb
            dp = _ray_circle_2d(ox, oy, dx, dy, px, py, POST_RADIUS, max_r)
            low_d = np.minimum(low_d, dp)
            high_d = np.minimum(high_d, dp)
        dbar = _ray_obb_2d(ox, oy, dx, dy, bx, by, byaw, hlen, BEAM_HALF_THICK, max_r)
        high_d = np.minimum(high_d, dbar)

    # 3. Active cannonball intersects ring if its sphere overlaps ring height
    if ball_active:
        bz = float(ball_xyz[2])
        for z_ring, arr in ((LIDAR_Z_LOW, "low"), (LIDAR_Z_HIGH, "high")):
            dz = abs(bz - z_ring)
            if dz < BALL_RADIUS + 0.28:  # sensor vertical FOV band (+/- 28cm) so mid-chest balls register cleanly
                r_eff = max(BALL_RADIUS * 0.7, math.sqrt(max(BALL_RADIUS * BALL_RADIUS - min(dz, BALL_RADIUS * 0.7) ** 2, 0.01)))
                db = _ray_circle_2d(ox, oy, dx, dy, float(ball_xyz[0]), float(ball_xyz[1]), r_eff, max_r)
                if arr == "low":
                    low_d = np.minimum(low_d, db)
                else:
                    high_d = np.minimum(high_d, db)

    return np.concatenate([low_d, high_d], axis=0) / max_r


# ---------------------------------------------------------------------------
# Wipeout Scenario Spec
# ---------------------------------------------------------------------------

@dataclass
class WipeoutSpec:
    name: str = "wipeout_nominal"
    enable_pillars: bool = True
    enable_static_beam: bool = True
    enable_sweeping_beam: bool = True
    sweeping_speed: float = 1.05
    cannonball_enabled: bool = True
    cannonball_interval: int = 85
    cannonball_speed: float = 7.2
    cannonball_spawn_dist: float = 4.6
    # Knockdown / get-up stress tests
    init_knockdown_pose: Optional[str] = None  # None | "random" | "face_down" | "back_down" | "left_side" | "right_side"
    mid_knockdown_step: int = -1               # If >0, launches a heavy knockdown wrecking ball or impulse at this step
    # Physical / IRL stress tests
    floor_friction: float = 1.0
    payload_kg: float = 0.0
    actuator_scales: Dict[str, float] = field(default_factory=dict)
    action_delay_steps: int = 0
    obs_noise_std: float = 0.0
    lidar_noise_std: float = 0.0
    onset_step: int = 20


# ---------------------------------------------------------------------------
# Official CPU STL Whole-Body Wipeout Environment
# ---------------------------------------------------------------------------

class G1WipeoutEnv:
    """Official full-fidelity CPU STL Unitree G1 29-DoF Whole-Body Wipeout Arena."""

    def __init__(self, seed: int = 42):
        self.xml_path = ensure_wipeout_xml()
        self.mjm = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.mjm.opt.timestep = 0.005
        self.mjd = mujoco.MjData(self.mjm)
        self.rng = np.random.default_rng(seed)

        self.base_floor_friction = self.mjm.geom_friction.copy()
        self.base_body_mass = self.mjm.body_mass.copy()
        self.default_joint_pos = np.asarray(DEFAULT_JOINT_POS, dtype=np.float64)
        self.kp_gains = np.asarray(KP_GAINS, dtype=np.float64)
        self.kd_gains = np.asarray(KD_GAINS, dtype=np.float64)
        self.action_scales = np.asarray(ACTION_SCALES, dtype=np.float64)
        self.action_rescale = float(ACTION_RESCALE)
        self.torque_limits = self.mjm.actuator_ctrlrange[:NUM_DOFS, 1].astype(np.float64).copy()
        self.joint_name_to_idx: Dict[str, int] = dict(JOINT_INDEX)

        self.floor_gid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.torso_bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.pelvis_bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.head_bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "head_link")

        self.pillar_mids = [
            int(self.mjm.body_mocapid[mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, f"pillar_{k}")])
            for k in range(NUM_PILLARS)
        ]
        self.beam0_mid = int(self.mjm.body_mocapid[mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "beam_0")])
        self.beam1_mid = int(self.mjm.body_mocapid[mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "beam_1")])
        self.target_mid = int(self.mjm.body_mocapid[mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "target_marker")])

        self.ball_bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "cannonball")
        self.ball_jid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_JOINT, "cannonball_free")
        self.ball_qpos_adr = int(self.mjm.jnt_qposadr[self.ball_jid])
        self.ball_qvel_adr = int(self.mjm.jnt_dofadr[self.ball_jid])

        # Precompute geom ID sets for exact MuJoCo rigid-contact detection!
        self.mjm.geom_priority[self.floor_gid] = 1
        self.beam_gids = set()
        self.pillar_gids = set()
        self.ball_gids = set()
        self.robot_gids = set()
        self.left_knee_gids = set()
        self.right_knee_gids = set()
        for gid in range(self.mjm.ngeom):
            b = int(self.mjm.geom_bodyid[gid])
            if b == 0:
                continue
            bn = mujoco.mj_id2name(self.mjm, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            gn = mujoco.mj_id2name(self.mjm, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if "beam_0_bar" in gn or "beam_1_bar" in gn:
                self.beam_gids.add(gid)
            elif "pillar_" in bn or "_post_" in gn:
                self.pillar_gids.add(gid)
            elif "cannonball" in bn:
                self.ball_gids.add(gid)
            elif "target" not in bn:
                self.robot_gids.add(gid)
                if "left_knee" in bn:
                    self.left_knee_gids.add(gid)
                elif "right_knee" in bn:
                    self.right_knee_gids.add(gid)
        self.knee_self_collisions = 0

        self.joint_name_to_idx: Dict[str, int] = {}
        for j in range(self.mjm.njnt):
            jname = mujoco.mj_id2name(self.mjm, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jname and self.mjm.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                qadr = int(self.mjm.jnt_qposadr[j])
                if 7 <= qadr < 7 + NUM_DOFS:
                    self.joint_name_to_idx[jname] = qadr - 7

        self.spec = WipeoutSpec()
        self.step_count = 0
        self.fault_active = False
        self.actuator_health = np.ones(NUM_DOFS, dtype=np.float32)

        self.last_action = np.zeros(NUM_DOFS, dtype=np.float32)
        self.hist_dof_pos = np.zeros((HIST_STEPS, NUM_DOFS), dtype=np.float32)
        self.hist_dof_vel = np.zeros((HIST_STEPS, NUM_DOFS), dtype=np.float32)
        self.hist_proj_g = np.zeros((HIST_STEPS, 3), dtype=np.float32)
        self.hist_ang_vel = np.zeros((HIST_STEPS, 3), dtype=np.float32)
        self.hist_actions = np.zeros((HIST_STEPS, NUM_DOFS), dtype=np.float32)
        self.action_queue: List[np.ndarray] = []

        # Obstacle & course state
        self.target_xy = np.array([3.6, 0.0], dtype=np.float32)
        self.pillars_xy = np.full((NUM_PILLARS, 2), 20.0, dtype=np.float32)
        self.beam0_xy = np.array([20.0, -20.0], dtype=np.float32)
        self.beam0_yaw = 0.0
        self.beam1_anchor_xy = np.array([-20.0, -20.0], dtype=np.float32)
        self.beam1_xy = np.array([-20.0, -20.0], dtype=np.float32)
        self.beam1_yaw = 0.0
        self.beam1_phase = 0.0
        self.beam1_amp = 2.1

        self.ball_active = False
        self.ball_cooldown = 40
        self.ball_hit_this_launch = False
        self.ball_min_dist = 10.0

        # LiDAR 2-frame history (32D now + 32D 40ms ago)
        self.lidar_hist = np.ones((3, 32), dtype=np.float32)

        # Beam crossing & knockdown recovery trackers
        self.beam0_prev_side = 0.0
        self.beam1_prev_side = 0.0
        self.beam0_crossed_cd = 0
        self.beam1_crossed_cd = 0

        self.down_steps = 0
        self.stand_streak = 0
        self.awaiting_recovery = False
        self.was_knocked_down_ep = False

        # Episode metrics
        self.targets_reached = 0
        self.beams_ducked = 0
        self.beam_hits = 0
        self.pillar_hits = 0
        self.ball_dodges = 0
        self.ball_hits = 0
        self.knockdowns = 0
        self.recoveries = 0

    def _set_mocap_pose(self, mid: int, x: float, y: float, z: float, yaw: float) -> None:
        self.mjd.mocap_pos[mid] = [x, y, z]
        self.mjd.mocap_quat[mid] = [math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)]

    def _sync_obstacle_mocaps(self) -> None:
        for k in range(NUM_PILLARS):
            self._set_mocap_pose(self.pillar_mids[k], float(self.pillars_xy[k, 0]), float(self.pillars_xy[k, 1]), PILLAR_HALF_H, 0.0)
        self._set_mocap_pose(self.beam0_mid, float(self.beam0_xy[0]), float(self.beam0_xy[1]), 0.0, self.beam0_yaw)
        self._set_mocap_pose(self.beam1_mid, float(self.beam1_xy[0]), float(self.beam1_xy[1]), 0.0, self.beam1_yaw)
        self._set_mocap_pose(self.target_mid, float(self.target_xy[0]), float(self.target_xy[1]), 0.02, 0.0)

    def _layout_course_for_target(self) -> None:
        """Place next waypoint + fresh obstacle corridor (limbo gate + sweeping bar + pillars) ahead of robot."""
        rx, ry = float(self.mjd.qpos[0]), float(self.mjd.qpos[1])
        ryaw = heading_angle_from_wxyz(self.mjd.qpos[3:7])

        # Spawn waypoint 3.4 - 4.4 m ahead within +/- 75 deg of current heading
        ang = ryaw + float(self.rng.uniform(-1.15, 1.15))
        dist = float(self.rng.uniform(3.4, 4.4))
        tx = rx + dist * math.cos(ang)
        ty = ry + dist * math.sin(ang)
        self.target_xy = np.array([tx, ty], dtype=np.float32)

        ux, uy = math.cos(ang), math.sin(ang)
        nx, ny = -uy, ux  # perpendicular left vector

        # Static Limbo Gate `beam_0`: spans perpendicular across the corridor at 45% distance!
        if self.spec.enable_static_beam:
            d0 = dist * 0.45
            self.beam0_xy = np.array([rx + d0 * ux, ry + d0 * uy], dtype=np.float32)
            # Bar local X axis lies along (nx, ny) -> perpendicular to travel direction!
            self.beam0_yaw = ang + math.pi * 0.5
        else:
            self.beam0_xy = np.array([25.0, -25.0], dtype=np.float32)
            self.beam0_yaw = 0.0

        # Sweeping Limbo Bar `beam_1`: sweeps along corridor around 72% distance!
        if self.spec.enable_sweeping_beam:
            d1 = dist * 0.72
            self.beam1_anchor_xy = np.array([rx + d1 * ux, ry + d1 * uy], dtype=np.float32)
            self.beam1_yaw = ang + math.pi * 0.5
            self.beam1_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
            self.beam1_xy = self.beam1_anchor_xy.copy()
        else:
            self.beam1_anchor_xy = np.array([-25.0, -25.0], dtype=np.float32)
            self.beam1_xy = self.beam1_anchor_xy.copy()
            self.beam1_yaw = 0.0

        # 3 Solid Vertical Pillars flanking/blocking the corridor (never overlapping robot or target!)
        if self.spec.enable_pillars:
            s_sign = float(self.rng.choice([-1.0, 1.0]))
            # Pillar 0: near center-offset before beam_0 (forces weave right before ducking!)
            p0 = np.array([rx + 1.15 * ux + s_sign * 0.48 * nx, ry + 1.15 * uy + s_sign * 0.48 * ny], dtype=np.float32)
            # Pillar 1: opposite side after beam_0 (forces S-curve slalom!)
            p1 = np.array([rx + (dist * 0.68) * ux - s_sign * 0.55 * nx, ry + (dist * 0.68) * uy - s_sign * 0.55 * ny], dtype=np.float32)
            # Pillar 2: flank blocker to prevent trivial wide looping around beam_0
            p2 = np.array([rx + (dist * 0.30) * ux - s_sign * 1.35 * nx, ry + (dist * 0.30) * uy - s_sign * 1.35 * ny], dtype=np.float32)
            self.pillars_xy = np.stack([p0, p1, p2], axis=0)
        else:
            self.pillars_xy = np.full((NUM_PILLARS, 2), 25.0, dtype=np.float32)

        self.beam0_prev_side = self._signed_beam_dist(self.beam0_xy, self.beam0_yaw)
        self.beam1_prev_side = self._signed_beam_dist(self.beam1_xy, self.beam1_yaw)
        self._sync_obstacle_mocaps()

    def _signed_beam_dist(self, bxy: np.ndarray, byaw: float) -> float:
        """Signed distance perpendicular to beam bar (local Y coordinate of robot in beam frame)."""
        rx, ry = float(self.mjd.qpos[0]) - float(bxy[0]), float(self.mjd.qpos[1]) - float(bxy[1])
        return -math.sin(byaw) * rx + math.cos(byaw) * ry

    def _local_beam_x(self, bxy: np.ndarray, byaw: float) -> float:
        rx, ry = float(self.mjd.qpos[0]) - float(bxy[0]), float(self.mjd.qpos[1]) - float(bxy[1])
        return math.cos(byaw) * rx + math.sin(byaw) * ry

    def _park_ball(self) -> None:
        self.mjd.qpos[self.ball_qpos_adr : self.ball_qpos_adr + 3] = [25.0, 25.0, 1.0]
        self.mjd.qpos[self.ball_qpos_adr + 3 : self.ball_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.mjd.qvel[self.ball_qvel_adr : self.ball_qvel_adr + 6] = 0.0
        self.ball_active = False

    def launch_cannonball(self, speed: Optional[float] = None, head_height: Optional[bool] = None) -> None:
        rx, ry = float(self.mjd.qpos[0]), float(self.mjd.qpos[1])
        ryaw = heading_angle_from_wxyz(self.mjd.qpos[3:7])
        ang = ryaw + float(self.rng.uniform(-0.85, 0.85))
        dist = float(self.spec.cannonball_spawn_dist)
        sx = rx + dist * math.cos(ang)
        sy = ry + dist * math.sin(ang)
        if head_height is None:
            head_height = bool(self.rng.random() < 0.40)
        sz = 1.15 if head_height else float(self.rng.uniform(0.72, 0.92))

        spd = float(speed if speed is not None else self.spec.cannonball_speed)
        t_flight = dist / max(spd, 2.0)
        lead = min(t_flight * 0.80, 0.55)
        aim_x = rx + float(np.clip(self.mjd.qvel[0], -2.0, 2.0)) * lead
        aim_y = ry + float(np.clip(self.mjd.qvel[1], -2.0, 2.0)) * lead
        vx = (aim_x - sx) / t_flight
        vy = (aim_y - sy) / t_flight
        vz = 0.5 * 9.81 * t_flight

        self.mjd.qpos[self.ball_qpos_adr : self.ball_qpos_adr + 3] = [sx, sy, sz]
        self.mjd.qpos[self.ball_qpos_adr + 3 : self.ball_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.mjd.qvel[self.ball_qvel_adr : self.ball_qvel_adr + 6] = [vx, vy, vz, 0.0, 0.0, 0.0]
        self.ball_active = True
        self.ball_hit_this_launch = False
        self.ball_min_dist = dist

    def trigger_knockdown(self, pose: str = "random") -> None:
        """Apply a realistic physical knockdown impulse or pose (used for stress tests & Game Master)."""
        if pose == "impulse":
            # Strong physical shove to torso that knocks the robot down naturally!
            # NOTE (P0-2 fix): reset stand_streak=0 and DO NOT arm awaiting_recovery prematurely —
            # recovery arms strictly via is_down (down_steps >= 10) once the robot actually hits the floor!
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            self.mjd.qvel[0] += 3.8 * math.cos(ang)
            self.mjd.qvel[1] += 3.8 * math.sin(ang)
            self.mjd.qvel[2] -= 1.2
            self.mjd.qvel[3] += float(self.rng.uniform(-4.5, 4.5))
            self.mjd.qvel[4] += float(self.rng.uniform(-4.5, 4.5))
            self.stand_streak = 0
            return

        if pose == "random":
            pose = str(self.rng.choice(["face_down", "back_down", "left_side", "right_side"]))
        self.mjd.qpos[2] = 0.24
        yaw = float(self.rng.uniform(-math.pi, math.pi))
        cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
        if pose == "face_down":
            qt = np.array([math.cos(0.75), 0.0, math.sin(0.75), 0.0])
        elif pose == "back_down":
            qt = np.array([math.cos(-0.75), 0.0, math.sin(-0.75), 0.0])
        elif pose == "left_side":
            qt = np.array([math.cos(0.75), math.sin(0.75), 0.0, 0.0])
        else:
            qt = np.array([math.cos(-0.75), math.sin(-0.75), 0.0, 0.0])
        # Compose yaw * tilt
        w1, x1, y1, z1 = cy, 0.0, 0.0, sy
        w2, x2, y2, z2 = qt
        self.mjd.qpos[3:7] = [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
        self.mjd.qvel[:6] = 0.0
        mujoco.mj_forward(self.mjm, self.mjd)
        self.awaiting_recovery = True
        self.was_knocked_down_ep = True
        self.down_steps = 15
        self.stand_streak = 0
        self.knockdowns += 1

    def _apply_fault(self) -> None:
        if self.fault_active:
            return
        self.fault_active = True
        self.mjm.geom_priority[self.floor_gid] = 1
        self.mjm.geom_friction[self.floor_gid, 0] = self.spec.floor_friction
        self.mjm.body_mass[self.torso_bid] = self.base_body_mass[self.torso_bid] + self.spec.payload_kg
        self.actuator_health[:] = 1.0
        for jname, scale in self.spec.actuator_scales.items():
            if jname in self.joint_name_to_idx:
                self.actuator_health[self.joint_name_to_idx[jname]] = float(scale)

    def _reset_physics_mods(self) -> None:
        self.mjm.geom_friction[:] = self.base_floor_friction
        self.mjm.body_mass[:] = self.base_body_mass
        self.actuator_health[:] = 1.0
        self.fault_active = False

    def _compute_obs_and_policy_vec(self) -> Dict[str, np.ndarray]:
        qpos = self.mjd.qpos
        qvel = self.mjd.qvel
        quat = qpos[3:7]
        dof_pos = (qpos[7 : 7 + NUM_DOFS] - self.default_joint_pos).astype(np.float32)
        dof_vel = qvel[6 : 6 + NUM_DOFS].astype(np.float32)
        R = quat_wxyz_to_rotmat(quat)
        proj_g = (-R[2, :]).astype(np.float32)
        ang_vel = (qvel[3:6] * 0.25).astype(np.float32)

        ns = float(self.spec.obs_noise_std)
        if ns > 0.0:
            dof_pos = dof_pos + self.rng.normal(0.0, ns, size=NUM_DOFS).astype(np.float32)
            dof_vel = dof_vel + self.rng.normal(0.0, ns * 2.0, size=NUM_DOFS).astype(np.float32)
            proj_g = proj_g + self.rng.normal(0.0, ns, size=3).astype(np.float32)
            proj_g = proj_g / max(float(np.linalg.norm(proj_g)), 1e-6)
            ang_vel = ang_vel + self.rng.normal(0.0, ns, size=3).astype(np.float32)

        state = np.concatenate([dof_pos, dof_vel, proj_g, ang_vel], axis=0)

        # Roll onboard actor history buffers (matching BFM-Zero exact order: most recent at [0] BEFORE flattening)
        if self.step_count > 0:
            self.hist_dof_pos[1:] = self.hist_dof_pos[:-1]
            self.hist_dof_vel[1:] = self.hist_dof_vel[:-1]
            self.hist_proj_g[1:] = self.hist_proj_g[:-1]
            self.hist_ang_vel[1:] = self.hist_ang_vel[:-1]
            self.hist_actions[1:] = self.hist_actions[:-1]
        self.hist_dof_pos[0] = dof_pos
        self.hist_dof_vel[0] = dof_vel
        self.hist_proj_g[0] = proj_g
        self.hist_ang_vel[0] = ang_vel
        self.hist_actions[0] = self.last_action

        hist_actor = np.concatenate(
            [
                self.hist_actions.reshape(-1),
                self.hist_ang_vel.reshape(-1),
                self.hist_dof_pos.reshape(-1),
                self.hist_dof_vel.reshape(-1),
                self.hist_proj_g.reshape(-1),
            ],
            axis=0,
        ).astype(np.float32)

        # 100% Onboard Egocentric Dual-Ring 32-Ray LiDAR
        ryaw = heading_angle_from_wxyz(quat)
        lidar_now = compute_dual_ring_lidar_np(
            robot_xy=qpos[:2],
            robot_yaw=ryaw,
            pillars_xy=self.pillars_xy,
            beam0_xy_yaw=(float(self.beam0_xy[0]), float(self.beam0_xy[1]), self.beam0_yaw),
            beam1_xy_yaw=(float(self.beam1_xy[0]), float(self.beam1_xy[1]), self.beam1_yaw),
            ball_xyz=qpos[self.ball_qpos_adr : self.ball_qpos_adr + 3],
            ball_active=self.ball_active,
        )
        lns = float(self.spec.lidar_noise_std)
        if lns > 0.0:
            lidar_now = np.clip(lidar_now + self.rng.normal(0.0, lns / LIDAR_MAX_RANGE, size=32).astype(np.float32), 0.0, 1.0)
        self.lidar_hist = np.roll(self.lidar_hist, 1, axis=0)
        self.lidar_hist[0] = lidar_now
        lidar_prev = self.lidar_hist[2]  # 40ms earlier -> perceives beam & ball velocity cleanly!

        # 6D Onboard Goal Compass + IMU Orientation (zero privileged coords!)
        dx_t = float(self.target_xy[0] - qpos[0])
        dy_t = float(self.target_xy[1] - qpos[1])
        dist_t = math.hypot(dx_t, dy_t)
        rel_ang = math.atan2(dy_t, dx_t) - ryaw
        goal_imu = np.array(
            [
                math.cos(rel_ang),
                math.sin(rel_ang),
                min(dist_t / 5.0, 1.5),
                float(-proj_g[2]),  # uprightness from IMU (+1 upright, 0 horizontal, -1 upside-down)
                float(proj_g[0]),   # forward/back tilt from IMU
                float(proj_g[1]),   # left/right tilt from IMU
            ],
            dtype=np.float32,
        )
        extero = np.concatenate([goal_imu, lidar_now, lidar_prev], axis=0)  # 70D!

        return {
            "state": state,
            "history_actor": hist_actor,
            "last_action": self.last_action.copy(),
            "extero": extero,
        }

    def reset(self, spec: Optional[WipeoutSpec] = None, random_init_yaw: bool = True) -> Dict[str, np.ndarray]:
        self.spec = spec if spec is not None else WipeoutSpec()
        self._reset_physics_mods()
        mujoco.mj_resetData(self.mjm, self.mjd)

        self.mjd.qpos[:3] = [0.0, 0.0, 0.793]
        yaw = float(self.rng.uniform(-math.pi, math.pi)) if random_init_yaw else 0.0
        self.mjd.qpos[3:7] = [math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)]
        self.mjd.qpos[7 : 7 + NUM_DOFS] = self.default_joint_pos
        self.mjd.qvel[:] = 0.0
        self._park_ball()
        mujoco.mj_forward(self.mjm, self.mjd)

        self.step_count = 0
        self.last_action[:] = 0.0
        self.hist_dof_pos[:] = 0.0
        self.hist_dof_vel[:] = 0.0
        self.hist_proj_g[:] = 0.0
        self.hist_ang_vel[:] = 0.0
        self.hist_actions[:] = 0.0
        self.action_queue = [np.zeros(NUM_DOFS, dtype=np.float32) for _ in range(self.spec.action_delay_steps)]

        self.targets_reached = 0
        self.beams_ducked = 0
        self.beam_hits = 0
        self.pillar_hits = 0
        self.ball_dodges = 0
        self.ball_hits = 0
        self.knockdowns = 0
        self.recoveries = 0
        self.knee_self_collisions = 0
        self.down_steps = 0
        self.stand_streak = 0
        self.awaiting_recovery = False
        self.was_knocked_down_ep = False
        self.beam0_crossed_cd = 0
        self.beam1_crossed_cd = 0
        self.ball_cooldown = 35

        self._layout_course_for_target()

        # Optional initial 4-orientation knockdown start (settle 12 steps flat on floor!)
        if self.spec.init_knockdown_pose is not None:
            self.trigger_knockdown(self.spec.init_knockdown_pose)
            for _ in range(12):
                for _sub in range(SUBSTEPS):
                    mujoco.mj_step(self.mjm, self.mjd)

        # Prime LiDAR history
        self.lidar_hist[:] = 1.0
        obs = self._compute_obs_and_policy_vec()
        self.lidar_hist[1] = self.lidar_hist[0]
        self.lidar_hist[2] = self.lidar_hist[0]
        obs["extero"][38:70] = obs["extero"][6:38]
        return obs

    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict]:
        action = np.asarray(action, dtype=np.float32).reshape(NUM_DOFS)
        if self.spec.action_delay_steps > 0:
            self.action_queue.append(action.copy())
            exec_action = self.action_queue.pop(0)
        else:
            exec_action = action

        if self.step_count == self.spec.onset_step:
            self._apply_fault()

        # Optional scheduled mid-episode knockdown shock!
        if self.spec.mid_knockdown_step > 0 and self.step_count == self.spec.mid_knockdown_step:
            self.trigger_knockdown("impulse")

        # Update sweeping beam_1 kinematics smoothly along travel axis!
        if self.spec.enable_sweeping_beam:
            self.beam1_phase += self.spec.sweeping_speed * 0.02
            sweep_off = self.beam1_amp * math.sin(self.beam1_phase)
            # Sweep perpendicular to beam bar (which is along travel corridor!)
            nx = -math.sin(self.beam1_yaw)
            ny = math.cos(self.beam1_yaw)
            self.beam1_xy[0] = self.beam1_anchor_xy[0] + sweep_off * nx
            self.beam1_xy[1] = self.beam1_anchor_xy[1] + sweep_off * ny
            self._set_mocap_pose(self.beam1_mid, float(self.beam1_xy[0]), float(self.beam1_xy[1]), 0.0, self.beam1_yaw)

        # Manage cannonball launches
        if self.spec.cannonball_enabled and self.step_count >= min(self.spec.onset_step, 30):
            if not self.ball_active:
                self.ball_cooldown -= 1
                if self.ball_cooldown <= 0:
                    self.launch_cannonball()
                    self.ball_cooldown = int(self.spec.cannonball_interval)

        # Physics substeps (200 Hz PD control, 50 Hz policy step — bit-exact BFM-Zero scaling)
        target_q = exec_action * self.action_scales * self.action_rescale + self.default_joint_pos
        eff_lim = self.torque_limits * self.actuator_health
        peak_trq = 0.0
        sat_frac = 0.0
        beam_contact = False
        pillar_contact = False
        ball_contact = False
        knee_self_col = False

        for _ in range(SUBSTEPS):
            q = self.mjd.qpos[7 : 7 + NUM_DOFS]
            dq = self.mjd.qvel[6 : 6 + NUM_DOFS]
            tau_raw = self.kp_gains * (target_q - q) - self.kd_gains * dq
            tau = np.clip(tau_raw, -eff_lim, eff_lim)
            self.mjd.ctrl[:NUM_DOFS] = tau
            mujoco.mj_step(self.mjm, self.mjd)

            tr = np.abs(tau_raw) / np.maximum(eff_lim, 1.0)
            peak_trq = max(peak_trq, float(np.max(tr)))
            sat_frac += float(np.mean(np.abs(tau_raw) >= eff_lim))

            for ci in range(int(self.mjd.ncon)):
                c = self.mjd.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                if (g1 in self.robot_gids and g2 in self.beam_gids) or (g2 in self.robot_gids and g1 in self.beam_gids):
                    beam_contact = True
                elif (g1 in self.robot_gids and g2 in self.pillar_gids) or (g2 in self.robot_gids and g1 in self.pillar_gids):
                    pillar_contact = True
                elif (g1 in self.robot_gids and g2 in self.ball_gids) or (g2 in self.robot_gids and g1 in self.ball_gids):
                    ball_contact = True
                elif (g1 in self.left_knee_gids and g2 in self.right_knee_gids) or (g2 in self.left_knee_gids and g1 in self.right_knee_gids):
                    knee_self_col = True
        sat_frac /= SUBSTEPS
        if knee_self_col:
            self.knee_self_collisions += 1

        self.last_action = (action * self.action_rescale).astype(np.float32)
        self.step_count += 1

        # True uprightness & pelvis height
        R_true = quat_wxyz_to_rotmat(self.mjd.qpos[3:7])
        upright = float(R_true[2, 2])
        pelvis_z = float(self.mjd.xpos[self.pelvis_bid, 2])
        head_z = float(self.mjd.xpos[self.head_bid, 2])
        is_upright_ok = (upright > 0.68) and (pelvis_z > 0.38)

        # Cannonball dodge / hit evaluation (P1-2 fix: fallen robots cannot farm passive dodges!)
        ball_hit = False
        ball_dodged = False
        if self.ball_active:
            bpos = self.mjd.qpos[self.ball_qpos_adr : self.ball_qpos_adr + 3]
            rpos = self.mjd.xpos[self.torso_bid]
            d3 = float(np.linalg.norm(bpos - rpos))
            self.ball_min_dist = min(self.ball_min_dist, d3)
            if (ball_contact or d3 < 0.36) and not self.ball_hit_this_launch:
                self.ball_hit_this_launch = True
                ball_hit = True
                self.ball_hits += 1
            bvel = self.mjd.qvel[self.ball_qvel_adr : self.ball_qvel_adr + 3]
            to_r = rpos[:2] - bpos[:2]
            passed = (float(np.dot(bvel[:2], to_r)) < -0.5 and d3 > 1.0) or bpos[2] < 0.23
            if passed:
                if is_upright_ok and not self.ball_hit_this_launch and self.ball_min_dist < 1.8:
                    ball_dodged = True
                    self.ball_dodges += 1
                self._park_ball()

        if beam_contact:
            self.beam_hits += 1
        if pillar_contact:
            self.pillar_hits += 1

        # Clean Limbo Beam Duck-Pass Detection
        beam_ducked = False
        if self.beam0_crossed_cd > 0:
            self.beam0_crossed_cd -= 1
        if self.beam1_crossed_cd > 0:
            self.beam1_crossed_cd -= 1

        if self.spec.enable_static_beam:
            s0 = self._signed_beam_dist(self.beam0_xy, self.beam0_yaw)
            lx0 = abs(self._local_beam_x(self.beam0_xy, self.beam0_yaw))
            if (self.beam0_prev_side * s0 <= 0.0) and abs(s0) < 0.55 and lx0 < (BEAM0_HALF_LEN - 0.12) and self.beam0_crossed_cd == 0:
                if upright > 0.68 and pelvis_z > 0.36 and not beam_contact:
                    beam_ducked = True
                    self.beams_ducked += 1
                    self.beam0_crossed_cd = 45
            self.beam0_prev_side = s0

        if self.spec.enable_sweeping_beam:
            s1 = self._signed_beam_dist(self.beam1_xy, self.beam1_yaw)
            lx1 = abs(self._local_beam_x(self.beam1_xy, self.beam1_yaw))
            if (self.beam1_prev_side * s1 <= 0.0) and abs(s1) < 0.65 and lx1 < (BEAM1_HALF_LEN - 0.12) and self.beam1_crossed_cd == 0:
                if upright > 0.68 and pelvis_z > 0.36 and not beam_contact:
                    beam_ducked = True
                    self.beams_ducked += 1
                    self.beam1_crossed_cd = 45
            self.beam1_prev_side = s1

        # Knockdown & Autonomous Get-Up Recovery State Machine (P0-2 fix: requires confirmed floor contact!)
        is_down = (pelvis_z < 0.38) or (upright < 0.50)
        just_recovered = False
        if is_down:
            self.down_steps += 1
            self.stand_streak = 0
            if self.down_steps >= 10 and not self.awaiting_recovery:
                self.awaiting_recovery = True
                self.was_knocked_down_ep = True
                self.knockdowns += 1
        else:
            if pelvis_z > 0.55 and upright > 0.80:
                self.stand_streak += 1
                if self.awaiting_recovery and self.stand_streak >= 10:
                    just_recovered = True
                    self.recoveries += 1
                    self.awaiting_recovery = False
                    self.down_steps = 0
            else:
                self.stand_streak = 0

        # Waypoint reach check (requires upright > 0.68 so lying/crawling cannot cheat!)
        target_dist = float(math.hypot(self.target_xy[0] - self.mjd.qpos[0], self.target_xy[1] - self.mjd.qpos[1]))
        reached_target = (target_dist < 0.58) and (upright > 0.68) and (pelvis_z > 0.38)
        if reached_target:
            self.targets_reached += 1
            self._layout_course_for_target()
            target_dist = float(math.hypot(self.target_xy[0] - self.mjd.qpos[0], self.target_xy[1] - self.mjd.qpos[1]))

        obs = self._compute_obs_and_policy_vec()
        info = {
            "time": self.step_count * 0.02,
            "pelvis_z": pelvis_z,
            "head_z": head_z,
            "upright": upright,
            "is_down": is_down,
            "target_dist": target_dist,
            "reached_target": reached_target,
            "beam_ducked": beam_ducked,
            "beam_contact": beam_contact,
            "pillar_contact": pillar_contact,
            "ball_hit": ball_hit,
            "ball_dodged": ball_dodged,
            "just_recovered": just_recovered,
            "targets_reached": self.targets_reached,
            "beams_ducked": self.beams_ducked,
            "beam_hits": self.beam_hits,
            "pillar_hits": self.pillar_hits,
            "ball_dodges": self.ball_dodges,
            "ball_hits": self.ball_hits,
            "knockdowns": self.knockdowns,
            "recoveries": self.recoveries,
            "knee_self_collisions": self.knee_self_collisions,
            "peak_torque_ratio": peak_trq,
            "torque_sat_frac": sat_frac,
            "fault_active": self.fault_active,
        }
        return obs, info


class ParallelG1Wipeout:
    """Thread-pooled Official CPU STL Wipeout Arena for fast multi-episode evaluation."""

    def __init__(self, num_envs: int = 24, num_threads: int = 16, seed: int = 2026):
        self.num_envs = num_envs
        self.envs = [G1WipeoutEnv(seed=seed + i * 19) for i in range(num_envs)]
        self.pool = ThreadPoolExecutor(max_workers=min(num_threads, num_envs))

    def _stack(self, obs_list: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in obs_list[0]}

    def reset_all(self, specs: Optional[List[WipeoutSpec]] = None, random_init_yaw: bool = True) -> Dict[str, np.ndarray]:
        sp = specs if specs is not None else [WipeoutSpec()] * self.num_envs
        obs_list = list(self.pool.map(lambda args: args[0].reset(spec=args[1], random_init_yaw=random_init_yaw), zip(self.envs, sp)))
        return self._stack(obs_list)

    def step_all(self, actions: np.ndarray) -> Tuple[Dict[str, np.ndarray], List[Dict]]:
        results = list(self.pool.map(lambda args: args[0].step(args[1]), zip(self.envs, actions)))
        obs_list = [r[0] for r in results]
        infos = [r[1] for r in results]
        return self._stack(obs_list), infos

    def close(self) -> None:
        self.pool.shutdown(wait=True)
