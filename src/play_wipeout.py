"""
Cortex-Z 2.0 Interactive Real-Time 3D "Game Master" Wipeout Sandbox.

Play live at 50 Hz on the Official CPU STL Unitree G1 29-DoF humanoid and try to stop it!

Launch:
    uv run python -m src.play_wipeout --controller wipeout_pca16_dr

Hotkeys (in the MuJoCo 3D window):
    SPACE : Launch a 2.8 kg velocity-leading crimson cannonball at its chest/head
    K     : SMASH KNOCKDOWN! Shove the humanoid flat and watch it autonomously get back up
    F     : Drop completely FLAT FACE-DOWN on the floor (live prone get-up test!)
    M     : Hot-swap controller live (P_16+DR -> U_16+DR -> P_16 -> U_16 -> Full-256D -> Rand R_16 -> 29D JointRes -> Blind)
    I     : Toggle slippery Ice Floor (mu = 0.25)
    L     : Toggle strictly UNSEEN Left-Knee Failure (35% torque)
    P     : Toggle Sweeping Limbo Bar Turbo Speed (1.05 <-> 1.85 m/s)
    N     : Spawn a fresh randomized Wipeout obstacle corridor + waypoint
    A     : Toggle Auto-Cannonball Gauntlet
    R     : Full clean reset
"""

from __future__ import annotations

import argparse
import time
from typing import Dict

import mujoco
import mujoco.viewer
import torch

from src.bfm_wrapper import BFMZeroCortex
from src.exp_wipeout_v2 import (
    CKPT_DIR,
    WipeoutConfig,
    load_wipeout_checkpoint,
    map_wipeout_control,
)
from src.g1_wipeout_env import G1WipeoutEnv, WipeoutSpec


def main():
    parser = argparse.ArgumentParser(description="Cortex-Z 2.0 Interactive 3D Wipeout Game Master")
    parser.add_argument("--controller", "--method", dest="method", type=str, default="wipeout_pca16_dr")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--auto-balls", action="store_true")
    args = parser.parse_args()

    cortex = BFMZeroCortex(device="cuda")
    skills = cortex.load_skill_library()
    z_walk = skills["reward:move-ego-0-0.7"]

    candidates = [
        "wipeout_pca16_dr",
        "wipeout_u16_dr",
        "wipeout_pca16",
        "wipeout_u16",
        "wipeout_full256",
        "wipeout_rand16",
        "wipeout_joint_res",
        "bfm_zero_blind",
    ]
    if args.method in candidates:
        candidates.remove(args.method)
    candidates.insert(0, args.method)

    loaded: Dict[str, Dict] = {}
    cycle_methods = []
    for m in candidates:
        if m == "bfm_zero_blind":
            loaded[m] = {"pol": None, "bU": None, "cfg": WipeoutConfig()}
            cycle_methods.append(m)
            continue
        p = CKPT_DIR / f"{m}_s{args.seed}.pt"
        if p.exists():
            pol, bU, ck = load_wipeout_checkpoint(p, cortex.device)
            cfg_d = ck.get("cfg", {})
            cfg_m = WipeoutConfig(
                max_angle=float(cfg_d.get("max_angle", 1.70)),
                slerp_alpha=float(cfg_d.get("slerp_alpha", 0.55)),
            )
            loaded[m] = {"pol": pol, "bU": bU, "cfg": cfg_m}
            cycle_methods.append(m)

    if not cycle_methods:
        raise RuntimeError(f"No Wipeout checkpoints found in {CKPT_DIR} for seed={args.seed}!")

    active_idx = [0]
    auto_balls = [bool(args.auto_balls)]
    ice_on = [False]
    knee_on = [False]
    turbo_bar = [False]

    env = G1WipeoutEnv(seed=107)

    def make_spec() -> WipeoutSpec:
        return WipeoutSpec(
            name="interactive_wipeout",
            enable_pillars=True,
            enable_static_beam=True,
            enable_sweeping_beam=True,
            sweeping_speed=1.85 if turbo_bar[0] else 1.05,
            cannonball_enabled=auto_balls[0],
            floor_friction=0.25 if ice_on[0] else 1.0,
            actuator_scales={"left_knee_joint": 0.35} if knee_on[0] else {},
            onset_step=0,
        )

    obs = [env.reset(spec=make_spec(), random_init_yaw=False)]
    z_prev = [z_walk.unsqueeze(0).clone()]

    def apply_live_physics():
        env.spec.sweeping_speed = 1.85 if turbo_bar[0] else 1.05
        env.spec.cannonball_enabled = auto_balls[0]
        env.mjm.geom_priority[env.floor_gid] = 1
        env.mjm.geom_friction[env.floor_gid, 0] = 0.25 if ice_on[0] else 1.0
        env.actuator_health[:] = 1.0
        if knee_on[0] and "left_knee_joint" in env.joint_name_to_idx:
            env.actuator_health[env.joint_name_to_idx["left_knee_joint"]] = 0.35

    def key_callback(keycode: int) -> None:
        ch = chr(keycode).upper() if 32 <= keycode < 127 else ""
        if keycode == 32:  # SPACE -> launch cannonball
            env.launch_cannonball(speed=8.0)
            print("  [GAME MASTER] Fired 2.8 kg cannonball!")
        elif ch == "K":
            env.trigger_knockdown("impulse")
            print("  [GAME MASTER] SMASH KNOCKDOWN! Watching autonomous recovery...")
        elif ch == "F":
            env.trigger_knockdown("face_down")
            print("  [GAME MASTER] Dropped FLAT FACE-DOWN on the floor!")
        elif ch == "M":
            active_idx[0] = (active_idx[0] + 1) % len(cycle_methods)
            z_prev[0] = z_walk.unsqueeze(0).clone()
            print(f"  [GAME MASTER] Switched controller -> {cycle_methods[active_idx[0]]}")
        elif ch == "I":
            ice_on[0] = not ice_on[0]
            apply_live_physics()
            print(f"  [GAME MASTER] Ice Floor (mu=0.25): {'ON' if ice_on[0] else 'OFF'}")
        elif ch == "L":
            knee_on[0] = not knee_on[0]
            apply_live_physics()
            print(f"  [GAME MASTER] Unseen Left-Knee Fault (35%): {'ON' if knee_on[0] else 'OFF'}")
        elif ch == "P":
            turbo_bar[0] = not turbo_bar[0]
            apply_live_physics()
            print(f"  [GAME MASTER] Sweeping Bar Speed: {'TURBO (1.85 m/s)' if turbo_bar[0] else 'NORMAL (1.05 m/s)'}")
        elif ch == "A":
            auto_balls[0] = not auto_balls[0]
            apply_live_physics()
            print(f"  [GAME MASTER] Auto-Cannonballs: {'ON' if auto_balls[0] else 'OFF'}")
        elif ch == "N":
            env._layout_course_for_target()
            print("  [GAME MASTER] Spawned fresh obstacle corridor & waypoint!")
        elif ch == "R":
            obs[0] = env.reset(spec=make_spec(), random_init_yaw=False)
            z_prev[0] = z_walk.unsqueeze(0).clone()
            print("  [GAME MASTER] Full reset!")

    print("\n" + "=" * 78)
    print("CORTEX-Z 2.0 — INTERACTIVE REAL-TIME 3D WIPEOUT GAME MASTER (50 Hz)")
    print("=" * 78)
    print(f"Loaded controllers: {', '.join(cycle_methods)}")
    print("Hotkeys: [SPACE] Cannonball | [K] Smash Knockdown | [F] Face-Down Drop | [M] Swap Model")
    print("         [I] Ice Floor | [L] Unseen Left Knee | [P] Turbo Bar | [N] New Course | [A] Auto-Balls | [R] Reset")
    print("=" * 78)

    with mujoco.viewer.launch_passive(env.mjm, env.mjd, key_callback=key_callback) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = env.pelvis_bid
        viewer.cam.distance = 5.2
        viewer.cam.elevation = -25.0
        viewer.cam.azimuth = 135.0

        step_i = 0
        while viewer.is_running():
            t_loop = time.perf_counter()
            m_name = cycle_methods[active_idx[0]]
            pack = loaded[m_name]
            cfg_m: WipeoutConfig = pack["cfg"]

            obs_gpu = {k: torch.from_numpy(v[None]).to(cortex.device) for k, v in obs[0].items()}
            if pack["pol"] is None:
                u_t = torch.zeros((1, 1), device=cortex.device)
            else:
                obs_pol = torch.cat([obs_gpu["state"], obs_gpu["last_action"], obs_gpu["extero"]], dim=-1)
                u_t = pack["pol"].act_eval(obs_pol)

            g1_act_t, z_cur = map_wipeout_control(
                m_name, u_t, obs_gpu, cortex, z_walk, pack["bU"], z_prev=z_prev[0],
                max_angle=cfg_m.max_angle, slerp_alpha=cfg_m.slerp_alpha, use_bf16=False,
            )
            z_prev[0] = z_cur
            infer_ms = (time.perf_counter() - t_loop) * 1000.0

            obs[0], info = env.step(g1_act_t[0].cpu().numpy())
            viewer.sync()
            step_i += 1

            if step_i % 50 == 0:
                mode = "RECOVERING" if info["is_down"] else ("DUCKING" if info["pelvis_z"] < 0.60 else "SPRINTING")
                print(
                    f"[{m_name:18s}] {mode:10s} | z={info['pelvis_z']:.2f}m | Tgt={info['targets_reached']} "
                    f"| Duck={info['beams_ducked']} | GetUp={info['recoveries']}/{info['knockdowns']} "
                    f"| BeamHit={info['beam_hits']} | {infer_ms:.2f} ms"
                )

            dt_rem = 0.02 - (time.perf_counter() - t_loop)
            if dt_rem > 0:
                time.sleep(dt_rem)


if __name__ == "__main__":
    main()
