"""
Interactive Real-Time 3D MuJoCo Viewer for Unitree G1 Cortex-Z (Direction A & Direction B AdaManifold).

Launch:
    uv run python -m src.play_arena --auto-balls

Hotkeys (in the MuJoCo window):
    SPACE : Fire a 1.8 kg velocity-leading red physics cannonball at the humanoid
    T     : Teleport the green 3D Target Beacon to a new random spot
    M     : Hot-swap live controller (AdaManifold U_8 -> AdaManifold P_16 -> DirA U_8 -> DirB JointRes -> Rand R_8 -> Blind)
    K     : Toggle UNSEEN Damaged Left Knee (25% torque cap = 34.75 Nm — strictly held out in Dir B training!)
    I     : Toggle Real Slippery Ice Floor (contact friction mu = 0.20)
    P     : Toggle +10 kg Torso Payload
    L     : Toggle IRL Full-Sensor Latency+Noise (20ms act delay + 60ms stereo lag + 0.02 IMU/encoder/extero noise)
    A     : Toggle Auto-Cannonball Gauntlet Mode
    R     : Reset Unitree G1 upright
"""

from __future__ import annotations

import argparse
import time
from typing import Dict, Optional, Tuple

import mujoco
import mujoco.viewer
import torch

from src.bfm_wrapper import BFMZeroCortex
from src.cortex_z_rl import CortexActorCritic
from src.exp_dirA_gpu_suite import CKPT_DIR as DIRA_CKPT_DIR, map_control_gpu, parse_method_spec
from src.exp_dirB_adamanifold import (
    CKPT_DIR as DIRB_CKPT_DIR,
    ProprioHistoryBuffer,
    load_dirB_checkpoint,
    map_control_dirB,
)
from src.g1_arena_env import G1ArenaEnv, PerturbationSpec


def load_policy_any(method: str, seed: int, device: torch.device) -> Dict:
    if method == "bfm_zero_blind":
        return {"kind": "dirA", "pol": None, "basis_U": None, "slerp_alpha": 0.65, "spec": None}
    if method.startswith("dirB_"):
        path = DIRB_CKPT_DIR / f"{method}_s{seed}.pt"
        if not path.exists():
            print(f"[Warn] Dir B checkpoint not found: {path}")
            return {"kind": "missing"}
        pol, bU, spec = load_dirB_checkpoint(path, device)
        return {"kind": "dirB", "pol": pol, "basis_U": bU, "slerp_alpha": 0.65, "spec": spec}
    path = DIRA_CKPT_DIR / f"{method}_s{seed}.pt"
    if not path.exists():
        print(f"[Warn] Dir A checkpoint not found: {path}")
        return {"kind": "missing"}
    ckpt = torch.load(path, map_location=device, weights_only=False)
    pol = CortexActorCritic(obs_dim=ckpt["obs_dim"], act_dim=ckpt["act_dim"], hidden_dim=256).to(device)
    pol.load_state_dict(ckpt["state_dict"])
    pol.eval()
    basis_U = ckpt["basis_U"].to(device) if ckpt.get("basis_U") is not None else None
    slerp_alpha = float(ckpt.get("cfg", {}).get("slerp_alpha", 0.65))
    return {"kind": "dirA", "pol": pol, "basis_U": basis_U, "slerp_alpha": slerp_alpha, "spec": None}


def main():
    parser = argparse.ArgumentParser(description="Interactive Real-Time Unitree G1 Cortex-Z Arena (Dir A + Dir B)")
    parser.add_argument("--method", type=str, default="dirB_u8_dr_only")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--auto-balls", action="store_true")
    args = parser.parse_args()

    cortex = BFMZeroCortex(device="cuda")
    skills = cortex.load_skill_library()
    z_walk = skills["reward:move-ego-0-0.7"]

    candidates = [
        "dirB_u8_dr_only",
        "dirB_u8_adamanifold",
        "dirB_pca16_adamanifold",
        "cortex_z_u8",
        "dirB_joint_res_dr_hist",
        "cortex_z_rand8",
        "joint_residual_rl",
        "bfm_zero_blind",
    ]
    if args.method not in candidates:
        candidates.insert(0, args.method)

    loaded: Dict[str, Dict] = {}
    cycle_methods = []
    for m in candidates:
        entry = load_policy_any(m, args.seed, cortex.device)
        if entry["kind"] != "missing":
            loaded[m] = entry
            cycle_methods.append(m)

    start_m = args.method if args.method in cycle_methods else cycle_methods[0]
    state = {
        "method_idx": cycle_methods.index(start_m),
        "knee_broken": False,
        "ice": False,
        "payload": False,
        "irl_lag": False,
        "auto_balls": args.auto_balls,
        "reset_req": False,
        "fire_req": False,
        "target_req": False,
    }

    spec = PerturbationSpec(
        name="interactive",
        onset_step=10,
        floor_friction=1.0,
        cannonball_enabled=args.auto_balls,
        cannonball_interval=90,
        cannonball_speed=5.0,
        cannonball_spawn_dist=(5.6, 6.4),
    )
    env = G1ArenaEnv(arena_mode="gauntlet", seed=42)
    obs = env.reset(spec=spec, random_init_yaw=False)
    env.set_target_xy(2.8, 1.8)

    prop_buf = ProprioHistoryBuffer(1, window=25, feat_dim=ProprioHistoryBuffer.FEAT_DIM, device=cortex.device)
    prop_buf.reset_all(
        torch.from_numpy(obs["state"][None, :]).to(cortex.device),
        torch.from_numpy(obs["last_action"][None, :]).to(cortex.device),
    )

    def key_callback(keycode: int):
        ch = chr(keycode).upper() if 0 <= keycode < 128 else ""
        if keycode == 32:
            state["fire_req"] = True
        elif ch == "T":
            state["target_req"] = True
        elif ch == "R":
            state["reset_req"] = True
        elif ch == "M":
            state["method_idx"] = (state["method_idx"] + 1) % len(cycle_methods)
            print(f"[Controller] Switched -> {cycle_methods[state['method_idx']]}")
        elif ch == "K":
            state["knee_broken"] = not state["knee_broken"]
            env.set_actuator_fault("left_knee_joint", 0.25 if state["knee_broken"] else 1.0)
            print(f"[Fault] UNSEEN Left Knee 25% Torque Cap: {'ON' if state['knee_broken'] else 'OFF'}")
        elif ch == "I":
            state["ice"] = not state["ice"]
            env.set_friction(0.20 if state["ice"] else 1.0)
            print(f"[Fault] Real Slippery Ice (mu=0.20): {'ON' if state['ice'] else 'OFF'}")
        elif ch == "P":
            state["payload"] = not state["payload"]
            env.set_payload(10.0 if state["payload"] else 0.0)
            print(f"[Fault] +10 kg Torso Payload: {'ON' if state['payload'] else 'OFF'}")
        elif ch == "L":
            state["irl_lag"] = not state["irl_lag"]
            env.active_spec.action_delay_steps = 1 if state["irl_lag"] else 0
            env.active_spec.ball_obs_delay_steps = 3 if state["irl_lag"] else 0
            env.active_spec.obs_noise_std = 0.02 if state["irl_lag"] else 0.0
            print(f"[IRL] Full-Sensor Noise + 20ms Act + 60ms Stereo Lag: {'ON' if state['irl_lag'] else 'OFF'}")
        elif ch == "A":
            state["auto_balls"] = not state["auto_balls"]
            env.active_spec.cannonball_enabled = state["auto_balls"]
            print(f"[Arena] Auto-Cannonballs: {'ON' if state['auto_balls'] else 'OFF'}")

    print("\n" + "=" * 78)
    print("UNITREE G1 CORTEX-Z LIVE INTERACTIVE ARENA (50 Hz — Official STL MuJoCo)")
    print(f"  Loaded controllers (press M): {' -> '.join(cycle_methods)}")
    print("  SPACE: Fire leading ball | T: New target  | M: Switch controller")
    print("  K: Break left knee (25%) | I: Slip (0.20) | P: +10kg payload")
    print("  L: IRL 20ms+60ms+noise   | A: Auto-balls  | R: Reset")
    print("=" * 78 + "\n")

    with mujoco.viewer.launch_passive(env.mjm, env.mjd, key_callback=key_callback) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = env.pelvis_id
        viewer.cam.distance = 4.8
        viewer.cam.elevation = -22.0
        viewer.cam.azimuth = 135.0

        step = 0
        z_prev = z_walk.unsqueeze(0).clone()
        while viewer.is_running():
            t0 = time.perf_counter()

            if state["reset_req"]:
                obs = env.reset(spec=spec, random_init_yaw=False)
                z_prev = z_walk.unsqueeze(0).clone()
                prop_buf.reset_all(
                    torch.from_numpy(obs["state"][None, :]).to(cortex.device),
                    torch.from_numpy(obs["last_action"][None, :]).to(cortex.device),
                )
                if state["knee_broken"]:
                    env.set_actuator_fault("left_knee_joint", 0.25)
                if state["ice"]:
                    env.set_friction(0.20)
                if state["payload"]:
                    env.set_payload(10.0)
                state["reset_req"] = False
            if state["fire_req"]:
                env.launch_cannonball(speed=5.0, spawn_dist_range=(5.6, 6.4))
                state["fire_req"] = False
            if state["target_req"]:
                env.spawn_target(min_dist=2.2, max_dist=3.8)
                state["target_req"] = False

            cur_m = cycle_methods[state["method_idx"]]
            entry = loaded[cur_m]
            obs_gpu = {
                "state": torch.from_numpy(obs["state"][None, :]).to(cortex.device),
                "history_actor": torch.from_numpy(obs["history_actor"][None, :]).to(cortex.device),
                "last_action": torch.from_numpy(obs["last_action"][None, :]).to(cortex.device),
                "extero": torch.from_numpy(obs["extero"][None, :]).to(cortex.device),
            }
            obs_pol = torch.cat([obs_gpu["state"], obs_gpu["last_action"], obs_gpu["extero"]], dim=-1)

            beta_val = 1.0
            dyn_str = ""
            if entry["kind"] == "dirB":
                mspec = entry["spec"]
                raw_a, d_pred = entry["pol"].act_eval(obs_pol, prop_buf.buf if mspec["use_temporal"] else None)
                g1_act_t, z_cur, beta_t = map_control_dirB(
                    mspec, raw_a, obs_gpu, cortex, z_walk, entry["basis_U"],
                    z_prev=z_prev, d_pred=d_pred, slerp_alpha=entry["slerp_alpha"], use_bf16=False,
                )
                beta_val = float(beta_t[0].item())
                if d_pred is not None:
                    mu_h = float(d_pred[0, 0].item() * 1.05 + 0.15)
                    hl_h = float(d_pred[0, 2].item())
                    dyn_str = f" | est_μ={mu_h:.2f} est_hL={hl_h:.2f} β={beta_val:.2f}"
            else:
                pol = entry["pol"]
                family, _ = parse_method_spec(cur_m)
                u_t = torch.zeros((1, 1), device=cortex.device) if pol is None else pol.act_eval(obs_pol)
                g1_act_t, z_cur = map_control_gpu(
                    family, u_t, obs_gpu, cortex, z_walk, entry["basis_U"],
                    z_prev=z_prev, slerp_alpha=entry["slerp_alpha"], use_bf16=False,
                )

            z_prev = z_cur
            obs, info = env.step(g1_act_t[0].cpu().numpy(), include_privileged=False)
            prop_buf.push(
                torch.from_numpy(obs["state"][None, :]).to(cortex.device),
                torch.from_numpy(obs["last_action"][None, :]).to(cortex.device),
            )

            if info["fallen"]:
                print(
                    f"[FALLEN] {cur_m} at t={info['time']:.1f}s "
                    f"(Targets={info['targets_reached']}, Dodges={info['ball_dodges']}, Hits={info['ball_hits']})"
                )
                time.sleep(0.35)
                state["reset_req"] = True

            viewer.sync()
            step += 1
            if step % 50 == 0:
                print(
                    f"[{cur_m:22s}] t={info['time']:5.1f}s | Tgt={info['targets_reached']} "
                    f"| Dod={info['ball_dodges']} | Hit={info['ball_hits']}{dyn_str}"
                )

            sleep_t = env.ctrl_dt - (time.perf_counter() - t0)
            if sleep_t > 0:
                time.sleep(sleep_t)


if __name__ == "__main__":
    main()
