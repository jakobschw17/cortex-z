"""
Experiment 1: Dormant World-Model Forensics, FB-Surprise Physics-Fault Detection,
Zero-Training Riemannian Steering, and Skill-Sphere Geometry on Unitree G1 BFM-Zero.

Saves:
  - results/exp1_forensics.json
  - figures/fig1_fb_surprise_forensics.png
  - figures/fig2_skill_geometry_and_steering.png
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.bfm_wrapper import BFMZeroCortex, project_sphere, sphere_angle
from src.g1_arena_env import G1ArenaEnv, ParallelG1Arena, PerturbationSpec

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

GAMMA = 0.98  # Exact BFM-Zero training discount from checkpoint/config.json


def build_fault_suite(onset: int = 50) -> List[PerturbationSpec]:
    return [
        PerturbationSpec(name="nominal", onset_step=onset),
        PerturbationSpec(name="ice_floor", onset_step=onset, floor_friction=0.12),
        PerturbationSpec(name="dead_left_knee", onset_step=onset, actuator_scales={"left_knee_joint": 0.10}),
        PerturbationSpec(name="dead_right_knee", onset_step=onset, actuator_scales={"right_knee_joint": 0.10}),
        PerturbationSpec(
            name="weak_ankles",
            onset_step=onset,
            actuator_scales={
                "left_ankle_pitch_joint": 0.15,
                "left_ankle_roll_joint": 0.15,
                "right_ankle_pitch_joint": 0.15,
                "right_ankle_roll_joint": 0.15,
            },
        ),
        PerturbationSpec(name="heavy_payload", onset_step=onset, payload_kg=12.0),
        PerturbationSpec(
            name="lateral_push",
            onset_step=onset,
            push_step=onset,
            push_vel_xy=(0.0, 1.35),
            push_force_xyz=(0.0, 90.0, 0.0),
            push_duration=8,
        ),
    ]


def run_exp1a_fb_surprise(
    cortex: BFMZeroCortex,
    skills: Dict[str, torch.Tensor],
    n_episodes_per_fault: int = 16,
    max_steps: int = 200,
    onset: int = 50,
) -> Dict:
    """
    Collect batched rollouts across all 7 physics conditions while Unitree G1 walks
    (`reward:move-ego-0-0.7`), recording dormant telemetry (delta_FB, f_epistemic, Q_aux,
    Q_cpr, disc_logit) at every 50 Hz control step.
    """
    print("\n=== Experiment 1A: Online FB-Surprise Physics-Fault Forensics ===")
    z_walk = skills["reward:move-ego-0-0.7"]
    fault_suite = build_fault_suite(onset=onset)
    n_faults = len(fault_suite)
    total_envs = n_faults * n_episodes_per_fault

    specs: List[PerturbationSpec] = []
    labels: List[int] = []
    for f_idx, sp in enumerate(fault_suite):
        for _ in range(n_episodes_per_fault):
            specs.append(sp)
            labels.append(f_idx)
    labels_arr = np.array(labels, dtype=np.int64)

    par = ParallelG1Arena(num_envs=total_envs, arena_mode="disaster", num_threads=20, seed=42)
    obs = par.reset_all(specs=specs, random_init_yaw=True)
    # Small random initial joint noise without triggering fake t=0 finite-diff velocity jump
    import mujoco
    for i, env in enumerate(par.envs):
        env.mjd.qpos[7:36] += env.rng.normal(0.0, 0.025, size=29)
        mujoco.mj_forward(env.mjm, env.mjd)
        env.body_pos_prev = None
        env.body_quat_prev = None
    obs = {k: np.stack([e.get_obs(include_privileged=True)[k] for e in par.envs], axis=0) for k in obs}

    z_batch = z_walk.unsqueeze(0).expand(total_envs, -1)

    # Buffers: [T, N, ...]
    fb_surp_norms = np.zeros((max_steps, total_envs), dtype=np.float32)
    f_epistemic = np.zeros((max_steps, total_envs), dtype=np.float32)
    q_aux_arr = np.zeros((max_steps, total_envs), dtype=np.float32)
    q_cpr_arr = np.zeros((max_steps, total_envs), dtype=np.float32)
    disc_arr = np.zeros((max_steps, total_envs), dtype=np.float32)
    upright_arr = np.zeros((max_steps, total_envs), dtype=np.float32)
    fallen_step = np.full(total_envs, max_steps, dtype=np.int32)

    # Pre-fall window features (onset+2 .. onset+18 -> 40ms to 360ms after fault onset!)
    win_start, win_end = onset + 2, onset + 18
    win_fb_vecs = np.zeros((total_envs, 256), dtype=np.float32)
    win_state_vecs = np.zeros((total_envs, 64), dtype=np.float32)
    win_actor_raw_vecs = np.zeros((total_envs, 465), dtype=np.float32)
    win_f_raw_vecs = np.zeros((total_envs, 928), dtype=np.float32)
    win_b_vecs = np.zeros((total_envs, 256), dtype=np.float32)
    win_f_vecs = np.zeros((total_envs, 256), dtype=np.float32)
    win_counts = np.zeros(total_envs, dtype=np.float32)

    t0 = time.time()
    for t in range(max_steps):
        act_t = cortex.act(obs, z_batch, mean=True)
        next_obs, infos = par.step_all(act_t.cpu().numpy(), include_privileged=True)
        tel = cortex.dormant_step_metrics(obs, act_t, z_batch, next_obs, gamma=GAMMA)

        fb_surp_norms[t] = tel["fb_surprise_norm"].cpu().numpy()
        f_epistemic[t] = tel["f_epistemic"].cpu().numpy()
        q_aux_arr[t] = tel["q_aux"].cpu().numpy()
        q_cpr_arr[t] = tel["q_cpr"].cpu().numpy()
        disc_arr[t] = tel["disc_logit"].cpu().numpy()
        upright_arr[t] = np.array([inf["upright"] for inf in infos], dtype=np.float32)

        for i, inf in enumerate(infos):
            if inf["fallen"] and fallen_step[i] == max_steps:
                fallen_step[i] = t

        if win_start <= t < win_end:
            alive_mask = (fallen_step > t).astype(np.float32)[:, None]
            win_fb_vecs += tel["fb_surprise"].cpu().numpy() * alive_mask
            win_state_vecs += next_obs["state"] * alive_mask
            actor_raw = np.concatenate([next_obs["state"], next_obs["last_action"], next_obs["history_actor"]], axis=-1)
            f_raw = np.concatenate([actor_raw, next_obs["privileged_state"]], axis=-1)
            win_actor_raw_vecs += actor_raw * alive_mask
            win_f_raw_vecs += f_raw * alive_mask
            win_b_vecs += tel["b_next"].cpu().numpy() * alive_mask
            win_f_vecs += tel["f_t"].cpu().numpy() * alive_mask
            win_counts += alive_mask[:, 0]

        obs = next_obs

    par.close()
    print(f"Collected {total_envs} episodes x {max_steps} steps in {time.time()-t0:.1f}s")

    denom = np.maximum(win_counts[:, None], 1.0)
    win_fb_vecs /= denom
    win_state_vecs /= denom
    win_actor_raw_vecs /= denom
    win_f_raw_vecs /= denom
    win_b_vecs /= denom
    win_f_vecs /= denom

    # Nominal baseline distribution in post-onset window (steps 50..100)
    nom_mask = labels_arr == 0
    nom_surp_mean = float(fb_surp_norms[onset : onset + 50, nom_mask].mean())
    nom_surp_std = float(fb_surp_norms[onset : onset + 50, nom_mask].std())
    thresh_3sigma = nom_surp_mean + 3.0 * nom_surp_std

    fault_stats = {}
    for f_idx, sp in enumerate(fault_suite):
        m = labels_arr == f_idx
        surv_rate = float(np.mean(fallen_step[m] == max_steps))
        mean_fall_s = float(np.mean(fallen_step[m] - onset) * 0.02)
        pre_surp = float(fb_surp_norms[onset - 20 : onset, m].mean())
        post_surp = float(fb_surp_norms[onset + 1 : onset + 25, m].mean())
        peak_surp = float(fb_surp_norms[onset + 1 : onset + 25, m].max(axis=0).mean())
        post_qaux = float(q_aux_arr[onset + 1 : onset + 25, m].mean())
        post_epist = float(f_epistemic[onset + 1 : onset + 25, m].mean())

        # Detection latency (ms) until FB-surprise > nominal 3-sigma threshold
        det_latencies = []
        detected = 0
        for env_i in np.where(m)[0]:
            exceed = np.where(fb_surp_norms[onset : onset + 40, env_i] > thresh_3sigma)[0]
            if len(exceed) > 0:
                detected += 1
                det_latencies.append(float(exceed[0] * 20.0))  # ms (50 Hz)
        fault_stats[sp.name] = {
            "survival_rate": surv_rate,
            "mean_post_onset_survival_s": mean_fall_s,
            "pre_onset_fb_surprise": pre_surp,
            "post_onset_fb_surprise": post_surp,
            "peak_fb_surprise": peak_surp,
            "surprise_ratio_vs_nominal": post_surp / max(nom_surp_mean, 1e-6),
            "detection_rate_3sigma": detected / int(m.sum()),
            "median_detection_latency_ms": float(np.median(det_latencies)) if det_latencies else None,
            "post_onset_q_aux": post_qaux,
            "post_onset_f_epistemic": post_epist,
        }
        print(
            f"  {sp.name:16s} | surv={surv_rate*100:5.1f}% ({mean_fall_s:4.2f}s) "
            f"| FB-surp: {pre_surp:5.1f} -> {post_surp:5.1f} (peak {peak_surp:5.1f}, {post_surp/nom_surp_mean:.2f}x) "
            f"| det3s={detected}/{int(m.sum())} ({fault_stats[sp.name]['median_detection_latency_ms']} ms) "
            f"| Q_aux={post_qaux:+.1f}"
        )

    # Zero-shot linear fault classification (4-fold stratified CV on pre-fall 320ms window!)
    probe_results = {}
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    feature_sets = {
        "raw_proprio_state_64d": win_state_vecs,
        "raw_actor_proprio_465d": win_actor_raw_vecs,
        "raw_F_input_928d": win_f_raw_vecs,
        "backward_B_256d": win_b_vecs,
        "forward_F_256d": win_f_vecs,
        "fb_surprise_256d": win_fb_vecs,
    }
    cm_fb = None
    for fname, X in feature_sets.items():
        preds = np.zeros_like(labels_arr)
        for tr, te in skf.split(X, labels_arr):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr])
            X_te = scaler.transform(X[te])
            clf = LogisticRegression(max_iter=1000, C=0.5)
            clf.fit(X_tr, labels_arr[tr])
            preds[te] = clf.predict(X_te)
        acc = float(accuracy_score(labels_arr, preds))
        probe_results[fname] = acc
        if fname == "fb_surprise_256d":
            cm_fb = confusion_matrix(labels_arr, preds).tolist()
        print(f"  Linear Probe [{fname:24s}] 7-class pre-fall accuracy: {acc*100:.1f}%")

    # Save time-series curves (mean per fault across episodes) for plotting
    curves = {}
    for f_idx, sp in enumerate(fault_suite):
        m = labels_arr == f_idx
        curves[sp.name] = {
            "fb_surprise_mean": fb_surp_norms[:, m].mean(axis=1).tolist(),
            "fb_surprise_std": fb_surp_norms[:, m].std(axis=1).tolist(),
            "q_aux_mean": q_aux_arr[:, m].mean(axis=1).tolist(),
            "f_epistemic_mean": f_epistemic[:, m].mean(axis=1).tolist(),
            "upright_mean": upright_arr[:, m].mean(axis=1).tolist(),
        }

    return {
        "onset_step": onset,
        "max_steps": max_steps,
        "n_episodes_per_fault": n_episodes_per_fault,
        "nominal_3sigma_threshold": thresh_3sigma,
        "fault_names": [sp.name for sp in fault_suite],
        "fault_stats": fault_stats,
        "linear_probe_7class_acc": probe_results,
        "fb_surprise_confusion_matrix": cm_fb,
        "curves": curves,
    }


def run_exp1b_zero_training_steering(
    cortex: BFMZeroCortex,
    skills: Dict[str, torch.Tensor],
    n_episodes: int = 12,
    max_steps: int = 200,
    onset: int = 50,
) -> Dict:
    """
    Test zero-training, zero-simulator closed-loop Riemannian steering through BFM-Zero's
    dormant (F, Q_aux, C, D) networks under physics disturbances vs static z_task and
    norm-matched random tangent steering control!
    """
    print("\n=== Experiment 1B: Zero-Training Closed-Loop Riemannian Steering ===")
    z_walk = skills["reward:move-ego-0-0.7"]

    # Pick hard stress conditions where baseline fails or degrades significantly
    test_specs = [
        PerturbationSpec(name="lateral_push", onset_step=onset, push_step=onset, push_vel_xy=(0.0, 1.45), push_force_xyz=(0.0, 100.0, 0.0), push_duration=8),
        PerturbationSpec(name="ice_floor", onset_step=onset, floor_friction=0.05),
        PerturbationSpec(name="dead_left_knee", onset_step=onset, actuator_scales={"left_knee_joint": 0.10}),
        PerturbationSpec(name="heavy_payload", onset_step=onset, payload_kg=14.0),
    ]

    methods = {
        "static_bfm_zero": None,
        "random_tangent_ctrl": {"mode": "random", "angle": 0.20},
        "dormant_qaux_only": {"mode": "steer", "w_task": 0.0, "w_aux": 3.0, "w_cpr": 0.0, "w_disc": 0.0, "w_anchor": 1.0, "step_size": 0.06, "max_angle": 0.35, "n_steps": 3},
        "dormant_full_F_Qaux_D": {"mode": "steer", "w_task": 1.0, "w_aux": 3.0, "w_cpr": 0.5, "w_disc": 0.3, "w_anchor": 1.2, "step_size": 0.06, "max_angle": 0.35, "n_steps": 3},
        "dormant_cautious_high_anchor": {"mode": "steer", "w_task": 0.5, "w_aux": 2.0, "w_cpr": 0.5, "w_disc": 0.5, "w_anchor": 3.0, "step_size": 0.04, "max_angle": 0.22, "n_steps": 2},
    }

    results = {}
    for sp in test_specs:
        results[sp.name] = {}
        print(f"\n  Condition: {sp.name}")
        for mname, cfg in methods.items():
            par = ParallelG1Arena(num_envs=n_episodes, arena_mode="disaster", num_threads=12, seed=777)
            obs = par.reset_all(specs=[sp] * n_episodes, random_init_yaw=False)
            # Identical matched initial perturbations across methods!
            rng_init = np.random.default_rng(1234)
            import mujoco
            for i, env in enumerate(par.envs):
                env.mjd.qpos[7:36] += rng_init.normal(0.0, 0.02, size=29)
                mujoco.mj_forward(env.mjm, env.mjd)
                env.body_pos_prev = None
                env.body_quat_prev = None
            obs = {k: np.stack([e.get_obs(include_privileged=True)[k] for e in par.envs], axis=0) for k in obs}

            z_task_b = z_walk.unsqueeze(0).expand(n_episodes, -1)
            z_cur = z_task_b.clone()
            fallen_step = np.full(n_episodes, max_steps, dtype=np.int32)
            dist_traveled = np.zeros(n_episodes, dtype=np.float32)
            mean_angle = []
            gen = torch.Generator(device="cuda").manual_seed(999)

            for t in range(max_steps):
                if cfg is None:
                    z_cur = z_task_b
                elif cfg["mode"] == "random":
                    # Norm-matched random tangent perturbation
                    noise = torch.randn(z_task_b.shape, device="cuda", generator=gen)
                    u = F.normalize(z_task_b, dim=-1)
                    tan = noise - (noise * u).sum(dim=-1, keepdim=True) * u
                    tan = F.normalize(tan, dim=-1)
                    ang = cfg["angle"]
                    z_cur = 16.0 * (np.cos(ang) * u + np.sin(ang) * tan)
                    mean_angle.append(ang)
                else:
                    # Run Riemannian steering every 2 steps (25 Hz update) for fast real-time budget
                    if t % 2 == 0:
                        z_cur, st_info = cortex.riemannian_internal_steer(
                            obs,
                            z_task=z_task_b,
                            z_init=z_cur,
                            n_steps=cfg["n_steps"],
                            step_size=cfg["step_size"],
                            max_angle=cfg["max_angle"],
                            w_task=cfg["w_task"],
                            w_aux=cfg["w_aux"],
                            w_cpr=cfg["w_cpr"],
                            w_disc=cfg["w_disc"],
                            w_anchor=cfg["w_anchor"],
                        )
                        mean_angle.append(st_info["angle_rad"])

                act = cortex.act(obs, z_cur, mean=True).cpu().numpy()
                obs, infos = par.step_all(act, include_privileged=(cfg is not None and cfg["mode"] == "steer"))
                for i, inf in enumerate(infos):
                    if inf["fallen"] and fallen_step[i] == max_steps:
                        fallen_step[i] = t
                    if fallen_step[i] == max_steps:
                        dist_traveled[i] = float(np.linalg.norm(inf["root_pos"][:2]))

            par.close()
            surv_rate = float(np.mean(fallen_step == max_steps))
            mean_surv_s = float(np.mean(fallen_step) * 0.02)
            mean_dist = float(np.mean(dist_traveled))
            results[sp.name][mname] = {
                "survival_rate": surv_rate,
                "mean_survival_s": mean_surv_s,
                "mean_dist_m": mean_dist,
                "mean_steer_angle_rad": float(np.mean(mean_angle)) if mean_angle else 0.0,
                "fallen_steps": fallen_step.tolist(),
            }
            print(
                f"    {mname:30s} | surv={surv_rate*100:5.1f}% | time={mean_surv_s:4.2f}s "
                f"| dist={mean_dist:4.2f}m | angle={results[sp.name][mname]['mean_steer_angle_rad']:.3f} rad"
            )
    return results


def run_exp1c_skill_geometry(skills: Dict[str, torch.Tensor]) -> Dict:
    """
    Analyze intrinsic dimensionality & spherical skill-vector arithmetic across all 41
    official reward_locomotion.pkl Unitree G1 skills!
    """
    print("\n=== Experiment 1C: Intrinsic Geometry & Skill-Vector Arithmetic on S^255 ===")
    rew_keys = sorted([k for k in skills if k.startswith("reward:")])
    Z = torch.stack([skills[k] for k in rew_keys], dim=0).cpu().numpy()  # (41, 256)
    Z_centered = Z - Z.mean(axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(Z_centered, full_matrices=False)
    var_exp = (svals ** 2) / np.sum(svals ** 2)
    cum_var = np.cumsum(var_exp)
    # Effective rank (participation ratio)
    eff_rank = float((np.sum(svals ** 2) ** 2) / np.sum(svals ** 4))
    k90 = int(np.searchsorted(cum_var, 0.90) + 1)
    k95 = int(np.searchsorted(cum_var, 0.95) + 1)
    print(f"  41 Official G1 Skills: Participation Ratio = {eff_rank:.2f} | 90% var in {k90} PCs | 95% var in {k95} PCs")

    # Full-library PCA across all 13,064 walking tracking frames + 62 reward/goal skills (not rank-capped at 40!)
    all_vecs = [skills[k].cpu().numpy() for k in skills if skills[k].ndim == 1]
    if "track:seq" in skills:
        Z_full = np.concatenate([np.stack(all_vecs, axis=0), skills["track:seq"].cpu().numpy()], axis=0)
    else:
        Z_full = np.stack(all_vecs, axis=0)
    Zf_c = Z_full - Z_full.mean(axis=0, keepdims=True)
    _, sv_f, _ = np.linalg.svd(Zf_c, full_matrices=False)
    ve_f = (sv_f ** 2) / np.sum(sv_f ** 2)
    cv_f = np.cumsum(ve_f)
    eff_rank_full = float((np.sum(sv_f ** 2) ** 2) / np.sum(sv_f ** 4))
    k90_full = int(np.searchsorted(cv_f, 0.90) + 1)
    k95_full = int(np.searchsorted(cv_f, 0.95) + 1)
    print(f"  Full {len(Z_full):,} G1 Embeddings: PR = {eff_rank_full:.2f} | 90% var in {k90_full} PCs | 95% var in {k95_full} PCs")

    # Factorial composition test: z_pred = proj(z(move_dir) + (z(raisearms_XY) - z(stand))) vs true z(move-arms-dir-XY)
    z_stand = skills["reward:move-ego-0-0"]
    arith_tests = []
    for direction, speed in [("0", "0.7"), ("90", "0.7"), ("-90", "0.7"), ("180", "0.4")]:
        move_key = f"reward:move-ego-{direction}-{speed}"
        if move_key not in skills:
            move_key = f"reward:move-ego-{direction}-0.3"
        if move_key not in skills:
            continue
        z_move = skills[move_key]
        for arm_l in ("l", "m"):
            for arm_r in ("l", "m"):
                arm_key = f"reward:raisearms-{arm_l}-{arm_r}"
                comp_key = f"reward:move-arms-{direction}-{speed}-{arm_l}-{arm_r}"
                if arm_key in skills and comp_key in skills:
                    z_arm = skills[arm_key]
                    z_true = skills[comp_key]
                    z_arith = project_sphere(z_move + (z_arm - z_stand))
                    cos_arith = float(F.cosine_similarity(z_arith, z_true, dim=0).item())
                    cos_move_only = float(F.cosine_similarity(z_move, z_true, dim=0).item())
                    cos_arm_only = float(F.cosine_similarity(z_arm, z_true, dim=0).item())
                    arith_tests.append(
                        {
                            "target": comp_key,
                            "cos_arith": cos_arith,
                            "cos_move_only": cos_move_only,
                            "cos_arm_only": cos_arm_only,
                            "gain_over_best_component": cos_arith - max(cos_move_only, cos_arm_only),
                        }
                    )

    mean_arith = float(np.mean([x["cos_arith"] for x in arith_tests]))
    mean_move = float(np.mean([x["cos_move_only"] for x in arith_tests]))
    mean_arm = float(np.mean([x["cos_arm_only"] for x in arith_tests]))
    win_rate = float(np.mean([x["gain_over_best_component"] > 0 for x in arith_tests]))
    print(
        f"  Skill-Vector Arithmetic ({len(arith_tests)} compositions): "
        f"cos(z_move + dz_arm, z_true) = {mean_arith:.3f} vs move_only={mean_move:.3f}, arm_only={mean_arm:.3f} "
        f"| beats BOTH components on {win_rate*100:.1f}% of compositions!"
    )

    return {
        "n_skills": len(rew_keys),
        "effective_rank_pr": eff_rank,
        "pcs_for_90pct": k90,
        "pcs_for_95pct": k95,
        "n_full_embeddings": int(len(Z_full)),
        "full_effective_rank_pr": eff_rank_full,
        "full_pcs_for_90pct": k90_full,
        "full_pcs_for_95pct": k95_full,
        "full_cum_variance": cv_f[:140].tolist(),
        "cum_variance": cum_var[:25].tolist(),
        "arithmetic_mean_cos": mean_arith,
        "move_only_mean_cos": mean_move,
        "arm_only_mean_cos": mean_arm,
        "arithmetic_beats_both_rate": win_rate,
        "arithmetic_pairs": arith_tests,
    }


def make_exp1_figures(res1a: Dict, res1b: Dict, res1c: Dict) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    # --- Figure 1: Online FB-Surprise Forensics (3-panel publication plot) ---
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=180)
    t_s = np.arange(res1a["max_steps"]) * 0.02
    onset_s = res1a["onset_step"] * 0.02

    colors = {
        "nominal": "#2ecc71",
        "ice_floor": "#3498db",
        "dead_left_knee": "#e74c3c",
        "dead_right_knee": "#c0392b",
        "weak_ankles": "#9b59b6",
        "heavy_payload": "#f39c12",
        "lateral_push": "#1abc9c",
    }

    ax = axes[0]
    for name in res1a["fault_names"]:
        mu = np.array(res1a["curves"][name]["fb_surprise_mean"])
        ax.plot(t_s[:130], mu[:130], label=name.replace("_", " "), color=colors[name], lw=2.0)
    ax.axvline(onset_s, color="black", ls="--", lw=1.4, label="Fault onset (1.0s)")
    ax.axhline(res1a["nominal_3sigma_threshold"], color="gray", ls=":", lw=1.2, label="Nominal 3σ")
    ax.set_title("A. Online FB-Surprise ||δ_FB|| Over Time (Zero Training)", fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("||B(s_{t+1}) + γF(s_{t+1}, a_{t+1}, z) − F(s_t, a_t, z)||₂")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")

    # Panel B: Linear Probe 7-Class Fault Classification (Pre-Fall 320ms Window)
    ax = axes[1]
    probe_map = [
        ("raw_proprio_state_64d", "Raw State\n(64D)"),
        ("raw_actor_proprio_465d", "Raw Actor\n(465D)"),
        ("raw_F_input_928d", "Raw F Input\n(928D)"),
        ("backward_B_256d", "Backward B\n(256D)"),
        ("forward_F_256d", "Forward F\n(256D)"),
        ("fb_surprise_256d", "FB-Surprise\n(256D)"),
    ]
    pnames = [p[1] for p in probe_map]
    paccs = [res1a["linear_probe_7class_acc"][p[0]] * 100.0 for p in probe_map]
    bar_cols = ["#95a5a6", "#7f8c8d", "#34495e", "#5dade2", "#2980b9", "#e74c3c"]
    bars = ax.bar(pnames, paccs, color=bar_cols, edgecolor="black", lw=0.8)
    for b, v in zip(bars, paccs):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.axhline(100.0 / 7.0, color="gray", ls="--", lw=1.0, label="Chance (14.3%)")
    ax.set_ylim(0, 112)
    ax.set_ylabel("4-Fold CV Accuracy (%)")
    ax.set_title("B. 7-Class Fault ID From 320ms Pre-Fall Window", fontweight="bold")
    ax.tick_params(axis="x", labelsize=8)

    # Panel C: Confusion matrix of FB-Surprise probe
    ax = axes[2]
    cm = np.array(res1a["fb_surprise_confusion_matrix"], dtype=np.float32)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
    im = ax.imshow(cm_norm, cmap="YlOrRd", vmin=0, vmax=100)
    short_names = ["nom", "ice", "L-knee", "R-knee", "ankles", "12kg", "push"]
    ax.set_xticks(range(len(short_names)))
    ax.set_yticks(range(len(short_names)))
    ax.set_xticklabels(short_names, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(short_names, fontsize=8.5)
    for r in range(cm_norm.shape[0]):
        for c in range(cm_norm.shape[1]):
            if cm_norm[r, c] > 0:
                ax.text(c, r, f"{cm_norm[r,c]:.0f}", ha="center", va="center",
                        color="white" if cm_norm[r, c] > 55 else "black", fontsize=8)
    ax.set_title("C. FB-Surprise 7-Class Confusion (%)", fontweight="bold")
    ax.set_xlabel("Predicted Fault")
    ax.set_ylabel("True Fault")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_fb_surprise_forensics.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Skill Geometry (13,127 Embeddings) + Honest Probe Comparison + Zero-Training Steering ---
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.0), dpi=180)

    # Panel A: Full 13,127-Embedding PCA Cumulative Variance (Not rank-capped at 40!)
    ax = axes[0]
    cv_full = np.array(res1c.get("full_cum_variance", res1c["cum_variance"])) * 100.0
    cv_41 = np.array(res1c["cum_variance"]) * 100.0
    ax.plot(np.arange(1, len(cv_full) + 1), cv_full, color="#2980b9", lw=2.3,
            label=f"All {res1c.get('n_full_embeddings', len(cv_full)):,} G1 Embeddings (PR={res1c.get('full_effective_rank_pr', res1c['effective_rank_pr']):.1f})")
    ax.plot(np.arange(1, len(cv_41) + 1), cv_41, color="#16a085", ls="-.", lw=1.8,
            label=f"41 Reward Skills (PR={res1c['effective_rank_pr']:.1f})")
    ax.axhline(90, color="#e74c3c", ls="--", lw=1.2,
               label=f"90% var @ {res1c.get('full_pcs_for_90pct', res1c['pcs_for_90pct'])} PCs (full)")
    ax.axhline(95, color="#f39c12", ls=":", lw=1.2,
               label=f"95% var @ {res1c.get('full_pcs_for_95pct', res1c['pcs_for_95pct'])} PCs (full)")
    ax.set_title(f"A. G1 Latent Manifold Intrinsic Dim (PR={res1c.get('full_effective_rank_pr', res1c['effective_rank_pr']):.1f}/256)", fontweight="bold")
    ax.set_xlabel("Principal Components (out of 256)")
    ax.set_ylabel("Cumulative Variance Explained (%)")
    ax.legend(fontsize=7.8, loc="lower right")

    # Panel B: Honest Apples-to-Apples 7-Class Fault Linear Probes (Pre-Fall Window)
    ax = axes[1]
    probes = res1a.get("linear_probe_7class_acc", {})
    probe_order = [
        ("raw_proprio_state_64d", "Raw Proprio\n(64D)", "#7f8c8d"),
        ("raw_actor_proprio_465d", "Actor Proprio\n(465D)", "#95a5a6"),
        ("raw_F_input_928d", "Raw F Input\n(928D)", "#34495e"),
        ("forward_F_256d", "Dormant F\n(256D)", "#2980b9"),
        ("fb_surprise_256d", "FB-Surprise\nδ_FB (256D)", "#e67e22"),
    ]
    p_lbls, p_vals, p_cols = [], [], []
    for k, lbl, col in probe_order:
        if k in probes:
            p_lbls.append(lbl)
            p_vals.append(probes[k] * 100.0)
            p_cols.append(col)
    bars = ax.bar(p_lbls, p_vals, color=p_cols, edgecolor="black", lw=0.7)
    for b, v in zip(bars, p_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("7-Class Pre-Fall Probe Accuracy (%)")
    ax.set_title("B. Diagnostic: Raw Proprio vs Dormant FB Probes", fontweight="bold")
    ax.tick_params(axis="x", labelsize=8.0)

    # Panel C: Zero-Training Riemannian Steering Survival Time across Faults
    ax = axes[2]
    conds = list(res1b.keys())
    m_keys = ["static_bfm_zero", "random_tangent_ctrl", "dormant_qaux_only", "dormant_full_F_Qaux_D", "dormant_cautious_high_anchor"]
    m_lbls = ["Static BFM", "Rand Tangent", "Steer Q_aux", "Steer F+Q+D", "Steer Cautious"]
    x = np.arange(len(conds))
    width = 0.16
    mcols = ["#34495e", "#95a5a6", "#e67e22", "#e74c3c", "#2ecc71"]
    for idx, (mk, ml, mc) in enumerate(zip(m_keys, m_lbls, mcols)):
        surv_s = [res1b[c][mk]["mean_survival_s"] for c in conds]
        ax.bar(x + (idx - 2) * width, surv_s, width, label=ml, color=mc, edgecolor="black", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in conds], fontsize=8.5)
    ax.set_ylabel("Mean Survival Time (s, max 4.0s)")
    ax.set_title("C. Zero-Training Dormant-Network Steering", fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper right")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_skill_geometry_and_steering.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures to {FIGURES_DIR}")


def main():
    cortex = BFMZeroCortex(device="cuda")
    skills = cortex.load_skill_library()

    res1a = run_exp1a_fb_surprise(cortex, skills, n_episodes_per_fault=16, max_steps=200, onset=50)
    res1b = run_exp1b_zero_training_steering(cortex, skills, n_episodes=12, max_steps=200, onset=50)
    res1c = run_exp1c_skill_geometry(skills)

    full = {"exp1a_fb_surprise": res1a, "exp1b_zero_training_steering": res1b, "exp1c_skill_geometry": res1c}
    out_path = RESULTS_DIR / "exp1_forensics.json"
    with out_path.open("w") as f:
        json.dump(full, f, indent=2)
    print(f"\nSaved {out_path}")

    make_exp1_figures(res1a, res1b, res1c)


if __name__ == "__main__":
    main()
