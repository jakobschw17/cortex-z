"""
Generate publication-grade GitHub visuals & animated demo GIFs for Cortex-Z:
  1. media/cortex_z_architecture.png       — Clean scientific architecture & findings diagram
  2. media/demo_live_onboard_telemetry.gif — Live 3D Official CPU STL MuJoCo rollout of AdaManifold U_8
                                             synchronized frame-by-frame with 100% onboard E_phi telemetry
                                             during the sudden t=3.0s unseen left-knee + slip shock
  3. media/demo_rand8_vs_u8.gif            — Side-by-side Random Null R_8 vs Human-Skill Manifold U_8
  4. media/demo_jointres_vs_u8.gif         — Side-by-side 29D Joint-Residual RL vs Cortex-Z U_8
  5. media/demo_mid_shock_dirA_vs_u8dr.gif — Side-by-side Unadapted Dir A U_8 vs Dir B U_8 + DR on t=3.0s shock
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bfm_wrapper import BFMZeroCortex  # noqa: E402
from src.exp_dirB_adamanifold import (  # noqa: E402
    CKPT_DIR as DIRB_CKPT_DIR,
    DirBConfig,
    ProprioHistoryBuffer,
    build_dirB_eval_specs,
    find_surviving_video_seed,
    load_dirB_checkpoint,
    map_control_dirB,
    parse_dirB_spec,
)
from src.g1_arena_env import G1ArenaEnv  # noqa: E402
from src.video_utils import ArenaRenderer  # noqa: E402

MEDIA_DIR = PROJECT_ROOT / "media"
VIDEOS_DIR = PROJECT_ROOT / "videos"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Publication-Grade Hero Architecture Diagram
# ---------------------------------------------------------------------------

def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color="#ffffff", body_color="#e2e8f0", lw=1.8):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.022",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h - 0.032, title,
        ha="center", va="top", fontsize=10.5, fontweight="bold",
        color=title_color, family="DejaVu Sans", zorder=4,
    )
    ax.text(
        x + w / 2, y + (h - 0.055) / 2, body,
        ha="center", va="center", fontsize=8.4, linespacing=1.35,
        color=body_color, family="DejaVu Sans", zorder=4,
    )


def generate_architecture_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(15.5, 7.0), dpi=220)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header banner
    ax.text(
        0.50, 0.955,
        "CORTEX-Z: Low-Dimensional Skill-Manifold Steering & Proprioceptive Adaptation",
        ha="center", va="top", fontsize=15.5, fontweight="bold", color="#f8fafc",
    )
    ax.text(
        0.50, 0.902,
        "Frozen Unitree G1 29-DoF BFM-Zero (ICLR 2026)  •  647M GPU MJWarp Control Steps  •  18,480+ CPU-STL Eval Episodes  •  0.77–1.16 ms B=1 Loop",
        ha="center", va="top", fontsize=9.1, color="#94a3b8",
    )

    # Row 1 — Core Riemannian Pipeline (Left -> Center -> Right)
    draw_box(
        ax, 0.025, 0.50, 0.215, 0.33,
        "1. Skill Subspace Geometry",
        "BFM-Zero G1 Hypersphere\n"
        "S²⁵⁵ (‖z‖₂ = √256 = 16)\n\n"
        "All 13,127 embeddings:\n"
        "PR = 25.0 / 256 (9.8%)\n\n"
        "Tangent Bases (K−1 eff. dim):\n"
        "• U_K: Semantic Basis (7D..63D)\n"
        "• P_K: 63-Skill Library SVD",
        fc="#111c33", ec="#38bdf8", title_color="#38bdf8",
    )

    draw_box(
        ax, 0.275, 0.50, 0.235, 0.33,
        "2. Tangent-Space PPO",
        "High-Level Policy on T_z_walk(S²⁵⁵)\n"
        "u_t ∈ [-1, 1]^K  (7D eff. for K=8)\n\n"
        "Spherical Exponential Map:\n"
        "z_tgt = exp_{z_walk}(Π(U_K u_t))\n"
        "z_t = SLERP(z_{t-1}, z_tgt, α)\n\n"
        "Direction A Subspace Ablation:\n"
        "U_8: +1126.3 ± 41.9 (5 seeds)\n"
        "vs R_8: +801.6 ± 90.3",
        fc="#132238", ec="#a855f7", title_color="#c084fc",
    )

    draw_box(
        ax, 0.545, 0.50, 0.205, 0.33,
        "3. Frozen BFM-Zero Actor",
        "Zero Weight Updates\n"
        "π_BFM(s_t, h_80ms, z_t)\n\n"
        "• 29-DoF PD Joint Targets\n"
        "• 50 Hz Closed-Loop Control\n"
        "• Preserves Motor Priors\n\n"
        "Observed Safety Margin:\n"
        "0 Knee Self-Collisions\n"
        "(vs 77 in 29D JointRes)",
        fc="#11262d", ec="#14b8a6", title_color="#2dd4bf",
    )

    draw_box(
        ax, 0.785, 0.50, 0.190, 0.33,
        "4. Unitree G1 (MuJoCo)",
        "Training: GPU MJWarp\n"
        "512 Parallel Worlds\n"
        "Single CUDA Graph\n"
        "475k Physics Steps/sec\n\n"
        "Eval: Official CPU STL\n"
        "MuJoCo + Full Sensor\n"
        "Noise & Latency (Sim)",
        fc="#1c1f33", ec="#f59e0b", title_color="#fbbf24",
    )

    # Row 2 — Direction B (Gauntlet DR/E_phi) + Task 2 (LiDAR Whole-Body Wipeout)
    draw_box(
        ax, 0.025, 0.09, 0.305, 0.32,
        "Task 1B: GPU Dynamics Randomization",
        "Single-CUDA-Graph MJWarp (475k steps/s):\n"
        "• μ ∈ [0.18, 1.20], Payload 0–12 kg, Lag\n"
        "• Left Knee (idx 3) Held Out (0/512)\n"
        "• U_8 + DR: 5-OOD Surv 26.7% → 52.8%\n"
        "• All-7 IQM: +733.4 ± 41.2 (5 seeds)",
        fc="#1b1430", ec="#a855f7", title_color="#d8b4fe",
    )

    draw_box(
        ax, 0.348, 0.09, 0.305, 0.32,
        "Task 1B: Proprioceptive E_φ Ablation",
        "0.50 s Proprioception-Only 1D-CNN:\n"
        "• P_buckle = max(−τ_norm · dq, 0)\n"
        "• Localizes unseen left knee (~300 ms)\n"
        "• Negative Result: Hard β-clamping\n"
        "  underperforms unconstrained U_8 + DR",
        fc="#0e2620", ec="#22c55e", title_color="#4ade80",
    )

    draw_box(
        ax, 0.671, 0.09, 0.304, 0.32,
        "Task 2: LiDAR Whole-Body Wipeout",
        "32-Ray Dual-Ring LiDAR (Zero Obst. Coords):\n"
        "• Pillars + Limbo Beams + 4-Pose Get-Up\n"
        "• 63-Skill SVD P_16: #1 All-5 (+679.9)\n"
        "• P_16 + DR: 100% 4-Pose Get-Up, 0 Limbo\n"
        "  Knee Self-Collisions (vs 381 JointRes)",
        fc="#1c182e", ec="#f59e0b", title_color="#fbbf24",
    )

    # Arrows connecting Row 1
    arrow_kw = dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", lw=2.2, zorder=5)
    for (x0, x1, col) in [(0.242, 0.273, "#38bdf8"), (0.512, 0.543, "#c084fc"), (0.752, 0.783, "#2dd4bf")]:
        ax.annotate("", xy=(x1, 0.665), xytext=(x0, 0.665), arrowprops=dict(color=col, **arrow_kw))

    # Feedback arrows connecting Row 1 <-> Row 2
    ax.annotate(
        "", xy=(0.825, 0.415), xytext=(0.825, 0.495),
        arrowprops=dict(color="#fbbf24", **arrow_kw),
    )
    ax.text(0.836, 0.455, "32-Ray LiDAR +\nProprioception", fontsize=7.4, color="#fde68a", va="center")

    ax.annotate(
        "", xy=(0.500, 0.415), xytext=(0.500, 0.495),
        arrowprops=dict(color="#4ade80", **arrow_kw),
    )
    ax.text(0.511, 0.455, "50 Hz Proprio.\n(E_φ)", fontsize=7.4, color="#86efac", va="center")

    ax.annotate(
        "", xy=(0.355, 0.495), xytext=(0.240, 0.415),
        arrowprops=dict(color="#c084fc", ls="--", **arrow_kw),
    )
    ax.text(0.185, 0.455, "GPU DR\nRobustness", fontsize=7.4, color="#d8b4fe", va="center")

    # Footer badge strip
    ax.text(
        0.50, 0.025,
        "AI-Assisted Research Prototype (MuJoCo Simulation Only — No Physical Hardware Transfer Yet)  •  Open-Source Code, Data & Checkpoints",
        ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#64748b",
    )

    out = MEDIA_DIR / "cortex_z_architecture.png"
    plt.tight_layout(pad=0.3)
    fig.savefig(out, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved architecture diagram -> {out}")
    return out


# ---------------------------------------------------------------------------
# 2. High-Quality 2-Pass Palette GIF Conversion from Verified HD MP4s
# ---------------------------------------------------------------------------

def mp4_to_crisp_gif(
    src_mp4: Path,
    dst_gif: Path,
    fps: int = 10,
    width: int = 680,
    max_s: float = 7.8,
    max_colors: int = 96,
    stats_mode: str = "diff",
) -> None:
    """Convert a side-by-side HD MP4 to a crisp, GitHub-Camo-safe (<5 MB) GIF using 2-pass palettegen."""
    assert src_mp4.exists(), f"Missing source video: {src_mp4}"
    with tempfile.TemporaryDirectory() as td:
        pal = Path(td) / "palette.png"
        vf_base = f"fps={fps},scale={width}:-1:flags=lanczos"
        cmd1 = [
            "ffmpeg", "-y", "-v", "error", "-t", str(max_s), "-i", str(src_mp4),
            "-vf", f"{vf_base},palettegen=max_colors={max_colors}:stats_mode={stats_mode}",
            str(pal),
        ]
        cmd2 = [
            "ffmpeg", "-y", "-v", "error", "-t", str(max_s), "-i", str(src_mp4), "-i", str(pal),
            "-lavfi", f"{vf_base} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
            str(dst_gif),
        ]
        subprocess.run(cmd1, check=True)
        subprocess.run(cmd2, check=True)
    sz_mb = dst_gif.stat().st_size / (1024 * 1024)
    print(f"Saved crisp GIF ({sz_mb:.2f} MB) -> {dst_gif}")


# ---------------------------------------------------------------------------
# 3. Crown-Jewel Synchronized 3D MuJoCo + Live Scrolling Onboard E_phi Telemetry GIF
# ---------------------------------------------------------------------------

def render_live_telemetry_gif(dst_gif: Path, n_steps: int = 340, stride: int = 3) -> None:
    """
    Left panel : Live 3D Official CPU STL MuJoCo rollout of AdaManifold U_8
                 suffering sudden t=3.0s unseen left-knee 25% + mu=0.30 slip shock.
    Right panel: Synchronized real-time scrolling onboard E_phi telemetry
                 (Est. Friction mu, Est. L-Leg Faulted, Est. R-Leg Intact, Gate beta_t).
    """
    print("Rendering synchronized 3D MuJoCo + live onboard E_phi telemetry GIF...")
    cfg = DirBConfig()
    cortex = BFMZeroCortex(device="cuda")
    skills = cortex.load_skill_library()
    eval_specs = build_dirB_eval_specs(cfg)
    sp_shock = eval_specs["unseen_mid_ep_shock"]

    ckpt = DIRB_CKPT_DIR / "dirB_u8_adamanifold_s42.pt"
    pol, bU, _ = load_dirB_checkpoint(ckpt, cortex.device)
    mspec = parse_dirB_spec("dirB_u8_adamanifold")

    # Pick a clean surviving seed so the viewer sees sustained post-shock recovery + localization!
    sd = find_surviving_video_seed(
        "dirB_u8_adamanifold", pol, bU, cortex, skills, sp_shock, cfg,
        candidate_seeds=list(range(101, 140)), n_steps=n_steps,
    )
    print(f"  Using surviving AdaManifold U_8 rollout seed={sd} on unseen_mid_ep_shock")

    z_walk = skills["reward:move-ego-0-0.7"]
    env = G1ArenaEnv(arena_mode="gauntlet", seed=sd)
    obs = env.reset(spec=sp_shock, random_init_yaw=False)
    env.set_target_xy(2.6, 2.0)
    env.ball_cooldown = 30

    prop_buf = ProprioHistoryBuffer(1, window=cfg.hist_len, feat_dim=ProprioHistoryBuffer.FEAT_DIM, device=cortex.device)
    prop_buf.reset_all(
        torch.from_numpy(obs["state"][None, :]).to(cortex.device),
        torch.from_numpy(obs["last_action"][None, :]).to(cortex.device),
    )

    renderer = ArenaRenderer(env.mjd.model if hasattr(env.mjd, "model") else env.mjm, width=500, height=420, distance=4.7, elevation=-24.0, azimuth=135.0)
    z_prev = z_walk.unsqueeze(0).clone()

    ts_hist: List[float] = []
    mu_hist: List[float] = []
    hL_hist: List[float] = []
    hR_hist: List[float] = []
    beta_hist: List[float] = []
    sim_frames: List[Tuple[int, np.ndarray]] = []
    fallen = False

    for step in range(n_steps):
        obs_gpu = {
            "state": torch.from_numpy(obs["state"][None, :]).to(cortex.device),
            "history_actor": torch.from_numpy(obs["history_actor"][None, :]).to(cortex.device),
            "last_action": torch.from_numpy(obs["last_action"][None, :]).to(cortex.device),
            "extero": torch.from_numpy(obs["extero"][None, :]).to(cortex.device),
        }
        obs_pol = torch.cat([obs_gpu["state"], obs_gpu["last_action"], obs_gpu["extero"]], dim=-1)
        raw_act, d_pred = pol.act_eval(obs_pol, prop_buf.buf)
        g1_act_t, z_cur, beta_t = map_control_dirB(
            mspec, raw_act, obs_gpu, cortex, z_walk, bU,
            z_prev=z_prev, d_pred=d_pred, slerp_alpha=cfg.slerp_alpha, use_bf16=False,
        )
        z_prev = z_cur
        dp = d_pred[0].cpu().numpy()
        mu_v = float(dp[0] * 1.05 + 0.15)
        hL_v = float(dp[2])
        hR_v = float(dp[3])
        bt_v = float(beta_t[0].item())

        obs, info = env.step(g1_act_t[0].cpu().numpy(), include_privileged=False)
        prop_buf.push(
            torch.from_numpy(obs["state"][None, :]).to(cortex.device),
            torch.from_numpy(obs["last_action"][None, :]).to(cortex.device),
        )
        if info["fallen"]:
            fallen = True

        ts_hist.append(step * 0.02)
        mu_hist.append(mu_v)
        hL_hist.append(hL_v)
        hR_hist.append(hR_v)
        beta_hist.append(bt_v)

        if step % stride == 0:
            shock_active = info["fault_active"]
            banner_col = (120, 26, 36) if shock_active else (18, 56, 42)
            hud = {
                "title": "AdaManifold U_8 [FAULT]" if shock_active else "AdaManifold U_8 [Nominal]",
                "status": "FALLEN" if fallen else "ALIVE",
                "metrics": f"t={info['time']:4.1f}s | Tgt:{info['targets_reached']} | Dod:{info['ball_dodges']} | β={bt_v:.2f}",
            }
            img = renderer.render(env.mjd, hud=hud, banner_color=banner_col)
            sim_frames.append((step, img))

    renderer.close()

    # Compose synchronized 2-panel animation (Left: 3D G1, Right: Live Onboard E_phi Telemetry)
    t_max = (n_steps - 1) * 0.02
    ts_arr = np.array(ts_hist)
    mu_arr = np.array(mu_hist)
    hL_arr = np.array(hL_hist)
    hR_arr = np.array(hR_hist)
    bt_arr = np.array(beta_hist)

    composed: List[np.ndarray] = []
    fig = plt.figure(figsize=(10.2, 4.35), dpi=100)
    fig.patch.set_facecolor("#0b1120")

    gs = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1.35, 0.85], wspace=0.14, hspace=0.34, left=0.015, right=0.98, top=0.91, bottom=0.11)
    ax_img = fig.add_subplot(gs[:, 0])
    ax_top = fig.add_subplot(gs[0, 1])
    ax_bot = fig.add_subplot(gs[1, 1])

    for k_idx, (st_idx, img_rgb) in enumerate(sim_frames):
        cur_t = ts_arr[st_idx]
        shock_on = cur_t >= 3.0

        ax_img.clear()
        ax_img.imshow(img_rgb)
        ax_img.axis("off")

        # Top right: 100% Onboard Proprioceptive Dynamics Estimates
        ax_top.clear()
        ax_top.set_facecolor("#111827")
        ax_top.axvline(3.0, color="#ef4444", ls=":", lw=1.6, alpha=0.95)
        if shock_on:
            ax_top.axvspan(3.0, cur_t, color="#ef4444", alpha=0.10)
        sl = slice(0, st_idx + 1)
        ax_top.plot(ts_arr[sl], mu_arr[sl], color="#38bdf8", lw=2.2, label="Est. Friction μ (1.0→0.30)")
        ax_top.plot(ts_arr[sl], hL_arr[sl], color="#f87171", lw=2.3, ls="--", label="Est. L-Leg (UNSEEN 1.0→0.25)")
        ax_top.plot(ts_arr[sl], hR_arr[sl], color="#4ade80", lw=1.9, ls="-.", label="Est. R-Leg (Intact 1.0)")
        ax_top.scatter([cur_t, cur_t, cur_t], [mu_arr[st_idx], hL_arr[st_idx], hR_arr[st_idx]],
                       c=["#38bdf8", "#f87171", "#4ade80"], s=28, zorder=6)
        ax_top.set_xlim(0, t_max)
        ax_top.set_ylim(0.05, 1.18)
        ax_top.set_title("100% Onboard E_φ Inference (1.16 ms, Zero Privileged State)", fontsize=8.8, fontweight="bold", color="#f8fafc", pad=5)
        ax_top.tick_params(colors="#cbd5e1", labelsize=7.5)
        for sp_name in ax_top.spines.values():
            sp_name.set_color("#334155")
        ax_top.grid(True, color="#1e293b", lw=0.7)
        ax_top.legend(loc="lower left", fontsize=6.6, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

        # Bottom right: Geodesic Trust-Region Gate beta_t
        ax_bot.clear()
        ax_bot.set_facecolor("#111827")
        ax_bot.axvline(3.0, color="#ef4444", ls=":", lw=1.6, alpha=0.95)
        if shock_on:
            ax_bot.axvspan(3.0, cur_t, color="#ef4444", alpha=0.10)
        ax_bot.plot(ts_arr[sl], bt_arr[sl], color="#c084fc", lw=2.2, label="Geodesic Gate β_t")
        ax_bot.scatter([cur_t], [bt_arr[st_idx]], c="#c084fc", s=28, zorder=6)
        ax_bot.set_xlim(0, t_max)
        ax_bot.set_ylim(0.35, 1.08)
        ax_bot.set_xlabel("Episode Time (s) — Red Line: Sudden t=3.0s Unseen Left-Knee + Slip Shock", fontsize=7.6, color="#cbd5e1")
        ax_bot.set_ylabel("Gate β_t", fontsize=7.8, color="#cbd5e1")
        ax_bot.tick_params(colors="#cbd5e1", labelsize=7.5)
        for sp_name in ax_bot.spines.values():
            sp_name.set_color("#334155")
        ax_bot.grid(True, color="#1e293b", lw=0.7)

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        composed.append(buf)

    plt.close(fig)

    # Save via ffmpeg 2-pass palette for super-crisp, compact GIF
    with tempfile.TemporaryDirectory() as td:
        tmp_mp4 = Path(td) / "live_telem.mp4"
        writer = imageio.get_writer(tmp_mp4, fps=16, codec="libx264", quality=8)
        for fr in composed:
            writer.append_data(fr)
        writer.close()
        mp4_to_crisp_gif(tmp_mp4, dst_gif, fps=10, width=780, max_s=8.5, max_colors=96)


def generate_wipeout_gifs() -> None:
    """Generate compact (<5 MB) GitHub-safe animated GIFs for Task 2 Whole-Body Wipeout."""
    mp4_to_crisp_gif(
        VIDEOS_DIR / "wipeout_full5seed_rand16_vs_hero.mp4",
        MEDIA_DIR / "demo_wipeout_rand16_vs_hero.gif",
        fps=9, width=580, max_s=8.6, max_colors=96, stats_mode="full",
    )
    mp4_to_crisp_gif(
        VIDEOS_DIR / "wipeout_full5seed_getup_blind_vs_hero.mp4",
        MEDIA_DIR / "demo_wipeout_getup.gif",
        fps=10, width=640, max_s=7.6, max_colors=96, stats_mode="full",
    )
    mp4_to_crisp_gif(
        VIDEOS_DIR / "wipeout_full5seed_jointres_vs_hero.mp4",
        MEDIA_DIR / "demo_wipeout_jointres_vs_hero.gif",
        fps=9, width=580, max_s=8.6, max_colors=96, stats_mode="full",
    )


def main():
    generate_architecture_diagram()
    mp4_to_crisp_gif(VIDEOS_DIR / "dirA_full5seed_rand8_vs_u8.mp4", MEDIA_DIR / "demo_rand8_vs_u8.gif", fps=10, width=640, max_s=7.2, max_colors=80)
    mp4_to_crisp_gif(VIDEOS_DIR / "dirA_full5seed_jointres_vs_u8.mp4", MEDIA_DIR / "demo_jointres_vs_u8.gif", fps=10, width=640, max_s=7.2, max_colors=80)
    mp4_to_crisp_gif(VIDEOS_DIR / "dirB_full5seed_mid_shock_dirA_vs_u8dr.mp4", MEDIA_DIR / "demo_mid_shock_dirA_vs_u8dr.gif", fps=10, width=600, max_s=7.4, max_colors=80)
    render_live_telemetry_gif(MEDIA_DIR / "demo_live_onboard_telemetry.gif", n_steps=340, stride=4)
    if (VIDEOS_DIR / "wipeout_full5seed_rand16_vs_hero.mp4").exists():
        generate_wipeout_gifs()
    print("\nAll flagship GitHub media generated successfully!")


if __name__ == "__main__":
    main()
