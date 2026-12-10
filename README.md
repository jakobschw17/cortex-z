<div align="center">

# CORTEX-Z

### Riemannian Skill-Manifold Steering & 100% Onboard Proprioceptive Adaptation for Humanoid Behavioral Foundation Models

[![Unitree G1 29-DoF](https://img.shields.io/badge/Humanoid-Unitree%20G1%2029--DoF-0ea5e9?style=for-the-badge)](https://huggingface.co/LeCAR-Lab/BFM-Zero)
[![Physics Steps](https://img.shields.io/badge/GPU%20MJWarp-1.72B%20Physics%20Steps-8b5cf6?style=for-the-badge)]()
[![Real-Time Control](https://img.shields.io/badge/RTX%205090%20Loop-1.16%20ms%20(860%20Hz)-10b981?style=for-the-badge)]()
[![Agent-Driven Research](https://img.shields.io/badge/Methodology-Autonomous%20Agent--Driven%20Research-f59e0b?style=for-the-badge)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-64748b?style=for-the-badge)](LICENSE)

<br/>

<img src="media/cortex_z_architecture.png" alt="Cortex-Z Architecture Overview" width="100%"/>

<br/>

**What happens when you steer a frozen 29-DoF Humanoid Behavioral Foundation Model (`BFM-Zero`, ICLR 2026) along an 8-dimensional Riemannian tangent submanifold of its skill hypersphere $S^{255}$ — instead of residual joint torques or unconstrained 256D latents?**

</div>

---

> [!IMPORTANT]
> **Autonomous Agent-Driven Research:** This entire research program — from formulating geometric hypotheses and building a 475,000 physics-steps/sec single-CUDA-Graph MJWarp GPU simulator, to executing 90 multi-seed PPO runs (429M control steps / 1.72B physics steps), evaluating 13,680+ Official CPU STL MuJoCo episodes, diagnosing failed pilots, and writing this report — was conducted via an **autonomous agent-driven research workflow**. Every major claim, simulator invariant, statistical test, and figure was independently audited by a dedicated **Adversarial Robotics Reviewer agent** tasked with trying to break the work, catch leakage/shortcut exploits, and enforce zero-spin reporting of negative findings.

---

## Live Official CPU-STL MuJoCo Demonstrations

All rollouts below execute **strictly on the official full-fidelity CPU STL-mesh Unitree G1 MuJoCo simulator** (zero GPU-training shortcuts, zero privileged state at test time).

### 1. The Causal Proof of the Human-Skill Submanifold (`R_8` vs `U_8`)
*Exact same 8D action dimensionality, exact same PPO hyperparameters, exact same frozen `BFM-Zero` weights — the ONLY difference is whether the 8D tangent plane spans an isotropic Haar-random subspace (`R_8`) or the intrinsic human-skill submanifold (`U_8`).*

<div align="center">
  <img src="media/demo_rand8_vs_u8.gif" alt="Haar-Random Null R_8 vs Human-Skill Manifold U_8" width="94%"/>
  <br/>
  <sub><b>Left:</b> Haar-Random Null <code>R_8</code> (+788.7 IQM) &nbsp;|&nbsp; <b>Right:</b> Cortex-Z Human-Skill Manifold <code>U_8</code> (<b>+1131.2 IQM</b>, +342.6 gain across 5/5 seeds, <i>p</i> &lt; 10<sup>-3</sup>).</sub>
</div>

<br/>

### 2. Why Steering Latent Skill Manifolds Beats 29-DoF Joint-Residual RL
*Injecting 29D joint-space residuals fights `BFM-Zero`'s motor priors — causing knee self-collisions (77 `left_knee ↔ right_knee` collisions even after DR) and 35.8% nominal falls. Riemannian 8D geodesic steering eliminates knee self-collisions entirely (**0 collisions, 100.0% survival**).*

<div align="center">
  <img src="media/demo_jointres_vs_u8.gif" alt="29D Joint-Residual RL vs Cortex-Z U_8" width="94%"/>
  <br/>
  <sub><b>Left:</b> 29D Joint-Residual RL (+701.2 IQM, 64.2% surv) &nbsp;|&nbsp; <b>Right:</b> Cortex-Z <code>U_8</code> (<b>+1131.2 IQM</b>, 100.0% surv, +430.1 IQM gain, 5/5 seeds <i>p</i> &lt; 0.005).</sub>
</div>

<br/>

### 3. Direction B: Surviving a Sudden `t = 3.0 s` Unseen Left-Knee Failure + Ice Shock
*At `t = 3.0 s`, floor friction suddenly plunges to `μ = 0.30` AND **`left_knee_joint` (strictly held out from all training — `0/512` GPU worlds faulted)** loses 75% torque. GPU Dynamics Randomization on `U_8` (`U_8 + DR`, #1 overall) boosts 5-seed post-shock survival **5.7×** (`6.7% → 38.3%`) and doubles mean 5-OOD survival (`26.7% → 52.8%`).*

<div align="center">
  <img src="media/demo_mid_shock_dirA_vs_u8dr.gif" alt="Unadapted Dir A U_8 vs Dir B U_8 + DR on sudden t=3s unseen knee and slip shock" width="94%"/>
  <br/>
  <sub><b>Left:</b> Unadapted Dir A <code>U_8</code> (6.7% 5-seed shock surv) &nbsp;|&nbsp; <b>Right:</b> Dir B <code>U_8 + DR</code> (<b>38.3%</b> 5-seed shock surv, <b>+691.3</b> IQM, #1 overall across all 7 conditions).</sub>
</div>

<br/>

### 4. Real-Time 1.16 ms (`860 Hz`) 100% Onboard Proprioceptive Forensics (`E_φ`)
*Synchronized 3D Official CPU-STL rollout + live scrolling telemetry from our decoupled 2-branch dilated 1D-CNN using **joint-permutation-invariant Lagrangian buckling power** ($P_{\text{buckle}} = \max(-\tau_{\text{norm}} \cdot \dot{q}, 0)$) and **zero privileged state**. Watch `Est. Friction μ` plunge from `1.0 → 0.28` within ~250 ms of the `t = 3.0 s` shock while `Est. L-Leg` flags the unseen fault and intact `Est. R-Leg` remains high.*

<div align="center">
  <img src="media/demo_live_onboard_telemetry.gif" alt="Synchronized 3D G1 MuJoCo rollout and live 1.16ms onboard E_phi telemetry" width="96%"/>
  <br/>
  <sub><b>Left:</b> Live 3D Official CPU-STL MuJoCo (<code>AdaManifold U_8</code>, surviving seed=103) &nbsp;|&nbsp; <b>Right:</b> Synchronized 100% onboard <code>E_φ</code> estimates & geodesic gate <code>β_t</code>.</sub>
</div>

---

## Key Scientific Discoveries (Independently Audited, Zero Spin)

### Experiment 1 — Intrinsic Low-Rank Geometry of `BFM-Zero`
Analyzing **all 13,127 Unitree G1 embeddings** in `BFM-Zero`'s 256-dimensional hypersphere $S^{255}$ ($\|z\|_2 = \sqrt{256} = 16$):
- **Effective Dimensionality:** Participation Ratio **`PR = 25.0 / 256`** (`9.8%` of ambient space; `67` PCs explain 90% variance, `101` PCs explain 95%). Humanoid locomotion & agile whole-body behaviors occupy a remarkably compact curved submanifold inside $S^{255}$.
- **Honest Diagnostic Finding on Dormant World Models:** Apples-to-apples 7-class linear fault probes show that raw onboard proprioception (`88.4%` for 64D state, `92.0%` for 928D `F`-input) **outperforms** dormant frozen `BFM-Zero` features (`F`: `84.8%`, `B`: `81.3%`, Bellman surprise `δ_FB`: `80.4%`) for linear fault classification — directly motivating our onboard temporal proprioceptive encoder `E_φ` in Direction B rather than relying on dormant `δ_FB`.

<div align="center">
  <img src="figures/fig2_skill_geometry_and_steering.png" alt="Intrinsic Skill Geometry on S^255" width="96%"/>
</div>

---

### Direction A — Causal Proof of the Human-Skill Submanifold (14 Methods × 5 Seeds = 65 GPU Runs)
We trained **65 independent PPO policies** (`298M` control steps / `1.19B` physics steps on GPU MJWarp) and evaluated **`7,800+` Official CPU STL MuJoCo episodes** across a rigorous 14-method causal matrix controlling for dimensionality (`K ∈ {8, 16, 32, 64}`), basis source (**Semantic `U_K`**, **Zero-Manual Unsupervised SVD `P_K`**, **Haar-Random Null `R_K`**), unconstrained **`Full-256D`**, and **29D `Joint-Residual RL`**.

| Method | Action Dim | Basis Type | Nominal IQM `[95% CI]` | Nom Surv | Targets | Dodge Rate | IRL Noise+Lag IQM | IRL Surv |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`cortex_z_u8` (Dir A #1)** | **8D** | **Semantic Skill `U_8`** | **`+1131.2`** `[+1079, +1178]` | **100.0%** | **1.91** | **87.1%** | **`+949.3`** | **100.0%** |
| **`cortex_z_pca8`** | **8D** | **Unsupervised SVD `P_8`** | **`+1069.3`** `[+997, +1117]` | **100.0%** | **1.79** | 82.0% | `+858.9` | **100.0%** |
| `cortex_z_u16` | 16D | Semantic Skill `U_16` | `+1055.6` `[+1005, +1107]` | 100.0% | 1.88 | 83.5% | `+850.0` | 100.0% |
| `cortex_z_pca16` | 16D | Unsupervised SVD `P_16` | `+1045.8` `[+998, +1105]` | 100.0% | 1.87 | 83.3% | `+836.5` | 99.2% |
| `cortex_z_u32` | 32D | Semantic Skill `U_32` | `+988.3` `[+925, +1054]` | 100.0% | 1.57 | 84.5% | `+743.2` | 100.0% |
| `cortex_z_rand32` | 32D | Haar-Random Null `R_32` | `+816.8` `[+735, +876]` | 100.0% | 1.08 | 82.2% | `+712.9` | 100.0% |
| `cortex_z_rand8` | 8D | Haar-Random Null `R_8` | `+788.7` `[+709, +882]` | 100.0% | 1.07 | 81.2% | `+670.8` | 100.0% |
| `cortex_z_full256` | 256D | Unconstrained $S^{255}$ | `+741.7` `[+682, +800]` | 100.0% | 1.02 | 75.0% | `+732.8` | 100.0% |
| `joint_residual_rl` | 29D | Direct Joint Torque Res. | `+701.2` `[+497, +842]` | 64.2% | 1.20 | 74.8% | `+529.4` | 47.5% |
| `bfm_zero_blind` | 0D | Static `z_walk` | `-544.2` `[-630, -433]` | 100.0% | 0.04 | 0.0% | `-582.1` | 100.0% |

**Verified Causal Takeaways (Direction A):**
1. **Dimensionality Compression Alone Does NOT Explain the Win:** `U_8` beats matched-dimension Haar-random `R_8` by **`+342.6` IQM** (`P(imp) = 87.8%`, **5/5 seeds `p < 1e-3`**), and beats unconstrained `Full-256D` by **`+389.5` IQM** (`P(imp) = 93.2%`, **5/5 seeds `p < 1e-4`**).
2. **Zero Hand-Engineering Needed:** Purely unsupervised SVD of all 13,127 embeddings (`P_8` / `P_16`) beats matched Haar-random nulls by **`+280.7` / `+242.3` IQM** (**5/5 seeds `p < 0.05` / `p < 0.002`**) and beats 29D `Joint-Residual RL` by **`+368.2` IQM** (`5/5 seeds p < 0.011`).
3. **The Agility-vs-OOD-Survival Tradeoff Exposed:** Agile `U_8` (`~40°` geodesic steering) shattered nominal and IRL benchmarks, yet collapsed under extreme unmodeled physical disasters (`6.7%` survival on sudden `t = 3.0 s` unseen knee + slip shock) — directly motivating Direction B.

<div align="center">
  <img src="figures/fig_dirA_full5seed_causal.png" alt="Direction A 14-Method Causal Proof" width="98%"/>
</div>

---

### Direction B — GPU Dynamics Randomization & 100% Onboard Proprioceptive Adaptation (7 Methods × 5 Seeds = 5,880 CPU-STL Episodes)

We upgraded our single-CUDA-Graph GPU MJWarp simulator (`475k` physics steps/sec) with per-world batched floor friction (`μ ∈ [0.18, 1.20]`), payload mass/inertia (`0–12 kg`), action/perception latency, full-sensor noise, and mid-episode surprise shocks — while **strictly holding out `left_knee_joint` (`idx 3`)** from all training faults (`0/512` worlds).

| Method | Nominal IQM | IRL FullNoise IQM | +10kg IQM (Surv) | Slip `μ=0.20` IQM (Surv) | **Unseen L-Knee** IQM (Surv) | **Unseen Compnd** IQM (Surv) | **t=3s Shock** IQM (Surv) | Mean 5-OOD Surv | Mean 5-OOD IQM | **Mean All-7 IQM** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dirB_u8_dr_only` (`U_8 + DR`, #1 Overall)** | `+1002.6` | `+837.9` | `+915.6` (`100%`) | **`+708.2`** (`76.7%`) | `+538.4` (`31.7%`) | **`+399.2`** (`17.5%`) | **`+691.3`** (`38.3%`) | `52.8%` | **`+650.5`** | **`+727.6`** |
| `dirB_u8_adamanifold` (`E_φ + β`, #2 Overall) | **`+1069.1`** | **`+878.8`** | **`+919.8`** (`100%`) | `+634.1` (`71.7%`) | `+472.7` (`26.7%`) | `+352.0` (`21.7%`) | `+579.1` (`24.2%`) | `48.8%` | `+591.5` | `+700.8` |
| `dirA_u8_unadapted` (Dir A Agile Anchor) | `+1104.7` | `+898.4` | `+831.3` (`74.2%`) | `+507.5` (`37.5%`) | `+444.7` (`12.5%`) | `+270.1` (`2.5%`) | `+591.7` (`6.7%`) | `26.7%` | `+529.1` | `+664.1` |
| `dirB_pca16_adamanifold` (Unsup SVD `P_16`) | `+1006.2` | `+743.6` | `+882.2` (`100%`) | `+590.9` (`73.3%`) | `+381.6` (`12.5%`) | `+367.7` (`25.0%`) | `+541.8` (`19.2%`) | `46.0%` | `+552.8` | `+644.8` |
| `dirA_full256_unadapted` (Dir A Conservative) | `+762.3` | `+683.5` | `+745.5` (`100%`) | `+454.9` (`57.5%`) | **`+742.7` (`85.8%`)** | `+322.1` (`20.0%`) | `+406.2` (`10.0%`) | `54.7%` | `+534.3` | `+588.2` |
| `dirB_joint_res_dr_hist` (Adapted 29D JointRes) | `+807.2` | `+681.4` | `+725.8` (`97.5%`) | `+391.4` (`61.7%`) | `+268.2` (`29.2%`) | `+365.0` (`51.7%`) | `+392.5` (`30.0%`) | `54.0%` | `+428.6` | `+518.8` |
| `dirB_rand8_dr_hist` (Adapted Random `R_8`) | `+678.8` | `+556.5` | `+638.9` (`100%`) | `+311.1` (`94.2%`) | `+143.1` (`30.8%`) | `+219.2` (`77.5%`) | `+344.0` (`52.5%`) | `71.0%`\* | `+331.3` | `+413.1` |

*\*`Rand8 + DR + Ada` achieves high survival purely by barely moving — yielding the lowest IQM return on every condition (`+331.3` mean 5-OOD IQM vs `+650.5` for `U_8 + DR`).*

<div align="center">
  <img src="figures/fig_dirB_full5seed_pareto_matrix.png" alt="Direction B Pareto Shift and 7-Condition Matrix" width="98%"/>
  <br/><br/>
  <img src="figures/fig_dirB_full5seed_online_shock_trace.png" alt="5-Seed Online Onboard Dynamics Inference and Post-Shock Survival" width="98%"/>
  <br/><br/>
  <img src="figures/fig_dirB_full5seed_shock_filmstrip.png" alt="U_8 + DR Surviving Rollout Filmstrip" width="98%"/>
</div>

#### Honest Mechanistic & Negative Discoveries (What Actually Worked vs What Didn't)
- **What Won (#1 Overall):** **`U_8 + GPU DR`** shifts the entire Agility-vs-OOD-Survival Pareto frontier — **doubling 5-OOD survival (`26.7% → 52.8%`)** and boosting 5-OOD IQM by `+121.4` while preserving 100% nominal/IRL/payload survival and **zero knee self-collisions** across all 1,440 nominal/IRL/payload episodes.
- **What Worked on Onboard Forensics:** Joint-permutation-invariant **Lagrangian buckling power** ($P_{\text{buckle}} = \max(-\tau_{\text{norm}} \cdot \dot{q}, 0)$, spiking `3.1×` on a yielding motor) inside a decoupled 2-branch dilated 1D-CNN (`E_φ`) achieves **zero-shot unilateral localization** of the strictly unseen `left_knee_joint` failure within `~300 ms` (`est_hL = 0.41` vs intact `est_hR = 0.84`) at **`1.155 ms`** (`P95 = 1.259 ms`) on RTX 5090.
- **Honest Negative Result (Hard Geodesic Clamping):** Hard-clamping steering authority (`β → 0.50`) in `AdaManifold U_8` **underperforms unconstrained `U_8 + DR` on acute slip, knee fault, and mid-episode shock (`-66` to `-112` IQM)**. When a disturbance hits, `BFM-Zero`'s frozen 80 ms proprioceptive actor recovers better when the high-level 8D skill-manifold policy keeps full steering authority rather than being bottlenecked by a scalar clamp.
- **Transparent Edge Cases:** Under `0.02` encoder noise, `E_φ` shows a mild `est_hMin = 0.76` false dip, and leg dragging during pure knee faults produces `est_mu = 0.61` friction cross-talk. On pure `unseen_left_knee_25` alone, slow conservative `Dir A Full-256D` (`14.9°` gait) still maintains higher survival (`85.8%`, `+742.7`) than agile `40°` `U_8 + DR` (`31.7%`, `+538.4`).

---

## Interactive Real-Time 3D Arena & Reproducibility

### 1. Environment Setup
Requires Python 3.12+, [`uv`](https://github.com/astral-sh/uv), and an NVIDIA GPU (tested on RTX 5090 32 GB Blackwell `sm_120`).

```bash
git clone https://github.com/jakobschw17/cortex-z.git
cd cortex-z
uv sync
```

Download the official frozen **`LeCAR-Lab/BFM-Zero`** checkpoint & Unitree G1 inference meshes into `models/bfm_zero/` and `external/bfm_zero_ref/`:
```bash
# 1. Pretrained BFM-Zero checkpoint (Hugging Face)
uv run hf download LeCAR-Lab/BFM-Zero --local-dir models/bfm_zero

# 2. BFM-Zero Unitree G1 inference code & official STL meshes
git clone -b minimal_inference --single-branch https://github.com/LeCAR-Lab/BFM-Zero.git external/bfm_zero_ref
```

### 2. Verify Unit Tests (Geometry, Full-Sensor Noise, Onboard Buckling Power)
```bash
uv run python tests/test_geometry_and_env.py
```

### 3. Play the Interactive Real-Time 3D Arena!
Click anywhere in the 3D MuJoCo viewer or press keys to spawn dynamic waypoints, fire cannonballs, trigger unseen knee faults, drop floor friction to ice, and live-swap between `dirB_u8_dr_only` (#1 overall), `dirB_u8_adamanifold`, `cortex_z_u8`, `joint_residual_rl`, and `bfm_zero_blind`:

```bash
uv run python -m src.play_arena --controller dirB_u8_dr_only
```

### 4. Reproduce All Audited Experiments From Scratch
```bash
# Exp 1: Intrinsic Skill Geometry (13,127 embeddings) & Dormant World-Model Forensics (~3 min)
uv run python -m src.exp1_dormant_forensics

# Direction A: Full 14-Method x 5-Seed Causal Proof Suite (~80 min on RTX 5090)
uv run python -m src.exp_dirA_gpu_suite --mode full

# Direction B: Full 7-Method x 5-Seed GPU DR & Onboard Adaptation Suite (~66 min on RTX 5090)
uv run python -m src.exp_dirB_adamanifold --mode full

# Regenerate all 5-seed figures & media without retraining
uv run python -m src.exp_dirB_adamanifold --mode full --refresh-figures-only
uv run python scripts/generate_github_media.py
```

---

## Repository Layout

```text
cortex-z/
├── media/                          # Architecture diagram & animated Official CPU-STL demo GIFs
├── figures/                        # Audited publication-grade multi-seed figures (Exp 1, Dir A, Dir B)
├── results/                        # Full raw multi-seed JSON outputs (IQMs, CIs, Wilcoxon stats, traces)
│   ├── exp1_forensics.json
│   ├── exp_dirA_full5seed.json
│   └── exp_dirB_full5seed.json
├── src/
│   ├── bfm_wrapper.py              # GPU BFM-Zero wrapper, exact S^255 Riemannian exp/log/SLERP ops
│   ├── g1_arena_env.py             # Strict Official CPU STL Unitree G1 arena + full-sensor IRL noise
│   ├── g1_gpu_arena.py             # Single-CUDA-Graph GPU MJWarp DR engine (475k physics steps/sec)
│   ├── cortex_z_rl.py              # Orthonormal skill-subspace bases (U_K, P_K, R_K) & Tangent PPO
│   ├── exp1_dormant_forensics.py   # Exp 1 intrinsic PR=25.0 geometry & 7-class linear probes
│   ├── exp_dirA_gpu_suite.py       # Direction A 14-method x 5-seed causal benchmark
│   ├── exp_dirB_adamanifold.py     # Direction B GPU DR, decoupled 2-branch E_phi, buckling power
│   ├── play_arena.py               # Interactive real-time 3D Unitree G1 arena
│   ├── rliable_stats.py            # Stratified bootstrap IQM CIs, P(improvement), Wilcoxon tests
│   └── video_utils.py              # Offscreen MuJoCo HUD renderer & filmstrip composer
├── scripts/
│   └── generate_github_media.py    # Reproducible script for banner + synchronized telemetry GIFs
└── tests/
    └── test_geometry_and_env.py    # Unit tests for S^255 geometry, full-sensor noise, and E_phi
```

---

## Acknowledgments & Citation

Built on top of the frozen Unitree G1 29-DoF Behavioral Foundation Model [**BFM-Zero** (LeCAR-Lab, ICLR 2026)](https://huggingface.co/LeCAR-Lab/BFM-Zero) and [**MuJoCo Warp**](https://github.com/google-deepmind/mujoco_warp).

```bibtex
@misc{schwarzmaier2026cortexz,
  author       = {Schwarzmaier, Jakob},
  title        = {Cortex-Z: Riemannian Skill-Manifold Steering and Onboard Proprioceptive Adaptation for Humanoid Behavioral Foundation Models},
  year         = {2026},
  howpublished = {\url{https://github.com/jakobschw17/cortex-z}},
  note         = {Autonomous agent-driven research, independently audited across 13,680+ Official CPU-STL MuJoCo evaluation episodes}
}
```
