<div align="center">

# CORTEX-Z

### Low-Dimensional Skill-Manifold Steering & Proprioceptive Adaptation for Frozen Humanoid Behavioral Foundation Models

[![Unitree G1 29-DoF](https://img.shields.io/badge/Humanoid-Unitree%20G1%2029--DoF-0ea5e9?style=for-the-badge)](https://huggingface.co/LeCAR-Lab/BFM-Zero)
[![Simulation](https://img.shields.io/badge/Simulation-MuJoCo%20%2B%20MJWarp-8b5cf6?style=for-the-badge)]()
[![Inference](https://img.shields.io/badge/RTX%205090%20Loop-1.16%20ms%20(B%3D1)-10b981?style=for-the-badge)]()
[![Workflow](https://img.shields.io/badge/Workflow-Agent--Driven%20Research-f59e0b?style=for-the-badge)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-64748b?style=for-the-badge)](LICENSE)

<br/>

<img src="media/cortex_z_architecture.png" alt="Cortex-Z Architecture Overview" width="100%"/>

</div>

---

**Cortex-Z** investigates low-dimensional latent steering of a frozen 29-DoF humanoid Behavioral Foundation Model ([`LeCAR-Lab/BFM-Zero`](https://huggingface.co/LeCAR-Lab/BFM-Zero), ICLR 2026) in MuJoCo simulation. Rather than adding 29-DoF joint-space residuals or optimizing over the full 256-dimensional skill hypersphere $S^{255}$, we constrain high-level PPO policies to tangent subspaces aligned with the foundation model's own skill library via spherical exponential maps and SLERP smoothing.

> [!NOTE]
> **Agent-Driven Research Workflow:** This repository was developed through an AI-assisted research workflow in which autonomous coding/research agents formulated hypotheses, implemented the GPU MJWarp simulation and training pipelines, ran multi-seed ablations, and ran automated code and methodology checks via a secondary reviewer agent. Automated agent checks catch implementation bugs and shortcut exploits, but are **not** equivalent to independent human peer review. All results reported below are in MuJoCo simulation only; see [Limitations & Scope](#limitations--scope).

---

## Visual Rollouts (Official CPU-STL MuJoCo)

All rollouts below are executed on the full-fidelity CPU STL-mesh Unitree G1 MuJoCo simulator (distinct from the primitive-collider GPU MJWarp model used during training).

### 1. Matched-Dimension Subspace Ablation (`R_8` vs `U_8`)
*Same effective tangent dimensionality (`7D`), same PPO hyperparameters, same frozen `BFM-Zero` weights — comparing an isotropic Haar-random subspace (`R_8`) against a skill-aligned subspace (`U_8`).*

<div align="center">
  <img src="media/demo_rand8_vs_u8.gif" alt="Haar-Random Subspace R_8 vs Skill-Aligned Subspace U_8" width="94%"/>
  <br/>
  <sub><b>Left:</b> Haar-Random <code>R_8</code> (5-seed IQM: +801.6 ± 90.3) &nbsp;|&nbsp; <b>Right:</b> Skill-Aligned <code>U_8</code> (5-seed IQM: <b>+1126.3 ± 41.9</b>).</sub>
</div>

<br/>

### 2. Latent Tangent Steering vs 29-DoF Joint-Space Residual RL
*Adding 29-DoF joint-space residuals directly to `BFM-Zero` induces falls (64.2% nominal survival) and knee self-collisions (77 `left_knee ↔ right_knee` collisions observed in `dirB_joint_res_dr_hist` seed 202 even after DR). Restricting control to the latent skill subspace yields 100% nominal/IRL/payload survival with 0 knee self-collisions across all 20 Direction B latent checkpoints.*

<div align="center">
  <img src="media/demo_jointres_vs_u8.gif" alt="29D Joint-Residual RL vs Cortex-Z U_8" width="94%"/>
  <br/>
  <sub><b>Left:</b> 29D Joint-Residual RL (+687.6 ± 207.2, 64.2% surv) &nbsp;|&nbsp; <b>Right:</b> Skill-Aligned <code>U_8</code> (<b>+1126.3 ± 41.9</b>, 100.0% surv).</sub>
</div>

<br/>

### 3. Dynamics Randomization Under Mid-Episode Unseen Faults (`t = 3.0 s`)
*At `t = 3.0 s`, floor friction drops to `μ = 0.30` and `left_knee_joint` (excluded from all training fault sampling: `0/512` GPU worlds) drops to 25% torque. Pairing `U_8` with GPU dynamics randomization (`U_8 + DR`, our strongest overall controller) raises 5-seed post-shock survival from `6.7%` to `38.3%` and mean 5-OOD survival from `26.7%` to `52.8%`.*

<div align="center">
  <img src="media/demo_mid_shock_dirA_vs_u8dr.gif" alt="Unadapted U_8 vs U_8 + DR on sudden t=3s unseen knee and slip shock" width="94%"/>
  <br/>
  <sub><b>Left:</b> Unadapted Dir A <code>U_8</code> (6.7% 5-seed shock surv) &nbsp;|&nbsp; <b>Right:</b> Dir B <code>U_8 + DR</code> (<b>38.3%</b> 5-seed shock surv, All-7 IQM <b>+733.4 ± 41.2</b>).</sub>
</div>

<br/>

### 4. Proprioceptive Dynamics Estimator (`E_φ`) Telemetry (`1.16 ms`, `B = 1`)
*Synchronized CPU-STL rollout and live output of the decoupled 2-branch dilated 1D-CNN `E_φ`, which takes only 0.50 s of onboard proprioception (no `privileged_state`) and uses joint-permutation-invariant buckling power $P_{\text{buckle}} = \max(-\tau_{\text{norm}} \cdot \dot{q}, 0)$ to detect floor slip and unilateral unseen leg degradation. Note: as documented below, feeding `E_φ` into a hard scalar geodesic clamp `β_t` underperforms unconstrained `U_8 + DR` on acute shocks.*

<div align="center">
  <img src="media/demo_live_onboard_telemetry.gif" alt="Synchronized 3D G1 MuJoCo rollout and live proprioceptive E_phi telemetry" width="96%"/>
  <br/>
  <sub><b>Left:</b> CPU-STL MuJoCo rollout (<code>AdaManifold U_8</code>, surviving seed=103) &nbsp;|&nbsp; <b>Right:</b> Live proprioceptive <code>E_φ</code> estimates and geodesic gate <code>β_t</code>.</sub>
</div>

---

## Empirical Findings

### Experiment 1 — Skill Library Dimensionality & Dormant-Feature Probes
- **Intrinsic dimensionality (`results/exp1_forensics.json`):** Across all **13,127** Unitree G1 embeddings stored in `BFM-Zero`'s `S^{255}` library ($\|z\|_2 = \sqrt{256} = 16$), the participation ratio is **`PR = 25.0 / 256`** (`9.8%` of ambient dimension; `67` PCs explain 90% variance, `101` PCs explain 95%). Across the 41 locomotion/crouch subset embeddings, `PR = 15.5 / 256`.
- **Negative diagnostic on frozen FB features:** In 7-class linear fault classification probes, raw proprioceptive inputs (`88.4%` for 64D state, `92.0%` for 928D `F`-input) outperform frozen `BFM-Zero` internal representations (`F`: `84.8%`, `B`: `81.3%`, Bellman surprise `δ_FB`: `80.4%`). This motivated building a dedicated proprioceptive temporal estimator (`E_φ`) in Direction B rather than using dormant `δ_FB`.

<div align="center">
  <img src="figures/fig2_skill_geometry_and_steering.png" alt="BFM-Zero Skill Geometry on S^255" width="96%"/>
</div>

---

### Direction A — Controlled Subspace Ablation (14 Methods × 5 Seeds = 65 GPU Runs)
We trained 65 PPO policies (`298M` control steps / `1.19B` physics steps in GPU MJWarp) and evaluated `7,800+` episodes in Official CPU-STL MuJoCo, comparing semantic bases (`U_K`), SVD bases (`P_K`), Haar-random orthogonal bases (`R_K`), unconstrained `Full-256D`, and 29-DoF `Joint-Residual RL`.

**Precise mathematical notes on basis construction (`src/exp_dirA_gpu_suite.py`):**
- **Effective tangent dimension (`K − 1`):** Column 0 of `U_K`, `P_K`, and `R_K` in Direction A/B is the walking anchor `u_walk`, which `tangent_exp_map` (`src/bfm_wrapper.py`) subsequently removes via tangent projection. Consequently, the effective tangent space dimension is **`K − 1`** (`7D` for `K = 8`, `15D` for `K = 16`, etc.), matched identically across `U_K`, `P_K`, and `R_K`.
- **SVD basis source (`P_K`):** For `K ∈ {8, 16, 32}`, `build_pca_skill_basis_k` computes the SVD over the **63 official BFM-Zero reward and goal embeddings** (zero manual key selection; tracking sequences are only appended when `K > 63`).
- **Observation scope:** Policies receive 64D proprioception + 29D last action + 14D **simulator-derived exteroception** (`src/g1_arena_env.py`, relative target and cannonball state).

| Method | Eff. Dim | Basis Source | Nominal 5-Seed IQM (`Mean ± Std`) | Pooled IQM `[95% CI]` | Nom Surv | IRL 5-Seed IQM (`Mean ± Std`) | IRL Surv |
|---|---:|---|---:|---:|---:|---:|---:|
| **`cortex_z_u8`** | **7D** | Semantic skills (`U_8`) | **`+1126.3 ± 41.9`** | `+1131.2` `[+1079, +1178]` | **100.0%** | **`+937.8 ± 87.2`** | **100.0%** |
| **`cortex_z_pca8`** | **7D** | 63-skill SVD (`P_8`) | **`+1055.4 ± 55.1`** | `+1069.3` `[+997, +1117]` | **100.0%** | `+866.3 ± 63.9` | **100.0%** |
| `cortex_z_u16` | 15D | Semantic skills (`U_16`) | `+1060.3 ± 54.2` | `+1055.6` `[+1005, +1107]` | 100.0% | `+855.2 ± 137.7` | 100.0% |
| `cortex_z_pca16` | 15D | 63-skill SVD (`P_16`) | `+1049.2 ± 54.1` | `+1045.8` `[+998, +1105]` | 100.0% | `+843.7 ± 82.7` | 99.2% |
| `cortex_z_u32` | 31D | Semantic skills (`U_32`) | `+987.0 ± 68.0` | `+988.3` `[+925, +1054]` | 100.0% | `+753.3 ± 94.5` | 100.0% |
| `cortex_z_rand32` | 31D | Haar-random (`R_32`) | `+807.5 ± 84.7` | `+816.8` `[+735, +876]` | 100.0% | `+701.9 ± 100.4` | 100.0% |
| `cortex_z_rand8` | 7D | Haar-random (`R_8`) | `+801.6 ± 90.3` | `+788.7` `[+709, +882]` | 100.0% | `+674.9 ± 99.6` | 100.0% |
| `cortex_z_full256` | 255D | Unconstrained $S^{255}$ | `+738.1 ± 73.7` | `+741.7` `[+682, +800]` | 100.0% | `+735.0 ± 47.6` | 100.0% |
| `joint_residual_rl` | 29D | Direct joint residuals | `+687.6 ± 207.2` | `+701.2` `[+497, +842]` | 64.2% | `+517.5 ± 307.7` | 47.5% |
| `bfm_zero_blind` | 0D | Static `z_walk` | `-544.2` | `-544.2` `[-630, -433]` | 100.0% | `-582.1` | 100.0% |

*Table reports both the mean ± sample std of per-seed IQMs across the `N = 5` independently trained seeds and the pooled stratified-bootstrap 95% CI (`24` episodes/seed).*

**Summary of Direction A findings:**
1. Skill-aligned low-dimensional steering (`U_8`: `+1126.3 ± 41.9`) substantially outperforms matched-dimension Haar-random subspaces (`R_8`: `+801.6 ± 90.3`), unconstrained `Full-256D` (`+738.1 ± 73.7`), and 29D `Joint-Residual RL` (`+687.6 ± 207.2`, `64.2%` survival), indicating that subspace alignment—not dimensionality reduction alone—drives the gain.
2. Selecting the subspace automatically via SVD of the 63-skill library (`P_8`: `+1055.4 ± 55.1`) recovers most of the semantic-basis gain without manual skill curation.
3. Unadapted agile policies (`U_8`) degrade sharply under unmodeled physical faults (e.g., `6.7%` survival on sudden mid-episode knee + slip shock), exposing an agility-versus-robustness tradeoff.

<div align="center">
  <img src="figures/fig_dirA_full5seed_causal.png" alt="Direction A 14-Method Subspace Ablation" width="98%"/>
</div>

---

### Direction B — GPU Dynamics Randomization & Proprioceptive Adaptation (7 Methods × 5 Seeds = 5,880 CPU-STL Episodes)

We extended the single-CUDA-Graph MJWarp simulator (`475k` physics steps/sec) with per-world friction (`μ ∈ [0.18, 1.20]`), payload mass/inertia (`0–12 kg`), action/perception lag, full-sensor noise, and mid-episode faults, while strictly excluding **`left_knee_joint` (`idx 3`)** from training faults (`0/512` worlds).

| Method | Nom IQM | IRL IQM | +10kg IQM (Surv) | Slip `μ=0.20` IQM (Surv) | Unseen L-Knee IQM (Surv) | Unseen Compnd IQM (Surv) | `t=3s` Shock IQM (Surv) | Mean 5-OOD Surv | 5-Seed 5-OOD IQM (`Mean ± Std`) | **5-Seed All-7 IQM (`Mean ± Std`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dirB_u8_dr_only` (`U_8 + DR`)** | `+1002.6` | `+837.9` | `+915.6` (`100%`) | **`+708.2`** (`76.7%`) | `+538.4` (`31.7%`) | **`+399.2`** (`17.5%`) | **`+691.3`** (`38.3%`) | `52.8%` | **`+658.7 ± 53.1`** | **`+733.4 ± 41.2`** |
| `dirB_u8_adamanifold` (`E_φ + β`) | **`+1069.1`** | **`+878.8`** | **`+919.8`** (`100%`) | `+634.1` (`71.7%`) | `+472.7` (`26.7%`) | `+352.0` (`21.7%`) | `+579.1` (`24.2%`) | `48.8%` | `+606.6 ± 65.9` | `+712.1 ± 64.2` |
| `dirA_u8_unadapted` (Dir A anchor) | `+1104.7` | `+898.4` | `+831.3` (`74.2%`) | `+507.5` (`37.5%`) | `+444.7` (`12.5%`) | `+270.1` (`2.5%`) | `+591.7` (`6.7%`) | `26.7%` | `+533.5 ± 44.6` | `+666.4 ± 23.5` |
| `dirB_pca16_adamanifold` (SVD `P_16`) | `+1006.2` | `+743.6` | `+882.2` (`100%`) | `+590.9` (`73.3%`) | `+381.6` (`12.5%`) | `+367.7` (`25.0%`) | `+541.8` (`19.2%`) | `46.0%` | `+560.3 ± 27.3` | `+649.8 ± 23.6` |
| `dirA_full256_unadapted` (Dir A) | `+762.3` | `+683.5` | `+745.5` (`100%`) | `+454.9` (`57.5%`) | **`+742.7` (`85.8%`)** | `+322.1` (`20.0%`) | `+406.2` (`10.0%`) | `54.7%` | `+526.1 ± 44.3` | `+582.0 ± 26.0` |
| `dirB_joint_res_dr_hist` (29D DR) | `+807.2` | `+681.4` | `+725.8` (`97.5%`) | `+391.4` (`61.7%`) | `+268.2` (`29.2%`) | `+365.0` (`51.7%`) | `+392.5` (`30.0%`) | `54.0%` | `+429.3 ± 27.5` | `+520.1 ± 28.7` |
| `dirB_rand8_dr_hist` (`R_8` DR) | `+678.8` | `+556.5` | `+638.9` (`100%`) | `+311.1` (`94.2%`) | `+143.1` (`30.8%`) | `+219.2` (`77.5%`) | `+344.0` (`52.5%`) | `71.0%`\* | `+337.6 ± 57.5` | `+415.5 ± 47.6` |

*\*`dirB_rand8_dr_hist` maintains high survival primarily by moving very little, resulting in the lowest return on every condition (`+337.6 ± 57.5` 5-OOD IQM).*

<div align="center">
  <img src="figures/fig_dirB_full5seed_pareto_matrix.png" alt="Direction B Agility vs OOD Survival and 7-Condition Matrix" width="98%"/>
  <br/><br/>
  <img src="figures/fig_dirB_full5seed_online_shock_trace.png" alt="5-Seed Proprioceptive Inference and Post-Shock Survival" width="98%"/>
  <br/><br/>
  <img src="figures/fig_dirB_full5seed_shock_filmstrip.png" alt="U_8 + DR Surviving Rollout Filmstrip" width="98%"/>
</div>

#### Negative Results & Failure Modes (Direction B)
- **Simpler `U_8 + DR` outperforms `AdaManifold` overall:** Hard-clamping geodesic steering amplitude (`β → 0.50`) in `AdaManifold U_8` reduces performance relative to unconstrained `U_8 + DR` on acute slip (`-74.1`), unseen knee (`-65.7`), and sudden shock (`-112.2`). Preserving full 7D tangent authority during DR training outperforms scalar trust-region clamping.
- **Estimator calibration cross-talk:** Under `0.02` encoder noise, `E_φ` exhibits a false-dip (`est_hMin = 0.76`) on nominal friction, and leg dragging during pure knee faults induces `est_mu = 0.61` friction cross-talk.
- **Unseen knee survival:** On `unseen_left_knee_25` alone, conservative `Dir A Full-256D` (`14.9°` gait) still achieves higher survival (`85.8%`, `+742.7`) than agile `U_8 + DR` (`31.7%`, `+538.4`).

---

## Limitations & Scope

1. **Simulation-only evaluation:** All training (GPU MJWarp) and testing (CPU-STL MuJoCo) occur in simulation. No physical Unitree G1 sim-to-real transfer has been performed.
2. **Single foundation model & morphology:** Results are established only on `LeCAR-Lab/BFM-Zero` for the Unitree G1 29-DoF robot. Generalization to other BFMs or robot morphologies remains untested.
3. **Simulated exteroception in Direction A/B:** While `E_φ` uses only proprioception, the Direction A/B steering policy consumes simulator-derived target and projectile kinematics (`extero`). *(Note: active follow-up work in `src/g1_wipeout_env.py` removes obstacle/projectile state coordinates in favor of simulated 32-ray Dual-Ring LiDAR depth scans.)*
4. **Statistical scope:** Five independently trained seeds (`42, 100, 202, 303, 404`) quantify cross-seed variance; per-seed episode tests (`24` episodes/seed) measure evaluation stability within a seed rather than training-level significance.
5. **Methodological novelty:** Spherical exponential maps, QR orthonormalization, and SVD are standard mathematical tools; the contribution here is empirical—evaluating their role when steering a frozen humanoid BFM under controlled ablations and dynamics randomization.

---

## Quickstart, Pretrained Checkpoints & Reproducibility

### 1. Environment & Base `BFM-Zero` Assets
Requires Python 3.12+, [`uv`](https://github.com/astral-sh/uv), and an NVIDIA GPU (tested on RTX 5090 32 GB).

```bash
git clone https://github.com/jakobschw17/cortex-z.git
cd cortex-z
uv sync

# Download frozen BFM-Zero checkpoint (Hugging Face) and inference meshes
uv run hf download LeCAR-Lab/BFM-Zero --local-dir models/bfm_zero
git clone -b minimal_inference --single-branch https://github.com/LeCAR-Lab/BFM-Zero.git external/bfm_zero_ref
```

### 2. Download Pretrained Flagship Checkpoints (`v0.1.0` Release — ~8 MB)
Skip GPU training and immediately run the interactive 3D viewer or evaluation scripts using our published `seed=42` checkpoints:

```bash
gh release download v0.1.0 -R jakobschw17/cortex-z -p "cortex-z-checkpoints-v0.1.0.tar.gz"
tar -xzf cortex-z-checkpoints-v0.1.0.tar.gz
```

### 3. Run Unit Tests & Interactive 3D Viewer
```bash
# Verify hypersphere geometry, full-sensor noise, and estimator invariants
uv run python tests/test_geometry_and_env.py

# Launch real-time 50 Hz 3D MuJoCo viewer (defaults to best overall dirB_u8_dr_only)
uv run python -m src.play_arena --method dirB_u8_dr_only --auto-balls
```

### 4. Reproduce All Experiments From Scratch
```bash
# Exp 1: Intrinsic dimensionality (13,127 embeddings) & 7-class linear probes (~3 min)
uv run python -m src.exp1_dormant_forensics

# Direction A: 14-method x 5-seed subspace ablation (~80 min on RTX 5090)
uv run python -m src.exp_dirA_gpu_suite --mode full

# Direction B: 7-method x 5-seed GPU DR & proprioceptive adaptation (~66 min on RTX 5090)
uv run python -m src.exp_dirB_adamanifold --mode full

# Refresh 5-seed shock traces, figures, and media from saved checkpoints (no retraining)
uv run python -m src.exp_dirB_adamanifold --mode full --refresh-figures-only
uv run python scripts/generate_github_media.py
```

---

## Acknowledgments & Citation

Built on the frozen Unitree G1 29-DoF Behavioral Foundation Model [**BFM-Zero** (LeCAR-Lab, ICLR 2026)](https://huggingface.co/LeCAR-Lab/BFM-Zero) and [**MuJoCo Warp**](https://github.com/google-deepmind/mujoco_warp).

```bibtex
@misc{schwarzmaier2026cortexz,
  author       = {Schwarzmaier, Jakob},
  title        = {Cortex-Z: Low-Dimensional Skill-Manifold Steering and Proprioceptive Adaptation for Frozen Humanoid Behavioral Foundation Models},
  year         = {2026},
  howpublished = {\url{https://github.com/jakobschw17/cortex-z}}
}
```
