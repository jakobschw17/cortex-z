<div align="center">

# CORTEX-Z

### Low-Dimensional Skill-Manifold Steering & Proprioceptive Adaptation for Frozen Humanoid Behavioral Foundation Models

[![Unitree G1 29-DoF](https://img.shields.io/badge/Humanoid-Unitree%20G1%2029--DoF-0ea5e9?style=for-the-badge)](https://huggingface.co/LeCAR-Lab/BFM-Zero)
[![Simulation](https://img.shields.io/badge/Simulation-MuJoCo%20%2B%20MJWarp-8b5cf6?style=for-the-badge)]()
[![Inference](https://img.shields.io/badge/RTX%205090%20Loop-0.77--1.16%20ms%20(B%3D1)-10b981?style=for-the-badge)]()
[![Workflow](https://img.shields.io/badge/Workflow-Agent--Driven%20Research-f59e0b?style=for-the-badge)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-64748b?style=for-the-badge)](LICENSE)

<br/>

<img src="media/cortex_z_architecture.png" alt="Cortex-Z Architecture Overview" width="100%"/>

</div>

---

**Cortex-Z** investigates low-dimensional latent steering of a frozen 29-DoF humanoid Behavioral Foundation Model ([`LeCAR-Lab/BFM-Zero`](https://huggingface.co/LeCAR-Lab/BFM-Zero), ICLR 2026) across two MuJoCo task suites (`647M` GPU MJWarp control steps / `2.59B` physics steps; `18,480+` Official CPU-STL MuJoCo evaluation episodes). Rather than adding 29-DoF joint-space residuals or optimizing over the full 256-dimensional skill hypersphere $S^{255}$, we constrain high-level PPO policies to tangent subspaces aligned with the foundation model's own skill library via spherical exponential maps and SLERP smoothing.

> [!NOTE]
> **Agent-Driven Research Workflow:** This repository was developed through an AI-assisted research workflow in which autonomous coding/research agents formulated hypotheses, implemented the GPU MJWarp simulation and training pipelines, ran multi-seed ablations, and ran automated code and methodology checks via a secondary reviewer agent. Automated agent checks catch implementation bugs and shortcut exploits, but are **not** equivalent to independent human peer review. All results reported below are in MuJoCo simulation only; see [Limitations & Scope](#limitations--scope).

---

## Visual Rollouts (Official CPU-STL MuJoCo)

All rollouts below are executed on the full-fidelity CPU STL-mesh Unitree G1 MuJoCo simulator (distinct from the primitive-collider GPU MJWarp model used during training).

### Task 2 — Whole-Body Wipeout (32-Ray Dual-Ring LiDAR, Zero Obstacle Coordinates)

#### 1. Matched-Dimension 16D Subspace Ablation on Full Wipeout Course (`R_16` vs `SVD P_16 + DR`)
*Pure onboard 32-ray Dual-Ring LiDAR (two stacked depth rings at `z = 0.62 m` and `z = 1.13 m`) + 6D goal compass/IMU — zero obstacle, beam, or cannonball coordinates. Exact rank-16 orthonormal tangent steering (`B_16 ⊥ z_walk`) comparing Haar-random `R_16` against zero-hand-selection 63-skill SVD `P_16 + DR` (`0.77 ms` B=1 closed-loop inference).*

<div align="center">
  <img src="media/demo_wipeout_rand16_vs_hero.gif" alt="Haar-Random R_16 vs SVD P_16 + DR on Whole-Body Wipeout" width="94%"/>
  <br/>
  <sub><b>Left:</b> Haar-Random <code>R_16</code> (Full Course IQM: +347.5, 0.44 tgt/ep) &nbsp;|&nbsp; <b>Right:</b> 63-Skill SVD <code>P_16 + DR</code> (Full Course IQM: <b>+603.2</b>, 1.11 tgt/ep; clean <code>P_16</code>: <b>+739.8</b>, 1.38 tgt/ep).</sub>
</div>

<br/>

#### 2. Autonomous Flat-Face-Down Floor Recovery & Immediate Beam Ducking (`Static BFM-Zero` vs `SVD P_16 + DR`)
*With fall termination disabled, the humanoid is dropped flat face-down (`z = 0.20 m`) at `t = 0`. Static `BFM-Zero` remains stuck on hands and knees (`0%` face-down recovery across 30 episodes), whereas `SVD P_16 + DR` achieves `100.0%` (`120/120`) recovery across all 4 orientations (Face-Down, Back-Down, Left-Side, Right-Side) and immediately ducks under low overhead beams.*

<div align="center">
  <img src="media/demo_wipeout_getup.gif" alt="Static BFM-Zero vs SVD P_16 + DR flat face-down floor recovery" width="94%"/>
  <br/>
  <sub><b>Left:</b> Static <code>BFM-Zero</code> (0% face-down recovery, 4-Pose IQM -495.0) &nbsp;|&nbsp; <b>Right:</b> <code>SVD P_16 + DR</code> (<b>100.0%</b> 4-pose recovery, 4-Pose IQM <b>+756.5</b>).</sub>
</div>

<br/>

#### 3. Fair 29-DoF Joint-Space Residual RL vs 16D Skill-Manifold Steering (`JointRes` vs `SVD P_16 + DR`)
*Even with step-0-stable zero-initialized residuals (`scale = 0.35`, `init_log_std = -1.50`) and fair dimension-normalized entropy, 29D joint-space residual RL accumulates `2,525` knee-knee self-collisions across the 5 benchmarks (`381` on Limbo Gauntlet alone) and `0%` face-down recovery, while `SVD P_16 + DR` records `0` knee self-collisions on Limbo Gauntlet.*

<div align="center">
  <img src="media/demo_wipeout_jointres_vs_hero.gif" alt="Fair 29D Joint-Residual RL vs SVD P_16 + DR on Wipeout" width="94%"/>
  <br/>
  <sub><b>Left:</b> Fair 29D Joint-Residual RL (Full IQM: -238.2, 2,525 total knee self-collisions) &nbsp;|&nbsp; <b>Right:</b> <code>SVD P_16 + DR</code> (Full IQM: <b>+603.2</b>, 0 Limbo knee self-collisions).</sub>
</div>

<br/>

### Task 1 — Arena Gauntlet & Proprioceptive Adaptation

#### 4. Matched-Dimension Subspace Ablation (`R_8` vs `U_8`) & Joint-Residual Comparison
*Same effective tangent dimensionality (`7D`), same PPO hyperparameters, same frozen `BFM-Zero` weights — comparing isotropic Haar-random `R_8` and 29D `Joint-Residual RL` against skill-aligned `U_8`.*

<div align="center">
  <img src="media/demo_rand8_vs_u8.gif" alt="Haar-Random Subspace R_8 vs Skill-Aligned Subspace U_8" width="94%"/>
  <br/>
  <sub><b>Left:</b> Haar-Random <code>R_8</code> (5-seed IQM: +801.6 ± 90.3) &nbsp;|&nbsp; <b>Right:</b> Skill-Aligned <code>U_8</code> (5-seed IQM: <b>+1126.3 ± 41.9</b>).</sub>
</div>

<br/>

<div align="center">
  <img src="media/demo_jointres_vs_u8.gif" alt="29D Joint-Residual RL vs Cortex-Z U_8" width="94%"/>
  <br/>
  <sub><b>Left:</b> 29D Joint-Residual RL (+687.6 ± 207.2, 64.2% surv) &nbsp;|&nbsp; <b>Right:</b> Skill-Aligned <code>U_8</code> (<b>+1126.3 ± 41.9</b>, 100.0% surv).</sub>
</div>

<br/>

#### 5. Dynamics Randomization & Proprioceptive Estimator (`E_φ`) Under Mid-Episode Unseen Faults (`t = 3.0 s`)
*At `t = 3.0 s`, floor friction drops to `μ = 0.30` and `left_knee_joint` (excluded from all training fault sampling: `0/512` GPU worlds) drops to 25% torque. Pairing `U_8` with GPU DR (`U_8 + DR`) raises 5-seed post-shock survival from `6.7%` to `38.3%`. Bottom: synchronized live output of the proprioception-only dilated 1D-CNN `E_φ` (`1.16 ms` loop); note that hard scalar `β_t` clamping underperforms unconstrained `U_8 + DR`.*

<div align="center">
  <img src="media/demo_mid_shock_dirA_vs_u8dr.gif" alt="Unadapted U_8 vs U_8 + DR on sudden t=3s unseen knee and slip shock" width="94%"/>
  <br/>
  <sub><b>Left:</b> Unadapted Dir A <code>U_8</code> (6.7% 5-seed shock surv) &nbsp;|&nbsp; <b>Right:</b> Dir B <code>U_8 + DR</code> (<b>38.3%</b> 5-seed shock surv, All-7 IQM <b>+733.4 ± 41.2</b>).</sub>
</div>

<br/>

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

### Task 1A (Direction A) — Controlled Subspace Ablation (14 Methods × 5 Seeds = 65 GPU Runs)
We trained 65 PPO policies (`298M` control steps / `1.19B` physics steps in GPU MJWarp) and evaluated `7,800+` episodes in Official CPU-STL MuJoCo, comparing semantic bases (`U_K`), SVD bases (`P_K`), Haar-random orthogonal bases (`R_K`), unconstrained `Full-256D`, and 29-DoF `Joint-Residual RL`.

**Precise mathematical notes on Task 1 basis construction (`src/exp_dirA_gpu_suite.py`):**
- **Effective tangent dimension (`K − 1`):** Column 0 of `U_K`, `P_K`, and `R_K` in Task 1 (Dir A/B) is the walking anchor `u_walk`, which `tangent_exp_map` (`src/bfm_wrapper.py`) subsequently removes via tangent projection. Consequently, the effective tangent dimension in Task 1 is **`K − 1`** (`7D` for `K = 8`, `15D` for `K = 16`, etc.), matched identically across `U_K`, `P_K`, and `R_K`.
- **SVD basis source (`P_K`):** For `K ∈ {8, 16, 32}`, `build_pca_skill_basis_k` computes the SVD over the **63 official BFM-Zero reward and goal embeddings** (zero manual key selection; tracking sequences are only appended when `K > 63`).
- **Observation scope (Task 1):** Policies receive 64D proprioception + 29D last action + 14D **simulator-derived exteroception** (`src/g1_arena_env.py`, relative target and cannonball state). Task 2 below removes all obstacle and projectile coordinates in favor of simulated 32-ray Dual-Ring LiDAR.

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

<div align="center">
  <img src="figures/fig_dirA_full5seed_causal.png" alt="Direction A 14-Method Subspace Ablation" width="98%"/>
</div>

---

### Task 1B (Direction B) — GPU Dynamics Randomization & Proprioceptive Adaptation (7 Methods × 5 Seeds = 5,880 CPU-STL Episodes)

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

#### Negative Results & Failure Modes (Task 1B)
- **Simpler `U_8 + DR` outperforms `AdaManifold` overall:** Hard-clamping geodesic steering amplitude (`β → 0.50`) in `AdaManifold U_8` reduces performance relative to unconstrained `U_8 + DR` on acute slip (`-74.1`), unseen knee (`-65.7`), and sudden shock (`-112.2`). Preserving full 7D tangent authority during DR training outperforms scalar trust-region clamping.
- **Estimator calibration cross-talk:** Under `0.02` encoder noise, `E_φ` exhibits a false-dip (`est_hMin = 0.76`) on nominal friction, and leg dragging during pure knee faults induces `est_mu = 0.61` friction cross-talk.
- **Unseen knee survival:** On `unseen_left_knee_25` alone, conservative `Dir A Full-256D` (`14.9°` gait) achieves higher survival (`85.8%`, `+742.7`) than agile `U_8 + DR` (`31.7%`, `+538.4`).

---

### Task 2 — Whole-Body Wipeout: LiDAR-Driven Multi-Regime Benchmark (8 Methods × 5 Seeds = 4,800 CPU-STL Episodes)

To test whether low-dimensional skill-manifold steering generalizes beyond open-floor target chasing and privileged obstacle kinematics, we built **Whole-Body Wipeout** (`src/g1_wipeout_env.py`, `src/g1_wipeout_gpu.py`, `src/exp_wipeout_v2.py`): a rigid-contact 3D obstacle and recovery benchmark combining **3 solid vertical pillars**, a **static low overhead limbo beam (`z_bottom = 1.065 m`)**, an **actively sweeping overhead limbo bar**, **2.8 kg cannonballs**, and **no fall termination** (requiring autonomous floor recovery from all 4 fallen orientations).

**Design & Fairness Protocols (`results/exp_wipeout_full5seed.json`, `35` GPU runs = `218M` control steps / `872M` physics steps):**
- **32-Ray Dual-Ring Onboard LiDAR (`0.001 cm` CPU↔GPU parity vs `mujoco.mj_ray`):** Policies receive 64D proprioception + 29D last action + 6D goal compass/IMU + **2 frames of 32-ray Dual-Ring LiDAR (`16` lower rays @ `z = 0.62 m` + `16` upper rays @ `z = 1.13 m`, processed by a Circular 1D-CNN)** — **zero obstacle, beam, or projectile coordinates**.
- **Exact Rank-16 Orthonormal Tangent Bases (`B_16 ⊥ z_walk`):** Unlike Task 1's `K − 1` construction, Task 2 explicitly projects out `z_walk` *before* QR/SVD so all 16D manifolds (`P_16` from 63-skill SVD, `U_16` semantic multi-regime, `R_16` Haar-random) span an **exact 16D tangent space**.
- **Fair Baselines & Real Physics Verification:** `wipeout_joint_res` uses zero-initialized residuals (`scale = 0.35`, `init_log_std = -1.50`, verified to walk 150/150 steps at step 0), all trainable policies use dimension-normalized `.mean(dim=-1)` PPO entropy (`ent_coef = 0.01`, `0.0%` action-std dimensions saturated), `floor` has `geom_priority = 1` so `ood_ice_and_unseen_knee` enforces real `μ = 0.28` foot-floor friction, and knockdown recovery requires `≥ 0.20 s` (`10` steps) genuinely fallen before any recovery event can register.

| Method | Eff. Dim | Full Wipeout IQM `[95% CI]` (`5-sd Mean±Std`) | Limbo Gauntlet IQM (`ducks / hits / dip`) | 4-Pose Get-Up IQM (`F / B / L / R %`) | IRL LiDAR Noise IQM | Ice `μ=0.28` + Unseen L-Knee IQM (`tgt / rec`) | **All-5 Stratified IQM** (`5-sd Mean±Std`) | Knee Self-Col (`Total / Limbo`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`wipeout_pca16`** (63-Skill SVD) | **16D** | **`+739.8`** `[+672, +791]` (`+731.4 ± 47.8`) | **`+1183.7`** (`4.79` / `0.44` / `+3.8cm`) | **`+807.4`** (`90/97/100/100`) | **`+577.1`** | `+91.6` (`0.53` / `29.1%`) | **`+679.9`** (`+669.6 ± 63.8`) | `162` / **`0`** |
| **`wipeout_pca16_dr`** (SVD + DR) | **16D** | `+603.2` `[+553, +645]` (`+600.3 ± 16.2`) | `+933.7` (`4.19` / `2.80` / `+7.9cm`) | `+756.5` (**`100/100/100/100`**) | `+515.1` | **`+261.8`** (**`0.67`** / **`46.0%`**) | **`+614.1`** (`+613.9 ± 46.4`) | `128` / **`0`** |
| `wipeout_u16` (Semantic) | 16D | `+653.6` `[+597, +717]` (`+665.1 ± 56.9`) | `+1077.6` (`4.68` / `0.51` / `+9.1cm`) | `+770.9` (`100/100/100/100`) | `+535.6` | `-212.2` (`0.15` / `19.2%`) | `+565.1` (`+566.9 ± 72.9`) | `263` / **`0`** |
| `wipeout_u16_dr` (Semantic + DR) | 16D | `+609.6` `[+537, +673]` (`+608.3 ± 68.7`) | `+928.0` (`4.12` / `1.53` / **`+10.9cm`**) | `+675.3` (`100/100/100/100`) | `+503.7` | `+1.2` (`0.28` / `27.5%`) | `+543.6` (`+548.6 ± 84.7`) | `146` / **`0`** |
| `wipeout_rand16` (Haar-Random) | 16D | `+347.5` `[+288, +472]` (`+378.9 ± 140.4`) | `+498.6` (`4.09` / `3.65` / `+4.2cm`) | `+341.5` (`100/100/100/93`) | `+289.8` | **`+317.4`**\* (`0.26` / `33.8%`) | `+359.0` (`+409.9 ± 184.9`) | `126` / `0` |
| `wipeout_full256` (Unconstrained) | 255D | `-13.1` `[-336, +245]` (`-39.4 ± 367.3`) | `+315.6` (`2.03` / `31.65` / `+3.0cm`) | `+33.9` (`100/100/100/100`) | `+1.1` | `-38.2` (`0.09` / `32.2%`) | `+59.9` (`+25.5 ± 376.8`) | `142` / `12` |
| `wipeout_joint_res` (Fair 29D) | 29D | `-238.2` `[-346, -139]` (`-234.7 ± 119.7`) | `-43.8` (`1.73` / `21.57` / `+5.8cm`) | `-433.2` (`0/27/27/100`) | `-314.7` | `-406.8` (`0.00` / `12.7%`) | `-287.3` (`-277.1 ± 82.1`) | **`2,525`** / **`381`** |
| `bfm_zero_blind` (Static `z_walk`) | 0D | `-608.7` `[-726, -527]` (`-616.1 ± 91.2`) | `-751.4` (`0.24` / `44.24` / `+1.5cm`) | `-495.0` (`0/93/0/100`) | `-554.5` | `-500.5` (`0.00` / `21.3%`) | `-582.0` (`-586.4 ± 24.3`) | `162` / `6` |

*All per-condition columns report stratified IQM (`iqm_return`, matching Figure 1 and `results/exp_wipeout_full5seed.json`) alongside 5-seed `Mean ± Std` on Full Wipeout and All-5 (`24` episodes/seed × `5` seeds = `120` episodes per method per condition).*

<div align="center">
  <img src="figures/fig_wipeout_full5seed_benchmark.png" alt="Task 2 Whole-Body Wipeout 8-Method 5-Seed Benchmark" width="98%"/>
  <br/><br/>
  <img src="figures/fig_wipeout_full5seed_recovery_curves.png" alt="Unconfounded 4-Pose Floor Recovery Curves" width="98%"/>
  <br/><br/>
  <img src="figures/fig_wipeout_full5seed_full_filmstrip.png" alt="SVD P_16 + DR Full Wipeout Course Rollout Filmstrip" width="98%"/>
  <br/><br/>
  <img src="figures/fig_wipeout_full5seed_getup_filmstrip.png" alt="SVD P_16 + DR Flat Face-Down Recovery Filmstrip" width="98%"/>
</div>

#### Summary of Task 2 Findings & Transparent Nuances
1. **Zero-manual 63-skill SVD (`wipeout_pca16`) ranks #1 overall (`+679.9` All-5 IQM; `5-seed +669.6 ± 63.8`)**, outperforming hand-curated semantic `U_16` (`+565.1`), matched-dimension Haar-random `R_16` (`+359.0`), unconstrained `Full-256D` (`+59.9`), and fair 29D `Joint-Residual RL` (`-287.3`). On all four non-ice benchmarks, both `P_16` and `U_16` beat fair `JointRes` and `Full-256D` on **`5/5` seeds (`p < 0.05`)** (`P(imp) = 92.6%–99.6%`).
2. **Matched-dimension `vs R_16` per-seed nuance:** All four skill-manifold methods (`P_16`, `U_16`, `P_16+DR`, `U_16+DR`) beat `R_16` on **`5/5` seeds (`p < 0.05`)** on `limbo_beam_gauntlet` (`+429` to `+685` IQM). On `wipeout_full_course`, `forced_4pose_knockdown`, and `irl_lidar_noise_lag`, `P_16` and `U_16` outperform `R_16` with large margins (`+246` to `+466` IQM, non-overlapping 95% CIs, `3.1–3.4×` more waypoints) on **`4/5` seeds (`p < 0.05`)**, because one random Haar basis seed happened to align better with locomotion/crouch directions.
3. **Real ice (`μ = 0.28`) + unseen left-knee nuance:** Slow, timid `R_16` attains the highest raw return IQM (`+317.4`) on `ood_ice_and_unseen_knee` because minimal forward velocity (`0.26` targets/ep) avoids slipping. By contrast, `SVD P_16 + DR` achieves **2.6× higher waypoint throughput (`0.67` targets/ep, #1)** and **highest recovery (`46.0%`, #1)**, while GPU DR lifts ice+knee IQM by **`+170.3`** (`P_16 + DR` vs `P_16`) and **`+213.4`** (`U_16 + DR` vs `U_16`, `5/5` seeds `p < 0.05`) — at the trade-off of `-51` to `-250` IQM on clean courses at an equal 380-update training budget.
4. **4-pose floor recovery nuance:** Even `R_16` (`97.6%`) and `Full-256D` (`96.3%`) eventually recover thanks to `BFM-Zero`'s smooth latent manifold; the skill-manifold advantage is **faster stand-up (`~1.3–1.8 s` vs `2.0–3.0 s`) plus immediate post-recovery obstacle mastery (`1.48–1.62` targets & `3.5–3.7` clean beam ducks vs `0.13–0.33` targets)**.
5. **Hardware safety margin:** Across `480` Limbo Gauntlet episodes, all four 16D skill-manifold controllers trigger **`0` knee-knee self-collisions** (`P95 torque = 0.95×–1.03×`, `0.1–0.2%` torque saturation), compared to **`381` knee self-collisions** (`2,525` total across all 5 benchmarks, `P95 torque = 3.32×`) for fair 29D `Joint-Residual RL`.

---

## Limitations & Scope

1. **Simulation-only evaluation:** All training (GPU MJWarp) and testing (CPU-STL MuJoCo) occur in simulation. No physical Unitree G1 sim-to-real transfer has been performed.
2. **Single foundation model & morphology:** Results are established only on `LeCAR-Lab/BFM-Zero` for the Unitree G1 29-DoF robot. Generalization to other BFMs or robot morphologies remains untested.
3. **Perception scope:** Task 1 (Dir A/B) steering policies consume simulator-derived target/projectile kinematics (`extero`), while `E_φ` uses only proprioception. Task 2 (Whole-Body Wipeout) eliminates obstacle, beam, and projectile coordinates using simulated 32-ray Dual-Ring LiDAR depth scans plus a 6D goal compass/IMU, though simulated LiDAR rays omit real-world sensor multipath and motion-blur artifacts.
4. **Statistical scope:** Five independently trained seeds (`42, 100, 202, 303, 404`) quantify cross-seed variance; per-seed episode tests (`24` episodes/seed) measure evaluation stability within a seed rather than training-level significance.
5. **Methodological novelty:** Spherical exponential maps, QR orthonormalization, and SVD are standard mathematical tools; the contribution here is empirical—evaluating their role when steering a frozen humanoid BFM across two multi-regime task suites under controlled ablations and dynamics randomization.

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

### 2. Download Pretrained Flagship Checkpoints (`v0.1.0` & `v0.2.0` Releases)
Skip GPU training and immediately launch either interactive 3D viewer or evaluation scripts using published `seed=42` checkpoints:

```bash
# Task 2 — Whole-Body Wipeout checkpoints (~10 MB, all 7 trainable controllers)
gh release download v0.2.0 -R jakobschw17/cortex-z -p "cortex-z-wipeout-v0.2.0.tar.gz"
tar -xzf cortex-z-wipeout-v0.2.0.tar.gz

# Task 1 — Direction A & B checkpoints (~8 MB)
gh release download v0.1.0 -R jakobschw17/cortex-z -p "cortex-z-checkpoints-v0.1.0.tar.gz"
tar -xzf cortex-z-checkpoints-v0.1.0.tar.gz
```

### 3. Run Unit Tests & Interactive 3D Viewers
```bash
# Verify hypersphere geometry, LiDAR parity, real ice contacts, zero-phantom recovery, and sensor noise
uv run python tests/test_geometry_and_env.py

# Task 2: Real-time 50 Hz 3D "Game Master" Wipeout Sandbox (defaults to SVD P_16 + DR)
# Hotkeys: SPACE=cannonball | K=knockdown shove | F=flat face-down drop | M=hot-swap controller | I=ice floor | L=unseen left-knee fault | P=turbo beam | N=new course
uv run python -m src.play_wipeout --controller wipeout_pca16_dr --auto-balls

# Task 1: Real-time 50 Hz 3D Arena Gauntlet viewer (defaults to U_8 + DR)
uv run python -m src.play_arena --method dirB_u8_dr_only --auto-balls
```

### 4. Reproduce All Experiments From Scratch
```bash
# Exp 1: Intrinsic dimensionality (13,127 embeddings) & 7-class linear probes (~3 min)
uv run python -m src.exp1_dormant_forensics

# Task 1A (Direction A): 14-method x 5-seed subspace ablation (~80 min on RTX 5090)
uv run python -m src.exp_dirA_gpu_suite --mode full

# Task 1B (Direction B): 7-method x 5-seed GPU DR & proprioceptive adaptation (~66 min on RTX 5090)
uv run python -m src.exp_dirB_adamanifold --mode full

# Task 2 (Whole-Body Wipeout): 8-method x 5-seed LiDAR obstacle & 4-pose recovery benchmark (~97 min on RTX 5090)
uv run python -m src.exp_wipeout_v2 --mode full

# Regenerate figures and compact GitHub media from saved results/videos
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
