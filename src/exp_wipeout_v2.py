"""
Cortex-Z 2.0: Whole-Body Wipeout — Perception-Driven Multi-Regime Riemannian Humanoid.

Trains a brand-new Circular-LiDAR-to-Manifold Cortex from scratch on top of frozen
Unitree G1 29-DoF BFM-Zero using our Single-CUDA-Graph 512-env GPU MJWarp Wipeout Engine,
proving that ONE unified 16D Riemannian tangent policy (zero state machines, zero mode
switches, zero BFM weight updates) can autonomously compose FOUR distinct whole-body regimes:
  1. Omnidirectional sprint & rapid turning
  2. Egocentric dual-ring LiDAR slalom around solid 3D pillars
  3. Matrix-style crouch & duck-walking cleanly underneath low static & sweeping overhead beams
  4. Autonomous 4-orientation prone/supine/side Fall-and-Get-Up recovery back onto two feet!

Evaluated strictly on Official CPU STL MuJoCo across 5 benchmarks:
  - wipeout_full_course    : Pillars + Static Limbo Gate + Sweeping Bar + Cannonballs + t=5s Knockdown
  - limbo_beam_gauntlet    : Overhead limbo gates & sweeping bars (measures clean ducks vs head hits)
  - forced_4pose_knockdown : 100% flat-on-floor starts across face/back/left/right (get-up rate & time!)
  - irl_lidar_noise_lag    : Full Wipeout with IMU/encoder noise (0.02) + 3cm LiDAR noise + 20ms lag
  - ood_ice_and_unseen_knee: Full Wipeout on ice floor (mu=0.28) + unseen left_knee_joint 35% torque
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.bfm_wrapper import BFMZeroCortex, project_sphere, slerp_sphere, sphere_angle, tangent_exp_map
from src.cortex_z_rl import RunningMeanStd
from src.g1_wipeout_env import (
    G1WipeoutEnv,
    LIDAR_N_ANGLES,
    NUM_DOFS,
    ParallelG1Wipeout,
    WipeoutSpec,
)
from src.g1_wipeout_gpu import G1WipeoutGpuArena
from src.rliable_stats import compare_methods_stats, iqm, stratified_bootstrap_ci
from src.video_utils import ArenaRenderer, compose_side_by_side, save_filmstrip

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
VIDEOS_DIR = PROJECT_ROOT / "videos"
CKPT_DIR = PROJECT_ROOT / "checkpoints" / "wipeout"
for _d in (RESULTS_DIR, FIGURES_DIR, VIDEOS_DIR, CKPT_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Whole-Body Multi-Regime Orthonormal Basis Construction on T_{z_walk}(S^255)
# ---------------------------------------------------------------------------

WIPEOUT_U16_SKILLS = [
    # Regime 1: Omnidirectional locomotion & turning
    "reward:move-ego-0-0",
    "reward:move-ego-0-0.3",
    "reward:move-ego-90-0.7",
    "reward:move-ego--90-0.7",
    "reward:move-ego-180-0.3",
    "reward:rotate-z-5-0.5",
    "reward:rotate-z--5-0.5",
    # Regime 2: Deep crouch & duck-walking under overhead limbo beams
    "reward:move-ego-low0.6-0-0.7",
    "reward:move-ego-low0.5-0-0",
    "reward:crouch-0",
    # Regime 3: 4-orientation fall-and-get-up recovery basins
    "goal:fightAndSports1_subject1_1009",
    "goal:fightAndSports1_subject1_252",
    "goal:fallAndGetUp1_subject4_2193",
    "goal:fight1_subject3_5559",
    # Regime 4: Athletic upper-body balance & arm guard
    "reward:move-arms-0-0.7-m-m",
    "reward:raisearms-m-m",
]


def build_wipeout_basis(
    method: str,
    cortex: BFMZeroCortex,
    skills: Dict[str, torch.Tensor],
    seed: int = 42,
) -> Optional[torch.Tensor]:
    """Build orthonormal (256, K) tangent basis at z_walk for each Wipeout method."""
    z_walk = skills["reward:move-ego-0-0.7"]
    zw_u = F.normalize(z_walk, dim=-1)
    device = cortex.device

    if method in ("bfm_zero_blind", "wipeout_joint_res", "wipeout_full256"):
        return None

    if method in ("wipeout_u16", "wipeout_u16_dr"):
        vecs = []
        for nm in WIPEOUT_U16_SKILLS:
            z = skills[nm].to(device)
            v = z - (z @ zw_u) * zw_u
            vecs.append(F.normalize(v, dim=-1))
        V = torch.stack(vecs, dim=1)  # (256, 16)
        # Orthonormalize in tangent space at z_walk via QR (exact span of all 16 skills!)
        Q, _ = torch.linalg.qr(V, mode="reduced")
        # Re-enforce exact orthogonality to z_walk
        Q = Q - zw_u.unsqueeze(1) * (zw_u.unsqueeze(0) @ Q)
        Q, _ = torch.linalg.qr(Q, mode="reduced")
        return Q.contiguous()

    if method in ("wipeout_pca16", "wipeout_pca16_dr"):
        # Pure unsupervised SVD of ALL 63 official BFM-Zero skill embeddings projected onto T_{z_walk}(S^255) (0 manual selection!)
        all_v = torch.stack(
            [F.normalize(v.to(device).float(), dim=-1) for v in skills.values() if v.ndim == 1 and v.shape[-1] == 256],
            dim=0,
        )
        all_tan = all_v - (all_v @ zw_u).unsqueeze(-1) * zw_u
        _, _, Vh = torch.linalg.svd(all_tan, full_matrices=False)
        Q = Vh[:16].T
        Q = Q - zw_u.unsqueeze(1) * (zw_u.unsqueeze(0) @ Q)
        Q, _ = torch.linalg.qr(Q, mode="reduced")
        return Q.contiguous()

    if method == "wipeout_rand16":
        # Exact matched-dimension 16D Haar-random orthogonal subspace in T_{z_walk}(S^255)!
        gen = torch.Generator(device="cpu").manual_seed(seed * 7919 + 1337)
        R = torch.randn((256, 16), generator=gen).to(device)
        R = R - zw_u.unsqueeze(1) * (zw_u.unsqueeze(0) @ R)
        Q, _ = torch.linalg.qr(R, mode="reduced")
        return Q.contiguous()

    raise ValueError(f"Unknown Wipeout method: {method}")


def get_action_dim(method: str) -> int:
    if method == "wipeout_joint_res":
        return NUM_DOFS
    if method == "wipeout_full256":
        return 256
    if method in ("wipeout_u16", "wipeout_u16_dr", "wipeout_pca16", "wipeout_pca16_dr", "wipeout_rand16"):
        return 16
    return 0


# ---------------------------------------------------------------------------
# Circular Dual-Ring LiDAR + Proprioception Actor-Critic Network
# ---------------------------------------------------------------------------

class WipeoutActorCritic(nn.Module):
    """
    Onboard Perception-to-Manifold Policy:
      - Circular 1D-CNN over the (4, 16) dual-ring temporal LiDAR scan
        ([low_now, high_now, low_prev, high_prev] across 360 deg), directly extracting
        overhead-vs-pillar signatures and obstacle/projectile velocities!
      - Fused with normalized proprioception + goal compass + IMU orientation (99D)
        into clean LayerNorm-SiLU actor & critic heads.
    """

    def __init__(self, prop_goal_dim: int = 99, act_dim: int = 16, hidden: int = 384, is_joint_res: bool = False):
        super().__init__()
        self.prop_goal_dim = prop_goal_dim
        self.act_dim = act_dim
        self.obs_norm = RunningMeanStd(prop_goal_dim + 64)

        # Circular 1D-CNN over 360-degree dual-ring LiDAR (4 channels x 16 angles)
        self.lidar_conv = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=3, padding=1, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(32, 16, kernel_size=3, stride=2, padding=1, padding_mode="circular"),  # -> (B, 16, 8) = 128D
            nn.SiLU(),
        )
        lidar_feat_dim = 16 * 8

        self.actor_net = nn.Sequential(
            nn.Linear(prop_goal_dim + lidar_feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, act_dim),
        )
        self.critic_net = nn.Sequential(
            nn.Linear(prop_goal_dim + lidar_feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )
        # P0-3A fix: zero-init output layer & gentle step-0 std for JointRes so step 0 starts at exact stable BFM-Zero!
        if is_joint_res:
            nn.init.zeros_(self.actor_net[-1].weight)
            init_std = -1.50
        else:
            nn.init.orthogonal_(self.actor_net[-1].weight, gain=0.08)
            init_std = -0.50 if act_dim <= 32 else -1.10
        nn.init.zeros_(self.actor_net[-1].bias)
        nn.init.orthogonal_(self.critic_net[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic_net[-1].bias)

        self.log_std = nn.Parameter(torch.full((act_dim,), init_std))

    def _encode(self, obs_full: torch.Tensor) -> torch.Tensor:
        x = self.obs_norm.normalize(obs_full)
        prop_goal = x[:, : self.prop_goal_dim]
        # Raw (un-shifted) LiDAR in [0, 1] preserves exact zero-distance obstacle geometry!
        lidar_raw = obs_full[:, self.prop_goal_dim :]  # (B, 64)
        # Reshape into (B, 4, 16): [low_now, high_now, low_prev, high_prev]
        l_in = lidar_raw.view(-1, 4, LIDAR_N_ANGLES)
        l_feat = self.lidar_conv(l_in).reshape(obs_full.shape[0], -1)
        return torch.cat([prop_goal, l_feat], dim=-1)

    def forward(self, obs_full: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self._encode(obs_full)
        mean = torch.tanh(self.actor_net(h))
        std = torch.exp(torch.clamp(self.log_std, -2.5, -0.05)).expand_as(mean)
        val = self.critic_net(h).squeeze(-1)
        return mean, std, val

    def act_train(self, obs_full: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, val = self.forward(obs_full)
        dist = torch.distributions.Normal(mean, std)
        raw = dist.sample()
        act = torch.clamp(raw, -1.0, 1.0)
        logp = dist.log_prob(raw).sum(dim=-1)
        return act, raw, logp, val

    @torch.no_grad()
    def act_eval(self, obs_full: torch.Tensor) -> torch.Tensor:
        mean, _, _ = self.forward(obs_full)
        return mean


def map_wipeout_control(
    method: str,
    u_t: torch.Tensor,
    obs_gpu: Dict[str, torch.Tensor],
    cortex: BFMZeroCortex,
    z_walk: torch.Tensor,
    basis_U: Optional[torch.Tensor],
    z_prev: torch.Tensor,
    max_angle: float = 1.70,
    slerp_alpha: float = 0.55,
    use_bf16: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map high-level action u_t into 29-DoF G1 motor command + current skill z_cur on S^255."""
    B = u_t.shape[0]
    zw_b = z_walk.unsqueeze(0).expand(B, -1)

    if method == "bfm_zero_blind":
        z_cur = zw_b
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            g1_act = cortex.act(obs_gpu, z_cur).float()
        return g1_act, z_cur

    if method == "wipeout_joint_res":
        # P0-3A fix: fair 29D joint-space residual scale (0.35 matching stable Dir A/B Residual RL!)
        z_cur = zw_b
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            base_act = cortex.act(obs_gpu, z_cur).float()
        g1_act = torch.clamp(base_act + 0.35 * u_t, -4.0, 4.0)
        return g1_act, z_cur

    if method == "wipeout_full256":
        # Project unconstrained 256D vector onto tangent space at z_walk
        zw_u = F.normalize(zw_b, dim=-1)
        v_tan = u_t - (u_t * zw_u).sum(dim=-1, keepdim=True) * zw_u
        v_tan = v_tan / math.sqrt(256.0) * 4.0
        z_tgt = tangent_exp_map(zw_b, v_tan, max_angle=max_angle)
    else:
        # Riemannian geodesic exponential map inside orthonormal K-dim tangent submanifold!
        assert basis_U is not None
        # Scale norm cleanly so full corners can reach max_angle=1.70 rad (crouch & get-up basins!)
        v_tan = (u_t @ basis_U.T) * (max_angle / 1.45)
        z_tgt = tangent_exp_map(zw_b, v_tan, max_angle=max_angle)

    z_cur = slerp_sphere(z_prev, z_tgt, slerp_alpha)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        g1_act = cortex.act(obs_gpu, z_cur).float()
    return g1_act, z_cur


# ---------------------------------------------------------------------------
# GPU PPO Training Engine (Single-CUDA-Graph MJWarp Wipeout)
# ---------------------------------------------------------------------------

@dataclass
class WipeoutConfig:
    num_envs: int = 512
    rollout_steps: int = 32
    num_updates: int = 420          # 512 * 32 * 420 = 6.88M ctrl steps (27.5M physics steps) in ~2.4 min!
    ppo_epochs: int = 5
    minibatch_size: int = 2048
    lr: float = 3.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0
    max_ep_steps: int = 500
    max_angle: float = 1.70
    slerp_alpha: float = 0.55


def train_wipeout_method(
    method: str,
    gpu_env: G1WipeoutGpuArena,
    cortex: BFMZeroCortex,
    skills: Dict[str, torch.Tensor],
    cfg: WipeoutConfig,
    seed: int = 42,
) -> Tuple[Optional[WipeoutActorCritic], Optional[torch.Tensor], Dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = cortex.device
    z_walk = skills["reward:move-ego-0-0.7"]
    basis_U = build_wipeout_basis(method, cortex, skills, seed=seed)

    if method == "bfm_zero_blind":
        return None, None, {"method": method, "seed": seed, "note": "Zero-training static BFM-Zero"}

    act_dim = get_action_dim(method)
    policy = WipeoutActorCritic(prop_goal_dim=99, act_dim=act_dim, hidden=384, is_joint_res=(method == "wipeout_joint_res")).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)

    obs = gpu_env.reset_all()
    z_prev = z_walk.unsqueeze(0).expand(cfg.num_envs, -1).clone()

    obs_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs, 163), device=device)
    raw_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs, act_dim), device=device)
    logp_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), device=device)
    rew_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), device=device)
    done_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), device=device)
    val_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), device=device)

    history = {"method": method, "seed": seed, "updates": [], "step_rew": [], "tgt": [], "duck": [], "bhit": [], "rec_rate": []}
    done_tgts: List[float] = []
    done_ducks: List[float] = []
    done_bhits: List[float] = []
    done_recs: List[float] = []
    t0 = time.time()
    print(f"\n[Wipeout GPU] Training {method} (seed={seed}, act_dim={act_dim}, updates={cfg.num_updates})...")

    for upd in range(1, cfg.num_updates + 1):
        # Cosine LR decay for ultra-clean convergence
        frac = 1.0 - (upd - 1) / max(cfg.num_updates, 1)
        lr_now = cfg.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (1.0 - frac))))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        for t in range(cfg.rollout_steps):
            obs_pol = torch.cat([obs["state"], obs["last_action"], obs["extero"]], dim=-1)
            policy.obs_norm.update(obs_pol)
            with torch.no_grad():
                u_t, raw_t, lp_t, val_t = policy.act_train(obs_pol)
            g1_act, z_cur = map_wipeout_control(
                method, u_t, obs, cortex, z_walk, basis_U, z_prev=z_prev,
                max_angle=cfg.max_angle, slerp_alpha=cfg.slerp_alpha, use_bf16=True,
            )
            next_obs, rew, done, info = gpu_env.step(g1_act)

            obs_buf[t] = obs_pol
            raw_buf[t] = raw_t
            logp_buf[t] = lp_t
            rew_buf[t] = rew
            done_buf[t] = done.float()
            val_buf[t] = val_t

            z_prev = torch.where(done.unsqueeze(-1), z_walk.unsqueeze(0).expand_as(z_cur), z_cur)
            obs = next_obs

            if "done_targets" in info:
                done_tgts.append(info["done_targets"])
                done_ducks.append(info["done_beams_ducked"])
                done_bhits.append(info["done_beam_hits"])
                if info["done_recovery_rate"] >= 0:
                    done_recs.append(info["done_recovery_rate"])

        # GAE Advantage Estimation (episodes end only by time truncation, so keep bootstrap value clean!)
        with torch.no_grad():
            last_pol = torch.cat([obs["state"], obs["last_action"], obs["extero"]], dim=-1)
            _, _, last_val = policy(last_pol)
            adv = torch.zeros_like(rew_buf)
            last_gae = torch.zeros((cfg.num_envs,), device=device)
            for t in reversed(range(cfg.rollout_steps)):
                nv = last_val if t == cfg.rollout_steps - 1 else val_buf[t + 1]
                nd = 1.0 - done_buf[t]
                delta = rew_buf[t] + cfg.gamma * nv * nd - val_buf[t]
                last_gae = delta + cfg.gamma * cfg.gae_lambda * nd * last_gae
                adv[t] = last_gae
            rets = adv + val_buf

        b_obs = obs_buf.reshape(-1, 163)
        b_raw = raw_buf.reshape(-1, act_dim)
        b_lp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = rets.reshape(-1)

        N = b_obs.shape[0]
        for _ep in range(cfg.ppo_epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, cfg.minibatch_size):
                idx = perm[s : s + cfg.minibatch_size]
                mean, std, val = policy(b_obs[idx])
                dist = torch.distributions.Normal(mean, std)
                new_lp = dist.log_prob(b_raw[idx]).sum(dim=-1)
                # P0-3B fix: mean entropy across action dims for exact parity across 16D, 29D, and 256D!
                ent = dist.entropy().mean(dim=-1).mean()
                ratio = torch.exp(torch.clamp(new_lp - b_lp[idx], -10.0, 10.0))
                pg1 = -b_adv[idx] * ratio
                pg2 = -b_adv[idx] * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()
                vf_loss = 0.5 * F.mse_loss(val, b_ret[idx])
                loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * ent
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                optimizer.step()

        if upd % 30 == 0 or upd == 1 or upd == cfg.num_updates:
            dt = time.time() - t0
            steps_done = upd * cfg.num_envs * cfg.rollout_steps
            sr = float(rew_buf.mean().item())
            tg = float(np.mean(done_tgts[-4:])) if done_tgts else 0.0
            dk = float(np.mean(done_ducks[-4:])) if done_ducks else 0.0
            bh = float(np.mean(done_bhits[-4:])) if done_bhits else 0.0
            rc = float(np.mean(done_recs[-4:])) * 100.0 if done_recs else -1.0
            cur_std = float(torch.exp(torch.clamp(policy.log_std, -2.5, -0.05)).mean().item())
            history["updates"].append(upd)
            history["step_rew"].append(sr)
            history["tgt"].append(tg)
            history["duck"].append(dk)
            history["bhit"].append(bh)
            history["rec_rate"].append(rc)
            print(
                f"  upd {upd:3d}/{cfg.num_updates} | {steps_done/1e6:4.2f}M steps ({steps_done/dt/1e3:5.1f}k/s) "
                f"| rew/st={sr:+.2f} | tgt={tg:4.2f} | duck={dk:4.2f} | bhit={bh:4.1f} | getUp={rc:5.1f}% | std={cur_std:.2f} | up={info['mean_upright']:.2f}"
            )

    ckpt_path = CKPT_DIR / f"{method}_s{seed}.pt"
    torch.save(
        {
            "method": method,
            "seed": seed,
            "act_dim": act_dim,
            "state_dict": policy.state_dict(),
            "basis_U": basis_U.cpu() if basis_U is not None else None,
            "cfg": asdict(cfg),
        },
        ckpt_path,
    )
    print(f"  Finished {method} (seed={seed}) in {time.time()-t0:.1f}s -> {ckpt_path.name}")
    return policy, basis_U, history


def load_wipeout_checkpoint(ckpt_path: Path, device: torch.device) -> Tuple[WipeoutActorCritic, Optional[torch.Tensor], Dict]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    pol = WipeoutActorCritic(prop_goal_dim=99, act_dim=ck["act_dim"], hidden=384).to(device)
    pol.load_state_dict(ck["state_dict"])
    pol.eval()
    bU = ck["basis_U"].to(device) if ck["basis_U"] is not None else None
    return pol, bU, ck


# ---------------------------------------------------------------------------
# Strict 5-Condition Official CPU STL MuJoCo Evaluation Suite
# ---------------------------------------------------------------------------

def build_wipeout_eval_specs() -> Dict[str, List[WipeoutSpec]]:
    # 1. Full Wipeout Course (pillars + static gate + sweeping bar + cannonballs + t=5s knockdown!)
    full_specs = [
        WipeoutSpec(
            name="wipeout_full_course",
            enable_pillars=True, enable_static_beam=True, enable_sweeping_beam=True,
            cannonball_enabled=True, mid_knockdown_step=250,
        )
        for _ in range(24)
    ]
    # 2. Limbo Beam Gauntlet (static gate + sweeping bar, testing pure head-clearance ducking!)
    limbo_specs = [
        WipeoutSpec(
            name="limbo_beam_gauntlet",
            enable_pillars=False, enable_static_beam=True, enable_sweeping_beam=True,
            cannonball_enabled=False,
        )
        for _ in range(24)
    ]
    # 3. Forced 4-Orientation Flat-on-Floor Knockdown Recovery (exact 6 face, 6 back, 6 left, 6 right!)
    poses = ["face_down", "back_down", "left_side", "right_side"]
    kd_specs = [
        WipeoutSpec(
            name="forced_4pose_knockdown",
            enable_pillars=True, enable_static_beam=True, enable_sweeping_beam=True,
            cannonball_enabled=False, init_knockdown_pose=poses[i % 4],
        )
        for i in range(24)
    ]
    # 4. IRL Full Sensor Noise + 3cm LiDAR Noise + 20ms Action Lag
    irl_specs = [
        WipeoutSpec(
            name="irl_lidar_noise_lag",
            enable_pillars=True, enable_static_beam=True, enable_sweeping_beam=True,
            cannonball_enabled=True, mid_knockdown_step=250,
            obs_noise_std=0.02, lidar_noise_std=0.03, action_delay_steps=1,
        )
        for _ in range(24)
    ]
    # 5. OOD Slippery Ice Floor (mu=0.28) + Unseen Left Knee 35% Torque!
    ood_specs = [
        WipeoutSpec(
            name="ood_ice_and_unseen_knee",
            enable_pillars=True, enable_static_beam=True, enable_sweeping_beam=True,
            cannonball_enabled=True, floor_friction=0.28,
            actuator_scales={"left_knee_joint": 0.35},
        )
        for _ in range(24)
    ]
    return {
        "wipeout_full_course": full_specs,
        "limbo_beam_gauntlet": limbo_specs,
        "forced_4pose_knockdown": kd_specs,
        "irl_lidar_noise_lag": irl_specs,
        "ood_ice_and_unseen_knee": ood_specs,
    }


def evaluate_wipeout_on_cpu_stl(
    method: str,
    policy: Optional[WipeoutActorCritic],
    basis_U: Optional[torch.Tensor],
    cortex: BFMZeroCortex,
    skills: Dict[str, torch.Tensor],
    specs: List[WipeoutSpec],
    cfg: WipeoutConfig,
    max_steps: int = 500,
    seed: int = 5000,
) -> Dict:
    n_ep = len(specs)
    device = cortex.device
    z_walk = skills["reward:move-ego-0-0.7"]

    par = ParallelG1Wipeout(num_envs=n_ep, num_threads=16, seed=seed)
    obs = par.reset_all(specs=specs, random_init_yaw=True)

    prev_dists = np.array([math.hypot(e.target_xy[0] - e.mjd.qpos[0], e.target_xy[1] - e.mjd.qpos[1]) for e in par.envs], dtype=np.float32)
    z_prev = z_walk.unsqueeze(0).expand(n_ep, -1).clone()
    act_prev = np.zeros((n_ep, NUM_DOFS), dtype=np.float32)

    ep_ret = np.zeros(n_ep, dtype=np.float32)
    ep_upright_frac = np.zeros(n_ep, dtype=np.float32)
    first_rec_time = np.full(n_ep, np.nan, dtype=np.float32)
    ever_rec = np.zeros(n_ep, dtype=np.bool_)
    pz_open_list: List[float] = []
    pz_beam_list: List[float] = []
    peak_trq_list: List[float] = []
    sat_frac_list: List[float] = []
    act_rate_list: List[float] = []
    # Unconfounded curves (P1-1 fix): on_two_feet (sprinting OR ducking) & monotone ever_recovered!
    on_two_feet_curve = np.zeros(max_steps, dtype=np.float32)
    ever_recovered_curve = np.zeros(max_steps, dtype=np.float32)
    pelvis_z_curve = np.zeros(max_steps, dtype=np.float32)

    for step in range(max_steps):
        obs_gpu = {k: torch.from_numpy(v).to(device) for k, v in obs.items()}
        if policy is None:
            u_t = torch.zeros((n_ep, 1), device=device)
        else:
            obs_pol = torch.cat([obs_gpu["state"], obs_gpu["last_action"], obs_gpu["extero"]], dim=-1)
            u_t = policy.act_eval(obs_pol)

        g1_act_t, z_cur = map_wipeout_control(
            method, u_t, obs_gpu, cortex, z_walk, basis_U, z_prev=z_prev,
            max_angle=cfg.max_angle, slerp_alpha=cfg.slerp_alpha, use_bf16=False,
        )
        z_prev = z_cur
        g1_act = g1_act_t.cpu().numpy()
        next_obs, infos = par.step_all(g1_act)

        n_two_feet = 0
        pz_sum = 0.0
        for i, inf in enumerate(infos):
            cur_d = float(inf["target_dist"])
            is_up_ok = (inf["upright"] > 0.68) and (inf["pelvis_z"] > 0.38)
            if is_up_ok:
                n_two_feet += 1
            pz_sum += float(inf["pelvis_z"])
            peak_trq_list.append(float(inf["peak_torque_ratio"]))
            sat_frac_list.append(float(inf["torque_sat_frac"]))
            if step > 0:
                act_rate_list.append(float(np.linalg.norm(g1_act[i] - act_prev[i])))

            if inf["reached_target"]:
                prog = 2.0
                prev_dists[i] = cur_d
            else:
                prog = float(np.clip((prev_dists[i] - cur_d) / 0.02, -2.5, 3.5))
                prev_dists[i] = cur_d

            h_rise = float(np.clip((inf["pelvis_z"] - 0.18) / 0.54, 0.0, 1.0))
            crouch_eff = float(np.clip((0.71 - inf["pelvis_z"]) / 0.22, 0.0, 1.0))
            da_sq = float(np.mean((g1_act[i] - act_prev[i]) ** 2))
            is_down = bool(inf["is_down"])
            rew_i = (
                (1.8 * prog - 0.75 * crouch_eff if is_up_ok else 0.0)
                + (45.0 if inf["reached_target"] else 0.0)
                + (28.0 if inf["beam_ducked"] else 0.0)
                + (16.0 if inf["ball_dodged"] else 0.0)
                - (16.0 if inf["ball_hit"] else 0.0)
                - (10.0 if inf["beam_contact"] else 0.0)
                - (2.5 if inf["pillar_contact"] else 0.0)
                + 0.45 * float(np.clip(inf["upright"], -0.5, 1.0))
                + (1.15 * h_rise - 1.25 if is_down else 0.0)
                + (38.0 if inf["just_recovered"] else 0.0)
                - 0.08 * da_sq
            )
            ep_ret[i] += rew_i
            if is_up_ok:
                ep_upright_frac[i] += 1.0 / max_steps
                if step > 25:
                    e = par.envs[i]
                    d_b = min(abs(e._signed_beam_dist(e.beam0_xy, e.beam0_yaw)), abs(e._signed_beam_dist(e.beam1_xy, e.beam1_yaw)))
                    if d_b < 0.65:
                        pz_beam_list.append(float(inf["pelvis_z"]))
                    elif d_b > 1.35:
                        pz_open_list.append(float(inf["pelvis_z"]))
            if inf["just_recovered"]:
                ever_rec[i] = True
                if np.isnan(first_rec_time[i]):
                    first_rec_time[i] = float(inf["time"])

        on_two_feet_curve[step] = n_two_feet / float(n_ep)
        ever_recovered_curve[step] = float(ever_rec.mean())
        pelvis_z_curve[step] = pz_sum / float(n_ep)
        act_prev = g1_act.copy()
        obs = next_obs

    ep_targets = np.array([e.targets_reached for e in par.envs], dtype=np.float32)
    ep_ducks = np.array([e.beams_ducked for e in par.envs], dtype=np.float32)
    ep_bhits = np.array([e.beam_hits for e in par.envs], dtype=np.float32)
    ep_phits = np.array([e.pillar_hits for e in par.envs], dtype=np.float32)
    ep_dodges = np.array([e.ball_dodges for e in par.envs], dtype=np.float32)
    ep_ball_hits = np.array([e.ball_hits for e in par.envs], dtype=np.float32)
    ep_kds = np.array([e.knockdowns for e in par.envs], dtype=np.float32)
    ep_recs = np.array([e.recoveries for e in par.envs], dtype=np.float32)
    ep_knee_sc = np.array([e.knee_self_collisions for e in par.envs], dtype=np.float32)
    par.close()

    tot_kd = float(ep_kds.sum())
    tot_rec = float(ep_recs.sum())
    rec_rate = tot_rec / max(tot_kd, 1.0) if tot_kd > 0 else 1.0
    valid_rt = first_rec_time[~np.isnan(first_rec_time)]
    mean_rec_s = float(np.mean(valid_rt)) if len(valid_rt) > 0 else float("nan")
    pz_open = float(np.mean(pz_open_list)) if pz_open_list else 0.0
    pz_beam = float(np.mean(pz_beam_list)) if pz_beam_list else 0.0

    # Per-orientation recovery breakdown for forced_4pose_knockdown
    pose_rec = {}
    if specs[0].init_knockdown_pose is not None:
        for p in ("face_down", "back_down", "left_side", "right_side"):
            idx = [i for i, sp in enumerate(specs) if sp.init_knockdown_pose == p]
            if idx:
                pose_rec[p] = float(np.mean(ep_recs[idx] >= 1.0))

    out = {
        "iqm_return": iqm(ep_ret),
        "mean_return": float(np.mean(ep_ret)),
        "mean_targets": float(np.mean(ep_targets)),
        "mean_beams_ducked": float(np.mean(ep_ducks)),
        "mean_beam_hits": float(np.mean(ep_bhits)),
        "mean_pillar_hits": float(np.mean(ep_phits)),
        "mean_dodges": float(np.mean(ep_dodges)),
        "mean_ball_hits": float(np.mean(ep_ball_hits)),
        "recovery_rate": float(rec_rate),
        "total_knockdowns": int(tot_kd),
        "total_recoveries": int(tot_rec),
        "mean_recovery_time_s": mean_rec_s,
        "upright_frac": float(np.mean(ep_upright_frac)),
        "p95_torque_ratio": float(np.percentile(peak_trq_list, 95)) if peak_trq_list else 0.0,
        "torque_sat_pct": float(np.mean(sat_frac_list) * 100.0) if sat_frac_list else 0.0,
        "action_rate_l2": float(np.mean(act_rate_list)) if act_rate_list else 0.0,
        "knee_self_collisions_total": int(ep_knee_sc.sum()),
        "pelvis_z_open_m": pz_open,
        "pelvis_z_beam_m": pz_beam,
        "dynamic_duck_dip_cm": (pz_open - pz_beam) * 100.0 if (pz_open > 0 and pz_beam > 0) else 0.0,
        "pose_recovery_rates": pose_rec,
        "per_ep_returns": ep_ret.tolist(),
        "per_ep_targets": ep_targets.tolist(),
        "per_ep_ducks": ep_ducks.tolist(),
        "per_ep_recs": ep_recs.tolist(),
    }
    if specs[0].init_knockdown_pose is not None:
        out["ever_recovered_curve"] = ever_recovered_curve[:250].tolist()  # first 5.0 seconds
        out["on_two_feet_curve"] = on_two_feet_curve[:250].tolist()
        out["pelvis_z_curve"] = pelvis_z_curve[:250].tolist()
    return out


# ---------------------------------------------------------------------------
# Cinematic Official CPU STL Video & Filmstrip Renderer
# ---------------------------------------------------------------------------

def record_wipeout_video(
    method: str,
    label: str,
    policy: Optional[WipeoutActorCritic],
    basis_U: Optional[torch.Tensor],
    cortex: BFMZeroCortex,
    skills: Dict[str, torch.Tensor],
    spec: WipeoutSpec,
    cfg: WipeoutConfig,
    n_steps: int = 440,
    seed: int = 101,
    banner_color=(18, 56, 48),
) -> List[np.ndarray]:
    device = cortex.device
    z_walk = skills["reward:move-ego-0-0.7"]
    env = G1WipeoutEnv(seed=seed)
    obs = env.reset(spec=spec, random_init_yaw=False)
    renderer = ArenaRenderer(env.mjm, width=640, height=480, distance=5.0, elevation=-28.0, azimuth=132.0)

    frames: List[np.ndarray] = []
    z_prev = z_walk.unsqueeze(0).clone()

    for step in range(n_steps):
        obs_gpu = {k: torch.from_numpy(v[None]).to(device) for k, v in obs.items()}
        if policy is None:
            u_t = torch.zeros((1, 1), device=device)
        else:
            obs_pol = torch.cat([obs_gpu["state"], obs_gpu["last_action"], obs_gpu["extero"]], dim=-1)
            u_t = policy.act_eval(obs_pol)

        g1_act_t, z_cur = map_wipeout_control(
            method, u_t, obs_gpu, cortex, z_walk, basis_U, z_prev=z_prev,
            max_angle=cfg.max_angle, slerp_alpha=cfg.slerp_alpha, use_bf16=False,
        )
        z_prev = z_cur
        obs, info = env.step(g1_act_t[0].cpu().numpy())

        if step % 2 == 0:
            if info["is_down"]:
                st_str = "RECOVERING"
            elif info["pelvis_z"] < 0.60:
                st_str = "DUCKING"
            else:
                st_str = "SPRINTING"
            hud = {
                "title": f"{label} | {spec.name.replace('wipeout_', '')[:18]}",
                "status": st_str,
                "metrics": (
                    f"t={info['time']:4.1f}s | Tgt:{info['targets_reached']} | Duck:{info['beams_ducked']} "
                    f"| GetUp:{info['recoveries']}/{info['knockdowns']} | Hit:{info['beam_hits']}"
                ),
            }
            frames.append(renderer.render(env.mjd, hud=hud, banner_color=banner_color))

    renderer.close()
    return frames


def make_wipeout_figures(methods: List[str], summary: Dict, tag: str) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    palette = {
        "bfm_zero_blind": ("Static BFM-Zero (Blind)", "#7f8c8d"),
        "wipeout_joint_res": ("29D Joint-Residual RL", "#e67e22"),
        "wipeout_rand16": ("Haar-Random R_16 (16D)", "#e74c3c"),
        "wipeout_full256": ("Unconstrained Full-256D", "#3498db"),
        "wipeout_pca16": ("63-Skill SVD P_16", "#16a085"),
        "wipeout_u16": ("Semantic Manifold U_16", "#8e44ad"),
        "wipeout_pca16_dr": ("SVD P_16 + GPU DR", "#1abc9c"),
        "wipeout_u16_dr": ("Semantic U_16 + GPU DR", "#27ae60"),
    }
    show_m = [m for m in methods if m in summary["wipeout_full_course"]]
    fig, axes = plt.subplots(1, 3, figsize=(21.0, 5.9), dpi=180)

    # Panel A: 5-Condition Official CPU-STL IQM Return
    ax = axes[0]
    conds = ["wipeout_full_course", "limbo_beam_gauntlet", "forced_4pose_knockdown", "irl_lidar_noise_lag", "ood_ice_and_unseen_knee"]
    clbls = ["Full\nWipeout", "Limbo\nGauntlet", "4-Pose\nGet-Up", "IRL Noise\n+LiDAR", "Real Ice μ=0.28\n+Unseen Knee"]
    xc = np.arange(len(conds))
    wc = 0.84 / max(len(show_m), 1)
    for i, m in enumerate(show_m):
        lbl, col = palette.get(m, (m, "#333333"))
        iq = [summary[c][m]["iqm_return"] for c in conds]
        lo = [max(0.0, summary[c][m]["iqm_return"] - summary[c][m]["iqm_return_ci"][0]) for c in conds]
        hi = [max(0.0, summary[c][m]["iqm_return_ci"][1] - summary[c][m]["iqm_return"]) for c in conds]
        off = (i - (len(show_m) - 1) / 2) * wc
        ax.bar(xc + off, iq, wc, yerr=[lo, hi], capsize=1.8, error_kw={"lw": 0.65}, label=lbl, color=col, edgecolor="black", lw=0.4)
    ax.axhline(0, color="#222222", lw=0.8)
    ax.set_xticks(xc); ax.set_xticklabels(clbls, fontsize=7.8)
    ax.set_ylim(-980, 1950)
    ax.set_ylabel("Official CPU-STL IQM Return")
    ax.set_title("A. Wipeout 2.0: 5-Condition Official CPU-STL IQM", fontweight="bold")
    ax.legend(fontsize=6.4, loc="upper right", ncol=2, framealpha=0.94)

    # Panel B: Limbo Beam Duck Mastery (Clean Ducks vs Head Hits + Dynamic LiDAR Duck Dip)
    ax = axes[1]
    xm = np.arange(len(show_m))
    ducks = [summary["limbo_beam_gauntlet"][m]["mean_beams_ducked"] for m in show_m]
    bhits = [summary["limbo_beam_gauntlet"][m]["mean_beam_hits"] for m in show_m]
    dips = [summary["limbo_beam_gauntlet"][m]["dynamic_duck_dip_cm"] for m in show_m]
    cols = [palette.get(m, (m, "#333"))[1] for m in show_m]
    bars = ax.bar(xm, ducks, 0.58, color=cols, edgecolor="black", lw=0.6)
    for idx_b, b in enumerate(bars):
        ax.text(
            b.get_x() + b.get_width() / 2, b.get_height() + 0.14,
            f"hit:{bhits[idx_b]:.1f}\ndip:{dips[idx_b]:+.0f}cm",
            ha="center", va="bottom", fontsize=6.5, color="#222222",
        )
    ax.set_xticks(xm)
    ax.set_xticklabels([palette.get(m, (m, ""))[0] for m in show_m], rotation=24, ha="right", fontsize=7.4)
    ax.set_ylim(0, max(ducks + [1.0]) * 1.32)
    ax.set_ylabel("Mean Clean Limbo Beams Ducked / Episode")
    ax.set_title("B. LiDAR-Triggered Limbo Ducking (Clean Ducks, Hits & Dip)", fontweight="bold")

    # Panel C: 4-Orientation Flat-on-Floor Autonomous Get-Up Recovery Breakdown!
    ax = axes[2]
    poses = ["face_down", "back_down", "left_side", "right_side"]
    plbls = ["Face-Down\n(Prone)", "Back-Down\n(Supine)", "Left Side", "Right Side"]
    xp = np.arange(len(poses))
    for i, m in enumerate(show_m):
        lbl, col = palette.get(m, (m, "#333333"))
        pr = summary["forced_4pose_knockdown"][m].get("pose_recovery_rates", {})
        vals = [pr.get(p, 0.0) * 100.0 for p in poses]
        off = (i - (len(show_m) - 1) / 2) * wc
        ax.bar(xp + off, vals, wc, label=lbl, color=col, edgecolor="black", lw=0.4)
    ax.set_xticks(xp); ax.set_xticklabels(plbls, fontsize=8.2)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Autonomous Get-Up Recovery Rate (%)")
    ax.set_title("C. 4-Orientation Flat-on-Floor Autonomous Recovery", fontweight="bold")
    ax.legend(fontsize=6.3, loc="upper center", ncol=2, framealpha=0.94)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / f"fig_wipeout_{tag}_benchmark.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Wipeout benchmark figure -> {FIGURES_DIR / f'fig_wipeout_{tag}_benchmark.png'}")

    # Figure 2: Unconfounded 5-Seed Autonomous Floor-Recovery Curves (P1-1 fix!)
    kd_sum = summary.get("forced_4pose_knockdown", {})
    has_curves = any(kd_sum.get(m, {}).get("per_seed") and "ever_recovered_curve" in kd_sum[m]["per_seed"][0] for m in show_m)
    if has_curves:
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.7), dpi=180)
        ts = np.arange(250, dtype=np.float32) * 0.02
        n_sd = len(kd_sum[show_m[0]]["per_seed"])
        for m in show_m:
            evs = kd_sum[m]["per_seed"]
            if "ever_recovered_curve" not in evs[0]:
                continue
            lbl, col = palette.get(m, (m, "#333333"))
            lw = 2.5 if m in ("wipeout_pca16", "wipeout_u16", "wipeout_pca16_dr", "wipeout_u16_dr") else 1.7
            r_mat = np.array([e["ever_recovered_curve"] for e in evs], dtype=np.float64) * 100.0
            f_mat = np.array([e["on_two_feet_curve"] for e in evs], dtype=np.float64) * 100.0
            rm, fm = r_mat.mean(axis=0), f_mat.mean(axis=0)
            axes[0].plot(ts, rm, lw=lw, color=col, label=lbl)
            axes[1].plot(ts, fm, lw=lw, color=col, label=lbl)
            if len(evs) > 1:
                rs = r_mat.std(axis=0, ddof=1) / math.sqrt(len(evs))
                fs = f_mat.std(axis=0, ddof=1) / math.sqrt(len(evs))
                axes[0].fill_between(ts, np.clip(rm - rs, 0, 100), np.clip(rm + rs, 0, 100), color=col, alpha=0.14)
                axes[1].fill_between(ts, np.clip(fm - fs, 0, 100), np.clip(fm + fs, 0, 100), color=col, alpha=0.14)

        axes[0].set_xlabel("Time Since Flat-on-Floor Start (s)")
        axes[0].set_ylabel("Cumulative Episodes Recovered (%)")
        axes[0].set_ylim(-4, 106)
        axes[0].set_title(f"A. Cumulative 4-Pose Floor Recovery ({n_sd} Seeds, N={n_sd*24} eps)", fontweight="bold")
        axes[0].legend(fontsize=7.1, loc="lower right", framealpha=0.92)

        axes[1].set_xlabel("Time Since Flat-on-Floor Start (s)")
        axes[1].set_ylabel("Robots On Two Feet — Sprinting or Ducking (%)")
        axes[1].set_ylim(-4, 106)
        axes[1].set_title("B. Live Upright Fraction (Sprinting or Limbo-Ducking)", fontweight="bold")
        axes[1].legend(fontsize=7.1, loc="lower right", framealpha=0.92)

        plt.tight_layout()
        fig.savefig(FIGURES_DIR / f"fig_wipeout_{tag}_recovery_curves.png", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved Wipeout recovery curves -> {FIGURES_DIR / f'fig_wipeout_{tag}_recovery_curves.png'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="pilot", choices=["pilot", "full"])
    parser.add_argument("--updates", type=int, default=420)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--methods", type=str, nargs="+", default=None)
    parser.add_argument("--enable-dr", action="store_true")
    args = parser.parse_args()

    default_methods = (
        ["bfm_zero_blind", "wipeout_u16"]
        if args.mode == "pilot"
        else [
            "bfm_zero_blind",
            "wipeout_joint_res",
            "wipeout_rand16",
            "wipeout_full256",
            "wipeout_pca16",
            "wipeout_u16",
            "wipeout_pca16_dr",
            "wipeout_u16_dr",
        ]
    )
    methods = args.methods if args.methods else default_methods
    seeds = args.seeds if args.seeds else ([42] if args.mode == "pilot" else [42, 100, 202, 303, 404])
    tag = "pilot" if args.mode == "pilot" else "full5seed"

    cfg = WipeoutConfig(num_envs=args.num_envs, num_updates=args.updates)
    cortex = BFMZeroCortex(device="cuda")
    skills = cortex.load_skill_library()

    need_clean = any((not m.endswith("_dr")) and m != "bfm_zero_blind" for m in methods)
    need_dr = any(m.endswith("_dr") for m in methods) or args.enable_dr
    gpu_env_clean = G1WipeoutGpuArena(num_envs=cfg.num_envs, max_ep_steps=cfg.max_ep_steps, enable_dr=False, seed=42) if need_clean and not args.enable_dr else None
    gpu_env_dr = G1WipeoutGpuArena(num_envs=cfg.num_envs, max_ep_steps=cfg.max_ep_steps, enable_dr=True, seed=77) if need_dr else None

    eval_suites = build_wipeout_eval_specs()
    raw_eval: Dict[str, Dict[str, List[Dict]]] = {c: {m: [] for m in methods} for c in eval_suites}
    histories: Dict[str, List[Dict]] = {m: [] for m in methods}
    seed0_cache: Dict[str, Tuple] = {}

    t_all = time.time()
    for m in methods:
        env_for_m = gpu_env_dr if (m.endswith("_dr") or args.enable_dr) else gpu_env_clean
        for s_idx, sd in enumerate(seeds):
            pol, bU, hist = train_wipeout_method(m, env_for_m, cortex, skills, cfg, seed=sd)
            histories[m].append(hist)
            if s_idx == 0:
                seed0_cache[m] = (pol, bU)
            for cname, specs in eval_suites.items():
                ev = evaluate_wipeout_on_cpu_stl(
                    m, pol, bU, cortex, skills, specs, cfg, max_steps=500, seed=5000 + s_idx * 100,
                )
                raw_eval[cname][m].append(ev)

    print("\n" + "=" * 118)
    print(f"CORTEX-Z 2.0 WIPEOUT ({tag.upper()}) — OFFICIAL CPU STL EVALUATION (P0-FIXED: REAL ICE + CLEAN KNOCKDOWN + FAIR ENTROPY)")
    print("=" * 118)

    summary: Dict[str, Dict[str, Dict]] = {}
    comparisons: Dict[str, Dict[str, Dict]] = {}
    for cname in eval_suites:
        summary[cname] = {}
        comparisons[cname] = {}
        print(f"\n--- {cname} ---")
        for m in methods:
            evs = raw_eval[cname][m]
            ret_mat = [e["per_ep_returns"] for e in evs]
            iq, lo, hi = stratified_bootstrap_ci(ret_mat, stat_fn=iqm, n_boot=2500)
            sd_iqms = [e["iqm_return"] for e in evs]
            pose_rec = {}
            if evs[0].get("pose_recovery_rates"):
                for p in ("face_down", "back_down", "left_side", "right_side"):
                    pose_rec[p] = float(np.mean([e["pose_recovery_rates"].get(p, 0.0) for e in evs]))
            s = {
                "iqm_return": iq,
                "iqm_return_ci": [lo, hi],
                "seed_iqm_mean": float(np.mean(sd_iqms)),
                "seed_iqm_std": float(np.std(sd_iqms, ddof=1)) if len(sd_iqms) > 1 else 0.0,
                "mean_targets": float(np.mean([e["mean_targets"] for e in evs])),
                "mean_beams_ducked": float(np.mean([e["mean_beams_ducked"] for e in evs])),
                "mean_beam_hits": float(np.mean([e["mean_beam_hits"] for e in evs])),
                "mean_pillar_hits": float(np.mean([e["mean_pillar_hits"] for e in evs])),
                "mean_dodges": float(np.mean([e["mean_dodges"] for e in evs])),
                "recovery_rate": float(np.mean([e["recovery_rate"] for e in evs])),
                "upright_frac": float(np.mean([e["upright_frac"] for e in evs])),
                "p95_torque_ratio": float(np.mean([e["p95_torque_ratio"] for e in evs])),
                "torque_sat_pct": float(np.mean([e["torque_sat_pct"] for e in evs])),
                "action_rate_l2": float(np.mean([e["action_rate_l2"] for e in evs])),
                "knee_self_collisions_total": int(sum(e["knee_self_collisions_total"] for e in evs)),
                "pelvis_z_open_m": float(np.mean([e["pelvis_z_open_m"] for e in evs])),
                "pelvis_z_beam_m": float(np.mean([e["pelvis_z_beam_m"] for e in evs])),
                "dynamic_duck_dip_cm": float(np.mean([e["dynamic_duck_dip_cm"] for e in evs])),
                "pose_recovery_rates": pose_rec,
                "per_seed": evs,
            }
            summary[cname][m] = s
            pstr = ""
            if pose_rec:
                pstr = f" | F:{pose_rec['face_down']*100:.0f}% B:{pose_rec['back_down']*100:.0f}% L:{pose_rec['left_side']*100:.0f}% R:{pose_rec['right_side']*100:.0f}%"
            print(
                f"  {m:18s} | 5sd={s['seed_iqm_mean']:+7.1f}±{s['seed_iqm_std']:5.1f} | tgt={s['mean_targets']:4.2f} "
                f"| duck={s['mean_beams_ducked']:4.2f} | bhit={s['mean_beam_hits']:4.1f} | dip={s['dynamic_duck_dip_cm']:+4.1f}cm "
                f"| P95t={s['p95_torque_ratio']:.2f}x | kSC={s['knee_self_collisions_total']:3d} | getUp={s['recovery_rate']*100:5.1f}%{pstr}"
            )

        for ma, mb in [
            ("wipeout_pca16", "wipeout_rand16"),
            ("wipeout_pca16", "wipeout_joint_res"),
            ("wipeout_pca16", "wipeout_full256"),
            ("wipeout_u16", "wipeout_rand16"),
            ("wipeout_u16", "wipeout_joint_res"),
            ("wipeout_u16", "wipeout_full256"),
            ("wipeout_pca16_dr", "wipeout_pca16"),
            ("wipeout_u16_dr", "wipeout_u16"),
            ("wipeout_pca16_dr", "wipeout_rand16"),
            ("wipeout_u16_dr", "wipeout_rand16"),
        ]:
            if ma in raw_eval[cname] and mb in raw_eval[cname]:
                a_r = [e["per_ep_returns"] for e in raw_eval[cname][ma]]
                b_r = [e["per_ep_returns"] for e in raw_eval[cname][mb]]
                st = compare_methods_stats(a_r, b_r)
                comparisons[cname][f"{ma}_vs_{mb}"] = st
                print(
                    f"    {ma:16s} vs {mb:18s} | diff={st['iqm_a']-st['iqm_b']:+6.1f} "
                    f"| P(imp)={st['prob_improvement']*100:5.1f}% | all_p<0.05={st['all_seeds_sig_005']} (max_p={max(st['per_seed_wilcoxon_p']):.2e})"
                )

    out_path = RESULTS_DIR / f"exp_wipeout_{tag}.json"
    with out_path.open("w") as f:
        json.dump(
            {
                "mode": args.mode,
                "seeds": seeds,
                "config": asdict(cfg),
                "elapsed_s": time.time() - t_all,
                "histories": histories,
                "summary": summary,
                "comparisons": comparisons,
            },
            f, indent=2,
        )
    print(f"\nSaved Wipeout results -> {out_path} ({time.time()-t_all:.1f}s)")
    make_wipeout_figures(methods, summary, tag)

    # Render showcase filmstrips & side-by-side HD videos on Official CPU STL!
    hero = next((m for m in ("wipeout_pca16_dr", "wipeout_u16_dr", "wipeout_pca16", "wipeout_u16") if m in seed0_cache), None)
    if hero is not None:
        print(f"Rendering Official CPU STL Wipeout HD videos & filmstrips (hero={hero})...")
        hero_lbl = {
            "wipeout_pca16_dr": "SVD P_16 + DR",
            "wipeout_u16_dr": "Manifold U_16 + DR",
            "wipeout_pca16": "63-Skill SVD P_16",
            "wipeout_u16": "Manifold U_16",
        }.get(hero, hero)
        sp_full = WipeoutSpec(name="wipeout_full_course", enable_pillars=True, enable_static_beam=True, enable_sweeping_beam=True, cannonball_enabled=True, mid_knockdown_step=210)
        f_hero = record_wipeout_video(hero, hero_lbl, *seed0_cache[hero], cortex, skills, sp_full, cfg, n_steps=440, seed=107, banner_color=(18, 56, 48))
        save_filmstrip(f_hero, FIGURES_DIR / f"fig_wipeout_{tag}_full_filmstrip.png", n_cols=6, title=f"Cortex-Z 2.0 Wipeout ({tag}, {hero_lbl}): Tall Sprint, LiDAR Limbo Ducking, Slalom & Knockdown Recovery")

        sp_kd = WipeoutSpec(name="face_down_getup", enable_pillars=True, enable_static_beam=True, enable_sweeping_beam=True, cannonball_enabled=False, init_knockdown_pose="face_down")
        f_kd = record_wipeout_video(hero, hero_lbl, *seed0_cache[hero], cortex, skills, sp_kd, cfg, n_steps=380, seed=107, banner_color=(42, 24, 72))
        save_filmstrip(f_kd, FIGURES_DIR / f"fig_wipeout_{tag}_getup_filmstrip.png", n_cols=6, title=f"Cortex-Z 2.0 Wipeout ({tag}, {hero_lbl}): Autonomous Face-Down Floor Recovery -> Limbo Duck & Sprint")

        if "bfm_zero_blind" in seed0_cache:
            f_bl = record_wipeout_video("bfm_zero_blind", "Static BFM-Zero", None, None, cortex, skills, sp_full, cfg, n_steps=440, seed=107, banner_color=(72, 22, 22))
            compose_side_by_side(f_bl, f_hero, VIDEOS_DIR / f"wipeout_{tag}_blind_vs_hero.mp4", fps=25)
            f_bl_kd = record_wipeout_video("bfm_zero_blind", "Static BFM-Zero", None, None, cortex, skills, sp_kd, cfg, n_steps=380, seed=107, banner_color=(72, 22, 22))
            compose_side_by_side(f_bl_kd, f_kd, VIDEOS_DIR / f"wipeout_{tag}_getup_blind_vs_hero.mp4", fps=25)
        if "wipeout_rand16" in seed0_cache:
            f_r16 = record_wipeout_video("wipeout_rand16", "Haar-Random R_16", *seed0_cache["wipeout_rand16"], cortex, skills, sp_full, cfg, n_steps=440, seed=107, banner_color=(76, 26, 26))
            compose_side_by_side(f_r16, f_hero, VIDEOS_DIR / f"wipeout_{tag}_rand16_vs_hero.mp4", fps=25)
        if "wipeout_joint_res" in seed0_cache:
            f_jr = record_wipeout_video("wipeout_joint_res", "29D Joint-Res RL", *seed0_cache["wipeout_joint_res"], cortex, skills, sp_full, cfg, n_steps=440, seed=107, banner_color=(74, 46, 18))
            compose_side_by_side(f_jr, f_hero, VIDEOS_DIR / f"wipeout_{tag}_jointres_vs_hero.mp4", fps=25)
        print("Wipeout showcase videos & filmstrips saved!")


if __name__ == "__main__":
    main()
