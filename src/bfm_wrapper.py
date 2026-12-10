"""
GPU-accelerated wrapper around the Unitree G1 29-DoF BFM-Zero checkpoint (FBcprAuxModel).

Exposes:
  1. Fast batched 50 Hz actor inference on RTX 5090.
  2. Dormant-network telemetry: Forward ensemble F, Backward B, Aux stability critic Q_aux,
     CPR critic C, Discriminator D, and Online Forward-Backward Bellman Surprise (delta_FB).
  3. Exact Riemannian hypersphere geometry (tangent projection, exponential map, slerp).
  4. Zero-training closed-loop Riemannian gradient steering through frozen (F, Q_aux, D).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REF_ROOT = PROJECT_ROOT / "external" / "bfm_zero_ref"
if str(REF_ROOT) not in sys.path:
    sys.path.insert(0, str(REF_ROOT))

from bfm_zero_inference_code.fb_cpr_aux.model import FBcprAuxModel  # noqa: E402

DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "bfm_zero" / "model" / "checkpoint" / "model"
DEFAULT_ASSETS_DIR = PROJECT_ROOT / "models" / "bfm_zero" / "model"


def hypersphere_radius(z_dim: int = 256) -> float:
    return math.sqrt(z_dim)


def project_sphere(z: torch.Tensor) -> torch.Tensor:
    """Project z onto the BFM-Zero hypersphere ||z||_2 = sqrt(d)."""
    return math.sqrt(z.shape[-1]) * F.normalize(z, dim=-1, eps=1e-8)


def sphere_angle(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """Geodesic angle (radians) between points on the skill hypersphere."""
    cos = F.cosine_similarity(z1, z2, dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos)


def slerp_sphere(z1: torch.Tensor, z2: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
    """Spherical linear interpolation on the BFM-Zero hypersphere ||z|| = sqrt(d)."""
    radius = math.sqrt(z1.shape[-1])
    u1 = F.normalize(z1, dim=-1, eps=1e-8)
    u2 = F.normalize(z2, dim=-1, eps=1e-8)
    dot = (u1 * u2).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega).clamp_min(1e-6)
    w1 = torch.sin((1.0 - t) * omega) / sin_omega
    w2 = torch.sin(t * omega) / sin_omega
    # Fallback to linear interpolation when angle is tiny
    small = omega < 1e-4
    out = torch.where(small, (1.0 - t) * u1 + t * u2, w1 * u1 + w2 * u2)
    return radius * F.normalize(out, dim=-1, eps=1e-8)


def tangent_exp_map(
    z_base: torch.Tensor,
    delta_raw: torch.Tensor,
    max_angle: float = 0.75,
) -> torch.Tensor:
    """
    Exact Riemannian Exponential Map on S^{d-1}(sqrt(d)):
      1. Project delta_raw onto T_{z_base} S^{d-1} (strictly orthogonal to z_base).
      2. Bound geodesic step angle via smooth tanh squash: theta = max_angle * tanh(||v_tan||).
      3. Move along the exact geodesic: u_new = cos(theta) u_base + sin(theta) (v_tan / ||v_tan||).

    Guarantees:
      - delta_raw == 0  ==>  z_new == z_base identically (zero degradation at init!).
      - ||z_new||_2 == sqrt(d) identically.
    """
    radius = math.sqrt(z_base.shape[-1])
    u = F.normalize(z_base, dim=-1, eps=1e-8)
    # Orthogonal projection onto tangent plane at u
    v_tan = delta_raw - (delta_raw * u).sum(dim=-1, keepdim=True) * u
    v_norm = torch.linalg.norm(v_tan, dim=-1, keepdim=True)
    theta = max_angle * torch.tanh(v_norm)
    v_dir = v_tan / (v_norm + 1e-8)
    u_new = torch.cos(theta) * u + torch.sin(theta) * v_dir
    return radius * F.normalize(u_new, dim=-1, eps=1e-8)


class BFMZeroCortex:
    """High-performance GPU interface to BFM-Zero + all dormant training networks."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        device: str = "cuda",
        use_bf16: bool = False,
        drop_targets: bool = True,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_dir = Path(model_dir)
        self.model: FBcprAuxModel = FBcprAuxModel.load(
            str(self.model_dir), device=str(self.device), strict=True
        )
        self.model.eval()
        self.model.requires_grad_(False)
        self.use_bf16 = use_bf16
        self.z_dim: int = int(self.model.cfg.archi.z_dim)

        if drop_targets:
            for attr in (
                "_target_forward_map",
                "_target_backward_map",
                "_target_critic",
                "_target_aux_critic",
            ):
                if hasattr(self.model, attr):
                    delattr(self.model, attr)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def _to_device_obs(self, obs: Dict[str, torch.Tensor | np.ndarray]) -> Dict[str, torch.Tensor]:
        out = {}
        for k, v in obs.items():
            if isinstance(v, np.ndarray):
                t = torch.from_numpy(v).to(self.device, dtype=torch.float32)
            else:
                t = v.to(self.device, dtype=torch.float32)
            if t.ndim == 1:
                t = t.unsqueeze(0)
            out[k] = t
        return out

    @torch.no_grad()
    def act(self, obs: Dict[str, torch.Tensor | np.ndarray], z: torch.Tensor, mean: bool = True) -> torch.Tensor:
        obs_d = self._to_device_obs(obs)
        if z.ndim == 1:
            z = z.unsqueeze(0)
        z = z.to(self.device, dtype=torch.float32)
        return self.model.act(obs_d, z, mean=mean)

    @torch.no_grad()
    def backward(self, obs: Dict[str, torch.Tensor | np.ndarray]) -> torch.Tensor:
        obs_d = self._to_device_obs(obs)
        return self.model.backward_map(obs_d).float()

    @torch.no_grad()
    def dormant_step_metrics(
        self,
        obs_t: Dict[str, torch.Tensor | np.ndarray],
        action_t: torch.Tensor,
        z_t: torch.Tensor,
        obs_next: Dict[str, torch.Tensor | np.ndarray],
        gamma: float = 0.98,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all dormant training-network signals for transition (obs_t, action_t, z_t -> obs_next):
          - fb_surprise: delta_FB = B(s_{t+1}) + gamma * F_mean(s_{t+1}, a_{t+1}, z_t) - F_mean(s_t, a_t, z_t)
          - fb_surprise_norm: ||delta_FB||_2
          - f_epistemic: ||F^(1) - F^(2)||_2 (ensemble disagreement)
          - q_aux: mean auxiliary stability/safety critic Q_aux(s_t, a_t, z_t)
          - q_cpr: mean CPR critic C(s_t, a_t, z_t)
          - disc_logit: discriminator D(s_t, z_t) (human motion manifold density ratio)
          - q_task: predicted task return F_mean(s_t, a_t, z_t)^T z_t
        """
        obs_t_d = self._to_device_obs(obs_t)
        obs_n_d = self._to_device_obs(obs_next)
        if z_t.ndim == 1:
            z_t = z_t.unsqueeze(0)
        z_t = z_t.to(self.device, dtype=torch.float32)
        if action_t.ndim == 1:
            action_t = action_t.unsqueeze(0)
        action_t = action_t.to(self.device, dtype=torch.float32)

        norm_t = self.model._normalize(obs_t_d)
        norm_n = self.model._normalize(obs_n_d)

        # Next action under same z_t
        a_next = self.model._actor(norm_n, z_t, self.model.cfg.actor_std).mean.float()

        # Forward ensemble [2, B, 256]
        F_t_ens = self.model._forward_map(norm_t, z_t, action_t).float()
        F_n_ens = self.model._forward_map(norm_n, z_t, a_next).float()
        F_t = F_t_ens.mean(dim=0)
        F_n = F_n_ens.mean(dim=0)
        f_epistemic = torch.linalg.norm(F_t_ens[0] - F_t_ens[1], dim=-1)

        # Backward embedding B(s_{t+1}) [B, 256]
        B_next = self.model._backward_map(norm_n).float()

        # Online Forward-Backward Bellman Residual (FB-Surprise)
        fb_surprise = B_next + gamma * F_n - F_t
        fb_surprise_norm = torch.linalg.norm(fb_surprise, dim=-1)

        # Auxiliary stability critic & CPR critic & Discriminator
        q_aux_ens = self.model._aux_critic(norm_t, z_t, action_t).float().squeeze(-1)  # [2, B]
        q_aux = q_aux_ens.mean(dim=0)
        q_aux_std = (q_aux_ens[0] - q_aux_ens[1]).abs()

        q_cpr = self.model._critic(norm_t, z_t, action_t).float().squeeze(-1).mean(dim=0)
        disc_logit = self.model._discriminator.compute_logits(norm_t, z_t).float().squeeze(-1)
        q_task = (F_t * z_t).sum(dim=-1)

        return {
            "fb_surprise": fb_surprise,
            "fb_surprise_norm": fb_surprise_norm,
            "f_epistemic": f_epistemic,
            "b_next": B_next,
            "f_t": F_t,
            "q_aux": q_aux,
            "q_aux_std": q_aux_std,
            "q_cpr": q_cpr,
            "disc_logit": disc_logit,
            "q_task": q_task,
        }

    def riemannian_internal_steer(
        self,
        obs_t: Dict[str, torch.Tensor | np.ndarray],
        z_task: torch.Tensor,
        z_init: Optional[torch.Tensor] = None,
        n_steps: int = 3,
        step_size: float = 0.08,
        max_angle: float = 0.45,
        w_task: float = 1.0,
        w_aux: float = 2.0,
        w_cpr: float = 0.5,
        w_disc: float = 0.2,
        w_anchor: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Zero-training, zero-simulator closed-loop Riemannian gradient ascent on S^{255}:
        Directly wakes up BFM-Zero's frozen (F, Q_aux, C, D, Actor) networks to optimize z_t
        from the robot's current state s_t.
        """
        obs_d = self._to_device_obs(obs_t)
        with torch.no_grad():
            norm_obs = self.model._normalize(obs_d)

        if z_task.ndim == 1:
            z_task = z_task.unsqueeze(0)
        z_task = project_sphere(z_task.to(self.device, dtype=torch.float32))
        z_cur = project_sphere(z_init.to(self.device, dtype=torch.float32)) if z_init is not None else z_task.clone()
        if z_cur.ndim == 1:
            z_cur = z_cur.unsqueeze(0)

        u_anchor = F.normalize(z_task, dim=-1)
        radius = math.sqrt(self.z_dim)

        init_score = 0.0
        final_score = 0.0
        for step in range(n_steps):
            z_var = z_cur.detach().requires_grad_(True)
            a_mu = self.model._actor(norm_obs, z_var, self.model.cfg.actor_std).mean.float()

            F_ens = self.model._forward_map(norm_obs, z_var, a_mu).float()  # [2, B, 256]
            q_task_ens = (F_ens * z_task.unsqueeze(0)).sum(dim=-1) / self.z_dim  # [2, B]
            q_task = q_task_ens.min(dim=0).values  # true pessimistic min over scalar Q

            q_aux = self.model._aux_critic(norm_obs, z_var, a_mu).float().squeeze(-1).min(dim=0).values
            q_cpr = self.model._critic(norm_obs, z_var, a_mu).float().squeeze(-1).min(dim=0).values
            disc = self.model._discriminator.compute_logits(norm_obs, z_var).float().squeeze(-1)

            cos_anchor = (F.normalize(z_var, dim=-1) * u_anchor).sum(dim=-1)
            obj = (
                w_task * q_task
                + w_aux * q_aux
                + w_cpr * q_cpr
                + w_disc * disc
                + w_anchor * cos_anchor
            )
            if step == 0:
                init_score = float(obj.mean().item())

            grad = torch.autograd.grad(obj.sum(), z_var)[0]
            # Project Euclidean gradient onto tangent space of S^{d-1}
            u_cur = F.normalize(z_var.detach(), dim=-1)
            grad_tan = grad - (grad * u_cur).sum(dim=-1, keepdim=True) * u_cur
            grad_norm = torch.linalg.norm(grad_tan, dim=-1, keepdim=True).clamp_min(1e-8)
            # Geodesic step on sphere
            u_next = F.normalize(u_cur + step_size * (grad_tan / grad_norm), dim=-1)

            # Enforce geodesic trust region around z_task: angle(u_next, u_anchor) <= max_angle
            dot = (u_next * u_anchor).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            ang = torch.acos(dot)
            if (ang > max_angle).any():
                ortho = F.normalize(u_next - dot * u_anchor, dim=-1, eps=1e-8)
                u_clamped = math.cos(max_angle) * u_anchor + math.sin(max_angle) * ortho
                u_next = torch.where(ang > max_angle, u_clamped, u_next)

            z_cur = radius * u_next
            final_score = float(obj.mean().item())

        angle_moved = float(sphere_angle(z_cur, z_task).mean().item())
        return z_cur.detach(), {
            "init_obj": init_score,
            "final_obj": final_score,
            "angle_rad": angle_moved,
        }

    def load_skill_library(self, assets_dir: str | Path = DEFAULT_ASSETS_DIR) -> Dict[str, torch.Tensor]:
        """Load official BFM-Zero pre-computed reward, goal, and tracking z vectors."""
        assets_dir = Path(assets_dir)
        skills: Dict[str, torch.Tensor] = {}

        def _extract_dict(path: Path, prefix: str):
            if not path.exists():
                return
            obj = joblib.load(path)
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, list) and len(v) > 0:
                        elems = []
                        for item in v:
                            t_i = item.detach().float() if isinstance(item, torch.Tensor) else torch.tensor(np.asarray(item, dtype=np.float32))
                            elems.append(t_i.reshape(-1))
                        stacked = torch.stack(elems, dim=0).to(self.device)
                        if stacked.shape[-1] == self.z_dim:
                            skills[f"{prefix}:{k}"] = project_sphere(stacked.mean(dim=0))
                    else:
                        t = v.detach().float().to(self.device) if isinstance(v, torch.Tensor) else torch.from_numpy(np.asarray(v, dtype=np.float32)).to(self.device)
                        if t.ndim == 2 and t.shape[0] == 1:
                            t = t[0]
                        if t.ndim == 1 and t.shape[0] == self.z_dim:
                            skills[f"{prefix}:{k}"] = project_sphere(t)
                        elif t.ndim == 2 and t.shape[1] == self.z_dim:
                            skills[f"{prefix}:{k}_mean"] = project_sphere(t.mean(dim=0))
                            skills[f"{prefix}:{k}_seq"] = project_sphere(t)
            else:
                arr = np.asarray(obj, dtype=np.float32)
                t = torch.from_numpy(arr).to(self.device)
                if t.ndim == 2 and t.shape[1] == self.z_dim:
                    skills[f"{prefix}:seq"] = project_sphere(t)
                    skills[f"{prefix}:mean"] = project_sphere(t.mean(dim=0))
                elif t.ndim == 1 and t.shape[0] == self.z_dim:
                    skills[f"{prefix}:vec"] = project_sphere(t)

        _extract_dict(assets_dir / "reward_inference" / "reward_locomotion.pkl", "reward")
        _extract_dict(assets_dir / "goal_inference" / "goal_reaching.pkl", "goal")
        _extract_dict(assets_dir / "tracking_inference" / "zs_walking.pkl", "track")
        return skills
