"""Unit tests for Cortex-Z Riemannian hypersphere geometry and Unitree G1 Arena invariants."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from src.bfm_wrapper import project_sphere, slerp_sphere, sphere_angle, tangent_exp_map
from src.g1_arena_env import G1ArenaEnv, PerturbationSpec


def test_hypersphere_geometry():
    torch.manual_seed(0)
    z1 = project_sphere(torch.randn(8, 256))
    z2 = project_sphere(torch.randn(8, 256))
    assert torch.allclose(z1.norm(dim=-1), torch.full((8,), 16.0), atol=1e-5)

    # Zero tangent step must preserve z1 identically
    z_zero = tangent_exp_map(z1, torch.zeros_like(z1), max_angle=0.8)
    assert torch.allclose(z_zero, z1, atol=1e-5)

    # Non-zero step stays on S^255(16) and respects max_angle
    v = torch.randn(8, 256) * 5.0
    z_moved = tangent_exp_map(z1, v, max_angle=0.4)
    assert torch.allclose(z_moved.norm(dim=-1), torch.full((8,), 16.0), atol=1e-4)
    ang = sphere_angle(z1, z_moved)
    assert (ang <= 0.4 + 1e-4).all() and (ang > 0.35).all()

    # Slerp endpoints and midpoint
    z_mid = slerp_sphere(z1, z2, 0.5)
    assert torch.allclose(z_mid.norm(dim=-1), torch.full((8,), 16.0), atol=1e-4)
    a1 = sphere_angle(z1, z_mid)
    a2 = sphere_angle(z_mid, z2)
    assert torch.allclose(a1, a2, atol=1e-4)


def test_g1_arena_env_invariants():
    env = G1ArenaEnv(arena_mode="gauntlet", seed=7)
    obs = env.reset(
        spec=PerturbationSpec(
            name="test_fault",
            onset_step=2,
            floor_friction=0.07,
            actuator_scales={"left_knee_joint": 0.2},
            payload_kg=8.0,
            cannonball_enabled=True,
        )
    )
    assert obs["state"].shape == (64,)
    assert obs["history_actor"].shape == (372,)
    assert obs["last_action"].shape == (29,)
    assert obs["privileged_state"].shape == (463,)
    assert obs["extero"].shape == (14,)

    for _ in range(5):
        obs, info = env.step(np.zeros(29, dtype=np.float32), include_privileged=True)
    assert abs(env.current_friction - 0.07) < 1e-6
    assert env.mjm.geom_priority[env.floor_geom_id] == 1
    if env.mjd.ncon > 0:
        assert abs(env.mjd.contact[0].friction[0] - 0.07) < 1e-5
    assert abs(env.current_payload - 8.0) < 1e-6
    assert abs(env.actuator_health[3] - 0.2) < 1e-6

    env.launch_cannonball(speed=6.2, spawn_dist_range=(4.8, 5.6))
    assert env.ball_active
    ex = env.get_extero_obs()
    assert ex[5] == 1.0  # ball_active flag
    assert ex.shape == (14,)

    # Verify true full-sensor IRL noise perturbs state + history_actor + extero!
    env_clean = G1ArenaEnv(arena_mode="gauntlet", seed=99)
    o_clean = env_clean.reset(spec=PerturbationSpec(name="clean", obs_noise_std=0.0))
    env_noisy = G1ArenaEnv(arena_mode="gauntlet", seed=99)
    o_noisy = env_noisy.reset(spec=PerturbationSpec(name="noisy", obs_noise_std=0.02))
    assert np.linalg.norm(o_noisy["state"] - o_clean["state"]) > 1e-3
    assert np.linalg.norm(o_noisy["history_actor"] - o_clean["history_actor"]) > 1e-3
    assert np.linalg.norm(o_noisy["extero"] - o_clean["extero"]) > 1e-3


def test_adamanifold_invariants():
    from src.exp_dirB_adamanifold import AdaManifoldActorCritic, ProprioHistoryBuffer, compute_geodesic_beta

    dev = torch.device("cpu")
    buf = ProprioHistoryBuffer(4, window=25, feat_dim=ProprioHistoryBuffer.FEAT_DIM, device=dev)
    h = buf.reset_all(torch.randn(4, 64), torch.randn(4, 29))
    assert h.shape == (4, 25, 130)
    pol = AdaManifoldActorCritic(act_dim=8, prop_dim=130, hist_len=25, use_temporal_encoder=True, use_geodesic_gate=True)
    dist, val, e_t, d_pred = pol(torch.randn(4, 107), h)
    assert dist.mean.shape == (4, 8) and val.shape == (4,) and e_t.shape == (4, 20) and d_pred.shape == (4, 6)
    b_nom = compute_geodesic_beta(torch.tensor([[0.81, 0.0, 1.0, 1.0, 1.0, 0.0]]), 1, dev)
    b_fault = compute_geodesic_beta(torch.tensor([[0.81, 0.0, 0.25, 1.0, 0.25, 0.0]]), 1, dev)
    assert float(b_nom) > 0.99 and float(b_fault) < 0.45


def test_wipeout_v2_invariants():
    import math
    import mujoco
    from src.exp_wipeout_v2 import WipeoutActorCritic
    from src.g1_wipeout_env import (
        G1WipeoutEnv,
        LIDAR_MAX_RANGE,
        LIDAR_N_ANGLES,
        LIDAR_Z_HIGH,
        LIDAR_Z_LOW,
        WipeoutSpec,
    )

    env = G1WipeoutEnv(seed=77)
    obs = env.reset(spec=WipeoutSpec(cannonball_enabled=False), random_init_yaw=False)
    assert obs["state"].shape == (64,)
    assert obs["history_actor"].shape == (372,)
    assert obs["extero"].shape == (70,)  # 6D goal+IMU + 32D LiDAR now + 32D LiDAR prev

    # Exact parity check: analytic dual-ring 32-ray LiDAR vs official MuJoCo mj_ray (< 1 cm)
    lidar_analytic = obs["extero"][6:38] * LIDAR_MAX_RANGE
    rx, ry = float(env.mjd.qpos[0]), float(env.mjd.qpos[1])
    env.mjd.qpos[2] = 10.0  # clear robot out of ray origin to test pure world obstacle rays
    mujoco.mj_forward(env.mjm, env.mjd)
    angles = np.linspace(0.0, 2.0 * math.pi, LIDAR_N_ANGLES, endpoint=False)
    geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    mj_dists = []
    for z_ring in (LIDAR_Z_LOW, LIDAR_Z_HIGH):
        for a in angles:
            gid = np.array([-1], dtype=np.int32)
            d = mujoco.mj_ray(
                env.mjm, env.mjd,
                np.array([rx, ry, z_ring], dtype=np.float64),
                np.array([math.cos(a), math.sin(a), 0.0], dtype=np.float64),
                geomgroup, 1, -1, gid,
            )
            mj_dists.append(LIDAR_MAX_RANGE if (d < 0 or d > LIDAR_MAX_RANGE) else d)
    err_cm = float(np.abs(lidar_analytic - np.array(mj_dists, dtype=np.float32)).max()) * 100.0
    assert err_cm < 1.0, f"Dual-ring LiDAR diverged from mj_ray by {err_cm:.2f} cm"

    # Circular 1D-CNN WipeoutActorCritic shape + fair JointRes step-0 zero-init check
    pol = WipeoutActorCritic(prop_goal_dim=99, act_dim=16, hidden=384)
    mean, std, val = pol(torch.randn(4, 163))
    assert mean.shape == (4, 16) and std.shape == (4, 16) and val.shape == (4,)
    pol_jr = WipeoutActorCritic(prop_goal_dim=99, act_dim=29, hidden=384, is_joint_res=True)
    with torch.no_grad():
        m_jr, s_jr, _ = pol_jr(torch.randn(4, 163))
        assert float(m_jr.abs().max().item()) == 0.0 and float(s_jr.mean().item()) < 0.25

    # P0-1 regression: CPU STL ice floor MUST have priority=1 so contact friction == 0.28 (not max(0.28, 1.0)=1.0)
    env_ice = G1WipeoutEnv(seed=42)
    env_ice.reset(spec=WipeoutSpec(floor_friction=0.28, onset_step=0, enable_pillars=False, enable_static_beam=False, enable_sweeping_beam=False, cannonball_enabled=False))
    for _ in range(4):
        env_ice.step(np.zeros(29, dtype=np.float32))
    ff = [float(env_ice.mjd.contact[i].friction[0]) for i in range(env_ice.mjd.ncon) if env_ice.mjd.contact[i].geom1 == env_ice.floor_gid or env_ice.mjd.contact[i].geom2 == env_ice.floor_gid]
    assert ff and all(abs(x - 0.28) < 1e-4 for x in ff), f"Ice floor priority regression: {ff}"

    # P0-2 regression: mid_knockdown_step impulse MUST NOT fire phantom recovery on shove step
    env_kd = G1WipeoutEnv(seed=42)
    env_kd.reset(spec=WipeoutSpec(mid_knockdown_step=5, enable_pillars=False, enable_static_beam=False, enable_sweeping_beam=False, cannonball_enabled=False))
    for st in range(7):
        _, inf_kd = env_kd.step(np.zeros(29, dtype=np.float32))
        if st <= 6:
            assert not inf_kd["just_recovered"], f"Phantom recovery fired at step {st}!"


if __name__ == "__main__":
    test_hypersphere_geometry()
    test_g1_arena_env_invariants()
    test_adamanifold_invariants()
    test_wipeout_v2_invariants()
    print("All Cortex-Z unit tests passed!")
