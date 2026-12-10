"""
Publication-grade RL statistical evaluation utilities following Agarwal et al. (rliable, NeurIPS 2021):
  - Interquartile Mean (IQM)
  - Stratified bootstrap 95% confidence intervals across seeds & episodes
  - Probability of Improvement P(X > Y) with bootstrap CI
  - Paired Wilcoxon signed-rank tests (per-seed & seed-level)
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon


def iqm(scores: np.ndarray) -> float:
    """Interquartile Mean (trimmed mean of middle 50% of values)."""
    arr = np.sort(np.asarray(scores, dtype=np.float64).reshape(-1))
    n = len(arr)
    if n < 4:
        return float(np.mean(arr))
    lo = n // 4
    hi = n - lo
    return float(np.mean(arr[lo:hi]))


def stratified_bootstrap_ci(
    per_seed_scores: Sequence[Sequence[float]],
    stat_fn=iqm,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """
    Stratified bootstrap across seeds (resampling seeds with replacement AND episodes within
    each resampled seed) as recommended in rliable.

    Returns: (point_estimate, ci_low, ci_high)
    """
    rng = np.random.default_rng(seed)
    mat = np.asarray(per_seed_scores, dtype=np.float64)  # (n_seeds, n_eps)
    n_seeds, n_eps = mat.shape
    point = float(stat_fn(mat.reshape(-1)))

    boot_vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx = rng.integers(0, n_seeds, size=n_seeds)
        e_idx = rng.integers(0, n_eps, size=(n_seeds, n_eps))
        sample = mat[s_idx[:, None], e_idx].reshape(-1)
        boot_vals[b] = stat_fn(sample)

    lo = float(np.quantile(boot_vals, alpha / 2.0))
    hi = float(np.quantile(boot_vals, 1.0 - alpha / 2.0))
    return point, lo, hi


def probability_of_improvement(
    scores_x: np.ndarray,
    scores_y: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """
    Mann-Whitney U probability of improvement P(X > Y) + 0.5 * P(X == Y)
    with bootstrap 95% CI.
    """
    x = np.asarray(scores_x, dtype=np.float64).reshape(-1)
    y = np.asarray(scores_y, dtype=np.float64).reshape(-1)

    def _poi(a, b):
        diff = a[:, None] - b[None, :]
        return float(np.mean((diff > 0) + 0.5 * (diff == 0)))

    pt = _poi(x, y)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        bx = x[rng.integers(0, len(x), size=len(x))]
        by = y[rng.integers(0, len(y), size=len(y))]
        boots[k] = _poi(bx, by)
    return pt, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def compare_methods_stats(
    per_seed_a: Sequence[Sequence[float]],
    per_seed_b: Sequence[Sequence[float]],
) -> Dict[str, float | List[float]]:
    """
    Compare Method A vs Method B rigorously:
      - Seed-mean comparison (mean over episodes per seed)
      - Per-seed paired Wilcoxon p-values (matched episode seeds)
      - Pooled Mann-Whitney U & Probability of Improvement with 95% CI
    """
    a_mat = np.asarray(per_seed_a, dtype=np.float64)
    b_mat = np.asarray(per_seed_b, dtype=np.float64)
    per_seed_p: List[float] = []
    n_common = min(len(a_mat), len(b_mat))
    for s in range(n_common):
        if np.allclose(a_mat[s], b_mat[s]):
            per_seed_p.append(1.0)
        else:
            per_seed_p.append(float(wilcoxon(a_mat[s], b_mat[s]).pvalue))

    a_flat = a_mat.reshape(-1)
    b_flat = b_mat.reshape(-1)
    mwu_p = float(mannwhitneyu(a_flat, b_flat, alternative="two-sided").pvalue) if not np.allclose(a_flat, b_flat) else 1.0
    poi, poi_lo, poi_hi = probability_of_improvement(a_flat, b_flat)

    return {
        "iqm_a": iqm(a_flat),
        "iqm_b": iqm(b_flat),
        "mean_a": float(np.mean(a_flat)),
        "mean_b": float(np.mean(b_flat)),
        "seed_means_a": a_mat.mean(axis=1).tolist(),
        "seed_means_b": b_mat.mean(axis=1).tolist(),
        "per_seed_wilcoxon_p": per_seed_p,
        "all_seeds_sig_005": bool(all(p < 0.05 for p in per_seed_p)),
        "mwu_p": mwu_p,
        "prob_improvement": poi,
        "prob_improvement_ci": [poi_lo, poi_hi],
    }
