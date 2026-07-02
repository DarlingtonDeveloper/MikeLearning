"""Shared statistics helpers for the v2 battery.

Every accuracy/score in a v2 output carries n and a 95% bootstrap CI. This is the
one place that logic lives.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CI:
    mean: float
    lo: float
    hi: float
    n: int

    def __str__(self) -> str:
        return f"{self.mean:.3f} [{self.lo:.3f}, {self.hi:.3f}] (n={self.n})"


def bootstrap_ci(values, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0,
                 statistic=np.mean) -> CI:
    """Percentile bootstrap CI of a statistic (default: mean) over `values`.

    Deterministic given `seed`. Resamples with replacement `n_boot` times and
    takes the [alpha/2, 1-alpha/2] percentiles. Use on a per-example correctness
    vector (0/1) for an accuracy CI, or a per-pair score vector for a score CI.
    """
    vals = np.asarray(values, dtype=np.float64).ravel()
    n = vals.shape[0]
    if n == 0:
        return CI(float("nan"), float("nan"), float("nan"), 0)
    if n == 1:
        v = float(statistic(vals))
        return CI(v, v, v, 1)
    rng = np.random.default_rng(seed)
    # Vectorized resample: [n_boot, n] index matrix.
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = statistic(vals[idx], axis=1)
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return CI(float(statistic(vals)), lo, hi, n)


def diff_ci(values_a, values_b, n_boot: int = 10000, alpha: float = 0.05,
            seed: int = 0) -> CI:
    """Paired bootstrap CI for mean(a) - mean(b), resampling the SAME indices in
    both (a and b are aligned per-example, e.g. real vs control correctness on the
    same test examples). Used for the selectivity gap and necessity-signal CIs.
    """
    a = np.asarray(values_a, dtype=np.float64).ravel()
    b = np.asarray(values_b, dtype=np.float64).ravel()
    assert a.shape == b.shape, "diff_ci expects aligned, equal-length inputs"
    n = a.shape[0]
    if n == 0:
        return CI(float("nan"), float("nan"), float("nan"), 0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return CI(float(a.mean() - b.mean()), lo, hi, n)
