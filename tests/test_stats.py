"""Tests for the bootstrap CI helper (v2 global constraint)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from steering.stats import bootstrap_ci, diff_ci


def test_bootstrap_ci_brackets_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(0.7, 0.1, size=500)
    ci = bootstrap_ci(x, n_boot=2000, seed=0)
    assert ci.lo < ci.mean < ci.hi
    assert ci.mean == np.mean(x)  # point estimate is the plain mean
    assert ci.n == 500


def test_bootstrap_ci_deterministic():
    x = [0, 1, 1, 0, 1, 1, 0, 1]
    a = bootstrap_ci(x, n_boot=1000, seed=42)
    b = bootstrap_ci(x, n_boot=1000, seed=42)
    assert (a.lo, a.hi) == (b.lo, b.hi)  # same seed -> same interval


def test_bootstrap_ci_accuracy_width_shrinks_with_n():
    rng = np.random.default_rng(1)
    small = bootstrap_ci(rng.integers(0, 2, 20), n_boot=2000, seed=0)
    big = bootstrap_ci(rng.integers(0, 2, 2000), n_boot=2000, seed=0)
    assert (big.hi - big.lo) < (small.hi - small.lo)


def test_bootstrap_ci_edge_cases():
    empty = bootstrap_ci([], n_boot=100)
    assert np.isnan(empty.mean) and empty.n == 0
    one = bootstrap_ci([0.5], n_boot=100)
    assert one.mean == one.lo == one.hi == 0.5


def test_diff_ci_paired():
    # a is systematically higher than b -> positive gap, CI excludes 0.
    rng = np.random.default_rng(3)
    a = (rng.random(400) < 0.9).astype(float)
    b = (rng.random(400) < 0.5).astype(float)
    ci = diff_ci(a, b, n_boot=2000, seed=0)
    assert ci.mean > 0
    assert ci.lo > 0  # confidently positive gap
