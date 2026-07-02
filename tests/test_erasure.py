"""Erasure-operator tests (v2 requirement): post-erasure probe at chance, and
LEACE/MP shift representations only a little relative to their norm (surgical)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from steering.erasure import fit_eraser, random_eraser


def _clusters(n=200, d=128, sep=3.0, seed=0):
    # High-dim with a modest per-side shift on ONE axis: the concept direction is
    # a small fraction of the total representation norm (realistic for activations),
    # so a surgical eraser removes little of the norm.
    rng = np.random.default_rng(seed)
    h = n // 2
    pos = rng.normal(0, 1, (h, d)); pos[:, 0] += sep
    neg = rng.normal(0, 1, (h, d)); neg[:, 0] -= sep
    X = np.vstack([pos, neg]).astype(np.float32)
    y = np.array([1] * h + [0] * h)
    return X, y


@pytest.mark.parametrize("kind", ["leace", "mp", "inlp"])
def test_post_erasure_probe_at_chance(kind):
    # "No longer linearly recoverable" == cross-validated (generalization) accuracy
    # at chance. Training accuracy overfits at d>n and is not the meaningful signal.
    X, y = _clusters()
    er = fit_eraser(kind, X, y, seed=0)
    Xe = er.apply(X)
    acc = cross_val_score(LogisticRegression(max_iter=500), Xe, y, cv=5).mean()
    assert acc < 0.6, f"{kind}: probe still {acc:.2f} (CV) after erasure"


@pytest.mark.parametrize("kind", ["leace", "mp"])
def test_surgical_small_shift(kind):
    # LEACE / MP should move representations little relative to their norm.
    X, y = _clusters()
    er = fit_eraser(kind, X, y, seed=0)
    Xe = er.apply(X)
    shift = np.linalg.norm(Xe - X) / np.linalg.norm(X)
    assert shift < 0.6, f"{kind}: shift ratio {shift:.2f} too large"
    assert er.rank_removed == 1


def test_random_eraser_rank_matched():
    er = random_eraser(32, 5, seed=0)
    assert er.rank_removed == 5
    assert np.allclose(er.P @ er.P, er.P, atol=1e-4)  # projection
