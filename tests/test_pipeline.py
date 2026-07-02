"""Pipeline tests.

Pure tests (probe selectivity, control ~= chance, direction math) run with no
model download. Model-dependent tests (extraction shape, steering changes
output) skip cleanly if transformer_lens / the weights aren't available, so the
suite is runnable in CI without a 500MB download but still covers the real path
when a model is present.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # before torch import

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from steering.probe import train_probe
from steering.direction import diff_of_means, compare_directions


# ---- pure tests (no model) ------------------------------------------------

def _two_clusters(n=40, d=32, sep=6.0, seed=0):
    """Trivially separable: two gaussian blobs pushed apart along axis 0."""
    rng = np.random.default_rng(seed)
    half = n // 2
    pos = rng.normal(0, 1, (half, d)); pos[:, 0] += sep
    neg = rng.normal(0, 1, (half, d)); neg[:, 0] -= sep
    X = torch.tensor(np.vstack([pos, neg]), dtype=torch.float32)
    y = np.array([1] * half + [0] * half)
    return X, y


def test_probe_gap_on_separable_set():
    X, y = _two_clusters()
    rep = train_probe(X, y, seed=0)
    assert rep.real_acc > 0.9, rep.summary()
    assert rep.gap > 0.3, f"expected selective gap, got {rep.summary()}"
    assert rep.n == X.shape[0]
    # weight_dir is unit length.
    assert abs(rep.weight_dir.norm().item() - 1.0) < 1e-4


def test_control_is_chance_on_random_labels():
    """Random labels over gaussian noise: real AND control both ~chance, gap ~0."""
    rng = np.random.default_rng(1)
    X = torch.tensor(rng.normal(0, 1, (40, 32)), dtype=torch.float32)
    y = rng.integers(0, 2, size=40)
    rep = train_probe(X, y, seed=0)
    assert rep.control_acc < 0.7, rep.summary()      # control near chance
    assert rep.gap < 0.25, f"noise should not be selective: {rep.summary()}"


def test_diff_of_means_unit_and_direction():
    X, y = _two_clusters()
    n_pos = int((y == 1).sum())
    d = diff_of_means(X[:n_pos], X[n_pos:])
    assert abs(d.norm().item() - 1.0) < 1e-5
    # Blobs are separated along axis 0, so the direction concentrates there.
    assert d[0].item() > 0.8


def test_compare_directions_bounds():
    v = torch.randn(16)
    assert compare_directions(v, v) == pytest.approx(1.0, abs=1e-5)
    assert compare_directions(v, -v) == pytest.approx(-1.0, abs=1e-5)


# ---- Tier 2 / Tier 3 pure functions (no model) ----------------------------

def test_inlp_erases_concept():
    from steering.amnesic import fit_inlp, apply_guard

    X, y = _two_clusters(n=120, sep=6.0)
    res = fit_inlp(X, y, seed=0)
    assert res.n_directions_removed >= 1
    # After erasure a fresh probe can no longer recover the concept.
    erased = apply_guard(X, res.P_total)
    assert train_probe(erased, y).real_acc < 0.75


def test_random_nullspace_is_rank_matched_projection():
    from steering.amnesic import random_nullspace

    d, k = 32, 5
    P = random_nullspace(d, k, seed=0)
    assert np.allclose(P @ P, P, atol=1e-4)      # idempotent -> a projection
    assert round(float(np.trace(P))) == d - k    # removes exactly k dimensions


def test_transfer_accuracy_same_distribution():
    from steering.deconfound import transfer_accuracy

    Xa, ya = _two_clusters(n=80, seed=0)
    Xb, yb = _two_clusters(n=80, seed=1)  # same concept, different sample
    res = transfer_accuracy(Xa, ya, Xb, yb)
    assert res["transfer_acc"] > 0.9


# ---- model-dependent tests (skip if unavailable) --------------------------

@pytest.fixture(scope="module")
def model():
    tl = pytest.importorskip("transformer_lens")
    try:
        from steering.model import load_model
        return load_model("gpt2", device="cpu")
    except Exception as e:  # no network / weights unavailable
        pytest.skip(f"could not load gpt2: {e}")


def test_extraction_shape(model):
    from steering.activations import extract
    prompts = ["Hello world.", "The cat sat down."]
    X = extract(model, prompts, layer=0)
    assert X.shape == (2, model.cfg.d_model)


def test_nonzero_coeff_changes_output(model):
    from steering.activations import extract
    from steering.direction import diff_of_means
    from steering.steer import generate
    from steering.datasets import load_dataset

    ds = load_dataset("negative")
    n_pos = len(ds.pos_prompts)
    layer = 6
    X = extract(model, ds.prompts, layer)
    direction = diff_of_means(X[:n_pos], X[n_pos:])

    # Use a magnitude scaled to the residual norm; a tiny absolute coeff (e.g. 12)
    # is too weak to move greedy generation at this layer (per the dose-response
    # findings), which is a property of steering, not a bug.
    from steering.activations import mean_resid_norm
    mag = 0.5 * mean_resid_norm(model, ds.prompts, layer)  # ~0.5x the resid norm

    prompt = "I think that"
    base = generate(model, prompt, direction, layer, coeff=0.0, n=20)
    steered = generate(model, prompt, direction, layer, coeff=mag, n=20)
    assert base != steered, "nonzero coeff should change generation vs baseline"
