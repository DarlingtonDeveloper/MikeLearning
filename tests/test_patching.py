"""Patching-hook sanity tests (model-gated; skip if gpt2 unavailable)."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("transformer_lens")
    try:
        from steering.model import load_model
        return load_model("gpt2", device="cpu")
    except Exception as e:
        pytest.skip(f"gpt2 unavailable: {e}")


def test_patch_final_layer_recovers_and_noop_is_zero(model):
    from steering.model import n_layers
    from steering.patching import precompute, patch_at, first_tok

    clean, corrupt = "The capital of France is", "The capital of Japan is"
    a, b = first_tok(model, " Paris"), first_tok(model, " Tokyo")
    cr, cld, kld = precompute(model, clean, corrupt, a, b)
    assert cld > kld  # clean prompt favors the clean answer

    NL = n_layers(model)
    # Patching the clean final residual into the corrupt run recovers clean output.
    rec_final = patch_at(model, corrupt, cr[NL - 1], cld, kld, a, b, NL - 1)
    assert rec_final > 0.9

    # A zero-direction patch changes nothing -> recovery 0.
    rec_noop = patch_at(model, corrupt, cr[0], cld, kld, a, b, 0,
                        direction=torch.zeros(model.cfg.d_model))
    assert abs(rec_noop) < 0.1
