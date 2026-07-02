"""Activation steering: add coeff * direction at resid_post[layer] during gen.

Steering is a DIAL. `generate` is called across a sweep of coefficients; the
deliverable is the dose-response, not one cherry-picked coeff. coeff == 0 is the
honest unsteered baseline (no hook attached at all).

Coefficient scale is model- AND layer-dependent -- residual norms grow with
depth, so a coeff that's right at layer 6 can be far too weak at layer 2 or too
strong at layer 10. The CLI exposes coeffs precisely because there's no
universal value; treat the spec's ranges as a starting point.
"""

from __future__ import annotations

import torch
from transformer_lens import HookedTransformer

from .model import model_device, resid_hook_name


def _steering_hook(direction: torch.Tensor, coeff: float):
    """Return a fwd hook that adds coeff*direction to every position's resid."""
    def hook(resid, hook):  # noqa: ARG001 (TransformerLens passes the hook obj)
        # Move/cast the direction to match the running activation -- this is the
        # device guard that lets MODEL_NAME swap to a GPU model unchanged.
        d = direction.to(device=resid.device, dtype=resid.dtype)
        return resid + coeff * d
    return hook


def steering_fwd_hooks(model: HookedTransformer, direction: torch.Tensor,
                       layer: int, coeff: float):
    """Public builder: the fwd_hooks list that injects coeff*direction at `layer`.

    Reused by both `generate` here and the UI backend's token-streaming loop, so
    the steering *logic* lives in exactly one place. Direction is moved onto the
    model's device once here.
    """
    direction = direction.to(model_device(model))
    return [(resid_hook_name(layer), _steering_hook(direction, coeff))]


@torch.no_grad()
def generate(
    model: HookedTransformer,
    prompt: str,
    direction: torch.Tensor,
    layer: int,
    coeff: float = 0.0,
    n: int = 40,
    seed: int = 0,
) -> str:
    """Generate `n` new tokens from `prompt`, steering at resid_post[layer].

    coeff == 0 -> unsteered baseline (no hook). Otherwise add coeff*direction.
    Greedy decoding (do_sample=False) so the dose-response reflects the steer,
    not sampling noise. `direction` is expected unit-norm; coeff is the magnitude.
    """
    torch.manual_seed(seed)  # only matters if a caller flips do_sample on
    gen_kwargs = dict(max_new_tokens=n, do_sample=False, verbose=False)

    if coeff == 0.0:
        return model.generate(prompt, **gen_kwargs)

    fwd_hooks = steering_fwd_hooks(model, direction, layer, coeff)
    with model.hooks(fwd_hooks=fwd_hooks):
        return model.generate(prompt, **gen_kwargs)
