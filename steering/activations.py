"""Residual-stream activation extraction, last-token, with caching.

We read `resid_post[layer]` at the *last* token position -- the point that has
attended over the whole prompt and that generation would continue from. Tensors
are detached and moved to CPU before returning so nothing here holds the graph
or the GPU (sklearn wants plain CPU numbers anyway).
"""

from __future__ import annotations

import torch
from transformer_lens import HookedTransformer

from .model import resid_hook_name

# In-memory cache keyed by (model name, prompt, layer). Datasets are tiny and a
# layer sweep re-reads the same prompts at every layer, so caching the forward
# passes is a real saving. clear_cache() resets it (e.g. after a finetune step,
# when the *same* prompt now has different activations -- see the consolidation
# experiment).
_CACHE: dict[tuple[str, str, int], torch.Tensor] = {}


def _model_key(model: HookedTransformer) -> str:
    return getattr(model.cfg, "model_name", None) or str(id(model))


def clear_cache() -> None:
    """Drop all cached activations. Call after mutating the model's weights."""
    _CACHE.clear()


@torch.no_grad()
def get_resid(model: HookedTransformer, prompt: str, layer: int) -> torch.Tensor:
    """Residual stream after `layer` at the last token: shape [d_model], on CPU."""
    key = (_model_key(model), prompt, layer)
    if key in _CACHE:
        return _CACHE[key]

    hook = resid_hook_name(layer)
    _, cache = model.run_with_cache(
        prompt,
        names_filter=hook,          # only cache the one hook we need
        return_type=None,           # we don't need logits
    )
    # cache[hook]: [batch=1, seq, d_model] -> last token -> [d_model]
    resid = cache[hook][0, -1, :].detach().to("cpu").float()
    _CACHE[key] = resid
    return resid


@torch.no_grad()
def extract(model: HookedTransformer, prompts: list[str], layer: int) -> torch.Tensor:
    """Stack last-token resid_post over prompts: shape [n, d_model], on CPU.

    Looped per-prompt (not padded-batched) on purpose: padding + last-token
    indexing is a classic silent bug (you read a PAD position), and these
    datasets are small enough that correctness beats the throughput. Caching
    makes the repeated reads in a layer sweep cheap regardless.
    """
    assert len(prompts) > 0, "extract() got an empty prompt list"
    rows = [get_resid(model, p, layer) for p in prompts]
    return torch.stack(rows, dim=0)


@torch.no_grad()
def mean_resid_norm(model: HookedTransformer, prompts: list[str], layer: int) -> float:
    """Mean L2 norm of the last-token residual stream at `layer` over prompts.

    Calibration reference for steering: because residual norms grow with depth
    (and differ across models), a raw coefficient that works at one layer is
    wrong at another. Expressing the steering coefficient as a *fraction of this
    norm* makes the dial layer- and model-independent. Uses the activation cache,
    so it's free once extract() has run for the same (prompts, layer).
    """
    X = extract(model, prompts, layer)          # [n, d_model], cached
    return float(X.norm(dim=-1).mean())
