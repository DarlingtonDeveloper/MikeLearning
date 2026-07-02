"""Phase 3: residual-stream activation patching (T2b) with transformer-lens hooks.

A cleaner causal metric than lexical steering scores. Given a (clean, corrupt)
minimal pair that flips the concept and two answer tokens A/B, we patch the
clean run's residual at layer L into the corrupt run and measure the recovered
normalized logit-difference:

    recovery = (patched_ld - corrupt_ld) / (clean_ld - corrupt_ld)   in [0, 1]

- **Full-residual** patching replaces the whole last-token residual.
- **Direction-only** patching moves the residual only along the trained probe
  direction. The gap between the two is the headline: how much of the causal
  effect the probe direction actually carries.

Sanity: patching the final layer's full residual ≈ 1.0 (you've set the output);
a no-op patch = 0.0 by construction.
"""

from __future__ import annotations

import torch

from .model import resid_hook_name, n_layers


def first_tok(model, s: str) -> int:
    """First token id of an answer string (mid-sentence, no BOS)."""
    return int(model.to_tokens(s, prepend_bos=False)[0, 0])


def _ld(logits, a: int, b: int) -> float:
    return float(logits[0, -1, a] - logits[0, -1, b])


@torch.no_grad()
def precompute(model, clean: str, corrupt: str, a: int, b: int):
    """Cache the clean run's resid_post (all layers) + the clean/corrupt baseline
    logit-diffs, so a layer sweep only re-runs the patched forward."""
    filt = lambda n: n.endswith("hook_resid_post")
    c_logits, cache = model.run_with_cache(clean, names_filter=filt)
    clean_resid = {L: cache[resid_hook_name(L)][0] for L in range(n_layers(model))}
    clean_ld = _ld(c_logits, a, b)
    corrupt_ld = _ld(model(corrupt), a, b)
    return clean_resid, clean_ld, corrupt_ld


@torch.no_grad()
def patch_at(model, corrupt: str, clean_resid_L, clean_ld: float, corrupt_ld: float,
             a: int, b: int, layer: int, direction=None, mode: str = "last") -> float:
    """Patch clean_resid_L (the clean run's resid_post[layer], shape [seq, d]) into
    the corrupt run at `layer`; return normalized recovery. `direction` (unit) ->
    patch only the component along it. mode 'last' patches the final token; 'all'
    patches every position (requires equal length, else falls back to no-op)."""
    name = resid_hook_name(layer)

    def hook(resid, hook):  # noqa: ARG001
        new = resid.clone()
        if mode == "last":
            src = clean_resid_L[-1].to(resid.device, resid.dtype)
            if direction is None:
                new[0, -1] = src
            else:
                u = direction.to(resid.device, resid.dtype)
                delta = torch.dot(src - resid[0, -1], u)
                new[0, -1] = resid[0, -1] + delta * u
        else:  # all positions
            if clean_resid_L.shape[0] != resid.shape[1]:
                return resid
            src = clean_resid_L.to(resid.device, resid.dtype)
            if direction is None:
                new[0] = src
            else:
                u = direction.to(resid.device, resid.dtype)
                delta = (src - resid[0]) @ u
                new[0] = resid[0] + torch.outer(delta, u)
        return new

    p_logits = model.run_with_hooks(corrupt, fwd_hooks=[(name, hook)])
    patched_ld = _ld(p_logits, a, b)
    denom = clean_ld - corrupt_ld
    return (patched_ld - corrupt_ld) / denom if abs(denom) > 1e-6 else float("nan")
