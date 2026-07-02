"""Model loading + hook-name helpers.

Device/dtype are resolved once, here, from the config policy (Apple Silicon:
CPU for GPT-2 small, MPS+fp16 for larger, unquantized). Everything downstream
asks the model for its device (`model_device`) rather than assuming a backend,
so swapping MODEL_NAME needs no other change.

No CUDA and no quantization (bitsandbytes/4bit/8bit are CUDA-only and fail on
Mac); 48GB unified memory covers up to ~9B in fp16 with headroom.
"""

from __future__ import annotations

import torch
from transformer_lens import HookedTransformer

from .config import MODEL_NAME, DEVICE

# GPT-2 small (124M) and friends run fastest on CPU; MPS transfer isn't worth it
# for a model this size. Anything bigger goes to MPS.
_CPU_MODELS = {"gpt2", "gpt2-small", "distilgpt2"}


def resolve_device(name: str, device: str | None = None) -> str:
    """Resolve the backend from the config policy. Single source of device truth.

    device=None -> use config.DEVICE. "auto" -> CPU for small GPT-2, else MPS
    (falling back to CPU if MPS isn't available). Explicit "cpu"/"mps" wins.
    """
    choice = device if device is not None else DEVICE
    if choice == "auto":
        if name in _CPU_MODELS:
            return "cpu"
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if choice == "mps" and not torch.backends.mps.is_available():
        return "cpu"
    return choice


def resolve_dtype(device: str) -> torch.dtype:
    """fp16 on MPS (unquantized, fits in 48GB); fp32 on CPU (exact + fast for gpt2)."""
    return torch.float16 if device == "mps" else torch.float32


def load_model(
    name: str = MODEL_NAME,
    device: str | None = None,
    dtype: torch.dtype | None = None,
) -> HookedTransformer:
    """Load a HookedTransformer per the config device/dtype policy, in eval mode.

    Requires PYTORCH_ENABLE_MPS_FALLBACK=1 in the environment when on MPS so any
    Metal-unimplemented op routes to CPU instead of crashing (set in the scripts'
    bootstrap and the README).
    """
    dev = resolve_device(name, device)
    if dtype is None:
        dtype = resolve_dtype(dev)
    model = HookedTransformer.from_pretrained(name, device=dev, dtype=dtype)
    model.eval()
    return model


def model_device(model: HookedTransformer) -> torch.device:
    """The device the model's parameters live on. Directions/hooks must match it."""
    return next(model.parameters()).device


def n_layers(model: HookedTransformer) -> int:
    return model.cfg.n_layers


def d_model(model: HookedTransformer) -> int:
    return model.cfg.d_model


def resid_hook_name(layer: int) -> str:
    """Hook point we read the probe from and inject the steering vector at.

    resid_post is the residual stream *after* block `layer` -- the running sum
    every later layer reads from, which is why adding a direction here steers.
    """
    return f"blocks.{layer}.hook_resid_post"
