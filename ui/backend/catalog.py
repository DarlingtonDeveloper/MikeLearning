"""Curated model catalog for the /models dropdown.

Single source of truth (the frontend must not hardcode this). Tuned for the
target M4 Pro (48GB unified): small models on CPU, everything larger on MPS in
fp16, gated models flagged as needing an HF token. Edit here to add/remove.
"""

CURATED_MODELS = [
    {
        "name": "gpt2",
        "label": "GPT-2 small",
        "params": "124M",
        "needs_token": False,
        "device_hint": "cpu",
        "note": "default; instant on CPU",
    },
    {
        "name": "gpt2-medium",
        "label": "GPT-2 medium",
        "params": "355M",
        "needs_token": False,
        "device_hint": "cpu",
        "note": "still fine on CPU",
    },
    {
        "name": "pythia-410m",
        "label": "Pythia 410M",
        "params": "410M",
        "needs_token": False,
        "device_hint": "mps",
        "note": "interp-friendly (clean residual stream)",
    },
    {
        "name": "pythia-1.4b",
        "label": "Pythia 1.4B",
        "params": "1.4B",
        "needs_token": False,
        "device_hint": "mps",
        "note": "",
    },
    {
        "name": "pythia-2.8b",
        "label": "Pythia 2.8B",
        "params": "2.8B",
        "needs_token": False,
        "device_hint": "mps",
        "note": "",
    },
    {
        "name": "google/gemma-2-2b",
        "label": "Gemma-2 2B",
        "params": "2B",
        "needs_token": True,
        "device_hint": "mps",
        "note": "requires HF token",
    },
    {
        "name": "google/gemma-2-9b",
        "label": "Gemma-2 9B",
        "params": "9B",
        "needs_token": True,
        "device_hint": "mps",
        "note": "multilingual; Gemma Scope SAEs; requires HF token",
    },
    {
        "name": "meta-llama/Llama-3.1-8B-Instruct",
        "label": "Llama-3.1 8B Instruct",
        "params": "8B",
        "needs_token": True,
        "device_hint": "mps",
        "note": "chat model; refusal work; requires HF token",
    },
]
