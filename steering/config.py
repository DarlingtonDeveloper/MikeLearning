"""Single source of truth for the model name and device.

Swap MODEL_NAME to a Llama/Gemma variant etc. and the rest of the code follows --
device placement for directions/hooks is derived from the loaded model, never
hard-coded. Keep this the *only* place the default model name/device is written.

Target machine: Apple Silicon (M4 Pro, 48GB unified). NOT CUDA. Models load
unquantized in fp16 on MPS (48GB covers up to ~9B with headroom); GPT-2 small
runs on CPU (instant; MPS not worth the transfer overhead).
"""

# The one config value the spec asks to be swappable. Anything TransformerLens
# `HookedTransformer.from_pretrained` accepts works here.
#
# Tiers (see README):
#   learn/demo : "gpt2"                        -> cpu   (prove pipeline + gap)
#   real work  : "meta-llama/Llama-3.1-8B-Instruct" or "google/gemma-2-9b"
#                                              -> mps, fp16 (both multilingual)
MODEL_NAME = "gpt2"

# Device policy, as a single config value. Never hard-code a device downstream.
#   "auto" -> CPU for GPT-2 small, MPS for anything larger (falls back to CPU if
#             MPS is unavailable). "cpu" / "mps" force a choice.
# No "cuda": this project targets Apple Silicon.
DEVICE = "auto"

# Default layer to read/steer at for GPT-2 small (12 layers). Mid-stack tends to
# hold the cleanest linear concepts. Overridable via every script's --layer flag.
DEFAULT_LAYER = 6
