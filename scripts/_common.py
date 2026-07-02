"""Shared CLI plumbing for the scripts (path bootstrap + arg helpers)."""

from __future__ import annotations

import os
import sys

# Route any Metal-unimplemented op to CPU instead of crashing. Set here -- before
# any `steering.*` import pulls in torch -- so it takes effect on MPS. Harmless on
# CPU. The README also documents exporting it in the shell.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# Let the scripts be run directly (`python scripts/run_probe.py`) without an
# install step by putting the repo root on sys.path.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def parse_coeffs(s: str) -> list[float]:
    """'4,8,12,16' -> [4.0, 8.0, 12.0, 16.0]."""
    return [float(x) for x in s.split(",") if x.strip() != ""]
