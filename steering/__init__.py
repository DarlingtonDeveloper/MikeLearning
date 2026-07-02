"""Linear-probe + activation-steering pipeline.

The probe is a *linear-separability gate* (does concept X live in a linear
direction at layer L?), reported via a selectivity number. Steering uses a
difference-of-means direction applied with a swept scalar coefficient.

Every primitive here that touches activations (`train_probe`, `diff_of_means`)
is a pure function of activation tensors so it can be called on any model
instance -- this is the seam the later probe -> finetune -> re-probe
consolidation experiment reuses.
"""

from .config import MODEL_NAME
from .model import load_model, n_layers, resid_hook_name
from .activations import get_resid, extract, mean_resid_norm, clear_cache
from .probe import train_probe, length_leakage, ProbeReport
from .direction import diff_of_means, compare_directions
from .steer import generate
from .amnesic import fit_inlp, apply_guard, random_nullspace, INLPResult
from .deconfound import transfer_accuracy

__all__ = [
    "MODEL_NAME",
    "load_model",
    "n_layers",
    "resid_hook_name",
    "get_resid",
    "extract",
    "mean_resid_norm",
    "clear_cache",
    "train_probe",
    "length_leakage",
    "ProbeReport",
    "diff_of_means",
    "compare_directions",
    "generate",
    "fit_inlp",
    "apply_guard",
    "random_nullspace",
    "INLPResult",
    "transfer_accuracy",
]
