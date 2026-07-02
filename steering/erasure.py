"""Phase 2: a unified linear-erasure interface with three backends.

- inlp  : Iterative Nullspace Projection (v1; kept for comparison). Removes as many
          directions as it takes to push a probe to chance -- often many, which
          perturbs representations non-selectively.
- leace : LEACE (Belrose et al. 2023, via the concept-erasure package). Closed-form,
          removes the minimal (covariance-adjusted) subspace -- rank = classes-1
          (1 for a binary concept). Surgical.
- mp    : Mean Projection. A single rank-1 projection out of the class-mean
          difference direction. Even simpler; also surgical.

Motivation for the swap (arXiv:2506.11673): INLP perturbs representations
non-selectively in amnesic probing, while MP and LEACE are more targeted. The
capability-damage check (perplexity ratio in phase2) makes that concrete.

Each Eraser exposes `apply` (erase activations, np or torch) and `fwd_hooks`
(erase resid_post[layer] in a forward pass), plus `rank_removed` so the random
control can be rank-matched to the eraser actually used.
"""

from __future__ import annotations

import numpy as np
import torch

from .direction import diff_of_means
from .amnesic import fit_inlp, random_nullspace


def _np(X):
    return X.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(X) else np.asarray(X, np.float32)


class Eraser:
    def __init__(self, kind: str, rank_removed: int, P=None, leace=None):
        self.kind = kind
        self.rank_removed = int(rank_removed)
        self.P = None if P is None else np.asarray(P, dtype=np.float32)  # [d,d] linear
        self.leace = leace                                              # LeaceEraser (affine)

    def apply(self, X):
        """Erase activations; returns the same type (np or torch) as the input."""
        is_t = torch.is_tensor(X)
        if self.leace is not None:
            t = X.detach().float() if is_t else torch.as_tensor(_np(X))
            out = self.leace(t)
            return out if is_t else out.numpy()
        out = _np(X) @ self.P
        return torch.as_tensor(out, dtype=X.dtype, device=X.device) if is_t else out

    def fwd_hooks(self, model, layer: int):
        """fwd_hooks list that erases resid_post[layer] during the forward pass."""
        from .model import resid_hook_name, model_device
        dev = model_device(model)
        if self.leace is not None:
            leace = self.leace  # frozen dataclass -> don't mutate; move the activation
            ldev = leace.P.device

            def hook(resid, hook):  # noqa: ARG001
                r = resid.to(device=ldev, dtype=torch.float32)
                return leace(r).to(device=resid.device, dtype=resid.dtype)
        else:
            P = torch.as_tensor(self.P, dtype=torch.float32, device=dev)

            def hook(resid, hook):  # noqa: ARG001
                return (resid.float() @ P).to(resid.dtype)
        return [(resid_hook_name(layer), hook)]


def fit_eraser(kind: str, X, y, seed: int = 0) -> Eraser:
    """Fit an eraser on (X, y). X: [n, d] activations; y: binary labels."""
    Xn = _np(X)
    y = np.asarray(y)
    d = Xn.shape[1]
    if kind == "inlp":
        res = fit_inlp(Xn, y, seed=seed)
        return Eraser("inlp", res.n_directions_removed, P=res.P_total)
    if kind == "mp":
        u = diff_of_means(torch.tensor(Xn[y == 1]), torch.tensor(Xn[y == 0])).numpy()
        P = np.eye(d, dtype=np.float32) - np.outer(u, u)  # project out the mean-diff axis
        return Eraser("mp", 1, P=P)
    if kind == "leace":
        from concept_erasure import LeaceEraser
        e = LeaceEraser.fit(torch.tensor(Xn), torch.tensor(y.astype(np.int64)))
        return Eraser("leace", int(e.proj_left.shape[1]), leace=e)
    raise ValueError(f"unknown eraser kind {kind!r}")


def random_eraser(d: int, rank: int, seed: int = 0) -> Eraser:
    """Rank-matched control: project out `rank` RANDOM orthonormal directions."""
    return Eraser("random", rank, P=random_nullspace(d, rank, seed=seed))
