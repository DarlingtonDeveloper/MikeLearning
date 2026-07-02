"""Tier 2 (necessity): amnesic probing via Iterative Nullspace Projection (INLP).

Necessity is the flip side of sufficiency (steering): instead of *adding* the
concept direction and watching behavior shift, we *linearly erase* the concept
from the activations and watch a downstream readout degrade -- and, crucially,
degrade MORE than a rank-matched random erasure. That difference is the necessity
signal, exactly analogous to selectivity = real_acc - control_acc.

References:
  - INLP: Ravfogel et al. 2020 ("Null It Out").
  - Amnesic probing: Elazar et al. 2020.

LIMITATION (state it, don't hide it): erasure is LINEAR. INLP removes the
linearly-decodable component of the concept; nonlinear traces may remain. A clean
necessity signal is evidence the concept is linearly used, not proof it is gone
in every sense.

`fit_inlp` and `apply_guard` are PURE functions of activations + labels (like
`train_probe` / `diff_of_means`), so the consolidation experiment can call them on
any model state. `n_directions_removed` is itself a consolidation signal: a
concept living in ~1 direction (few removals to reach chance) vs many.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


@dataclass
class INLPResult:
    P_total: np.ndarray          # [d, d] projection; apply as X @ P_total
    n_directions_removed: int    # how many directions to push the probe to chance
    acc_trace: list[float]       # probe test-acc before each removal (last <= tol)


def _to_numpy(X) -> np.ndarray:
    if isinstance(X, torch.Tensor):
        return X.detach().to("cpu").float().numpy()
    return np.asarray(X, dtype=np.float32)


def fit_inlp(X, y, max_iters: int = 32, tol_acc: float = 0.55, seed: int = 0) -> INLPResult:
    """Iteratively remove the linear concept direction until a probe can't beat
    tol_acc (≈ chance). Returns the accumulated nullspace projection.

    Each iteration: fit a linear probe on the *current* (already-projected)
    activations; if its held-out accuracy <= tol_acc, stop; else nullspace the
    probe's unit weight direction (P = I - ŵŵᵀ) and accumulate.
    """
    Xn = _to_numpy(X)
    y = np.asarray(y).astype(int)
    d = Xn.shape[1]

    # One fixed split so the accuracy trace is comparable across iterations.
    Xtr, Xte, ytr, yte = train_test_split(
        Xn, y, test_size=0.3, stratify=y, random_state=seed
    )

    P_total = np.eye(d, dtype=np.float32)
    Ptr, Pte = Xtr.copy(), Xte.copy()
    acc_trace: list[float] = []
    removed = 0

    for _ in range(max_iters):
        clf = LogisticRegression(max_iter=1000)
        clf.fit(Ptr, ytr)
        acc = float(clf.score(Pte, yte))
        acc_trace.append(acc)
        if acc <= tol_acc:
            break
        w = clf.coef_.reshape(-1).astype(np.float32)
        w = w / (np.linalg.norm(w) + 1e-9)
        P = np.eye(d, dtype=np.float32) - np.outer(w, w)  # nullspace of ŵ
        P_total = (P_total @ P).astype(np.float32)
        Ptr = Ptr @ P
        Pte = Pte @ P
        removed += 1

    return INLPResult(P_total=P_total, n_directions_removed=removed, acc_trace=acc_trace)


def apply_guard(resid, P_total):
    """Guarded ('amnesic') activations: resid @ P_total, with the concept scrubbed.
    Pure; works on numpy arrays or torch tensors (matching device/dtype)."""
    if isinstance(resid, torch.Tensor):
        P = torch.as_tensor(P_total, dtype=resid.dtype, device=resid.device)
        return resid @ P
    return _to_numpy(resid) @ np.asarray(P_total, dtype=np.float32)


def random_nullspace(d: int, k: int, seed: int = 0) -> np.ndarray:
    """Rank-matched CONTROL: project out k RANDOM orthonormal directions. If this
    hurts as much as the targeted erasure, the damage is generic capacity loss,
    not concept removal -- so this is the number the necessity signal subtracts."""
    if k <= 0:
        return np.eye(d, dtype=np.float32)
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, k)).astype(np.float32)
    Q, _ = np.linalg.qr(A)                    # d x k orthonormal columns
    return (np.eye(d, dtype=np.float32) - Q @ Q.T).astype(np.float32)


# ---- model-dependent helpers (not pure; mirror steer.py's hook helpers) -----

def guard_fwd_hooks(model, P_total, layer: int):
    """fwd_hooks list that projects resid_post[layer] through P_total in the
    forward pass -- amnesic erasure applied causally, like steering's hook."""
    from .model import resid_hook_name, model_device

    P = torch.as_tensor(P_total, dtype=torch.float32, device=model_device(model))

    def hook(resid, hook):  # noqa: ARG001
        return resid @ P.to(resid.dtype)

    return [(resid_hook_name(layer), hook)]


@torch.no_grad()
def guarded_extract(model, prompts, layer: int, P_total, readout_layer=None):
    """Run each prompt with the guard applied at `layer`, read the last-token
    residual at `readout_layer` (default = `layer`). This is amnesic probing done
    causally (via hook), and it supports DOWNSTREAM readout to test whether later
    layers reconstruct the erased concept. names_filter keeps it to one hook."""
    from .model import resid_hook_name

    readout_layer = layer if readout_layer is None else readout_layer
    name = resid_hook_name(readout_layer)
    hooks = guard_fwd_hooks(model, P_total, layer)
    rows = []
    with model.hooks(fwd_hooks=hooks):
        for p in prompts:
            _, cache = model.run_with_cache(p, names_filter=name, return_type=None)
            rows.append(cache[name][0, -1].detach().to("cpu").float())
    return torch.stack(rows, dim=0)
