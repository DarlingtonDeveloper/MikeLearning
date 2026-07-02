"""Shared evaluation helpers for v2 phases (probe recovery with per-example output)."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _np(X) -> np.ndarray:
    return X.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(X) else np.asarray(X, np.float32)


def cv_probe_correct(X, y, seed: int = 0, folds: int = 5, scale: bool = True) -> np.ndarray:
    """5-fold out-of-fold per-example correctness (0/1) for a linear probe.
    Feed to `bootstrap_ci` for an accuracy CI, or `diff_ci` for a paired gap CI.

    scale=False drops the StandardScaler: use it when probing ERASER-fit data,
    where the erased direction has ~0 variance and scaling would divide by ~0 and
    amplify numerical noise into a spurious (anti-)signal.
    """
    Xn = _np(X)
    y = np.asarray(y)
    n_splits = min(folds, int(np.bincount(y).min()))
    n_splits = max(2, n_splits)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)) if scale \
        else LogisticRegression(max_iter=2000)
    pred = cross_val_predict(clf, Xn, y, cv=skf)
    return (pred == y).astype(float)
