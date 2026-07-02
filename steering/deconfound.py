"""Tier 3 (de-confounding): is the probe reading the CONCEPT or the VOCABULARY?

A probe can pass Tier 1 (decodable) and Tier 2 (causally used) while still being
keyed on surface tokens correlated with the concept ("terrible/awful" for
sentiment) rather than the concept itself. The checks:

  3a. neutral-vocab: train on the normal split, test on a lexically-controlled
      split (concept flips, giveaway words removed). Big drop = vocabulary probe.
  3b. cross-distribution transfer: train direction/probe on domain A phrasing,
      test on lexically dissimilar domain B. Concept probes transfer; vocabulary
      probes collapse. Also compare the direction fit on A vs B (cosine).
  3c. counterfactual minimal pairs: probe accuracy on near-identical pairs that
      flip only the concept -- the strictest single-dataset evidence.

`transfer_accuracy` is a PURE function of activations + labels, so the
consolidation experiment can ask "did transfer improve after finetuning?".
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .probe import train_probe


def _to_numpy(X) -> np.ndarray:
    if isinstance(X, torch.Tensor):
        return X.detach().to("cpu").float().numpy()
    return np.asarray(X, dtype=np.float32)


def transfer_accuracy(X_train, y_train, X_test, y_test, seed: int = 0) -> dict:
    """Fit a probe on domain A, evaluate on domain B.

    Returns {train_domain_acc, transfer_acc}. train_domain_acc is cross-validated
    within A (honest in-domain number); transfer_acc is the A-fit probe scored on
    B. A big gap => the probe leaned on A's surface form, not the concept.
    """
    Xtr, Xte = _to_numpy(X_train), _to_numpy(X_test)
    ytr, yte = np.asarray(y_train).astype(int), np.asarray(y_test).astype(int)

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(Xtr, ytr)
    return {
        "train_domain_acc": train_probe(Xtr, ytr, seed=seed).real_acc,
        "transfer_acc": float(clf.score(Xte, yte)),
    }
