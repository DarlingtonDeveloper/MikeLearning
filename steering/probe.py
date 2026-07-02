"""Linear probe as a *selectivity gate*, not a classifier you keep.

The number that matters is the gap between a probe trained on real labels and
the same probe trained on shuffled labels (Hewitt & Liang's control task). A
high real accuracy with a high control accuracy means the probe is powerful
enough to fit noise -- that's a NULL result, and `gap` surfaces it.

`train_probe` is a pure function of (activations, labels): no model, no globals.
That's the seam the consolidation experiment reuses -- call it on model_before
and model_after activations and diff the reports.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class ProbeReport:
    real_acc: float      # CV accuracy on true labels
    control_acc: float   # CV accuracy on shuffled labels (should be ~chance)
    gap: float           # real_acc - control_acc; THE selectivity number
    weight_dir: torch.Tensor  # unit probe direction [d_model], on CPU
    n: int               # number of examples

    def is_selective(self, threshold: float = 0.3) -> bool:
        return self.gap >= threshold

    def summary(self) -> str:
        flag = "" if self.is_selective() else "   <-- WARN: gap < 0.3, weak/null"
        return (
            f"n={self.n}  real_acc={self.real_acc:.3f}  "
            f"control_acc={self.control_acc:.3f}  gap={self.gap:.3f}{flag}"
        )


def _to_numpy(X: torch.Tensor) -> np.ndarray:
    # Detach before handing to sklearn -- sklearn can't consume a grad tensor.
    if isinstance(X, torch.Tensor):
        return X.detach().to("cpu").float().numpy()
    return np.asarray(X, dtype=np.float32)


def _cv_accuracy(X: np.ndarray, y: np.ndarray, seed: int) -> float:
    n_splits = min(5, int(np.bincount(y).min()))  # can't have more folds than the smallest class
    n_splits = max(2, n_splits)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0),
    )
    scores = cross_val_score(clf, X, y, cv=skf, scoring="accuracy")
    return float(scores.mean())


def train_probe(X: torch.Tensor, y, seed: int = 0) -> ProbeReport:
    """Train the probe on real and on shuffled labels; report the gap.

    X: [n, d_model] activations. y: length-n binary labels (1=pos, 0=neg).
    Cross-validated so a ~40-example dataset gives a stable number.
    """
    Xn = _to_numpy(X)
    y = np.asarray(y).astype(int)
    assert Xn.shape[0] == y.shape[0], "X and y length mismatch"
    assert set(np.unique(y)).issubset({0, 1}), "labels must be binary 0/1"

    real_acc = _cv_accuracy(Xn, y, seed)

    # Control task: permute labels so any structure the probe finds is spurious.
    # A probe that still scores well here is fitting noise, not the concept.
    rng = np.random.default_rng(seed)
    y_shuf = rng.permutation(y)
    control_acc = _cv_accuracy(Xn, y_shuf, seed)

    # Probe direction: fit once on all data, unit-normalize the weight vector.
    # This is an *alternative* concept direction to diff_of_means; compare them
    # with compare_directions() to sanity-check they agree.
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    clf.fit(Xn, y)
    w = clf.named_steps["logisticregression"].coef_.reshape(-1)
    w = torch.from_numpy(w).float()
    weight_dir = w / (w.norm() + 1e-8)

    return ProbeReport(
        real_acc=real_acc,
        control_acc=control_acc,
        gap=real_acc - control_acc,
        weight_dir=weight_dir,
        n=int(Xn.shape[0]),
    )


def length_leakage(prompts: list[str], y, seed: int = 0) -> float:
    """Leakage diagnostic: can prompt *length* alone predict the label?

    If contrast pairs are matched in length, this should sit near chance. A high
    number means the probe upstream may be reading length/topic, not the concept.
    Returns CV accuracy of a probe on the single 'character length' feature.
    """
    lengths = np.array([[len(p)] for p in prompts], dtype=np.float32)
    return _cv_accuracy(lengths, np.asarray(y).astype(int), seed)
