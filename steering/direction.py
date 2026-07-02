"""Steering direction = difference of class means (unit vector).

The probe answers *whether* the concept is linear; this is *the thing we push*.
Difference-of-means is deliberately simple and, unlike the probe weight vector,
doesn't depend on a regularizer -- it's the honest "which way is pos vs neg in
activation space" direction. The scalar coefficient at steer time carries all
the magnitude; this vector is always unit length.

Pure function of activations (no model) -- reusable across model_before /
model_after for the consolidation experiment.
"""

from __future__ import annotations

import torch


def diff_of_means(pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
    """Unit direction pointing from the neg mean toward the pos mean.

    pos: [n_pos, d_model], neg: [n_neg, d_model]. Returns [d_model], unit norm,
    on CPU/detached. Adding +coeff*this to the residual pushes toward `pos`.
    """
    assert pos.ndim == 2 and neg.ndim == 2, "expected [n, d_model] tensors"
    assert pos.shape[1] == neg.shape[1], "pos/neg d_model mismatch"
    pos = pos.detach().float()
    neg = neg.detach().float()
    d = pos.mean(dim=0) - neg.mean(dim=0)
    norm = d.norm()
    assert norm > 0, "pos and neg means are identical; no direction"
    return d / norm


def compare_directions(d1: torch.Tensor, d2: torch.Tensor) -> float:
    """Cosine similarity between two directions, in [-1, 1].

    The consolidation experiment's payoff metric: does the concept direction
    from model_before line up with the one from model_after (did the
    representation collapse toward a single axis)? Also useful now to check the
    probe weight_dir agrees with the diff_of_means direction.
    """
    a = d1.detach().float().reshape(-1)
    b = d2.detach().float().reshape(-1)
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-8))
