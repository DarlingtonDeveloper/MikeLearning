#!/usr/bin/env python
"""Sweep the probe gap across all layers, plot it, and report the best layer.

    python scripts/sweep_layers.py --behavior negative

Produces gap_vs_layer.png and prints the best layer by selectivity gap. Use it
to pick a layer for run_steer.py -- but remember the best *probe* layer is a
starting point for steering, not a guarantee (probe-able != best to push).
"""

from __future__ import annotations

import argparse

import _common

import matplotlib
matplotlib.use("Agg")  # headless: save PNG, never open a window
import matplotlib.pyplot as plt

from steering.config import MODEL_NAME
from steering.model import load_model, n_layers
from steering.activations import extract
from steering.probe import train_probe
from steering.datasets import load_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--behavior", default="negative")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--out", default="gap_vs_layer.png")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ds = load_dataset(args.behavior)
    model = load_model(args.model)
    y = ds.labels()

    layers = list(range(n_layers(model)))
    gaps, reals, controls = [], [], []
    for L in layers:
        X = extract(model, ds.prompts, L)
        rep = train_probe(X, y, seed=args.seed)
        gaps.append(rep.gap)
        reals.append(rep.real_acc)
        controls.append(rep.control_acc)
        print(f"layer {L:2d}: {rep.summary()}")

    best = max(layers, key=lambda L: gaps[L])
    print(f"\nBEST LAYER by gap: {best}  (gap={gaps[best]:.3f})")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(layers, reals, "o-", label="real acc", color="tab:blue")
    ax.plot(layers, controls, "s--", label="control acc", color="tab:gray")
    ax.plot(layers, gaps, "^-", label="gap (selectivity)", color="tab:red")
    ax.axhline(0.5, color="black", lw=0.6, alpha=0.4)
    ax.axhline(0.3, color="tab:red", lw=0.6, ls=":", alpha=0.5)
    ax.scatter([best], [gaps[best]], s=120, facecolors="none",
               edgecolors="tab:red", zorder=5, label=f"best (L{best})")
    ax.set_xlabel("layer")
    ax.set_ylabel("accuracy / gap")
    ax.set_title(f"Probe selectivity vs layer -- {ds.name} ({args.model})")
    ax.set_xticks(layers)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
