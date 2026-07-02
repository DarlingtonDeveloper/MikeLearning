#!/usr/bin/env python
"""Train the probe for one behavior at one layer and print the selectivity report.

    python scripts/run_probe.py --behavior negative --layer 6

Prints real acc, control acc (~0.5), the gap, a WARN if gap < 0.3, and the
length-leakage diagnostic (should be near chance if pairs are matched).
"""

from __future__ import annotations

import argparse

import _common  # noqa: F401  (path bootstrap)

from steering.config import MODEL_NAME, DEFAULT_LAYER
from steering.model import load_model
from steering.activations import extract
from steering.probe import train_probe, length_leakage
from steering.direction import diff_of_means, compare_directions
from steering.datasets import load_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--behavior", default="negative")
    ap.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ds = load_dataset(args.behavior)
    print(f"model={args.model}  behavior={ds.name}  layer={args.layer}")
    print(f"notes: {ds.notes}\n")

    model = load_model(args.model)
    X = extract(model, ds.prompts, args.layer)
    y = ds.labels()

    report = train_probe(X, y, seed=args.seed)
    print("PROBE (selectivity = real - control):")
    print("  " + report.summary())
    if not report.is_selective():
        print("  WARN: gap < 0.3 -- concept is weak/not linearly separable at this layer.")

    # Leakage guard: probe on prompt length alone should be near chance.
    leak = length_leakage(ds.prompts, y, seed=args.seed)
    print(f"\nLEAKAGE DIAGNOSTIC (length-only probe, want ~0.5): acc={leak:.3f}")
    if leak > 0.7:
        print("  WARN: length alone predicts the label -- pairs may be length-confounded.")

    # Sanity: the probe weight direction should broadly agree with diff-of-means.
    n_pos = len(ds.pos_prompts)
    direction = diff_of_means(X[:n_pos], X[n_pos:])
    cos = compare_directions(report.weight_dir, direction)
    print(f"\ncos(probe_weight_dir, diff_of_means) = {cos:.3f}  "
          f"(agreement between the two direction estimates)")


if __name__ == "__main__":
    main()
