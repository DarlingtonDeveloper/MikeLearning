#!/usr/bin/env python
"""Steer generation across a sweep of coefficients -> visible dose-response.

    python scripts/run_steer.py --behavior negative --layer 6 --coeffs 4,8,12,16

Prints the unsteered baseline (coeff 0) plus one generation per coefficient, so
the dose-response is readable in a single output. The direction is the
difference-of-means built from the dataset's pos/neg activations.

Coefficient modes (scale is model/layer-dependent -- there's no universal value):
  --coeff-mode abs   coeffs are absolute magnitudes added to the residual (default)
  --coeff-mode frac  coeffs are FRACTIONS of the layer's mean residual norm, so
                     the same numbers work across layers/models. E.g. on GPT-2
                     layer 6 (resid norm ~200) `--coeff-mode frac --coeffs 0.1,0.2`
                     injects magnitudes ~20 and ~40.
"""

from __future__ import annotations

import argparse

import _common
from _common import parse_coeffs

from steering.config import MODEL_NAME, DEFAULT_LAYER
from steering.model import load_model
from steering.activations import extract, mean_resid_norm
from steering.direction import diff_of_means
from steering.steer import generate
from steering.datasets import load_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--behavior", default="negative")
    ap.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    ap.add_argument("--coeffs", default="4,8,12,16",
                    help="comma-separated; interpreted per --coeff-mode")
    ap.add_argument("--coeff-mode", choices=["abs", "frac"], default="abs",
                    help="abs = raw magnitude; frac = fraction of the layer's mean resid norm")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--prompt", default=None, help="override the steering prompt")
    ap.add_argument("--tokens", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ds = load_dataset(args.behavior)
    coeffs = parse_coeffs(args.coeffs)
    prompt = args.prompt or ds.steer_prompt()

    print(f"model={args.model}  behavior={ds.name}  layer={args.layer}  mode={args.coeff_mode}")
    print(f"prompt: {prompt!r}")
    print(f"notes: {ds.notes}\n")

    model = load_model(args.model)

    # Build the steering direction from the dataset (pos vs neg means).
    n_pos = len(ds.pos_prompts)
    X = extract(model, ds.prompts, args.layer)
    direction = diff_of_means(X[:n_pos], X[n_pos:])

    # Resolve each swept value to an absolute magnitude. In frac mode we scale by
    # the layer's mean residual norm so the dial is layer/model-independent.
    if args.coeff_mode == "frac":
        ref = mean_resid_norm(model, ds.prompts, args.layer)  # cached; free after extract()
        print(f"resid norm @ layer {args.layer} (mean last-token) = {ref:.1f}")
        plan = [(c, c * ref) for c in coeffs]   # (frac, absolute)
    else:
        plan = [(c, c) for c in coeffs]         # (abs, abs)

    def label(shown: float, absolute: float) -> str:
        if args.coeff_mode == "frac":
            return f"[frac {shown:>5g} | mag {absolute:6.1f}]"
        return f"[coeff {shown:>4g}]"

    # coeff 0 first: the honest baseline to compare every steered gen against.
    base = generate(model, prompt, direction, args.layer, coeff=0.0,
                    n=args.tokens, seed=args.seed)
    print(f"[baseline coeff 0] {base}\n")

    for shown, absolute in plan:
        out = generate(model, prompt, direction, args.layer, coeff=absolute,
                       n=args.tokens, seed=args.seed)
        print(f"{label(shown, absolute)} {out}\n")


if __name__ == "__main__":
    main()
