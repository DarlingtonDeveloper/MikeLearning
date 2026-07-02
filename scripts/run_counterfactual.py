#!/usr/bin/env python
"""Tier 3c (de-confounding): counterfactual minimal pairs.

    python scripts/run_counterfactual.py --behavior negative --layer 5

Probe accuracy on near-identical pairs that flip ONLY the concept (one/few token
edits, surface form held constant). Strong performance here is the strictest
single-dataset evidence the probe tracks the concept and not incidental form.

Reports two numbers:
  - CV accuracy on the counterfactual set alone (can it separate the hard pairs?).
  - train-on-main -> test-on-counterfactual (does the *main* probe survive the
    minimal-pair stress test?).
"""

from __future__ import annotations

import argparse

import _common  # noqa: F401

from steering.config import MODEL_NAME, DEFAULT_LAYER
from steering.model import load_model
from steering.activations import extract
from steering.probe import train_probe
from steering.deconfound import transfer_accuracy
from steering.datasets import load_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--behavior", default="negative")
    ap.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ds = load_dataset(args.behavior)
    if "counterfactual" not in ds.available_splits():
        print(f"{ds.name} has no counterfactual split. Available: {ds.available_splits()}")
        return

    model = load_model(args.model)
    L = args.layer

    cf_prompts, y_cf = ds.split("counterfactual")
    Xcf = extract(model, cf_prompts, L)
    rep = train_probe(Xcf, y_cf, seed=args.seed)

    main_prompts, y_main = ds.split("main")
    Xmain = extract(model, main_prompts, L)
    res = transfer_accuracy(Xmain, y_main, Xcf, y_cf, seed=args.seed)

    print(f"counterfactual report (behavior={ds.name}, layer={L}, n_pairs={len(cf_prompts)//2})")
    print(f"  CV accuracy on counterfactual set : {rep.real_acc:.3f}  (gap {rep.gap:+.3f})")
    print(f"  main-probe -> counterfactual      : {res['transfer_acc']:.3f}")
    if rep.real_acc >= 0.8 and res["transfer_acc"] >= 0.7:
        print("  -> holds on minimal pairs: strong evidence the probe tracks the concept.")
    else:
        print("  -> struggles on minimal pairs: the probe may be leaning on surface form.")


if __name__ == "__main__":
    main()
