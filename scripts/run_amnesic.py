#!/usr/bin/env python
"""Tier 2 (necessity): amnesic probing via INLP.

    python scripts/run_amnesic.py --behavior negative --layer 5

Linearly erases the concept at `layer` (INLP), then compares a downstream readout
under three conditions on a HELD-OUT eval split:
  baseline           -> no erasure
  amnesic (concept)  -> project out the concept's k directions
  control (random)   -> project out k RANDOM directions (rank-matched)

necessity signal = amnesic_drop - control_drop  (want >> 0): the damage is
specific to erasing THIS concept, not generic capacity loss.
"""

from __future__ import annotations

import argparse

import numpy as np

import _common  # noqa: F401
from sklearn.model_selection import train_test_split

from steering.config import MODEL_NAME, DEFAULT_LAYER
from steering.model import load_model
from steering.activations import extract
from steering.probe import train_probe
from steering.amnesic import fit_inlp, random_nullspace, guarded_extract, guard_fwd_hooks
from steering.datasets import load_dataset


def _recovery(acts, y, seed: int) -> float:
    """Can a FRESH probe recover the concept from these activations? (real_acc)."""
    return train_probe(acts, y, seed=seed).real_acc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--behavior", default="negative")
    ap.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    ap.add_argument("--readout-layer", type=int, default=None,
                    help="where to measure recovery (default = erasure layer; "
                         "set deeper to test whether later layers rebuild the concept)")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--tol-acc", type=float, default=0.55)
    ap.add_argument("--max-iters", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ds = load_dataset(args.behavior)
    model = load_model(args.model)
    readout = args.layer if args.readout_layer is None else args.readout_layer

    prompts = ds.prompts
    y = ds.labels()

    # Hold out an eval split; fit INLP on the fit split only (so erasure must
    # generalize, not memorize the eval points).
    idx = np.arange(len(prompts))
    fit_idx, eval_idx = train_test_split(idx, test_size=0.4, stratify=y, random_state=args.seed)
    fit_prompts = [prompts[i] for i in fit_idx]
    eval_prompts = [prompts[i] for i in eval_idx]
    y_eval = y[eval_idx]

    X_fit = extract(model, fit_prompts, args.layer)
    inlp = fit_inlp(X_fit, y[fit_idx], max_iters=args.max_iters,
                    tol_acc=args.tol_acc, seed=args.seed)
    k = inlp.n_directions_removed
    P_rand = random_nullspace(X_fit.shape[1], k, seed=args.seed)

    # Downstream readout under each condition (amnesic/control applied via hook).
    base_acts = extract(model, eval_prompts, readout)
    amn_acts = guarded_extract(model, eval_prompts, args.layer, inlp.P_total, readout)
    ctl_acts = guarded_extract(model, eval_prompts, args.layer, P_rand, readout)

    base = _recovery(base_acts, y_eval, args.seed)
    amn = _recovery(amn_acts, y_eval, args.seed)
    ctl = _recovery(ctl_acts, y_eval, args.seed)
    amn_drop = base - amn
    ctl_drop = base - ctl
    signal = amn_drop - ctl_drop

    print(f"necessity report (behavior={ds.name}, layer={args.layer}, readout={readout})")
    print(f"  directions removed (to reach chance): k = {k}")
    print(f"  INLP acc trace: {[round(a, 2) for a in inlp.acc_trace]}")
    print(f"  baseline recovery         : {base:.3f}")
    print(f"  amnesic (concept)         : {amn:.3f}   drop = {amn_drop:+.3f}")
    print(f"  control (random, rank {k:>2}) : {ctl:.3f}   drop = {ctl_drop:+.3f}")
    print(f"  necessity signal = amnesic_drop - control_drop = {signal:+.3f}   (want >> 0)")
    if signal < 0.1:
        print("  NOTE: weak necessity signal -- erasure hurts no more than random.")

    # Qualitative: does erasing the concept flatten generation? (sanity, via hook)
    demo = ds.steer_prompt()
    base_gen = model.generate(demo, max_new_tokens=28, do_sample=False, verbose=False)
    with model.hooks(fwd_hooks=guard_fwd_hooks(model, inlp.P_total, args.layer)):
        amn_gen = model.generate(demo, max_new_tokens=28, do_sample=False, verbose=False)
    print(f"\n  generation @ {demo!r}")
    print(f"    baseline: {base_gen}")
    print(f"    amnesic : {amn_gen}")


if __name__ == "__main__":
    main()
