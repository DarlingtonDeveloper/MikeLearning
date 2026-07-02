#!/usr/bin/env python
"""Tier 3b (de-confounding): cross-distribution transfer.

    python scripts/run_transfer.py --behavior negative --layer 5 \
        --train-domain reviews --test-domain social

Train the probe/direction on one domain's phrasing, evaluate on a lexically
dissimilar domain. A concept-reading probe TRANSFERS; a vocabulary-reading probe
COLLAPSES. Also reports the cosine between the difference-of-means direction fit
on A vs B -- high cosine = the same underlying direction across surface forms.

This is also how 3a runs: --test-domain neutral (train on normal, test on the
lexically-controlled split).
"""

from __future__ import annotations

import argparse

import _common  # noqa: F401

from steering.config import MODEL_NAME, DEFAULT_LAYER
from steering.model import load_model
from steering.activations import extract
from steering.direction import diff_of_means, compare_directions
from steering.deconfound import transfer_accuracy
from steering.datasets import load_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--behavior", default="negative")
    ap.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    ap.add_argument("--train-domain", default=None)
    ap.add_argument("--test-domain", default=None)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ds = load_dataset(args.behavior)
    doms = list(ds.domains)
    train_domain = args.train_domain or (doms[0] if doms else "main")
    test_domain = args.test_domain or (doms[1] if len(doms) >= 2 else "neutral")

    try:
        train_prompts, y_train = ds.split(train_domain)
        test_prompts, y_test = ds.split(test_domain)
        posA, negA = ds.get_split(train_domain)
        posB, negB = ds.get_split(test_domain)
    except (ValueError, AssertionError) as e:
        print(f"error: {e}")
        print(f"available splits for {ds.name}: {ds.available_splits()}")
        return

    model = load_model(args.model)
    L = args.layer

    Xtr = extract(model, train_prompts, L)
    Xte = extract(model, test_prompts, L)
    res = transfer_accuracy(Xtr, y_train, Xte, y_test, seed=args.seed)

    dA = diff_of_means(extract(model, posA, L), extract(model, negA, L))
    dB = diff_of_means(extract(model, posB, L), extract(model, negB, L))
    cos = compare_directions(dA, dB)

    print(f"transfer report (behavior={ds.name}, layer={L})")
    print(f"  train domain '{train_domain}'  (n={len(train_prompts)})")
    print(f"  test  domain '{test_domain}'   (n={len(test_prompts)})")
    print(f"  in-domain acc (train, CV) : {res['train_domain_acc']:.3f}")
    print(f"  transfer acc  (-> test)   : {res['transfer_acc']:.3f}")
    print(f"  transfer drop             : {res['train_domain_acc'] - res['transfer_acc']:+.3f}")
    print(f"  cos(direction_A, direction_B) : {cos:+.3f}   (1.0 = same concept axis)")
    if res["transfer_acc"] < 0.65:
        print("  -> weak transfer: the probe may be reading surface vocabulary, not the concept.")
    elif cos > 0.5:
        print("  -> transfers with an aligned direction: evidence it reads the concept.")


if __name__ == "__main__":
    main()
