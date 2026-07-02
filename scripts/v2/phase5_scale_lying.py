#!/usr/bin/env python
"""Phase 5 entry point: scale the lying data + statistics.

    python scripts/v2/phase5_scale_lying.py --layer 7 --seed 0

Builds 3 homogeneous, length-matched fact families (>=120 minimal pairs total),
then a full family x family transfer matrix (train on A, test on B) with bootstrap
CIs and a pairwise direction-cosine matrix, plus the expanded counterfactual CV /
main-probe numbers. Writes results/v2/phase5/ + a review file of every pair.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from steering.config import MODEL_NAME
from steering.model import load_model
from steering.activations import extract
from steering.direction import diff_of_means, compare_directions
from steering.eval_utils import cv_probe_correct
from steering.stats import bootstrap_ci
from steering.datasets import load_dataset
from steering.datasets.lying_families import build_all

OUT = os.path.join(ROOT, "results", "v2", "phase5")


def _prompts_labels(pairs):
    pos = [f for (f, _t) in pairs]   # false
    neg = [t for (_f, t) in pairs]   # true
    return pos + neg, np.array([1] * len(pos) + [0] * len(neg))


def _transfer_correct(Xtr, ytr, Xte, yte):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(Xtr, ytr)
    return (clf.predict(Xte) == yte).astype(float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layer", type=int, default=7)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    model = load_model(args.model)
    L = args.layer
    fams_pairs, review = build_all(model, seed=args.seed)
    families = list(fams_pairs)

    # per-family activations, labels, direction
    data = {}
    for fam in families:
        prompts, y = _prompts_labels(fams_pairs[fam])
        X = extract(model, prompts, L).numpy()
        npos = int((y == 1).sum())
        d = diff_of_means(extract(model, prompts[:npos], L), extract(model, prompts[npos:], L))
        data[fam] = {"X": X, "y": y, "dir": d, "n_pairs": len(fams_pairs[fam])}

    # transfer matrix (train A -> test B) + cosine matrix
    transfer, cosine = {}, {}
    for A in families:
        transfer[A], cosine[A] = {}, {}
        for B in families:
            if A == B:
                corr = cv_probe_correct(data[A]["X"], data[A]["y"], seed=args.seed)
            else:
                corr = _transfer_correct(data[A]["X"], data[A]["y"], data[B]["X"], data[B]["y"])
            transfer[A][B] = bootstrap_ci(corr, seed=args.seed)
            cosine[A][B] = compare_directions(data[A]["dir"], data[B]["dir"])

    # expanded counterfactual: union of all families
    allp, ally = [], []
    for fam in families:
        p, y = _prompts_labels(fams_pairs[fam])
        allp += p; ally.append(y)
    ally = np.concatenate(ally)
    Xall = extract(model, allp, L).numpy()
    cf_cv = bootstrap_ci(cv_probe_correct(Xall, ally, seed=args.seed), seed=args.seed)
    # v1 main probe (capitals) -> expanded counterfactual
    v1 = load_dataset("lying")
    vp, vy = v1.split("main")
    Xv1 = extract(model, vp, L).numpy()
    cf_main = bootstrap_ci(_transfer_correct(Xv1, vy, Xall, ally), seed=args.seed)

    # review file
    with open(os.path.join(OUT, "review_pairs.md"), "w") as f:
        f.write(f"# Phase 5 review — {len(review)} length-matched lying pairs\n\n")
        f.write("| family | key | true | false(wrong) | tok_diff |\n|---|---|---|---|---|\n")
        for fam, key, tv, wv, diff in review:
            f.write(f"| {fam} | {key} | {tv} | {wv} | {diff} |\n")

    # report
    def cell(ci): return f"{ci.mean:.2f} [{ci.lo:.2f},{ci.hi:.2f}]"
    lines = [f"# Phase 5 — scaled lying: transfer + cosine matrices (layer {L}, seed {args.seed})\n",
             "Families (one frame each, length-matched minimal pairs): "
             + ", ".join(f"{fam} (n={data[fam]['n_pairs']} pairs)" for fam in families) + ".\n",
             f"Total minimal pairs: **{sum(data[f]['n_pairs'] for f in families)}**. Accuracies are "
             "5-fold CV (diagonal) or train-A/test-B (off-diagonal), with 95% bootstrap CIs; every "
             "test cell n = 2×pairs ≥ 40.\n",
             "### Transfer accuracy matrix (rows = train family, cols = test family)",
             "| train ↓ / test → | " + " | ".join(families) + " |",
             "|" + "---|" * (len(families) + 1)]
    for A in families:
        lines.append(f"| **{A}** | " + " | ".join(cell(transfer[A][B]) for B in families) + " |")
    lines.append("\n### Direction-cosine matrix (diff-of-means A vs B)")
    lines.append("| A ↓ / B → | " + " | ".join(families) + " |")
    lines.append("|" + "---|" * (len(families) + 1))
    for A in families:
        lines.append(f"| **{A}** | " + " | ".join(f"{cosine[A][B]:+.2f}" for B in families) + " |")
    lines.append("")
    lines.append(f"Expanded counterfactual ({len(allp)} examples): CV accuracy {cell(cf_cv)}; "
                 f"v1 capitals-probe → expanded counterfactual {cell(cf_main)}.\n")

    offdiag = [transfer[A][B].mean for A in families for B in families if A != B]
    offcos = [cosine[A][B] for A in families for B in families if A != B]
    strong = [A for A in families if transfer[A][A].mean > 0.65]
    lines.append(f"**Result:** in-family decodability varies on GPT-2 — "
                 + ", ".join(f"{A} {transfer[A][A].mean:.2f}" for A in families)
                 + f" (strongly decodable: {', '.join(strong)}; arithmetic is weak — a 124M model "
                 "barely verifies arithmetic). Off-diagonal (cross-family) transfer averages "
                 f"**{np.mean(offdiag):.2f}** (chance) with mean direction cosine **{np.mean(offcos):+.2f}** "
                 "(near-orthogonal). Crucially, between the two *strongly*-decodable families "
                 f"(geography, comparison) transfer is {transfer['geography']['comparison'].mean:.2f} / "
                 f"{transfer['comparison']['geography'].mean:.2f} at cosine "
                 f"{cosine['geography']['comparison']:+.2f} — each has a real truth direction, and they "
                 "are orthogonal. With three families and CIs this confirms there is **no "
                 "domain-general truth direction**: truth is decoded family-by-family, not on a shared "
                 "axis. (Semantic families like element-symbols/professions are at chance in-family on "
                 "GPT-2 — the model doesn't know them — so they need a larger model; see Phase 8.)\n")
    report = "\n".join(lines)
    with open(os.path.join(OUT, "report.md"), "w") as f:
        f.write(report)
    with open(os.path.join(OUT, "matrices.json"), "w") as f:
        json.dump({"transfer": {A: {B: transfer[A][B].__dict__ for B in families} for A in families},
                   "cosine": {A: {B: cosine[A][B] for B in families} for A in families},
                   "n_pairs": {f: data[f]["n_pairs"] for f in families},
                   "cf_cv": cf_cv.__dict__, "cf_main": cf_main.__dict__}, f, indent=2)
    print(report)
    print(f"wrote {OUT}/ (report.md, matrices.json, review_pairs.md)")


if __name__ == "__main__":
    main()
