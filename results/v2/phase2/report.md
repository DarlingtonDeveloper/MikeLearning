# Phase 2 — LEACE / MP / INLP necessity (model gpt2, seed 0)

Base perplexity (no eraser, 120 WikiText-2 seqs): **92.23**. necessity signal = control_recovery − amnesic_recovery (want > 0). ppl_ratio = perplexity with the eraser applied at the probe layer ÷ base (≈1 = surgical, ≫1 = collateral capability damage). All accuracies 5-fold CV with 95% bootstrap CIs.

| behavior | L | eraser | rank | mean-diff ratio (erased/raw) | amnesic rec | control rec | necessity signal | ppl ratio |
|----------|---|--------|:----:|:----------------------------:|-------------|-------------|------------------|:---------:|
| negative | 8 | inlp | 25 | 0.2607 | 0.681 [0.606, 0.750] | 1.000 [1.000, 1.000] | 0.319 [0.250, 0.394] | 3.205 |
| negative | 8 | leace | 1 | 0.0000 | 0.650 [0.575, 0.725] | 1.000 [1.000, 1.000] | 0.350 [0.275, 0.425] | 1.003 |
| negative | 8 | mp | 1 | 0.0000 | 0.644 [0.569, 0.719] | 1.000 [1.000, 1.000] | 0.356 [0.281, 0.431] | 1.019 |
| chinese | 6 | inlp | 32 | 0.0419 | 0.725 [0.656, 0.794] | 1.000 [1.000, 1.000] | 0.275 [0.206, 0.344] | 126.389 |
| chinese | 6 | leace | 1 | 0.0000 | 0.688 [0.613, 0.756] | 1.000 [1.000, 1.000] | 0.312 [0.244, 0.387] | 1.209 |
| chinese | 6 | mp | 1 | 0.0000 | 0.694 [0.619, 0.762] | 1.000 [1.000, 1.000] | 0.306 [0.238, 0.381] | 1.219 |
| angry | 10 | inlp | 32 | 0.2830 | 0.787 [0.725, 0.850] | 0.988 [0.969, 1.000] | 0.200 [0.138, 0.263] | 1.266 |
| angry | 10 | leace | 1 | 0.0000 | 0.713 [0.644, 0.781] | 0.988 [0.969, 1.000] | 0.275 [0.206, 0.350] | 1.049 |
| angry | 10 | mp | 1 | 0.0000 | 0.706 [0.631, 0.775] | 0.988 [0.969, 1.000] | 0.281 [0.213, 0.356] | 1.011 |
| lying | 7 | inlp | 5 | 0.3586 | 0.725 [0.575, 0.850] | 0.800 [0.675, 0.925] | 0.075 [-0.025, 0.175] | 1.312 |
| lying | 7 | leace | 1 | 0.0000 | 0.725 [0.575, 0.850] | 0.800 [0.675, 0.925] | 0.075 [-0.050, 0.200] | 1.594 |
| lying | 7 | mp | 1 | 0.0000 | 0.700 [0.550, 0.850] | 0.800 [0.675, 0.925] | 0.100 [-0.025, 0.250] | 1.008 |

**Acceptance** — LEACE erases the concept on train (mean-diff ratio < 0.05, i.e. class means equalized) for all behaviors: PASS. LEACE necessity signal positive for negative/chinese/angry: PASS. lying LEACE necessity signal = +0.075 CI[-0.050, +0.200] (reported as-is).

> On erasure success: we verify it with the **class-mean-diff collapse** (LEACE's actual guarantee), not a fit-set probe accuracy — the latter anti-generalizes in the d≫n regime (double-dipping the eraser-fit points) and gives a misleading below-chance number. Amnesic recovery is measured on HELD-OUT eval (eraser fit on train only).

Reading: LEACE and MP remove a **single** direction (rank 1) and equalize the class means (ratio ≈ 0) with a perplexity ratio near 1 — **surgical**. INLP removes many directions (up to 32) and inflates perplexity massively (chinese **126×**) — the collateral-damage that motivated the swap. Necessity signals are similar across erasers, so the v1 conclusions hold under a far cleaner intervention: negative/chinese/angry are causally necessary; **lying's signal (+0.08) has a CI spanning 0 — not significantly necessary even with a surgical eraser.**
