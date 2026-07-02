# Phase 1 — lying length confound (layer 7, seed 0, model gpt2)

Length-matched set: **70 pairs**, max token-count diff = **1** (≥ original 50).

All accuracies are 5-fold cross-validated out-of-fold accuracy with 95% bootstrap CIs (10k resamples over examples). `gap_cv` is `train_probe`'s CV gap.

> **Premise correction (surfaced, not hidden).** The v2 spec cites "lying length leakage 0.72". That 0.72 was actually the probe↔diff-of-means **cosine**, mis-transcribed into the leakage cell of an earlier summary table. Lying's true char-length leakage is ~0.46 (already at chance) — it was never length-confounded. Phase 1 therefore *confirms* rather than *fixes* that, and still delivers a length-matched dataset + a two-method robustness check.

| setup | n | selectivity gap (95% CI) | gap_cv | char-leak acc (95% CI) | tok-leak acc | cos(probe, diff-means) |
|-------|---|--------------------------|--------|------------------------|--------------|------------------------|
| v1 original (unmatched) | 100 | 0.470 [0.360, 0.570] | 0.470 | 0.460 [0.360, 0.560] | 0.420 | 0.723 |
| **v2 length-matched** | 140 | 0.386 [0.286, 0.479] | 0.386 | **0.450 [0.364, 0.529]** | 0.421 | 0.616 |
| v2 length-regressed reps | 100 | 0.440 [0.330, 0.550] | — | (length removed) | — | — |

**Acceptance — char length-leakage on v2 length-matched = 0.450 [0.364, 0.529] → target [0.45, 0.58]: PASS.** (v1 original char-leak was already 0.460 — at chance.)

Reading: the selectivity gap is statistically unchanged across all three setups (v1 / length-matched / length-regressed — overlapping CIs, each excluding 0), so lying T1 does **not** depend on sentence length by either route (matching the confound out of the data, or regressing it out of the representations). Note the probe↔diff-means cosine drops from 0.72 (v1) to ~0.62 on the length-matched set — the length-matched wrong cities give a slightly less axis-aligned probe, but the gap itself holds.
