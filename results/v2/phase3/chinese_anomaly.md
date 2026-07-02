# Phase 3 addendum — the chinese anomaly (necessary, but only a partial lever)

**Observation.** chinese has a strong LEACE necessity signal (+0.31, Phase 2) yet
its diff-of-means direction carries only 8% of the causal patching effect at the
probe layer (Phase 3, L6). This is a milder version of the lying dissociation
sitting inside the control behavior, so it was investigated rather than waved off.

## What was tested

**1. Neighbouring layers (last-token patch).** Direction-only recovery is not
flat — it rises monotonically with depth while full-residual recovery stays high:

| layer | full-residual | direction-only | dir/full |
|:-----:|:-------------:|:--------------:|:--------:|
| 4 | 0.76 | 0.04 | 0.05 |
| 6 (probe) | 0.79 | 0.08 | 0.10 |
| 8 | 0.87 | 0.15 | 0.17 |
| 10 | 0.98 | 0.25 | 0.26 |

So the diff-of-means direction *does* become a partial lever, but only deeper than
the probe layer, and it never dominates (≤ ~0.25–0.34 vs full ≈ 0.9–1.0).

**2. All-positions patch.** Not well-defined for chinese. Chinese tokenises to
~2× the tokens of equivalent English (14–16 vs 7–9), and there were **0**
equal-length clean/corrupt pairs. Even force-padding English to equal length
would patch non-corresponding positions (a Chinese byte-position ≠ an English
word-position), so cross-script all-positions patching cannot be interpreted.
This is a property of the script pair, not a gap in the method.

## Conclusion — a distinct profile from lying

chinese is **necessary AND fully causal in the residual** (full-residual recovery
≈ 0.9–1.0), but its rank-1 diff-of-means direction is only a **partial causal
lever** that consolidates toward that direction with depth. That is different from
lying, which is readable yet **neither necessary (necessity +0.08, CI∋0) nor
causal (direction-only ≈ 0.00) nor transferable**.

The likely geometry (cf. Phase 6): the language/script feature is causal but lives
in a subspace larger than one direction — full-residual patching captures the
whole subspace, a single direction captures only its projection. So the honest
framing is a **second data point**: "necessary, but only a partial lever through
the diff-of-means direction," not a nuisance to hide. A rank-r (subspace) steering
/ patching intervention would likely close the gap for chinese; it would not for
lying.
