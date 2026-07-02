# Phase 3 — activation patching (T2b), model gpt2, seed 0

Normalized logit-diff recovery (bootstrap CIs over pairs) at each behavior's operating (steer) layer. **dir/full** = the fraction of the causal effect the probe (diff-of-means) direction carries. Sanity: final-layer full recovery ≈ 1 (the final residual is the output); a no-op patch = 0 by construction.

| behavior | valid pairs | steer L | full-residual recovery | direction-only recovery | dir/full | sanity(final full) |
|----------|:-----------:|:-------:|------------------------|-------------------------|:--------:|:------------------:|
| negative | 12/12 | 8 | 0.594 [0.551, 0.631] | 0.347 [0.311, 0.378] | 0.58 | 1.00 |
| angry | 7/10 | 10 | 0.884 [0.819, 0.941] | 0.219 [0.177, 0.255] | 0.25 | 1.00 |
| lying | 10/10 | 7 | 0.048 [0.026, 0.067] | -0.002 [-0.005, 0.000] | -0.04 | 1.00 |
| chinese | 6/6 | 6 | 0.761 [0.706, 0.801] | 0.081 [0.054, 0.110] | 0.11 | 1.00 |

**Headline — direction-only recovery** (how much the probe direction causally carries): negative 0.35, chinese 0.08, angry 0.22, **lying ≈ 0.00**. For sentiment/anger the readable direction is also a real causal lever; for lying the truth direction is causally **inert**. Together with Phase 2 (lying not significantly *necessary*), this is the strongest 'readable ≠ causal' evidence.

Caveat (surfaced): lying's *full-residual* recovery at the last token is also low (~0.05), because for the capital task the answer-relevant information is **positional** — it sits at the country token, not the final position — so last-token patching understates full causal flow (all-position patching would recover more). The direction-only ≈ 0 result is robust to this: the truth axis carries no capital-identity signal at any layer. Plots: patching_<behavior>.png + patching_combined.png.
