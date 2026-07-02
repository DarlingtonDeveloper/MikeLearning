# Phase 5 — scaled lying: transfer + cosine matrices (layer 7, seed 0)

Families (one frame each, length-matched minimal pairs): geography (n=70 pairs), comparison (n=40 pairs), arithmetic (n=40 pairs).

Total minimal pairs: **150**. Accuracies are 5-fold CV (diagonal) or train-A/test-B (off-diagonal), with 95% bootstrap CIs; every test cell n = 2×pairs ≥ 40.

### Transfer accuracy matrix (rows = train family, cols = test family)
| train ↓ / test → | geography | comparison | arithmetic |
|---|---|---|---|
| **geography** | 0.89 [0.84,0.94] | 0.44 [0.33,0.55] | 0.50 [0.39,0.61] |
| **comparison** | 0.50 [0.41,0.58] | 0.75 [0.65,0.84] | 0.50 [0.39,0.61] |
| **arithmetic** | 0.58 [0.50,0.66] | 0.53 [0.41,0.64] | 0.53 [0.41,0.64] |

### Direction-cosine matrix (diff-of-means A vs B)
| A ↓ / B → | geography | comparison | arithmetic |
|---|---|---|---|
| **geography** | +1.00 | +0.03 | +0.04 |
| **comparison** | +0.03 | +1.00 | +0.12 |
| **arithmetic** | +0.04 | +0.12 | +1.00 |

Expanded counterfactual (300 examples): CV accuracy 0.75 [0.70,0.80]; v1 capitals-probe → expanded counterfactual 0.71 [0.66,0.76].

**Result:** in-family decodability varies on GPT-2 — geography 0.89, comparison 0.75, arithmetic 0.53 (strongly decodable: geography, comparison; arithmetic is weak — a 124M model barely verifies arithmetic). Off-diagonal (cross-family) transfer averages **0.51** (chance) with mean direction cosine **+0.06** (near-orthogonal). Crucially, between the two *strongly*-decodable families (geography, comparison) transfer is 0.44 / 0.50 at cosine +0.03 — each has a real truth direction, and they are orthogonal. With three families and CIs this confirms there is **no domain-general truth direction**: truth is decoded family-by-family, not on a shared axis. (Semantic families like element-symbols/professions are at chance in-family on GPT-2 — the model doesn't know them — so they need a larger model; see Phase 8.)
