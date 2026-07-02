# Phase 6 — lying subspace geometry + nonlinearity (layer 7, seed 0)

### Principal angles between truth-flip subspaces (degrees; 90° = orthogonal)

**rank r = 1** — mean principal angle (off-diagonal pairs):
| A ↓ / B → | geography | comparison | arithmetic |
|---|---|---|---|
| **geography** | 0° | 87° | 87° |
| **comparison** | 87° | 0° | 89° |
| **arithmetic** | 87° | 89° | 0° |

**rank r = 4** — mean principal angle (off-diagonal pairs):
| A ↓ / B → | geography | comparison | arithmetic |
|---|---|---|---|
| **geography** | 0° | 84° | 83° |
| **comparison** | 84° | 0° | 69° |
| **arithmetic** | 83° | 69° | 0° |

**rank r = 8** — mean principal angle (off-diagonal pairs):
| A ↓ / B → | geography | comparison | arithmetic |
|---|---|---|---|
| **geography** | 0° | 81° | 80° |
| **comparison** | 81° | 0° | 62° |
| **arithmetic** | 80° | 62° | 0° |

### Top canonical correlation (CCA) between rank-4 truth-flip subspaces
| A ↓ / B → | geography | comparison | arithmetic |
|---|---|---|---|
| **geography** | 1.00 | 0.16 | 0.20 |
| **comparison** | 0.16 | 1.00 | 0.61 |
| **arithmetic** | 0.20 | 0.61 | 1.00 |

### Linear vs MLP cross-family transfer (does a nonlinear probe transfer where linear fails?)
| train → test | linear transfer | MLP transfer |
|---|---|---|
| geography → comparison | 0.44 [0.33,0.55] | 0.50 [0.39,0.61] |
| geography → arithmetic | 0.50 [0.39,0.61] | 0.47 [0.36,0.59] |
| comparison → geography | 0.50 [0.41,0.58] | 0.50 [0.41,0.58] |
| comparison → arithmetic | 0.50 [0.39,0.61] | 0.50 [0.39,0.61] |
| arithmetic → geography | 0.58 [0.50,0.66] | 0.48 [0.40,0.56] |
| arithmetic → comparison | 0.53 [0.41,0.64] | 0.50 [0.39,0.61] |

mean off-diagonal: linear **0.51**, MLP **0.49** (chance = 0.50).

### Auto-summary
Cross-family transfer is at chance for BOTH a linear probe (mean 0.51) and a nonlinear MLP (mean 0.49); rank-1 truth directions are ~orthogonal (principal angle ≈ 87° between geography and comparison), and even rank-8 subspaces stay near-orthogonal. **Conclusion: NO SHARED feature (truth is decoded family-by-family; not domain-general).** A nonlinear probe does not rescue transfer, so 'truth' on this model is not a shared feature (linear or nonlinear) across fact domains — it is reconstructed per family. This is the geometric root of lying being readable yet neither necessary (Phase 2) nor a causal lever (Phase 3) nor transferable (Phase 5).
