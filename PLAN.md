# Causal-probe battery v2 — PLAN

Maps the v2 spec phases onto the existing repo. **Extend, don't rewrite.** All new
outputs go under `results/v2/<phase>/`; v1 numbers are never overwritten.

## Existing modules (reused as-is or extended)

| module | role | v2 use |
|--------|------|--------|
| `steering/config.py` | MODEL_NAME, device policy | unchanged; larger model swap for Phase 8 |
| `steering/model.py` | `load_model`, `resid_hook_name`, device | reused for hooks/patching |
| `steering/activations.py` | cached `extract` (last-token resid_post), `mean_resid_norm` | reused everywhere; add pooled/all-position extraction where patching needs it |
| `steering/probe.py` | `train_probe` (CV, shuffled control), `length_leakage` | reused for T1; wrap with CIs |
| `steering/direction.py` | `diff_of_means`, `compare_directions` | reused (MP eraser = rank-1 on this direction) |
| `steering/steer.py` | activation-addition steering + hooks | Phase 4 grid builds on `steering_fwd_hooks` |
| `steering/amnesic.py` | INLP eraser, `apply_guard`, `random_nullspace`, `guarded_extract` | Phase 2 keeps INLP as one backend; generalize to an eraser interface |
| `steering/deconfound.py` | `transfer_accuracy` | Phase 5 transfer matrix builds on it |
| `steering/datasets/*` | `Dataset` schema + 4 behaviors + splits | Phase 1/5 add length-matched + expanded lying |
| `scripts/run_*.py` | v1 entry points | untouched; v2 gets `scripts/v2/phaseN_*.py` |

## New shared code

- `steering/stats.py` — `bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=0)` (percentile). **Used by every v2 output.** *(Phase 0)*
- `steering/erasure.py` — eraser interface `{inlp, leace, mp}` wrapping `amnesic.py` + `concept-erasure`. *(Phase 2)*
- `steering/patching.py` — residual-stream + direction-only activation patching (transformer-lens hooks). *(Phase 3)*
- `steering/verdicts.py` + `configs/verdicts.yaml` — threshold-based pass/partial/fail per tier. *(Final)*

## Phase → deliverable → acceptance (summary)

0. **Setup**: git (done), `stats.py` + tests, `results/v2/` skeleton.
1. **Length confound (lying)**: `datasets/lying_lenmatched.py` (tokenizer ≤1 diff) + length-regression control → `results/v2/phase1/`. Accept: leakage ∈ [0.45, 0.58]; gap w/ CI; v1-vs-v2 report.
2. **LEACE/MP necessity**: `erasure.py` (inlp|leace|mp), rank-matched random control, WikiText perplexity-ratio capability check → `results/v2/phase2/`. Accept: LEACE post-erase probe at chance on train (CI∋0.5); perplexity ratios; signals for neg/chinese/angry stay +; lying reported as-is.
3. **Activation patching (T2b)**: `patching.py`, normalized logit-diff recovery, full-residual vs direction-only, layer sweep + plots → `results/v2/phase3/`. Accept: curves w/ CIs; dir-only vs full table; clean→clean≈1, corrupt→corrupt≈0.
4. **Steering dose-response**: layer×strength grid, held-out probe-readout scoring, fluency guard, heatmaps → `results/v2/phase4/`. Accept: full grid, every cell has probe score+fluency+n, operating point chosen on validation.
5. **Scale lying data**: ≥120 counterfactual pairs across ≥3 fact families (length-matched), transfer matrix + cosine matrix w/ CIs, review file → `results/v2/phase5/`. Accept: matrices w/ CIs, every cell n≥40, review file exists.
6. **Lying geometry**: principal angles (`scipy.linalg.subspace_angles`), CCA, linear-vs-MLP transfer → `results/v2/phase6/`. Accept: angle table + linear-vs-MLP table w/ CIs; auto summary of the 3 hypotheses.
7. **Layer sweep**: probes at every layer, LEACE necessity at top-3 layers, document/validate v1 layer choices → `results/v2/phase7/`. Accept: layer profiles; validation-based layer selection documented.
8. **Scale replication (optional)**: rerun lying pipeline on Pythia-410M / GPT-2-medium → `results/v2/phase8/`. Accept: side-by-side lying tables + written comparison.

**Final**: `scripts/v2/build_table.py` regenerates the v2 battery table from `results/v2/`, computed verdicts, `RESULTS_V2.md`.

## Determinism & stats conventions
- Every experiment takes `--seed` (default 0). Point estimates from CV (as v1); CIs from `bootstrap_ci` over per-example correctness / per-pair scores.
- Every table cell carries `n` and a 95% bootstrap CI.
- New numerical code (erasers, patching hooks, CI helper) gets unit tests.

## Execution note
Phases 2–8 are heavy (concept-erasure install, WikiText download, per-layer patching sweeps, MLP probes, a second model). Executed one phase at a time, each verified against its acceptance and committed before the next.
