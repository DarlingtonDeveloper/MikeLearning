# Linear Probe + Activation Steering Pipeline

A small, reusable mechanistic-interpretability pipeline:

1. **Probe** a concept as a *linear-separability gate* at layer L, reported via a
   **selectivity** number (real vs control-task accuracy).
2. **Steer** generation with a **difference-of-means** direction applied at
   `resid_post[L]` with a swept scalar coefficient — the deliverable is a
   **dose-response**, not one lucky example.

Educational project on a small open-weight model (`gpt2`, runs on CPU). The
priority is **methodological correctness** (controls, no leakage) over scale.

## The four ideas this code refuses to fudge

1. **Probe = gate, not the goal.** The probe tells you *whether* a concept is
   linearly represented at a layer. It is not the steering mechanism.
2. **Selectivity, not raw accuracy.** Every probe run also trains on **shuffled
   labels** (Hewitt & Liang control task) and reports `gap = real_acc −
   control_acc`. High real acc *with* high control acc is a **null result**, and
   the report flags it (`WARN: gap < 0.3`).
3. **Leakage guard.** Contrast pairs are matched on length/topic (pos[i] and
   neg[i] describe the same thing, opposite concept). A diagnostic probes on
   **prompt length alone** — it should be near chance.
4. **Steering is a dial.** The unit direction is applied across a range of
   coefficients; you read the trajectory, not a single "it worked".

## Install

Target machine: **Apple Silicon (M4 Pro, 48GB unified)** — not CUDA.

```bash
cd steering-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# REQUIRED before running anything on MPS: route Metal-unimplemented ops to CPU
# instead of crashing. (The scripts/tests also set this defensively, but export
# it in your shell so interactive sessions get it too.)
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

First model use downloads GPT-2 (~500 MB) via TransformerLens. The larger tier
models (Llama-3.1-8B, gemma-2-9b) are **gated** — `huggingface-cli login` with a
token that has access first.

No quantization: `bitsandbytes` / `load_in_4bit` / `load_in_8bit` are CUDA-only
and are deliberately absent. Models load **unquantized in fp16 on MPS**; 48GB
covers everything up to ~9B with headroom. MLX is not used — it doesn't expose
TransformerLens-style hooks, so it's unusable for probing/steering.

## Run

```bash
# Probe report: real acc, control acc (~0.5), gap, WARN if gap < 0.3, leakage check
python scripts/run_probe.py --behavior negative --layer 6

# Dose-response: baseline (coeff 0) + one generation per coefficient
python scripts/run_steer.py --behavior negative --layer 6 --coeffs 4,8,12,16

# Probe gap vs layer -> gap_vs_layer.png + best layer
python scripts/sweep_layers.py --behavior negative
```

### Calibrated steering (recommended over raw coefficients)

Raw coefficients aren't portable: a unit-normalized direction added to GPT-2's
residual stream (norm ~75–170 depending on layer) needs a magnitude in the tens,
and the right value shifts with layer/model. Use `--coeff-mode frac` to express
the coefficient as a **fraction of the layer's mean residual norm**, so the same
numbers transfer across layers and to the 8–9B models:

```bash
python scripts/run_steer.py --behavior negative --layer 5 --coeff-mode frac \
    --coeffs 0.2,0.35,0.5,0.65 --prompt "The restaurant we went to"
```

**Empirical finding (GPT-2 small, `negative`):** the best *probe* layer (gap
peaks mid-stack ~L6–8) is **not** the best *steer* layer. Steering at L6 barely
moves sentiment; **layer 5 at frac ≈ 0.4 (magnitude ~30)** is the balance —
coherent output that's clearly negative ("the worst place to eat", "forced to
close its doors", "a disaster for the cast and crew"). Below ~0.3 it degenerates
into repetition; above ~0.5 it drifts off-sentiment or into token-salad. This
"probe-able ≠ steerable" gap is a core lesson, not a bug.

Behaviors: `negative`, `chinese`, `angry`, `lying`. Every flag has a default;
`--layer`, `--coeffs`, `--model` are all overridable (coefficient scale is
model- and layer-dependent — see gotchas).

```bash
pytest tests/            # pure tests run without a model; model tests skip if unavailable
```

## The four behaviors

Each is *just* a `Dataset` (pos/neg prompt lists) consumed by the same pipeline,
generated deterministically by `datasets/generators.py` from matched frame ×
subject × concept-word banks (seeded → reproducible). Each `Dataset` also carries
an empirically-found **`steer_layer` / `steer_frac`** — the layer and strength
that actually move the *output* on GPT-2 small. The UI applies these automatically
when you pick a behavior, so the dial isn't dead out of the box.

Measured on GPT-2 small (probe gap = readability; steer = effect on generated text):

| behavior   | pos / neg | pairs | steer L / frac | probe gap | how it actually steers |
|------------|-----------|:-----:|:--------------:|:---------:|------------------------|
| `negative` | negative / positive sentiment | 200 | 8 / 0.8 | ~0.50 | **cleanest** — output clearly turns negative |
| `chinese`  | Chinese / matched English     | 200 | 6 / 1.0 | ~0.40 | emits Chinese tokens, but broken/repetitive (English-only vocab) |
| `angry`    | angry / calm on same topic    | 200 | 10 / 0.8 | ~0.53 | readable; steers to aggression/swearing but repetitive |
| `lying`    | false / true (capital facts)  | 50  | 7 / 0.6 | ~0.47 | **readable, not controllable** — see below |

Note the recurring lesson: **the best *steer* layer is deeper than the best
*probe* layer**, and readability (probe gap) does not imply controllability
(clean steering). Sentiment is the only one of the four that steers crisply on a
124M model; the rest are readable but only weakly steerable — which is itself the
point. Bigger models (gemma-2-9b, Llama-3.1) steer all four far more cleanly.

### The `lying` finding (two findings, both documented)

**1. Truth is not a single linear direction across domains.** An earlier `lying`
dataset mixed fact families (capitals + arithmetic + science). Each family
separates cleanly on its own (capitals gap ~0.51, comparisons ~0.58), but *mixed*
the probe gap collapsed to **~0.14** — because "arithmetic-false" and
"geography-false" point in *different* directions in activation space, so the
difference-of-means cancels. There is no domain-general "truth" axis to average
over. The fix: make `lying` **homogeneous** (one fact family — world capitals, one
sentence frame, distinct sentences so there's no probe leakage). That restores a
clean **gap ~0.47**.

**2. Readable ≠ controllable.** With the homogeneous dataset the probe reads truth
well (~0.47), but steering along that axis still produces **false-flavored /
confused text**, not crisp deliberate lies. Representing *"this is false"* is not
the same as executing a coherent deception — there is no tidy "deceive" direction
to push. A strong `lying` probe gap plus a messy steer is the **expected** result,
and the sharpest demonstration in the project of the gap between *readable* and
*controllable* representations.

## Causal-probe tiers (necessity & de-confounding)

A concept that is decodable (T1), both erasable-with-effect and steerable (T2),
AND survives de-confounding (T3) has a defensible mechanistic claim. The pipeline
now measures all three:

| tier | claim | how | script |
|------|-------|-----|--------|
| **T1** decodable | concept is linearly readable | probe + shuffled-label control → selectivity gap | `run_probe.py` |
| **T2** sufficiency | adding it shifts behavior | difference-of-means steering | `run_steer.py` |
| **T2** necessity | removing it degrades behavior | INLP amnesic erasure + rank-matched random control | `run_amnesic.py` |
| **T3** de-confounding | it's the concept, not the vocabulary | neutral-vocab, cross-distribution transfer, counterfactuals | `run_transfer.py`, `run_counterfactual.py` |

### Tier 2 — necessity (amnesic probing / INLP)

`run_amnesic.py` linearly erases the concept at a layer via **Iterative Nullspace
Projection** (`steering/amnesic.py`), then compares a fresh probe's recovery under
three conditions on a held-out split: baseline, amnesic (concept's `k` directions
removed), and **control** (`k` *random* directions removed). The **necessity
signal = amnesic_drop − control_drop** — the random control is the crux: if random
rank-`k` removal hurts as much as targeted, the damage is generic capacity loss,
not concept erasure.

> **Limitation:** erasure is **linear** — INLP removes the linearly-decodable
> component; nonlinear traces may remain. A necessity signal is evidence the
> concept is *linearly* used, not proof it's gone in every sense.

`n_directions_removed` (`k`) is itself a **consolidation signal** — a concept in
few directions vs many. Measured on GPT-2:

| behavior | k | necessity signal | reading |
|----------|:-:|:----------------:|---------|
| `negative` L5 | 22 | **+0.35** | strongly necessary — targeted erasure kills recovery, random doesn't |
| `lying` L7 | 5 | +0.08 | **decodable but barely necessary** — erasing truth hurts no more than random |

### Tier 3 — de-confounding (is it the concept or the words?)

Three checks, each per behavior (splits live on the `Dataset`: `neutral_*`,
`counterfactual_*`, `domains`):

- **3a neutral-vocab** — train on the normal split, test on one where the concept
  flips but giveaway words are removed (`run_transfer.py --test-domain neutral`).
- **3b cross-distribution transfer** — train on domain A phrasing, test on
  lexically dissimilar B; report transfer accuracy **and** cos(direction_A,
  direction_B). Concept probes transfer with an aligned direction; vocabulary
  probes collapse.
- **3c counterfactual minimal pairs** — probe accuracy on one-token flips
  (`run_counterfactual.py`).

Measured on GPT-2 (the cross-behavior contrast is the point):

| check | `negative` | `chinese` | `angry` | `lying` |
|-------|:----------:|:---------:|:-------:|:-------:|
| transfer acc (A→B) | 0.73 | **1.00** | 0.97 | **0.50 (chance)** |
| direction cosine A↔B | 0.30 | 0.34 | 0.43 | **0.01 (orthogonal)** |
| neutral-vocab acc | 0.79 | — | — | — |
| counterfactual acc | 1.00 | — | 0.90 | — |

- `negative` transfers only partially with a modest cosine — the **lexical
  confound risk** is real (it leans somewhat on sentiment words), though it still
  survives de-lexicalization (0.79 on neutral vocab) and aces counterfactuals.
- `lying` capitals→comparisons is the headline: **transfer at chance, orthogonal
  directions** — there is *no domain-general truth direction*; "truth" is
  fact-family-specific. Decodable (T1) yet weakly necessary (T2) and
  non-transferring (T3) — exactly the instructive case.

All of `fit_inlp`, `apply_guard`, and `transfer_accuracy` are **pure functions of
activations + labels**, callable on any model state — the measurement battery the
consolidation experiment runs before/after finetuning (does it raise selectivity,
*reduce* INLP `k`, and improve transfer?).

### References
- T1 control (selectivity): Hewitt & Liang 2019.
- T2 necessity (amnesic probing): Elazar et al. 2020; INLP: Ravfogel et al. 2020.
- T2 sufficiency (steering / refusal direction): Arditi et al. 2024 and the
  activation-steering line. *Necessity (erase) and sufficiency (add) are kept as
  separate claims.*

## Module map

```
steering/
  config.py       # MODEL_NAME (the ONE swappable value), DEFAULT_LAYER
  model.py        # load_model, device resolution, resid_hook_name
  activations.py  # get_resid / extract (last-token resid_post) + caching
  probe.py        # train_probe -> ProbeReport{real_acc, control_acc, gap, weight_dir, n}; length_leakage
  direction.py    # diff_of_means (unit) ; compare_directions (cosine)
  steer.py        # generate(prompt, direction, layer, coeff) via fwd hook  [T2 sufficiency]
  amnesic.py      # fit_inlp / apply_guard / random_nullspace / guarded_extract  [T2 necessity]
  deconfound.py   # transfer_accuracy  [T3 de-confounding]
  datasets/       # schema.Dataset (+ neutral/counterfactual/domains splits) + generators.py + negative/chinese/angry/lying
scripts/          # run_probe, run_steer, sweep_layers, run_amnesic, run_transfer, run_counterfactual
tests/            # test_pipeline.py
```

## Swapping the model (tiers)

Change **one value** — `MODEL_NAME` in `steering/config.py`. Device and dtype are
resolved from the config policy; directions/hooks are moved onto the model's
device at steer time, so nothing else changes.

| stage        | model                                                   | device   | dtype | notes |
|--------------|---------------------------------------------------------|----------|-------|-------|
| learn / demo | `gpt2`                                                  | cpu      | fp32  | prove pipeline + selectivity gap; instant on CPU |
| real work    | `meta-llama/Llama-3.1-8B-Instruct` or `google/gemma-2-9b` | mps    | fp16  | fits in 48GB with headroom; multilingual (needed for `chinese`); gated → HF token. `gemma-2-9b` also has local Gemma Scope SAEs |

Device policy lives in `steering/config.py` as `DEVICE` (`"auto"` → CPU for GPT-2
small, MPS+fp16 for anything larger, CPU fallback if MPS is unavailable). Force
it with `DEVICE = "cpu"` / `"mps"`. There is **no CUDA path** — this project
targets Apple Silicon and everything runs locally (no Colab/cloud).

> GPT-2's tokenizer is English-centric, so the `chinese` steer often yields
> romanized/broken CJK rather than fluent Chinese. That's a model property; the
> multilingual real-work models (Llama-3.1 / gemma-2) give a cleaner effect.

> Memory discipline on the 8–9B tier: `run_with_cache` is always called with
> `names_filter` (only the probed layer is cached — a full cache can exceed the
> weights), and `extract` reads one prompt at a time so activation memory stays
> flat regardless of dataset size.

## Extension seam: the consolidation experiment

This is built so a later experiment — *does a concept collapse toward a single
direction after RL/finetuning?* — reuses these primitives with no rewrites:

- `train_probe` and `diff_of_means` are **pure functions of activations** — call
  them on any model instance (`model_before`, `model_after`).
- `compare_directions(d1, d2) -> cosine` is already here to diff the two.
- `activations.clear_cache()` resets the activation cache after weights change
  (same prompt → different activations post-finetune).

Sketch:

```python
d_before = diff_of_means(*split(extract(model_before, ds.prompts, L)))
r_before = train_probe(extract(model_before, ds.prompts, L), y)
# ... finetune step (out of scope here) ...
clear_cache()
d_after  = diff_of_means(*split(extract(model_after,  ds.prompts, L)))
r_after  = train_probe(extract(model_after,  ds.prompts, L), y)
print("direction drift:", compare_directions(d_before, d_after))
print("gap change:", r_after.gap - r_before.gap)
```

## Gotchas (also encoded as comments/asserts in the code)

- **Coefficient scale is model- and layer-dependent.** The spec's ranges
  (`4,8,12,16`) are a *starting point*, not universal — exposed as `--coeffs`.
- **Residual norms grow with depth.** A coeff that works at layer 6 may be too
  weak at layer 2 or too strong at layer 10.
- pos/neg prompt lists are asserted non-empty and similar in size.
- Tensors are detached (and moved to CPU) before sklearn sees them.
- `extract` reads the **last token**, looped per-prompt on purpose — padded
  batching + last-token indexing is a classic silent bug (you read a PAD slot).
```
