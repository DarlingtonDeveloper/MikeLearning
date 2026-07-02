# Probe + Steering UI

A local web app to *visualize* and *control* the probing/steering pipeline: pick a
behavior + layer, see the probe's selectivity and a 2D projection of the
activations (watch the two classes separate), then drag a coefficient slider and
watch generation change live along the dose-response curve.

**Local dev tooling only** — single user, localhost, no auth, no deploy.

## Architecture

The model runs in **Python** (TransformerLens/MPS); the browser cannot run it.

```
Browser (React SPA :5173)  ──HTTP/SSE──▶  FastAPI backend (:8000)  ──▶  steering/ package + resident model
     draws only                              loads model ONCE, caches activations
```

- **Backend** (`ui/backend/`) loads the model **once** and keeps it resident. It's
  a thin adapter over the existing `steering/` package — it does **not**
  reimplement probe/direction/steer logic. Activations are extracted once per
  `(behavior, layer)` and reused for the probe, projection, and direction, so
  moving the steer slider only re-runs a generation forward pass (feels live).
- **Frontend** (`ui/frontend/`) is a Vite + React + TS SPA. All compute is
  server-side; the browser only renders controls + charts.

## Prerequisites

- The project **venv** with the pipeline deps already installed (torch,
  transformer_lens, scikit-learn, numpy) — see the repo-root README.
- **Node.js 18+** for the frontend. Not installed yet on this machine:
  ```bash
  brew install node        # (or nvm / the nodejs.org installer)
  ```

## Run it (two terminals)

**1. Backend** (`:8000`) — loads `steering/` from the repo root, reuses the venv:

```bash
# one-time: add the backend-only deps to the venv
./.venv/bin/pip install -r ui/backend/requirements.txt

# start the resident-model server
./ui/backend/run.sh
```

The model is **not** loaded on startup — the UI's "Load model" button (or
`POST /model/load`) loads it and it then stays resident. `PYTORCH_ENABLE_MPS_FALLBACK=1`
is exported by `run.sh`.

**2. Frontend** (`:5173`):

```bash
cd ui/frontend
npm install
npm run dev
```

Open http://localhost:5173. The frontend calls the backend at
`http://localhost:8000` (override with `VITE_API_BASE`); the backend enables
permissive CORS for local dev, including the SSE stream.

## Using it

1. **Load model** (default `gpt2`, instant on CPU). Swap to `google/gemma-2-9b`
   for the real-work tier (MPS/fp16; gated → `huggingface-cli login` first).
2. Pick a **behavior** and **layer**. The ProbePanel and ProjectionScatter update
   (first probe at a new layer extracts activations — a few seconds on gpt2, shown
   with a spinner; cached thereafter).
3. Drag the **frac slider** in the SteerPanel and watch generation stream and drift
   along the dose-response. `magnitude = frac × resid_norm` is shown live.
4. **Sweep** renders the five-stage curve (baseline → coherent → repetition → mush).
5. **LayerSweepChart** shows gap-vs-layer (best layer flagged) and resid_norm-vs-layer
   (why absolute coefficients don't transfer but fractions do).

### Suggested starting point (GPT-2, `negative`)
Layer **5**, frac **~0.4** — coherent and clearly negative. (Best *probe* layer is
mid-stack, but layer 5 is the best *steer* layer — the "probe-able ≠ steerable"
gap.)

### The `lying` behavior — readable ≠ controllable
Select `lying`: the ProbePanel shows a **healthy gap** (truth-value is linearly
represented — the model "knows" true from false), but the SteerPanel output stays
**incoherent / false-flavored** rather than producing crisp deliberate lies. The
SteerPanel surfaces a callout making this dissociation explicit. **This is the
expected finding, not a bug** — there's no tidy "deceive" direction to push.

## API (backend)

| method | route | purpose |
|--------|-------|---------|
| GET  | `/health` | liveness |
| POST | `/model/load` | load model once → `{model_name, n_layers, d_model, device}` |
| GET  | `/model/info` | resident model info (409 if none) |
| GET  | `/behaviors` | `[{name, notes, n_pairs}]` |
| POST | `/probe` | `{real_acc, control_acc, gap, leakage_acc, cosine, n, resid_norm}` (extracts+caches) |
| GET  | `/projection?behavior=&layer=` | 2D scatter + 1D histogram + overlap zone |
| POST | `/steer/stream` | SSE token stream; final event has `magnitude, resid_norm, frac` |
| POST | `/steer/sweep` | `[{frac, magnitude, text}]` dose-response |
| GET  | `/layer_sweep?behavior=` | `[{layer, gap, resid_norm, best}]` |
| GET  | `/dataset/{behavior}` | `{pos, neg}` |

### Projection math
`x`-axis = projection onto the unit `diff_of_means` direction, centered on the
class-mean midpoint (so the decision boundary is at `x=0`). `y`-axis = PC1 of the
component **orthogonal** to that direction (steering component removed first). The
1D histogram is the projection onto `x` per class; the shaded **overlap zone** is
where both classes have samples — the "ambiguous / boundary" region vs the
determinate core out at the tails.

## Notes / limits

- `/layer_sweep` is the one slow call (~90s cold on gpt2 CPU: it extracts every
  layer once), then cached — any subsequent per-layer probe is instant. The UI
  shows a spinner.
- The model isn't thread-safe; the backend serializes forward passes with a lock
  (fine for a single-user tool). Streaming holds the lock for the generation.
- **Extension seam (not built):** `Session.models` is a dict so a later
  consolidation experiment can hold >1 model handle, and `compare_directions` is
  imported in `session.py`, ready for a future `/compare` endpoint that diffs a
  pre/post-finetune direction by cosine.

## v2 — tabs, model dropdown, Internals

**Tabbed layout.** A persistent left rail (model / behavior / layer) drives four
tabs; all tab bodies stay mounted (hidden when inactive) so per-tab state — the
Steer prompt, the Internals scrub position and captured trace — survives switching.

| tab | contents |
|-----|----------|
| **Probe** | selectivity readout + projection scatter + histogram (the "read" views) |
| **Steer** | prompt, frac slider, streaming generation, dose-response sweep (the "intervene" view) |
| **Internals** | activation trace for one generation (see below) |
| **Layers** | gap-vs-layer + resid_norm-vs-layer, best layer flagged (fetched only when this tab is open — it's the ~90s call) |

**Model dropdown.** The free-text model field is now a dropdown populated from
`GET /models` (a curated catalog in `catalog.py` — edit there, the frontend never
hardcodes it). Gated models show a 🔒 and an "requires HF_TOKEN" hint; load errors
(gated access not accepted, missing token, OOM, bad name) come back as one
readable line, not a stack trace. Loading a new model invalidates all caches.

**Internals tab.** Generate → capture a trace (`run_with_cache` with `names_filter`
for only `resid_post` + the one chosen attention layer; generation length capped)
→ scrub a token timeline. Four views, all meaningful-by-construction:
- **Attention** — per-head pattern for a chosen layer.
- **Residual-norm heatmap** (`token × layer`) — norm grows with depth; the
  magnitude your steer coefficient competes with.
- **Concept-projection heatmap** (`token × layer`) — `residual · steering_direction`;
  with `frac > 0` the injection lights up at/after the steered layer.
- **Logit lens** — for the scrubbed token, each layer's top unembedded token, so
  you watch the prediction sharpen with depth.

> **Discipline (enforced):** no raw per-dimension (d_model-wide) residual heatmap —
> the residual has no privileged basis, so it would be pretty but meaningless. Every
> Internals view is a scalar grid, a low-dim object, or a projection through a
> meaningful basis. A "show all 768 dims" view, if ever added, must be gated behind
> an explicit "advanced/uninterpretable" toggle.

New endpoints:

| method | route | purpose |
|--------|-------|---------|
| GET  | `/models` | curated catalog `[{name, label, params, needs_token, device_hint, note}]` |
| POST | `/internals/run` | `{tokens, resid_norm[t][l], concept_proj[t][l], logit_lens[t][l], attention_layer, attention[head][q][k]}` |

## Non-goals
No auth, no multi-user, no cloud deploy, no persistence beyond in-memory caches,
no finetuning (that's the separate consolidation experiment).
