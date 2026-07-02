"""Resident model + caches + projection math for the UI backend.

This is a THIN ADAPTER over the existing `steering/` package -- it must not
reimplement probe/direction/steer logic. It only:
  - loads the model ONCE and keeps it resident,
  - caches the expensive activation extraction per (behavior, layer),
  - derives + caches direction / resid-norm / probe report from those,
  - computes the 2D projection for the scatter/histogram views,
  - drives token-streaming generation by reusing steering.steer's hook builder.

Extension seam (do not build, do not block): `models` is a dict keyed by name so
a future consolidation experiment can hold >1 model handle; `compare_directions`
is imported and re-exported so a `/compare` endpoint can diff two directions.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
import torch

# Reuse the pipeline package -- the whole point of the backend.
from steering.config import MODEL_NAME
from steering.model import (
    load_model,
    model_device,
    resid_hook_name,
    n_layers as _n_layers,
    d_model as _d_model,
)
from steering.activations import extract, mean_resid_norm, clear_cache as clear_act_cache
from steering.probe import train_probe, length_leakage
from steering.direction import diff_of_means, compare_directions  # noqa: F401 (re-export for /compare)
from steering.steer import generate as steer_generate, steering_fwd_hooks
from steering.datasets import load_dataset, BEHAVIORS


class ModelNotLoaded(RuntimeError):
    """Raised by endpoints that need a resident model when none is loaded."""


@dataclass
class ModelInfo:
    model_name: str
    n_layers: int
    d_model: int
    device: str


class Session:
    """Holds the resident model and all derived caches. One per server process."""

    def __init__(self) -> None:
        self.models: dict[str, object] = {}     # name -> HookedTransformer (seam: >1 later)
        self.model = None                        # the active handle
        self.model_name: str | None = None
        # Caches keyed by (behavior, layer).
        self._acts: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._direction: dict[tuple[str, int], torch.Tensor] = {}
        self._norm: dict[tuple[str, int], float] = {}
        self._probe: dict[tuple[str, int], dict] = {}
        self._projection: dict[tuple[str, int], dict] = {}
        # The model is not thread-safe; serialize all forward passes (single-user tool).
        self._lock = threading.Lock()

    # ---- model lifecycle ------------------------------------------------

    def load(self, model_name: str = MODEL_NAME) -> ModelInfo:
        """Load a model ONCE and keep it resident. Re-selecting a cached name is
        instant; loading a new name clears the derived caches."""
        with self._lock:
            if model_name in self.models:
                self.model = self.models[model_name]
            else:
                self.model = load_model(model_name)
                self.models[model_name] = self.model
            if model_name != self.model_name:
                self._clear_derived()
                clear_act_cache()  # steering.activations global cache too
            self.model_name = model_name
            return self.info()

    def info(self) -> ModelInfo:
        if self.model is None:
            raise ModelNotLoaded()
        return ModelInfo(
            model_name=self.model_name,
            n_layers=_n_layers(self.model),
            d_model=_d_model(self.model),
            device=str(model_device(self.model)),
        )

    def _require(self):
        if self.model is None:
            raise ModelNotLoaded()
        return self.model

    def _clear_derived(self) -> None:
        self._acts.clear(); self._direction.clear(); self._norm.clear()
        self._probe.clear(); self._projection.clear()

    # ---- cached primitives (the expensive extraction happens once) ------

    def activations(self, behavior: str, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Cached (pos_acts, neg_acts) last-token residuals at (behavior, layer)."""
        key = (behavior, layer)
        if key not in self._acts:
            model = self._require()
            ds = load_dataset(behavior)
            with self._lock:
                pos = extract(model, ds.pos_prompts, layer)
                neg = extract(model, ds.neg_prompts, layer)
            self._acts[key] = (pos, neg)
        return self._acts[key]

    def direction(self, behavior: str, layer: int) -> torch.Tensor:
        key = (behavior, layer)
        if key not in self._direction:
            pos, neg = self.activations(behavior, layer)
            self._direction[key] = diff_of_means(pos, neg)
        return self._direction[key]

    def resid_norm(self, behavior: str, layer: int) -> float:
        key = (behavior, layer)
        if key not in self._norm:
            model = self._require()
            ds = load_dataset(behavior)
            with self._lock:
                self._norm[key] = mean_resid_norm(model, ds.prompts, layer)
        return self._norm[key]

    def probe(self, behavior: str, layer: int) -> dict:
        """Probe report + leakage + cosine + resid_norm. Extracts+caches as needed."""
        key = (behavior, layer)
        if key not in self._probe:
            pos, neg = self.activations(behavior, layer)
            ds = load_dataset(behavior)
            X = torch.cat([pos, neg], dim=0)
            y = np.array([1] * pos.shape[0] + [0] * neg.shape[0], dtype=int)
            report = train_probe(X, y)
            leak = length_leakage(ds.prompts, y)
            cos = compare_directions(report.weight_dir, self.direction(behavior, layer))
            self._probe[key] = {
                "real_acc": report.real_acc,
                "control_acc": report.control_acc,
                "gap": report.gap,
                "leakage_acc": leak,
                "cosine": cos,
                "n": report.n,
                "resid_norm": self.resid_norm(behavior, layer),
            }
        return self._probe[key]

    # ---- projection math ------------------------------------------------

    def projection(self, behavior: str, layer: int, bins: int = 24) -> dict:
        """2D projection: x = steering axis (diff-of-means, unit), y = PC1 of the
        component orthogonal to x. x is centered on the class-mean midpoint so the
        decision boundary sits at x=0. Also returns the 1D histogram onto x and
        the pos/neg overlap ('ambiguous') zone."""
        key = (behavior, layer)
        if key in self._projection:
            return self._projection[key]

        pos_t, neg_t = self.activations(behavior, layer)
        d = self.direction(behavior, layer)                  # unit [d_model]
        pos = pos_t.numpy(); neg = neg_t.numpy(); dn = d.numpy()
        allv = np.concatenate([pos, neg], axis=0)            # [N, d_model]
        labels = ["pos"] * len(pos) + ["neg"] * len(neg)

        # x-axis: projection onto the steering direction, centered on the midpoint
        # of the two class means so x=0 is the boundary between the clouds.
        proj = allv @ dn                                     # [N]
        midpoint = 0.5 * (pos.mean(0) @ dn + neg.mean(0) @ dn)
        x = proj - midpoint

        # y-axis: PCA of the residual AFTER removing the steering component, so y
        # is genuinely orthogonal to the steering axis.
        resid = allv - np.outer(proj, dn)                    # remove d-component
        resid = resid - resid.mean(0, keepdims=True)
        # PC1 via SVD (top right-singular vector).
        _, _, Vt = np.linalg.svd(resid, full_matrices=False)
        pc1 = Vt[0]
        y = resid @ pc1

        points = [{"x": float(x[i]), "y": float(y[i]), "label": labels[i]}
                  for i in range(len(x))]

        # 1D histogram of x per class, shared bin edges.
        lo, hi = float(x.min()), float(x.max())
        if hi <= lo:
            hi = lo + 1.0
        edges = np.linspace(lo, hi, bins + 1)
        xpos = x[: len(pos)]; xneg = x[len(pos):]
        pos_counts, _ = np.histogram(xpos, bins=edges)
        neg_counts, _ = np.histogram(xneg, bins=edges)

        # Overlap ('ambiguous') zone: bins where BOTH classes have samples.
        both = (pos_counts > 0) & (neg_counts > 0)
        if both.any():
            idx = np.where(both)[0]
            overlap = [float(edges[idx[0]]), float(edges[idx[-1] + 1])]
        else:
            overlap = [0.0, 0.0]

        result = {
            "points": points,
            "x_axis": "steering direction (diff-of-means)",
            "y_axis": "orthogonal PC1",
            "hist": {
                "bins": [float(e) for e in edges],
                "pos_counts": [int(c) for c in pos_counts],
                "neg_counts": [int(c) for c in neg_counts],
            },
            "overlap_zone": overlap,
        }
        self._projection[key] = result
        return result

    # ---- generation -----------------------------------------------------

    def steer_stream(self, behavior: str, layer: int, frac: float, prompt: str,
                     n: int = 40):
        """Yield generated tokens one at a time (greedy), steering at `layer` with
        magnitude = frac * resid_norm. Reuses steering.steer's hook builder so the
        steering logic is not duplicated. Uses the CACHED direction/norm -- no
        re-extraction -- which is what makes the slider feel live.

        Yields ("token", text) per token, then ("done", meta_dict).
        """
        model = self._require()
        direction = self.direction(behavior, layer)
        norm = self.resid_norm(behavior, layer)
        magnitude = frac * norm

        with self._lock:
            tokens = model.to_tokens(prompt)
            hooks = [] if magnitude == 0.0 else steering_fwd_hooks(model, direction, layer, magnitude)
            ctx = model.hooks(fwd_hooks=hooks) if hooks else _nullcontext()
            # GPT-2 uses byte-level BPE: a Chinese char is several UTF-8 bytes
            # spread across MULTIPLE tokens, so decoding one token at a time yields
            # broken half-characters (U+FFFD). Instead decode the whole generated
            # suffix each step and emit only the delta, holding back a trailing
            # incomplete UTF-8 sequence until the remaining bytes arrive. This also
            # fixes token-boundary spacing for Latin text.
            generated: list[int] = []
            emitted = ""
            with torch.no_grad(), ctx:
                for _ in range(n):
                    logits = model(tokens)
                    next_id = int(logits[0, -1].argmax())
                    tokens = torch.cat(
                        [tokens, torch.tensor([[next_id]], device=tokens.device)], dim=1
                    )
                    generated.append(next_id)
                    text = model.tokenizer.decode(generated)
                    if text.endswith("�"):
                        continue  # incomplete multibyte char; wait for more bytes
                    if len(text) > len(emitted):
                        yield ("token", text[len(emitted):])
                        emitted = text
            # Flush any remainder decoded after the loop (e.g. a char that just
            # completed on the final token).
            final = model.tokenizer.decode(generated)
            if len(final) > len(emitted) and not final.endswith("�"):
                yield ("token", final[len(emitted):])
        yield ("done", {"magnitude": magnitude, "resid_norm": norm, "frac": frac})

    def steer_sweep(self, behavior: str, layer: int, fracs: list[float],
                    prompt: str, n: int = 40) -> list[dict]:
        """Non-streaming dose-response: one full generation per frac."""
        model = self._require()
        direction = self.direction(behavior, layer)
        norm = self.resid_norm(behavior, layer)
        out = []
        with self._lock:
            for f in fracs:
                mag = f * norm
                text = steer_generate(model, prompt, direction, layer, coeff=mag, n=n)
                out.append({"frac": f, "magnitude": mag, "text": text})
        return out

    # ---- layer sweep ----------------------------------------------------

    def layer_sweep(self, behavior: str) -> list[dict]:
        """Probe gap + resid_norm at every layer; flag the best-gap layer."""
        model = self._require()
        rows = []
        for L in range(_n_layers(model)):
            rep = self.probe(behavior, L)
            rows.append({"layer": L, "gap": rep["gap"], "resid_norm": rep["resid_norm"]})
        best = max(range(len(rows)), key=lambda i: rows[i]["gap"]) if rows else -1
        for i, r in enumerate(rows):
            r["best"] = (i == best)
        return rows

    # ---- internals (activation trace for one generation) ----------------

    def internals_run(self, behavior: str, layer: int, prompt: str, frac: float,
                      attention_layer: int | None = None, max_new: int = 24) -> dict:
        """Generate greedily (optionally steered), then capture ONE trace over the
        produced sequence and reduce it to interpretable views:

          - resid_norm[token][layer]   : L2 norm (why frac-mode exists)
          - concept_proj[token][layer] : residual · steering_direction (concept present?)
          - logit_lens[token][layer]   : top unembedded token per layer (prediction
                                         crystallizing with depth)
          - attention[head][seq][seq]  : chosen layer's attention pattern

        Memory discipline: names_filter captures ONLY resid_post (all layers) + the
        ONE chosen attention pattern; generation length is capped. We deliberately
        do NOT return the raw d_model residual (no privileged basis -> meaningless
        heatmap); every view above is a scalar, a low-dim object, or a meaningful
        projection.
        """
        model = self._require()
        nl = _n_layers(model)
        max_new = max(1, min(int(max_new), 48))
        att_layer = layer if attention_layer is None else int(attention_layer)
        att_layer = max(0, min(att_layer, nl - 1))

        direction = self.direction(behavior, layer)          # unit, CPU
        norm = self.resid_norm(behavior, layer)
        magnitude = frac * norm

        with self._lock:
            tokens = model.to_tokens(prompt)
            hooks = ([] if magnitude == 0.0
                     else steering_fwd_hooks(model, direction, layer, magnitude))

            # Greedy generation (steered if magnitude != 0).
            with torch.no_grad(), (model.hooks(fwd_hooks=hooks) if hooks else _nullcontext()):
                for _ in range(max_new):
                    logits = model(tokens)
                    nxt = int(logits[0, -1].argmax())
                    tokens = torch.cat(
                        [tokens, torch.tensor([[nxt]], device=tokens.device)], dim=1
                    )

            # One trace forward over the full produced sequence (steering still on),
            # capturing only what the views need.
            resid_names = {resid_hook_name(l) for l in range(nl)}
            pattern_name = f"blocks.{att_layer}.attn.hook_pattern"
            want = resid_names | {pattern_name}
            with torch.no_grad(), (model.hooks(fwd_hooks=hooks) if hooks else _nullcontext()):
                _, cache = model.run_with_cache(
                    tokens, names_filter=lambda n: n in want, return_type=None
                )

            seq = tokens.shape[1]
            d = direction.to(model_device(model)).float()

            # [n_layers, seq, d_model] on the model device for the unembed pass.
            resid = torch.stack(
                [cache[resid_hook_name(l)][0].float() for l in range(nl)], dim=0
            )

            norms = resid.norm(dim=-1)                        # [nl, seq]
            proj = torch.einsum("lsd,d->ls", resid, d)        # [nl, seq]

            # Logit lens: per layer, ln_final -> unembed -> top token/prob.
            lens: list[list[dict]] = [[None] * nl for _ in range(seq)]  # [token][layer]
            with torch.no_grad():
                for l in range(nl):
                    normed = model.ln_final(resid[l].unsqueeze(0))       # [1, seq, d]
                    logits_l = model.unembed(normed)[0].float()          # [seq, vocab]
                    probs = torch.softmax(logits_l, dim=-1)
                    top = probs.argmax(dim=-1)                           # [seq]
                    topp = probs.gather(-1, top.unsqueeze(-1)).squeeze(-1)
                    for t in range(seq):
                        lens[t][l] = {
                            "layer": l,
                            "top_token": model.to_single_str_token(int(top[t])),
                            "prob": float(topp[t]),
                        }

            attention = cache[pattern_name][0].float().cpu().tolist()    # [head, seq, seq]
            tok_strs = model.to_str_tokens(tokens[0])

            norms_cpu = norms.transpose(0, 1).cpu().tolist()             # [token][layer]
            proj_cpu = proj.transpose(0, 1).cpu().tolist()               # [token][layer]

        return {
            "tokens": [str(t) for t in tok_strs],
            "resid_norm": norms_cpu,
            "concept_proj": proj_cpu,
            "logit_lens": lens,
            "attention_layer": att_layer,
            "attention": attention,
        }

    # ---- datasets (stretch) --------------------------------------------

    def dataset(self, behavior: str) -> dict:
        ds = load_dataset(behavior)
        return {"pos": list(ds.pos_prompts), "neg": list(ds.neg_prompts)}

    def behaviors(self) -> list[dict]:
        out = []
        for name in BEHAVIORS:
            ds = load_dataset(name)
            out.append({
                "name": name,
                "notes": ds.notes,
                "n_pairs": len(ds.pos_prompts),
                "steer_layer": ds.steer_layer,
                "steer_frac": ds.steer_frac,
            })
        return out


class _nullcontext:
    def __enter__(self): return None
    def __exit__(self, *a): return False


# Module-level singleton the server imports.
SESSION = Session()
