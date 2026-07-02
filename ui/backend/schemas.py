"""Pydantic request/response models for the backend API.

Field names match the UI spec's API contract exactly -- the frontend's
TypeScript interfaces mirror these.
"""

from __future__ import annotations

from pydantic import BaseModel


# ---- requests -------------------------------------------------------------

class ModelLoadRequest(BaseModel):
    model_name: str = "gpt2"


class ProbeRequest(BaseModel):
    behavior: str
    layer: int


class SteerStreamRequest(BaseModel):
    behavior: str
    layer: int
    frac: float
    prompt: str


class InternalsRunRequest(BaseModel):
    behavior: str
    layer: int
    prompt: str
    frac: float = 0.0
    model: str | None = None            # informational; the resident model is used
    attention_layer: int | None = None  # default: the selected layer
    max_new: int = 24                   # capped server-side (<= 48)


class SteerSweepRequest(BaseModel):
    behavior: str
    layer: int
    fracs: list[float]
    prompt: str


class DatasetPutRequest(BaseModel):
    pos: list[str]
    neg: list[str]


# ---- responses ------------------------------------------------------------

class ModelInfoResponse(BaseModel):
    model_name: str
    n_layers: int
    d_model: int
    device: str


class BehaviorInfo(BaseModel):
    name: str
    notes: str
    n_pairs: int
    steer_layer: int
    steer_frac: float


class ProbeResponse(BaseModel):
    real_acc: float
    control_acc: float
    gap: float
    leakage_acc: float
    cosine: float
    n: int
    resid_norm: float


class ProjectionPoint(BaseModel):
    x: float
    y: float
    label: str


class Histogram(BaseModel):
    bins: list[float]
    pos_counts: list[int]
    neg_counts: list[int]


class ProjectionResponse(BaseModel):
    points: list[ProjectionPoint]
    x_axis: str
    y_axis: str
    hist: Histogram
    overlap_zone: list[float]


class SweepItem(BaseModel):
    frac: float
    magnitude: float
    text: str


class LayerSweepItem(BaseModel):
    layer: int
    gap: float
    resid_norm: float
    best: bool


class DatasetResponse(BaseModel):
    pos: list[str]
    neg: list[str]


class ModelOption(BaseModel):
    name: str
    label: str
    params: str
    needs_token: bool
    device_hint: str
    note: str


class LensCell(BaseModel):
    layer: int
    top_token: str
    prob: float


class InternalsResponse(BaseModel):
    tokens: list[str]                       # full sequence (prompt + generated)
    resid_norm: list[list[float]]           # [token][layer] scalar
    concept_proj: list[list[float]]         # [token][layer] residual · direction
    logit_lens: list[list[LensCell]]        # [token][layer] top guess
    attention_layer: int
    attention: list[list[list[float]]]      # [head][seq][seq] for the chosen layer
