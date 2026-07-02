"""FastAPI app exposing the probe/steer pipeline over HTTP + SSE.

Thin routing layer over `session.SESSION` (the resident model + caches). The
model loads once and stays put; switching behavior/layer never reloads it.

Run: ./run.sh   (uvicorn server:app --reload --port 8000)
"""

from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

import schemas
from catalog import CURATED_MODELS
from session import SESSION, ModelNotLoaded

app = FastAPI(title="Probe + Steering UI backend")

# Local dev tool: permissive CORS so the Vite dev server (:5173) can call us and
# read the SSE stream cross-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/models", response_model=list[schemas.ModelOption])
def models():
    return CURATED_MODELS


@app.post("/model/load", response_model=schemas.ModelInfoResponse)
def model_load(req: schemas.ModelLoadRequest):
    try:
        info = SESSION.load(req.model_name)
    except Exception as e:  # gated access, missing HF token, OOM, bad name...
        raise HTTPException(status_code=400, detail=_human_load_error(req.model_name, e))
    return info.__dict__


def _human_load_error(name: str, e: Exception) -> str:
    msg = str(e)
    low = msg.lower()
    if "gated" in low or "401" in low or "403" in low or "token" in low or "authenticate" in low:
        return (f"Could not load '{name}': it looks gated. Run `huggingface-cli login` "
                f"with a token that has access, then retry. ({type(e).__name__})")
    if "out of memory" in low or "cuda out of memory" in low or "mps backend out of memory" in low:
        return f"Could not load '{name}': out of memory. Try a smaller model. ({type(e).__name__})"
    # Keep it to one readable line, not a stack trace.
    return f"Could not load '{name}': {msg.splitlines()[0][:200]}"


@app.get("/model/info", response_model=schemas.ModelInfoResponse)
def model_info():
    try:
        return SESSION.info().__dict__
    except ModelNotLoaded:
        raise HTTPException(status_code=409, detail="no model loaded")


@app.get("/behaviors", response_model=list[schemas.BehaviorInfo])
def behaviors():
    return SESSION.behaviors()


def _require_model():
    try:
        SESSION.info()
    except ModelNotLoaded:
        raise HTTPException(status_code=409, detail="no model loaded; POST /model/load first")


@app.post("/probe", response_model=schemas.ProbeResponse)
def probe(req: schemas.ProbeRequest):
    _require_model()
    return SESSION.probe(req.behavior, req.layer)


@app.get("/projection", response_model=schemas.ProjectionResponse)
def projection(behavior: str = Query(...), layer: int = Query(...)):
    _require_model()
    return SESSION.projection(behavior, layer)


@app.post("/steer/stream")
def steer_stream(req: schemas.SteerStreamRequest):
    _require_model()

    def event_gen():
        # SSE frames: `data: {json}\n\n`. Token events then a final done event.
        for kind, payload in SESSION.steer_stream(req.behavior, req.layer, req.frac, req.prompt):
            if kind == "token":
                yield f"data: {json.dumps({'token': payload})}\n\n"
            else:  # done
                yield f"data: {json.dumps({'done': True, **payload})}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/steer/sweep", response_model=list[schemas.SweepItem])
def steer_sweep(req: schemas.SteerSweepRequest):
    _require_model()
    return SESSION.steer_sweep(req.behavior, req.layer, req.fracs, req.prompt)


@app.get("/layer_sweep", response_model=list[schemas.LayerSweepItem])
def layer_sweep(behavior: str = Query(...)):
    _require_model()
    return SESSION.layer_sweep(behavior)


@app.post("/internals/run", response_model=schemas.InternalsResponse)
def internals_run(req: schemas.InternalsRunRequest):
    _require_model()
    return SESSION.internals_run(
        req.behavior, req.layer, req.prompt, req.frac,
        attention_layer=req.attention_layer, max_new=req.max_new,
    )


@app.get("/dataset/{behavior}", response_model=schemas.DatasetResponse)
def get_dataset(behavior: str):
    return SESSION.dataset(behavior)
