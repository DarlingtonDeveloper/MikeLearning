// Typed fetch client + SSE-over-fetch helper for the steering pipeline backend.

export const API_BASE: string =
  (import.meta.env.VITE_API_BASE as string | undefined) ?? "http://localhost:8000";

// ---------------------------------------------------------------------------
// Response types (match the backend contract exactly).
// ---------------------------------------------------------------------------

export interface HealthResponse {
  ok: boolean;
}

export interface ModelInfo {
  model_name: string;
  n_layers: number;
  d_model: number;
  device: string;
}

export interface Behavior {
  name: string;
  notes: string;
  n_pairs: number;
  steer_layer: number; // recommended starting layer for steering
  steer_frac: number; // recommended starting strength
}

export interface ProbeResult {
  real_acc: number;
  control_acc: number;
  gap: number;
  leakage_acc: number;
  cosine: number;
  n: number;
  resid_norm: number;
}

export type ProjectionLabel = "pos" | "neg";

export interface ProjectionPoint {
  x: number;
  y: number;
  label: ProjectionLabel;
}

export interface ProjectionHist {
  bins: number[]; // length N+1 edges
  pos_counts: number[]; // length N
  neg_counts: number[]; // length N
}

export interface ProjectionResult {
  points: ProjectionPoint[];
  x_axis: string;
  y_axis: string;
  hist: ProjectionHist;
  overlap_zone: [number, number];
}

export interface SweepRow {
  frac: number;
  magnitude: number;
  text: string;
}

export interface LayerSweepRow {
  layer: number;
  gap: number;
  resid_norm: number;
  best: boolean;
}

export interface Dataset {
  pos: string[];
  neg: string[];
}

// Streaming events.
export interface SteerTokenEvent {
  token: string;
}

export interface SteerDoneEvent {
  done: true;
  magnitude: number;
  resid_norm: number;
  frac: number;
}

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function jsonFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body && typeof body.detail === "string") detail = body.detail;
    } catch {
      // ignore parse failures; use statusText
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

// ---------------------------------------------------------------------------
// Endpoints.
// ---------------------------------------------------------------------------

export function getHealth(): Promise<HealthResponse> {
  return jsonFetch<HealthResponse>("/health");
}

export function loadModel(modelName: string): Promise<ModelInfo> {
  return jsonFetch<ModelInfo>("/model/load", {
    method: "POST",
    body: JSON.stringify({ model_name: modelName }),
  });
}

/**
 * Returns the loaded model info, or null when the backend responds 409
 * (no model loaded yet).
 */
export async function getModelInfo(): Promise<ModelInfo | null> {
  try {
    return await jsonFetch<ModelInfo>("/model/info");
  } catch (err) {
    if (err instanceof ApiError && err.status === 409) return null;
    throw err;
  }
}

export function getBehaviors(): Promise<Behavior[]> {
  return jsonFetch<Behavior[]>("/behaviors");
}

export function probe(behavior: string, layer: number): Promise<ProbeResult> {
  return jsonFetch<ProbeResult>("/probe", {
    method: "POST",
    body: JSON.stringify({ behavior, layer }),
  });
}

export function getProjection(
  behavior: string,
  layer: number,
): Promise<ProjectionResult> {
  const params = new URLSearchParams({
    behavior,
    layer: String(layer),
  });
  return jsonFetch<ProjectionResult>(`/projection?${params.toString()}`);
}

export function steerSweep(
  behavior: string,
  layer: number,
  fracs: number[],
  prompt: string,
): Promise<SweepRow[]> {
  return jsonFetch<SweepRow[]>("/steer/sweep", {
    method: "POST",
    body: JSON.stringify({ behavior, layer, fracs, prompt }),
  });
}

export function getLayerSweep(behavior: string): Promise<LayerSweepRow[]> {
  const params = new URLSearchParams({ behavior });
  return jsonFetch<LayerSweepRow[]>(`/layer_sweep?${params.toString()}`);
}

export function getDataset(behavior: string): Promise<Dataset> {
  return jsonFetch<Dataset>(`/dataset/${encodeURIComponent(behavior)}`);
}

// ---------------------------------------------------------------------------
// v2 — model catalog + internals trace.
// ---------------------------------------------------------------------------

export interface ModelOption {
  name: string;
  label: string;
  params: string;
  needs_token: boolean;
  device_hint: string;
  note: string;
}

export function getModels(): Promise<ModelOption[]> {
  return jsonFetch<ModelOption[]>("/models");
}

export interface LensCell {
  layer: number;
  top_token: string;
  prob: number;
}

export interface InternalsResult {
  tokens: string[]; // full sequence (prompt + generated)
  resid_norm: number[][]; // [token][layer]
  concept_proj: number[][]; // [token][layer]
  logit_lens: LensCell[][]; // [token][layer]
  attention_layer: number;
  attention: number[][][]; // [head][seq][seq]
}

export interface InternalsParams {
  behavior: string;
  layer: number;
  prompt: string;
  frac: number;
  attention_layer?: number;
  max_new?: number;
}

export function runInternals(p: InternalsParams): Promise<InternalsResult> {
  return jsonFetch<InternalsResult>("/internals/run", {
    method: "POST",
    body: JSON.stringify(p),
  });
}

// ---------------------------------------------------------------------------
// SSE-over-fetch: POST /steer/stream with a body, stream tokens back.
// ---------------------------------------------------------------------------

export interface SteerStreamParams {
  behavior: string;
  layer: number;
  frac: number;
  prompt: string;
}

export interface SteerStreamHandlers {
  onToken: (token: string) => void;
  onDone: (event: SteerDoneEvent) => void;
  onError?: (err: unknown) => void;
  signal?: AbortSignal;
}

function isDoneEvent(v: unknown): v is SteerDoneEvent {
  return (
    typeof v === "object" &&
    v !== null &&
    (v as { done?: unknown }).done === true
  );
}

function isTokenEvent(v: unknown): v is SteerTokenEvent {
  return (
    typeof v === "object" &&
    v !== null &&
    typeof (v as { token?: unknown }).token === "string"
  );
}

/**
 * POST to /steer/stream and consume the text/event-stream response body.
 * Splits on blank lines ("\n\n"), parses "data:" payloads as JSON, and
 * dispatches token / done events. Pass an AbortSignal to cancel.
 */
export async function steerStream(
  params: SteerStreamParams,
  handlers: SteerStreamHandlers,
): Promise<void> {
  const { onToken, onDone, onError, signal } = handlers;
  try {
    const res = await fetch(`${API_BASE}/steer/stream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify(params),
      signal,
    });

    if (!res.ok || !res.body) {
      throw new ApiError(res.status, res.statusText || "stream failed");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    // Parse one SSE record (may contain multiple "data:" lines).
    const handleRecord = (record: string): void => {
      const dataLines = record
        .split("\n")
        .map((l) => l.replace(/\r$/, ""))
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trimStart());
      if (dataLines.length === 0) return;
      const payload = dataLines.join("\n");
      if (payload === "" || payload === "[DONE]") return;
      let parsed: unknown;
      try {
        parsed = JSON.parse(payload);
      } catch {
        return; // ignore malformed payloads
      }
      if (isDoneEvent(parsed)) {
        onDone(parsed);
      } else if (isTokenEvent(parsed)) {
        onToken(parsed.token);
      }
    };

    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let sepIdx: number;
      // Records are separated by a blank line ("\n\n").
      while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
        const record = buffer.slice(0, sepIdx);
        buffer = buffer.slice(sepIdx + 2);
        handleRecord(record);
      }
    }
    // Flush any trailing record.
    buffer += decoder.decode();
    if (buffer.trim() !== "") handleRecord(buffer);
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      return; // cancellation is not an error
    }
    if (onError) onError(err);
    else throw err;
  }
}
