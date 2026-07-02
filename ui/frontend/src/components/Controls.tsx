import { useEffect, useState, type CSSProperties } from "react";
import { getModels, type Behavior, type ModelInfo, type ModelOption } from "../api";

// Shown until GET /models responds (it works even before a model is loaded).
const FALLBACK_MODELS: ModelOption[] = [
  {
    name: "gpt2",
    label: "GPT-2 small",
    params: "124M",
    needs_token: false,
    device_hint: "cpu",
    note: "default",
  },
];

interface Props {
  modelInfo: ModelInfo | null;
  behaviors: Behavior[];
  behavior: string;
  layer: number;
  loadingModel: boolean;
  modelError: string | null;
  onLoadModel: (name: string) => void;
  onBehaviorChange: (behavior: string) => void;
  onLayerChange: (layer: number) => void;
}

export default function Controls({
  modelInfo,
  behaviors,
  behavior,
  layer,
  loadingModel,
  modelError,
  onLoadModel,
  onBehaviorChange,
  onLayerChange,
}: Props) {
  const [models, setModels] = useState<ModelOption[]>(FALLBACK_MODELS);
  const [selectedModel, setSelectedModel] = useState("gpt2");
  const loaded = modelInfo !== null;
  const maxLayer = loaded ? Math.max(0, modelInfo.n_layers - 1) : 0;
  const selected = models.find((m) => m.name === selectedModel) ?? null;

  useEffect(() => {
    let cancelled = false;
    getModels()
      .then((ms) => {
        if (!cancelled && ms.length > 0) setModels(ms);
      })
      .catch(() => {
        /* keep the fallback list */
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="rail">
      <div className="brand">
        <div className="brand-mark" />
        <div>
          <h1>Steering Pipeline</h1>
          <div className="subtitle">Read a concept, then steer it.</div>
        </div>
      </div>

      <div className="rail-section">Model</div>

      {/* Model status */}
      <div className="field">
        <span
          className="status"
          title={loaded ? "model loaded" : "no model loaded"}
        >
          <span className={`dot ${loaded ? "ok" : "bad"}`} />
          {loaded ? (
            <span className="mono">{modelInfo.model_name}</span>
          ) : (
            "no model loaded"
          )}
        </span>
      </div>

      <div className="field">
        <label htmlFor="model-select">Model</label>
        <select
          id="model-select"
          value={selectedModel}
          onChange={(e) => setSelectedModel(e.target.value)}
          disabled={loadingModel}
        >
          {models.map((m) => (
            <option key={m.name} value={m.name}>
              {m.label} · {m.params}
              {m.needs_token ? " 🔒" : ""}
            </option>
          ))}
        </select>
        {selected && (
          <div className="caption">
            {selected.device_hint}
            {selected.note ? ` · ${selected.note}` : ""}
            {selected.needs_token && (
              <span className="warn" title="requires HF_TOKEN">
                {" "}
                · 🔒 requires HF_TOKEN (huggingface-cli login)
              </span>
            )}
          </div>
        )}
        <div className="btn-row">
          <button
            onClick={() => onLoadModel(selectedModel)}
            disabled={loadingModel || selectedModel === ""}
          >
            {loadingModel ? "Loading…" : loaded ? "Reload model" : "Load model"}
          </button>
          {loadingModel && <span className="spinner" />}
        </div>
        {modelError && <div className="error-line">{modelError}</div>}
      </div>

      {loaded && (
        <div className="field">
          <div className="kv">
            <span className="k">device</span>
            <span className="v">{modelInfo.device}</span>
          </div>
          <div className="kv">
            <span className="k">d_model</span>
            <span className="v">{modelInfo.d_model}</span>
          </div>
          <div className="kv">
            <span className="k">n_layers</span>
            <span className="v">{modelInfo.n_layers}</span>
          </div>
        </div>
      )}

      <div className="rail-section">Dataset</div>

      {/* Behavior selector */}
      <div className="field">
        <label htmlFor="behavior">Behavior</label>
        <select
          id="behavior"
          value={behavior}
          onChange={(e) => onBehaviorChange(e.target.value)}
          disabled={!loaded}
        >
          {(behaviors.length > 0
            ? behaviors
            : (["negative", "chinese", "angry", "lying"] as const).map((n) => ({
                name: n,
                notes: "",
                n_pairs: 0,
              }))
          ).map((b) => (
            <option key={b.name} value={b.name}>
              {b.name}
            </option>
          ))}
        </select>
        {(() => {
          const b = behaviors.find((x) => x.name === behavior);
          if (!b) return null;
          return (
            <div className="caption">
              {b.notes}
              {b.n_pairs > 0 ? ` · ${b.n_pairs} pairs` : ""}
            </div>
          );
        })()}
      </div>

      <div className="rail-section">Layer</div>

      {/* Layer selector */}
      <div className="field">
        <label htmlFor="layer">
          Layer <span className="mono">{layer}</span> / {maxLayer}
        </label>
        <input
          id="layer"
          type="range"
          min={0}
          max={maxLayer}
          step={1}
          value={layer}
          disabled={!loaded}
          onChange={(e) => onLayerChange(Number(e.target.value))}
          style={
            {
              "--fill": `${maxLayer > 0 ? (layer / maxLayer) * 100 : 0}%`,
            } as CSSProperties
          }
        />
        <div className="slider-readout">
          <span className="muted">0</span>
          <span className="muted">{maxLayer}</span>
        </div>
      </div>
    </div>
  );
}
