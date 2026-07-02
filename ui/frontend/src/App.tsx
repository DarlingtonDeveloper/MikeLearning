import { useCallback, useEffect, useRef, useState } from "react";
import {
  getBehaviors,
  getModelInfo,
  getProjection,
  loadModel,
  probe,
  type Behavior,
  type ModelInfo,
  type ProbeResult,
  type ProjectionResult,
} from "./api";
import Controls from "./components/Controls";
import ProbePanel from "./components/ProbePanel";
import ProjectionScatter from "./components/ProjectionScatter";
import ProjectionHistogram from "./components/ProjectionHistogram";
import SteerPanel from "./components/SteerPanel";
import LayerSweepChart from "./components/LayerSweepChart";
import Internals from "./components/Internals";
import Tabs, { type TabItem } from "./components/Tabs";

const PROBE_DEBOUNCE_MS = 250;

type TabKey = "probe" | "steer" | "internals" | "layers";
const TABS: TabItem[] = [
  { key: "probe", label: "Probe" },
  { key: "steer", label: "Steer" },
  { key: "internals", label: "Internals" },
  { key: "layers", label: "Layers" },
];

function gapClass(gap: number): string {
  if (gap > 0.3) return "gap-green";
  if (gap > 0.1) return "gap-amber";
  return "gap-red";
}

export default function App() {
  // Owned selection state.
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [behaviors, setBehaviors] = useState<Behavior[]>([]);
  const [behavior, setBehavior] = useState<string>("negative");
  const [layer, setLayer] = useState<number>(0);
  const [steerFrac, setSteerFrac] = useState<number>(0.35);
  const [tab, setTab] = useState<TabKey>("probe");

  const [loadingModel, setLoadingModel] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);

  // Probe + projection results.
  const [probeResult, setProbeResult] = useState<ProbeResult | null>(null);
  const [probeLoading, setProbeLoading] = useState(false);
  const [probeError, setProbeError] = useState<string | null>(null);

  const [projection, setProjection] = useState<ProjectionResult | null>(null);
  const [projLoading, setProjLoading] = useState(false);
  const [projError, setProjError] = useState<string | null>(null);

  const modelLoaded = modelInfo !== null;

  // Debounce + race-guard for probe/projection.
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const reqIdRef = useRef(0);

  // On mount: probe /model/info; if loaded, fetch behaviors.
  useEffect(() => {
    let cancelled = false;
    getModelInfo()
      .then(async (info) => {
        if (cancelled) return;
        setModelInfo(info);
        if (info) {
          setLayer(Math.floor((info.n_layers - 1) / 2));
          try {
            const bs = await getBehaviors();
            if (!cancelled) setBehaviors(bs);
          } catch {
            /* behaviors are non-critical on boot */
          }
        }
      })
      .catch((err: unknown) => {
        if (!cancelled)
          setModelError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleLoadModel = useCallback(async (name: string) => {
    setLoadingModel(true);
    setModelError(null);
    try {
      const info = await loadModel(name);
      setModelInfo(info);
      setLayer(Math.floor((info.n_layers - 1) / 2));
      try {
        const bs = await getBehaviors();
        setBehaviors(bs);
      } catch {
        /* non-critical */
      }
    } catch (err) {
      setModelError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingModel(false);
    }
  }, []);

  // Fetch probe + projection whenever (behavior, layer) change and model loaded.
  useEffect(() => {
    if (!modelLoaded) return;
    if (debounceRef.current) clearTimeout(debounceRef.current);

    debounceRef.current = setTimeout(() => {
      const reqId = ++reqIdRef.current;
      setProbeLoading(true);
      setProbeError(null);
      setProjLoading(true);
      setProjError(null);

      probe(behavior, layer)
        .then((res) => {
          if (reqId !== reqIdRef.current) return;
          setProbeResult(res);
        })
        .catch((err: unknown) => {
          if (reqId !== reqIdRef.current) return;
          setProbeError(err instanceof Error ? err.message : String(err));
          setProbeResult(null);
        })
        .finally(() => {
          if (reqId === reqIdRef.current) setProbeLoading(false);
        });

      getProjection(behavior, layer)
        .then((res) => {
          if (reqId !== reqIdRef.current) return;
          setProjection(res);
        })
        .catch((err: unknown) => {
          if (reqId !== reqIdRef.current) return;
          setProjError(err instanceof Error ? err.message : String(err));
          setProjection(null);
        })
        .finally(() => {
          if (reqId === reqIdRef.current) setProjLoading(false);
        });
    }, PROBE_DEBOUNCE_MS);

    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current);
    };
  }, [behavior, layer, modelLoaded]);

  const handleSelectLayer = useCallback((l: number) => {
    setLayer(l);
  }, []);

  // Switching behavior jumps to that behavior's recommended steer layer + strength
  // (empirically found; the best steer layer differs per behavior), clamped to the
  // loaded model. So each behavior shows an effect immediately instead of a dead dial.
  const handleBehaviorChange = useCallback(
    (b: string) => {
      setBehavior(b);
      const info = behaviors.find((x) => x.name === b);
      if (info) {
        const maxLayer = modelInfo ? modelInfo.n_layers - 1 : info.steer_layer;
        setLayer(Math.min(info.steer_layer, maxLayer));
        setSteerFrac(info.steer_frac);
      }
    },
    [behaviors, modelInfo],
  );

  return (
    <div className="app">
      <Controls
        modelInfo={modelInfo}
        behaviors={behaviors}
        behavior={behavior}
        layer={layer}
        loadingModel={loadingModel}
        modelError={modelError}
        onLoadModel={(n) => void handleLoadModel(n)}
        onBehaviorChange={handleBehaviorChange}
        onLayerChange={setLayer}
      />

      <main className="main">
        <div className="main-topbar">
          <div className="crumbs">
            <span className="crumb strong">
              {modelInfo ? modelInfo.model_name : "no model"}
            </span>
            <span className="crumb-sep">›</span>
            <span className="crumb">{behavior}</span>
            <span className="crumb-sep">›</span>
            <span className="crumb">layer {layer}</span>
          </div>
          {probeResult && (
            <div className={`gap-chip ${gapClass(probeResult.gap)}`}>
              gap {probeResult.gap.toFixed(3)}
            </div>
          )}
        </div>

        {!modelLoaded && !loadingModel && (
          <div className="panel">
            <h2>No model loaded</h2>
            <div className="state-line">
              Pick a model in the left rail (default{" "}
              <span className="mono">gpt2</span>) and press{" "}
              <strong>Load model</strong> to begin.
            </div>
          </div>
        )}

        <Tabs
          tabs={TABS}
          active={tab}
          onChange={(k) => setTab(k as TabKey)}
          disabled={!modelLoaded}
        />

        {/* All tab bodies stay mounted (hidden when inactive) so per-tab state
            — prompt, scrub position, fetched trace — persists across switches. */}
        <div className="tab-body" hidden={tab !== "probe"}>
          <div className="grid-3">
            <ProbePanel
              probe={probeResult}
              loading={probeLoading}
              error={probeError}
            />
            <ProjectionScatter
              projection={projection}
              frac={steerFrac}
              residNorm={probeResult?.resid_norm ?? null}
              loading={projLoading}
              error={projError}
            />
            <ProjectionHistogram
              projection={projection}
              loading={projLoading}
              error={projError}
            />
          </div>
        </div>

        <div className="tab-body" hidden={tab !== "steer"}>
          <SteerPanel
            behavior={behavior}
            layer={layer}
            residNorm={probeResult?.resid_norm ?? null}
            modelLoaded={modelLoaded}
            frac={steerFrac}
            onFracChange={setSteerFrac}
          />
        </div>

        <div className="tab-body" hidden={tab !== "internals"}>
          <Internals
            behavior={behavior}
            layer={layer}
            nLayers={modelInfo?.n_layers ?? 0}
            frac={steerFrac}
            onFracChange={setSteerFrac}
            modelLoaded={modelLoaded}
            active={tab === "internals"}
          />
        </div>

        <div className="tab-body" hidden={tab !== "layers"}>
          <LayerSweepChart
            behavior={behavior}
            modelLoaded={modelLoaded}
            onSelectLayer={handleSelectLayer}
            active={tab === "layers"}
          />
        </div>
      </main>
    </div>
  );
}
