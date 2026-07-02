import { useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { getLayerSweep, type LayerSweepRow } from "../api";

interface Props {
  behavior: string;
  modelLoaded: boolean;
  onSelectLayer: (layer: number) => void;
  active: boolean; // only fetch (the ~90s sweep) when this tab is visible
}

interface ChartClickState {
  activeLabel?: string | number;
}

export default function LayerSweepChart({
  behavior,
  modelLoaded,
  onSelectLayer,
  active,
}: Props) {
  const [rows, setRows] = useState<LayerSweepRow[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    // Defer the expensive layer sweep until the tab is actually viewed.
    if (!modelLoaded || !active) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    getLayerSweep(behavior)
      .then((data) => {
        if (!cancelled) setRows(data);
      })
      .catch((err: unknown) => {
        if (!cancelled)
          setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [behavior, modelLoaded, active]);

  const best = useMemo(() => rows.find((r) => r.best) ?? null, [rows]);

  return (
    <div className="panel">
      <h2>Which layer holds the concept?</h2>
      <p className="panel-lead">
        The probe, run at every layer. The blue line is how cleanly the concept
        separates; the dashed line is the typical activation size, which grows
        with depth — that&rsquo;s why the steering dial is a <em>fraction</em>,
        not a fixed number. Click any point to jump to that layer.
      </p>

      {loading && (
        <div className="state-line">
          <span className="spinner" /> sweeping layers…
        </div>
      )}
      {error && !loading && <div className="error-line">{error}</div>}
      {!loading && !error && !modelLoaded && (
        <div className="state-line">Load a model to sweep layers.</div>
      )}

      {!loading && !error && rows.length > 0 && (
        <>
          <div style={{ width: "100%", height: 260 }}>
            <ResponsiveContainer>
              <LineChart
                data={rows}
                margin={{ top: 10, right: 46, bottom: 20, left: -14 }}
                onClick={(state: ChartClickState) => {
                  if (state?.activeLabel != null)
                    onSelectLayer(Number(state.activeLabel));
                }}
                style={{ cursor: "pointer" }}
              >
                <CartesianGrid stroke="#1e2633" />
                <XAxis
                  dataKey="layer"
                  type="number"
                  domain={["dataMin", "dataMax"]}
                  tick={{ fill: "#8b95a5", fontSize: 11 }}
                  axisLine={{ stroke: "#242c3a" }}
                  tickLine={false}
                  label={{
                    value: "layer",
                    position: "insideBottom",
                    offset: -8,
                    fill: "#8b95a5",
                    fontSize: 11,
                  }}
                />
                <YAxis
                  yAxisId="gap"
                  tick={{ fill: "#8b95a5", fontSize: 11 }}
                  axisLine={{ stroke: "#242c3a" }}
                  tickLine={false}
                />
                <YAxis
                  yAxisId="resid"
                  orientation="right"
                  tick={{ fill: "#8b95a5", fontSize: 11 }}
                  axisLine={{ stroke: "#242c3a" }}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={{
                    background: "#1a2029",
                    border: "1px solid #242c3a",
                    borderRadius: 6,
                    fontSize: 12,
                  }}
                  labelStyle={{ color: "#e6e9ef" }}
                  labelFormatter={(v: number) => `layer ${v}`}
                />
                {best && (
                  <ReferenceLine
                    yAxisId="gap"
                    x={best.layer}
                    stroke="#3fb950"
                    strokeDasharray="4 3"
                    label={{
                      value: `best · L${best.layer}`,
                      fill: "#3fb950",
                      fontSize: 11,
                      position: "top",
                    }}
                  />
                )}
                {best && (
                  <ReferenceDot
                    yAxisId="gap"
                    x={best.layer}
                    y={best.gap}
                    r={6}
                    fill="#3fb950"
                    stroke="#0f131b"
                    strokeWidth={2}
                  />
                )}
                <Line
                  yAxisId="gap"
                  type="monotone"
                  dataKey="gap"
                  stroke="#4c8bf5"
                  strokeWidth={2}
                  isAnimationActive={false}
                  dot={{ r: 3.5, fill: "#4c8bf5", strokeWidth: 0 }}
                  activeDot={{ r: 6, fill: "#4c8bf5", strokeWidth: 0 }}
                />
                <Line
                  yAxisId="resid"
                  type="monotone"
                  dataKey="resid_norm"
                  stroke="#8b95a5"
                  strokeWidth={1.5}
                  strokeDasharray="5 4"
                  isAnimationActive={false}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="legend">
            <span>
              <span className="swatch" style={{ background: "#4c8bf5" }} />
              gap (left axis)
            </span>
            <span>
              <span className="swatch" style={{ background: "#8b95a5" }} />
              resid_norm (right axis)
            </span>
            <span>
              <span className="swatch" style={{ background: "#3fb950" }} />
              best layer
            </span>
          </div>
          <div className="caption">
            Click a point to jump to that layer. resid_norm grows across depth,
            so an <em>absolute</em> steering coefficient means different things
            at different layers and doesn&rsquo;t transfer — but a{" "}
            <em>fraction</em> of resid_norm does, which is why steering is
            parameterized by frac.
          </div>
        </>
      )}
    </div>
  );
}
