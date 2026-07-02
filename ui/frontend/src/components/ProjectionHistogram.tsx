import { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ProjectionResult } from "../api";

interface Props {
  projection: ProjectionResult | null;
  loading: boolean;
  error: string | null;
}

const POS_COLOR = "#f5a623";
const NEG_COLOR = "#4c8bf5";

interface Bin {
  center: number;
  lo: number;
  hi: number;
  pos: number;
  neg: number;
}

export default function ProjectionHistogram({
  projection,
  loading,
  error,
}: Props) {
  const bins = useMemo<Bin[]>(() => {
    if (!projection) return [];
    const { bins: edges, pos_counts, neg_counts } = projection.hist;
    const out: Bin[] = [];
    for (let i = 0; i < pos_counts.length; i++) {
      const lo = edges[i];
      const hi = edges[i + 1];
      out.push({
        lo,
        hi,
        center: (lo + hi) / 2,
        pos: pos_counts[i] ?? 0,
        neg: neg_counts[i] ?? 0,
      });
    }
    return out;
  }, [projection]);

  return (
    <div className="panel">
      <h2>How cleanly do they separate?</h2>
      <p className="panel-lead">
        The same left-to-right position, counted up as a histogram. The shaded
        band in the middle is the fuzzy overlap — the borderline examples the
        model finds genuinely ambiguous.
      </p>

      {loading && (
        <div className="state-line">
          <span className="spinner" /> projecting activations…
        </div>
      )}
      {error && !loading && <div className="error-line">{error}</div>}
      {!loading && !error && !projection && (
        <div className="state-line">No projection yet.</div>
      )}

      {!loading && !error && projection && bins.length > 0 && (
        <>
          <div style={{ width: "100%", height: 240 }}>
            <ResponsiveContainer>
              <BarChart
                data={bins}
                margin={{ top: 8, right: 12, bottom: 20, left: -18 }}
                barGap={-6}
              >
                <CartesianGrid stroke="#1e2633" vertical={false} />
                <XAxis
                  dataKey="center"
                  type="number"
                  domain={["dataMin", "dataMax"]}
                  tick={{ fill: "#8b95a5", fontSize: 10 }}
                  tickFormatter={(v: number) => v.toFixed(1)}
                  axisLine={{ stroke: "#242c3a" }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: "#8b95a5", fontSize: 10 }}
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
                  labelFormatter={(v: number) => `x ≈ ${v.toFixed(2)}`}
                />
                {/* Overlap zone shading */}
                <ReferenceArea
                  x1={projection.overlap_zone[0]}
                  x2={projection.overlap_zone[1]}
                  fill="#e6e9ef"
                  fillOpacity={0.08}
                  stroke="#e6e9ef"
                  strokeOpacity={0.25}
                />
                <Bar dataKey="pos" fillOpacity={0.6} isAnimationActive={false}>
                  {bins.map((_, i) => (
                    <Cell key={i} fill={POS_COLOR} />
                  ))}
                </Bar>
                <Bar dataKey="neg" fillOpacity={0.6} isAnimationActive={false}>
                  {bins.map((_, i) => (
                    <Cell key={i} fill={NEG_COLOR} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="legend">
            <span>
              <span className="swatch" style={{ background: POS_COLOR }} />
              pos
            </span>
            <span>
              <span className="swatch" style={{ background: NEG_COLOR }} />
              neg
            </span>
            <span>
              <span
                className="swatch"
                style={{ background: "rgba(230,233,239,0.25)" }}
              />
              overlap zone [{projection.overlap_zone[0].toFixed(2)},{" "}
              {projection.overlap_zone[1].toFixed(2)}]
            </span>
          </div>
          <div className="caption">
            near-zero projection = ambiguous / boundary examples (the
            &ldquo;determinate core vs ambiguous zone&rdquo; view).
          </div>
        </>
      )}
    </div>
  );
}
