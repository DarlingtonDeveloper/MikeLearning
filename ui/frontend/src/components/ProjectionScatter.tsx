import { useMemo } from "react";
import { scaleLinear } from "d3-scale";
import type { ProjectionResult } from "../api";

interface Props {
  projection: ProjectionResult | null;
  frac: number;
  residNorm: number | null;
  loading: boolean;
  error: string | null;
}

const POS_COLOR = "#f5a623";
const NEG_COLOR = "#4c8bf5";

const WIDTH = 460;
const HEIGHT = 300;
const MARGIN = { top: 16, right: 16, bottom: 40, left: 44 };

export default function ProjectionScatter({
  projection,
  frac,
  residNorm,
  loading,
  error,
}: Props) {
  const innerW = WIDTH - MARGIN.left - MARGIN.right;
  const innerH = HEIGHT - MARGIN.top - MARGIN.bottom;

  const layout = useMemo(() => {
    if (!projection || projection.points.length === 0) return null;
    const xs = projection.points.map((p) => p.x);
    const ys = projection.points.map((p) => p.y);
    let xMin = Math.min(...xs);
    let xMax = Math.max(...xs);
    let yMin = Math.min(...ys);
    let yMax = Math.max(...ys);

    // Ensure x=0 boundary and the steer marker are in view.
    const steerX = residNorm != null ? frac * residNorm : 0;
    xMin = Math.min(xMin, 0, steerX);
    xMax = Math.max(xMax, 0, steerX);

    // Pad domains a touch so points aren't on the edge.
    const xPad = (xMax - xMin) * 0.05 || 1;
    const yPad = (yMax - yMin) * 0.05 || 1;

    const xScale = scaleLinear()
      .domain([xMin - xPad, xMax + xPad])
      .range([0, innerW]);
    const yScale = scaleLinear()
      .domain([yMin - yPad, yMax + yPad])
      .range([innerH, 0]);

    return { xScale, yScale, steerX };
  }, [projection, frac, residNorm, innerW, innerH]);

  const xTicks = layout ? layout.xScale.ticks(6) : [];
  const yTicks = layout ? layout.yScale.ticks(5) : [];

  return (
    <div className="panel">
      <h2>Watch the two groups separate</h2>
      <p className="panel-lead">
        Each dot is one example, placed left-to-right by how much of the concept
        it carries. When the model really represents the concept, the two colours
        pull apart into distinct clouds. The green marker shows where the current
        steering dial would push an example.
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

      {!loading && !error && projection && layout && (
        <>
          <svg
            width="100%"
            viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
            role="img"
            aria-label="projection scatter plot"
          >
            <g transform={`translate(${MARGIN.left},${MARGIN.top})`}>
              {/* Y grid + ticks */}
              {yTicks.map((t) => {
                const y = layout.yScale(t);
                return (
                  <g key={`y${t}`}>
                    <line
                      x1={0}
                      x2={innerW}
                      y1={y}
                      y2={y}
                      stroke="#1e2633"
                      strokeWidth={1}
                    />
                    <text
                      x={-8}
                      y={y}
                      textAnchor="end"
                      dominantBaseline="middle"
                      fill="#8b95a5"
                      fontSize={10}
                    >
                      {t}
                    </text>
                  </g>
                );
              })}
              {/* X ticks */}
              {xTicks.map((t) => {
                const x = layout.xScale(t);
                return (
                  <g key={`x${t}`}>
                    <line
                      x1={x}
                      x2={x}
                      y1={0}
                      y2={innerH}
                      stroke="#1e2633"
                      strokeWidth={1}
                    />
                    <text
                      x={x}
                      y={innerH + 16}
                      textAnchor="middle"
                      fill="#8b95a5"
                      fontSize={10}
                    >
                      {t}
                    </text>
                  </g>
                );
              })}

              {/* Points */}
              {projection.points.map((p, i) => (
                <circle
                  key={i}
                  cx={layout.xScale(p.x)}
                  cy={layout.yScale(p.y)}
                  r={3}
                  fill={p.label === "pos" ? POS_COLOR : NEG_COLOR}
                  fillOpacity={0.72}
                />
              ))}

              {/* Decision boundary at x=0 */}
              <line
                x1={layout.xScale(0)}
                x2={layout.xScale(0)}
                y1={0}
                y2={innerH}
                stroke="#e6e9ef"
                strokeWidth={1.5}
                strokeDasharray="4 3"
              />
              <text
                x={layout.xScale(0) + 4}
                y={12}
                fill="#e6e9ef"
                fontSize={10}
              >
                x = 0
              </text>

              {/* Steer marker at frac * resid_norm */}
              {residNorm != null && (
                <>
                  <line
                    x1={layout.xScale(layout.steerX)}
                    x2={layout.xScale(layout.steerX)}
                    y1={0}
                    y2={innerH}
                    stroke="#3fb950"
                    strokeWidth={1.5}
                  />
                  <text
                    x={layout.xScale(layout.steerX) + 4}
                    y={24}
                    fill="#3fb950"
                    fontSize={10}
                  >
                    steer +{layout.steerX.toFixed(1)}
                  </text>
                </>
              )}

              {/* X axis label */}
              <text
                x={innerW / 2}
                y={innerH + 34}
                textAnchor="middle"
                fill="#8b95a5"
                fontSize={11}
              >
                {projection.x_axis}
              </text>
            </g>
          </svg>

          <div className="legend">
            <span>
              <span className="swatch" style={{ background: POS_COLOR }} />
              pos
            </span>
            <span>
              <span className="swatch" style={{ background: NEG_COLOR }} />
              neg
            </span>
            <span className="muted">
              green line = frac × resid_norm along the direction
            </span>
          </div>
          <div className="caption">
            y-axis: {projection.y_axis}. x values are dot products with the unit
            steering direction, so the steer coefficient sits at{" "}
            <span className="mono">
              {residNorm != null ? (frac * residNorm).toFixed(2) : "—"}
            </span>{" "}
            in the same units.
          </div>
        </>
      )}
    </div>
  );
}
