import { useMemo, type ReactNode } from "react";
import { truncateToken } from "./format";

// A scalar token × layer grid: rows = tokens, cols = layers, one number per
// (token, layer). This is deliberately a *low-dimensional* projection — see the
// HARD CONSTRAINT note in Internals.tsx about never rendering raw d_model dims.

interface TokenLayerHeatmapProps {
  data: number[][]; // [token][layer]
  tokens: string[];
  t: number; // scrubbed token row to highlight
  colorFor: (v: number) => string;
  markerCol?: number | null; // steered-layer column marker (concept view)
  markerLabel?: string;
  legend: ReactNode;
  caption: ReactNode;
}

function cellW(nLayers: number): number {
  if (nLayers <= 20) return 16;
  if (nLayers <= 36) return 11;
  return 8;
}

function cellH(seq: number): number {
  if (seq <= 24) return 15;
  if (seq <= 40) return 10;
  return 7;
}

export default function TokenLayerHeatmap({
  data,
  tokens,
  t,
  colorFor,
  markerCol,
  markerLabel,
  legend,
  caption,
}: TokenLayerHeatmapProps) {
  const seq = tokens.length;
  const nLayers = data[0]?.length ?? 0;

  const layout = useMemo(() => {
    const cw = cellW(nLayers);
    const ch = cellH(seq);
    const rowLabelW = 52;
    const topPad = 14; // room for the steered-layer marker label
    const axisH = 18; // layer-number axis at the bottom
    const gridW = nLayers * cw;
    const gridH = seq * ch;
    const rowStep = ch >= 13 ? 1 : ch >= 9 ? 2 : 4;
    const colStep = nLayers <= 12 ? 2 : nLayers <= 28 ? 4 : 8;
    const fontSize = 9;
    return {
      cw,
      ch,
      rowLabelW,
      topPad,
      axisH,
      gridW,
      gridH,
      rowStep,
      colStep,
      fontSize,
      width: rowLabelW + gridW + 6,
      height: topPad + gridH + axisH,
    };
  }, [seq, nLayers]);

  const {
    cw,
    ch,
    rowLabelW,
    topPad,
    gridW,
    gridH,
    rowStep,
    colStep,
    fontSize,
  } = layout;

  const marker = markerCol != null && markerCol >= 0 && markerCol < nLayers ? markerCol : null;

  return (
    <>
      <div className="int-svg-wrap">
        <svg
          className="int-svg"
          viewBox={`0 0 ${layout.width} ${layout.height}`}
          role="img"
          aria-label="token by layer heatmap"
        >
          {/* Cells. */}
          {data.map((row, q) =>
            row.map((v, l) => (
              <rect
                key={`${q}-${l}`}
                x={rowLabelW + l * cw}
                y={topPad + q * ch}
                width={cw}
                height={ch}
                fill={colorFor(v)}
              />
            )),
          )}

          {/* Row (token) labels. */}
          {tokens.map((tok, q) =>
            q % rowStep === 0 ? (
              <text
                key={`r${q}`}
                x={rowLabelW - 5}
                y={topPad + q * ch + ch / 2}
                fill={q === t ? "var(--accent)" : "var(--muted)"}
                fontSize={fontSize}
                textAnchor="end"
                dominantBaseline="middle"
                className="int-tick"
              >
                {truncateToken(tok, 7)}
              </text>
            ) : null,
          )}

          {/* Layer axis (bottom). */}
          {Array.from({ length: nLayers }, (_, l) =>
            l % colStep === 0 ? (
              <text
                key={`c${l}`}
                x={rowLabelW + l * cw + cw / 2}
                y={topPad + gridH + 12}
                fill="var(--muted)"
                fontSize={fontSize}
                textAnchor="middle"
                className="int-tick"
              >
                {l}
              </text>
            ) : null,
          )}

          {/* Grid border. */}
          <rect
            x={rowLabelW}
            y={topPad}
            width={gridW}
            height={gridH}
            fill="none"
            stroke="var(--border)"
            strokeWidth={1}
          />

          {/* Scrubbed token-row highlight. */}
          {t < seq && (
            <rect
              x={rowLabelW}
              y={topPad + t * ch}
              width={gridW}
              height={ch}
              fill="none"
              stroke="var(--accent)"
              strokeWidth={1.5}
            />
          )}

          {/* Steered-layer marker (concept view, frac > 0). */}
          {marker != null && (
            <g>
              <line
                x1={rowLabelW + marker * cw + cw / 2}
                x2={rowLabelW + marker * cw + cw / 2}
                y1={topPad}
                y2={topPad + gridH}
                stroke="var(--steer)"
                strokeWidth={1.5}
                strokeDasharray="3 2"
              />
              <text
                x={rowLabelW + marker * cw + cw / 2}
                y={topPad - 4}
                fill="var(--steer)"
                fontSize={fontSize}
                textAnchor="middle"
                className="int-tick"
              >
                {markerLabel ?? `L${marker}`}
              </text>
            </g>
          )}
        </svg>
      </div>

      <div className="legend">{legend}</div>
      <div className="caption">{caption}</div>
    </>
  );
}
