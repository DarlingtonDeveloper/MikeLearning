import { useMemo } from "react";
import { truncateToken } from "./format";

// CircuitsVis-style custom view; swap in the circuitsvis package once Node is
// available to verify the dep. We render a hand-rolled seq×seq heatmap so the
// tab has no external attention-viz dependency.

interface AttentionViewProps {
  attention: number[][][]; // [head][query][key] for the loaded layer
  tokens: string[];
  head: number;
  onHeadChange: (h: number) => void;
  t: number; // scrubbed query row
  attentionLayer: number; // which layer these weights came from
  nLayers: number;
  onAttnLayerChange: (l: number) => void; // re-runs the trace for that layer
  busy: boolean;
}

const ACCENT = "var(--accent)";

function cellSize(seq: number): number {
  if (seq <= 18) return 18;
  if (seq <= 32) return 12;
  if (seq <= 44) return 9;
  return 7;
}

export default function AttentionView({
  attention,
  tokens,
  head,
  onHeadChange,
  t,
  attentionLayer,
  nLayers,
  onAttnLayerChange,
  busy,
}: AttentionViewProps) {
  const nHeads = attention.length;
  const seq = tokens.length;
  const matrix = attention[Math.min(head, nHeads - 1)] ?? [];

  const layout = useMemo(() => {
    const cell = cellSize(seq);
    const rowLabelW = 46;
    const colLabelH = 46;
    const gridW = seq * cell;
    const labelStep = cell >= 12 ? 1 : cell >= 9 ? 2 : 4;
    const fontSize = Math.min(10, Math.max(6, cell - 3));
    return {
      cell,
      rowLabelW,
      colLabelH,
      gridW,
      labelStep,
      fontSize,
      width: rowLabelW + gridW + 6,
      height: colLabelH + gridW + 6,
    };
  }, [seq]);

  const { cell, rowLabelW, colLabelH, gridW, labelStep, fontSize } = layout;

  return (
    <div className="int-view">
      <div className="int-view-head">
        <h3>Attention</h3>
        <div className="int-view-controls">
          <label className="int-inline-field">
            <span>head</span>
            <select
              value={head}
              onChange={(e) => onHeadChange(Number(e.target.value))}
            >
              {Array.from({ length: nHeads }, (_, h) => (
                <option key={h} value={h}>
                  {h}
                </option>
              ))}
            </select>
          </label>
          <label className="int-inline-field">
            <span>layer</span>
            <select
              value={attentionLayer}
              disabled={busy}
              onChange={(e) => onAttnLayerChange(Number(e.target.value))}
            >
              {Array.from({ length: nLayers }, (_, l) => (
                <option key={l} value={l}>
                  {l}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>

      <div className="caption">
        head {head} / {nHeads} · attention from layer{" "}
        <span className="mono">{attentionLayer}</span>. Changing the layer
        re-runs the trace (backend returns one layer at a time). Row = query,
        column = key; the scrubbed query row {t} is boxed.
      </div>

      <div className="int-svg-wrap">
        <svg
          className="int-svg"
          viewBox={`0 0 ${layout.width} ${layout.height}`}
          role="img"
          aria-label={`attention head ${head} layer ${attentionLayer}`}
        >
          {/* Column (key) labels — rotated. */}
          {tokens.map((tok, k) =>
            k % labelStep === 0 ? (
              <text
                key={`ck${k}`}
                x={rowLabelW + k * cell + cell / 2}
                y={colLabelH - 4}
                fill="var(--muted)"
                fontSize={fontSize}
                textAnchor="start"
                transform={`rotate(-90 ${rowLabelW + k * cell + cell / 2} ${colLabelH - 4})`}
                className="int-tick"
              >
                {truncateToken(tok, 6)}
              </text>
            ) : null,
          )}

          {/* Row (query) labels. */}
          {tokens.map((tok, q) =>
            q % labelStep === 0 ? (
              <text
                key={`rk${q}`}
                x={rowLabelW - 5}
                y={colLabelH + q * cell + cell / 2}
                fill={q === t ? "var(--accent)" : "var(--muted)"}
                fontSize={fontSize}
                textAnchor="end"
                dominantBaseline="middle"
                className="int-tick"
              >
                {truncateToken(tok, 6)}
              </text>
            ) : null,
          )}

          {/* Weight cells (skip near-zero to keep the rect count low). */}
          {matrix.map((row, q) =>
            row.map((w, k) =>
              w > 0.02 ? (
                <rect
                  key={`${q}-${k}`}
                  x={rowLabelW + k * cell}
                  y={colLabelH + q * cell}
                  width={cell}
                  height={cell}
                  fill={ACCENT}
                  fillOpacity={Math.min(1, w)}
                />
              ) : null,
            ),
          )}

          {/* Grid border. */}
          <rect
            x={rowLabelW}
            y={colLabelH}
            width={gridW}
            height={gridW}
            fill="none"
            stroke="var(--border)"
            strokeWidth={1}
          />

          {/* Scrubbed query-row highlight. */}
          {t < seq && (
            <rect
              x={rowLabelW}
              y={colLabelH + t * cell}
              width={gridW}
              height={cell}
              fill="none"
              stroke="var(--accent)"
              strokeWidth={1.5}
            />
          )}
        </svg>
      </div>

      <div className="legend">
        <span>
          <span
            className="swatch"
            style={{ background: ACCENT, opacity: 0.9 }}
          />
          weight (opacity ∝ value)
        </span>
        <span className="muted">causal mask ⇒ upper triangle is ~0</span>
      </div>
    </div>
  );
}
