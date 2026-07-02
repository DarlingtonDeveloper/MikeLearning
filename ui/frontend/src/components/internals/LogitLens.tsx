import type { LensCell } from "../../api";
import { displayToken } from "./format";

// Vanilla logit-lens: unembed each layer's residual for the scrubbed token and
// show its top guess + probability. Reading top→bottom (layer 0 → last) you
// watch the prediction sharpen with depth. tuned-lens is a future refinement.

interface LogitLensProps {
  cells: LensCell[]; // logit_lens[t]: one row per layer
}

export default function LogitLens({ cells }: LogitLensProps) {
  const maxProb = cells.reduce((m, c) => Math.max(m, c.prob), 0);

  return (
    <div className="int-view">
      <div className="int-view-head">
        <h3>Logit lens</h3>
      </div>
      <div className="caption">
        Top unembedded token per layer for the scrubbed position — vague early,
        confident late. Vanilla logit lens; tuned-lens is a future refinement.
      </div>

      <div className="int-lens" role="list">
        {cells.map((c) => {
          const isPeak = c.prob === maxProb && maxProb > 0;
          return (
            <div
              className={`int-lens-row${isPeak ? " peak" : ""}`}
              role="listitem"
              key={c.layer}
            >
              <span className="int-lens-layer mono">{c.layer}</span>
              <span className="int-lens-tok mono">{displayToken(c.top_token)}</span>
              <span className="int-lens-bar">
                <span
                  className="int-lens-fill"
                  style={{ width: `${Math.max(2, c.prob * 100)}%` }}
                />
              </span>
              <span className="int-lens-prob mono">{c.prob.toFixed(2)}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
