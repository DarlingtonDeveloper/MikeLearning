import {
  useCallback,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
} from "react";
import { runInternals, type InternalsResult } from "../api";
import AttentionView from "./internals/AttentionView";
import TokenLayerHeatmap from "./internals/TokenLayerHeatmap";
import LogitLens from "./internals/LogitLens";
import {
  diverging,
  divGradientCss,
  seqGradientCss,
  sequential,
} from "./internals/scales";
import { displayToken } from "./internals/format";
import "./internals.css";

// ---------------------------------------------------------------------------
// HARD CONSTRAINT — read before adding a view.
// Do NOT render a raw per-dimension (d_model / 768-wide) residual heatmap. The
// residual stream has no privileged basis, so a per-dim grid would be pretty
// but meaningless. Every view below is a SCALAR grid (resid_norm), a low-dim
// object, or a PROJECTION through a meaningful basis (concept direction, the
// unembedding). If anyone ever wants "all 768 dims", it must live behind an
// explicit "advanced / uninterpretable" toggle with a caption — not here.
// ---------------------------------------------------------------------------

interface InternalsProps {
  behavior: string;
  layer: number; // globally-selected (and steered) layer
  nLayers: number;
  frac: number; // shared with the Steer tab
  onFracChange: (f: number) => void;
  modelLoaded: boolean;
  active: boolean; // true when this tab is visible
}

const FRAC_MAX = 1.5;
const MAX_NEW = 24;
const DEFAULT_PROMPT = "The weekend was";

export default function Internals({
  behavior,
  layer,
  nLayers,
  frac,
  onFracChange,
  modelLoaded,
  active,
}: InternalsProps) {
  const [prompt, setPrompt] = useState(DEFAULT_PROMPT);
  const [result, setResult] = useState<InternalsResult | null>(null);
  const [t, setT] = useState(0);
  const [head, setHead] = useState(0);
  const [attnLayer, setAttnLayer] = useState(layer);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const reqIdRef = useRef(0);

  // Single trace run. `attn` lets the attention-layer selector re-fetch a
  // different layer's attention without touching the rest of the form.
  const doRun = useCallback(
    async (attn: number) => {
      if (!modelLoaded) return;
      const reqId = ++reqIdRef.current;
      setLoading(true);
      setError(null);
      try {
        const res = await runInternals({
          behavior,
          layer,
          prompt,
          frac,
          attention_layer: attn,
          max_new: MAX_NEW,
        });
        if (reqId !== reqIdRef.current) return;
        setResult(res);
        setAttnLayer(res.attention_layer);
        // Persist the scrub position but clamp to the new (possibly shorter) seq.
        setT((prev) => Math.min(prev, Math.max(0, res.tokens.length - 1)));
        setHead((prev) => Math.min(prev, Math.max(0, res.attention.length - 1)));
      } catch (err) {
        if (reqId !== reqIdRef.current) return;
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (reqId === reqIdRef.current) setLoading(false);
      }
    },
    [behavior, layer, prompt, frac, modelLoaded],
  );

  // Derived scales for the two token×layer heatmaps.
  const residScale = useMemo(() => {
    if (!result) return null;
    let min = Infinity;
    let max = -Infinity;
    for (const row of result.resid_norm)
      for (const v of row) {
        if (v < min) min = v;
        if (v > max) max = v;
      }
    if (!Number.isFinite(min)) return { min: 0, max: 1 };
    return { min, max };
  }, [result]);

  const conceptAbsMax = useMemo(() => {
    if (!result) return 1;
    let m = 0;
    for (const row of result.concept_proj)
      for (const v of row) m = Math.max(m, Math.abs(v));
    return m || 1;
  }, [result]);

  const residColor = useCallback(
    (v: number) =>
      residScale ? sequential(v, residScale.min, residScale.max) : "transparent",
    [residScale],
  );
  const conceptColor = useCallback(
    (v: number) => diverging(v, conceptAbsMax),
    [conceptAbsMax],
  );

  // Rules of hooks: everything above runs every render; bail out for JSX only.
  if (!active) return null;

  const seq = result ? result.tokens.length : 0;
  const tokens = result ? result.tokens : [];
  const safeT = seq > 0 ? Math.min(t, seq - 1) : 0;
  const scrubbedTok = result ? displayToken(result.tokens[safeT]) : "";

  return (
    <div className="panel">
      <h2>Look inside a single generation</h2>
      <p className="panel-lead">
        Generate some text, then scrub through it token by token to see what was
        happening inside the model at each step — where it&rsquo;s paying
        attention, how strongly the concept is present at each layer, and how its
        next-word guess sharpens as it goes deeper.
      </p>

      <div className="callout">
        <strong>One generation, four lenses.</strong> Enter a prompt and{" "}
        <strong>Run</strong> to capture a trace, then scrub the token timeline to
        inspect attention, residual norm, concept projection, and the logit lens
        at that position.
      </div>

      <div className="field">
        <label htmlFor="int-prompt">Prompt</label>
        <textarea
          id="int-prompt"
          value={prompt}
          spellCheck={false}
          disabled={!modelLoaded}
          onChange={(e) => setPrompt(e.target.value)}
        />
      </div>

      {/* frac readout — shared with Steer; changing it does NOT auto-run. */}
      <div className="field">
        <label htmlFor="int-frac">
          frac <span className="mono">{frac.toFixed(2)}</span>
        </label>
        <input
          id="int-frac"
          type="range"
          min={0}
          max={FRAC_MAX}
          step={0.05}
          value={frac}
          disabled={!modelLoaded}
          onChange={(e) => onFracChange(Number(e.target.value))}
          style={{ "--fill": `${(frac / FRAC_MAX) * 100}%` } as CSSProperties}
        />
        <div className="caption">
          shared with the Steer tab; re-run to apply. Steered layer{" "}
          <span className="mono">{layer}</span> · {nLayers} layers total.
        </div>
      </div>

      <div className="btn-row">
        <button onClick={() => void doRun(attnLayer)} disabled={!modelLoaded || loading}>
          {loading ? "Capturing…" : "Run"}
        </button>
        {loading && (
          <span className="state-line">
            <span className="spinner" /> capturing trace…
          </span>
        )}
      </div>
      {error && <div className="error-line">{error}</div>}

      {!modelLoaded && (
        <div className="placeholder">Load a model to capture a trace.</div>
      )}

      {modelLoaded && !result && !loading && (
        <div className="placeholder">
          No trace yet — press <strong>&nbsp;Run&nbsp;</strong> to generate and
          capture activations.
        </div>
      )}

      {result && (
        <>
          {/* ---------------- Token scrubber ---------------- */}
          <hr className="divider" />
          <div className="int-scrubber-head">
            <h3>Token timeline</h3>
            <span className="mono muted">
              t = {safeT} / {seq - 1} · <span className="int-cur">{scrubbedTok}</span>
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={Math.max(0, seq - 1)}
            step={1}
            value={safeT}
            onChange={(e) => setT(Number(e.target.value))}
            style={
              {
                "--fill": `${seq > 1 ? (safeT / (seq - 1)) * 100 : 0}%`,
              } as CSSProperties
            }
          />
          <div className="int-chips" role="listbox" aria-label="token timeline">
            {tokens.map((tok, i) => (
              <button
                type="button"
                role="option"
                aria-selected={i === safeT}
                key={i}
                className={`int-chip mono${i === safeT ? " active" : ""}`}
                onClick={() => setT(i)}
                title={`token ${i}`}
              >
                {displayToken(tok)}
              </button>
            ))}
          </div>

          {/* ---------------- Four views ---------------- */}
          <div className="int-views">
            <AttentionView
              attention={result.attention}
              tokens={result.tokens}
              head={Math.min(head, Math.max(0, result.attention.length - 1))}
              onHeadChange={setHead}
              t={safeT}
              attentionLayer={result.attention_layer}
              nLayers={nLayers}
              onAttnLayerChange={(l) => {
                setAttnLayer(l);
                void doRun(l);
              }}
              busy={loading}
            />

            <div className="int-view">
              <div className="int-view-head">
                <h3>Residual norm</h3>
              </div>
              <TokenLayerHeatmap
                data={result.resid_norm}
                tokens={result.tokens}
                t={safeT}
                colorFor={residColor}
                legend={
                  <>
                    <span>
                      <span
                        className="swatch int-grad"
                        style={{ background: seqGradientCss() }}
                      />
                      low → high L2 norm
                    </span>
                    {residScale && (
                      <span className="muted mono">
                        {residScale.min.toFixed(1)} – {residScale.max.toFixed(1)}
                      </span>
                    )}
                  </>
                }
                caption="norm grows with depth — the magnitude your steer coefficient competes with (why frac-mode exists)."
              />
            </div>

            <div className="int-view">
              <div className="int-view-head">
                <h3>Concept projection</h3>
              </div>
              <TokenLayerHeatmap
                data={result.concept_proj}
                tokens={result.tokens}
                t={safeT}
                colorFor={conceptColor}
                markerCol={frac > 0 ? layer : null}
                markerLabel={`steer L${layer}`}
                legend={
                  <>
                    <span>
                      <span
                        className="swatch int-grad"
                        style={{ background: divGradientCss() }}
                      />
                      − blue · 0 · amber +
                    </span>
                    <span className="muted mono">±{conceptAbsMax.toFixed(2)}</span>
                  </>
                }
                caption="how much of the concept is present; with steering it lights up at/after the injected layer."
              />
            </div>

            <LogitLens cells={result.logit_lens[safeT] ?? []} />
          </div>
        </>
      )}
    </div>
  );
}
