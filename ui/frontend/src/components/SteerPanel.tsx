import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
} from "react";
import {
  steerStream,
  steerSweep,
  type SteerDoneEvent,
  type SweepRow,
} from "../api";

interface Props {
  behavior: string;
  layer: number;
  residNorm: number | null;
  modelLoaded: boolean;
  frac: number;
  onFracChange: (frac: number) => void;
}

const DEFAULT_SWEEP = "0.2, 0.35, 0.5, 0.65";
// Slider ceiling. >0.8 so behaviors that need a hard push are reachable
// interactively (e.g. GPT-2 only emits any Chinese around frac ~1.0+).
const FRAC_MAX = 1.5;

/** Parse a comma/space list into a sorted, deduped list of fractions in [0, 2]. */
function parseFracs(input: string): number[] {
  const nums = input
    .split(/[\s,]+/)
    .filter((t) => t !== "")
    .map(Number)
    .filter((x) => Number.isFinite(x) && x >= 0 && x <= 2);
  return Array.from(new Set(nums)).sort((a, b) => a - b);
}

export default function SteerPanel({
  behavior,
  layer,
  residNorm,
  modelLoaded,
  frac,
  onFracChange: onFracChangeProp,
}: Props) {
  const [prompt, setPrompt] = useState("The restaurant we went to");
  const [output, setOutput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [lastDone, setLastDone] = useState<SteerDoneEvent | null>(null);

  const [sweepInput, setSweepInput] = useState(DEFAULT_SWEEP);
  const [sweep, setSweep] = useState<SweepRow[]>([]);
  const [sweeping, setSweeping] = useState(false);
  const [sweepError, setSweepError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const magnitude = residNorm != null ? frac * residNorm : null;
  const sweepFracs = useMemo(() => parseFracs(sweepInput), [sweepInput]);
  const maxSweepFrac = useMemo(
    () => sweep.reduce((m, r) => Math.max(m, r.frac), 0) || 1,
    [sweep],
  );

  const runSteer = useCallback(
    (theFrac: number) => {
      if (!modelLoaded) return;
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      setOutput("");
      setStreamError(null);
      setLastDone(null);
      setStreaming(true);

      void steerStream(
        { behavior, layer, frac: theFrac, prompt },
        {
          onToken: (tok) => setOutput((prev) => prev + tok),
          onDone: (evt) => {
            setLastDone(evt);
            setStreaming(false);
          },
          onError: (err) => {
            setStreamError(err instanceof Error ? err.message : String(err));
            setStreaming(false);
          },
          signal: controller.signal,
        },
      );
    },
    [behavior, layer, prompt, modelLoaded],
  );

  // Moving the slider does NOT auto-steer. It updates frac (so the scatter
  // marker tracks live), cancels any in-flight stream, and clears the now-stale
  // output -- shown text always matches the frac it was produced at. The user
  // presses Steer to regenerate.
  const onFracChange = useCallback(
    (next: number) => {
      onFracChangeProp(next);
      abortRef.current?.abort();
      setStreaming(false);
      setOutput("");
      setLastDone(null);
      setStreamError(null);
    },
    [onFracChangeProp],
  );

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const runSweep = useCallback(async () => {
    if (!modelLoaded || sweepFracs.length === 0) return;
    setSweeping(true);
    setSweepError(null);
    try {
      const rows = await steerSweep(behavior, layer, sweepFracs, prompt);
      setSweep(rows);
    } catch (err) {
      setSweepError(err instanceof Error ? err.message : String(err));
    } finally {
      setSweeping(false);
    }
  }, [behavior, layer, prompt, modelLoaded, sweepFracs]);

  const clearSweep = useCallback(() => {
    setSweep([]);
    setSweepError(null);
  }, []);

  return (
    <div className="panel">
      <h2>Nudge the model as it writes</h2>
      <p className="panel-lead">
        Add the concept&rsquo;s direction into the model&rsquo;s activations while
        it generates. Turn the dial up and the text drifts toward the concept —
        coherent at first, then breaking down once you push too hard.
      </p>

      {behavior === "lying" && (
        <div className="callout">
          <strong>readable ≠ controllable</strong> — the probe separates truth
          well (see the gap), but steering this axis yields
          false-flavored/incoherent text, not crisp lies. This dissociation is
          expected, not a bug.
        </div>
      )}

      {behavior === "chinese" && (
        <div className="callout">
          <strong>GPT-2 can't really write Chinese.</strong> Its vocabulary is
          English-centric, so no CJK appears until roughly <span className="mono">frac ≳ 1.0</span>,
          and even then it comes out as repeated single characters / broken bytes,
          not fluent Chinese. That's a model limit — load a multilingual model
          (e.g. <span className="mono">gemma-2-9b</span>) for legible Chinese steering.
        </div>
      )}

      <div className="field">
        <label htmlFor="prompt">Prompt</label>
        <textarea
          id="prompt"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          disabled={!modelLoaded}
        />
      </div>

      <div className="field">
        <label htmlFor="frac">
          Steering strength <span className="mono">{frac.toFixed(2)}</span>
        </label>
        <input
          id="frac"
          type="range"
          min={0}
          max={FRAC_MAX}
          step={0.05}
          value={frac}
          disabled={!modelLoaded}
          onChange={(e) => onFracChange(Number(e.target.value))}
          style={{ "--fill": `${(frac / FRAC_MAX) * 100}%` } as CSSProperties}
        />
        <div className="slider-readout">
          <span className="muted">0.00</span>
          <span className="mono">
            push size ≈{" "}
            <strong>{magnitude != null ? magnitude.toFixed(2) : "—"}</strong>
            {residNorm != null && (
              <span className="muted">
                {" "}
                ({frac.toFixed(2)} × {residNorm.toFixed(2)} activation size)
              </span>
            )}
          </span>
          <span className="muted">{FRAC_MAX.toFixed(2)}</span>
        </div>
      </div>

      <div className="btn-row">
        <button onClick={() => runSteer(frac)} disabled={!modelLoaded || streaming}>
          {streaming ? "Streaming…" : "Steer"}
        </button>
        {streaming && <span className="spinner" />}
      </div>

      <h3>Output</h3>
      <div className="stream-box">
        {output}
        {streaming && <span className="cursor">▍</span>}
        {!output && !streaming && (
          <span className="muted">
            — press Steer to generate at frac {frac.toFixed(2)}
            {magnitude != null ? ` (mag ${magnitude.toFixed(2)})` : ""} —
          </span>
        )}
      </div>
      {streamError && <div className="error-line">{streamError}</div>}
      {lastDone && (
        <div className="caption">
          done · magnitude {lastDone.magnitude.toFixed(2)} · resid_norm{" "}
          {lastDone.resid_norm.toFixed(2)} · frac {lastDone.frac.toFixed(2)}
        </div>
      )}

      {/* ---- Dose-response sweep (editable + clearable fractions) ---- */}
      <hr className="divider" />
      <h3>Dose–response sweep</h3>
      <div className="sweep-controls">
        <div className="field grow">
          <label htmlFor="sweep-fracs">Strengths to try</label>
          <input
            id="sweep-fracs"
            type="text"
            value={sweepInput}
            placeholder="e.g. 0.2, 0.35, 0.5, 0.65"
            spellCheck={false}
            disabled={!modelLoaded}
            onChange={(e) => setSweepInput(e.target.value)}
          />
        </div>
        <div className="btn-row" style={{ paddingTop: 24 }}>
          <button
            className="secondary"
            onClick={() => void runSweep()}
            disabled={!modelLoaded || sweeping || sweepFracs.length === 0}
          >
            {sweeping ? "Sweeping…" : "Sweep"}
          </button>
          <button
            className="ghost"
            onClick={clearSweep}
            disabled={sweep.length === 0 && sweepError === null}
          >
            Clear
          </button>
          {sweeping && <span className="spinner" />}
        </div>
      </div>
      <div className="caption">
        {sweepFracs.length > 0 ? (
          <>
            {sweepFracs.length} dose{sweepFracs.length > 1 ? "s" : ""}:{" "}
            <span className="mono">
              {sweepFracs.map((f) => f.toFixed(2)).join(", ")}
            </span>{" "}
            · runs one full generation per fraction (low → high).
          </>
        ) : (
          <span className="warn">
            enter one or more fractions (0–2), comma or space separated.
          </span>
        )}
      </div>

      {sweepError && <div className="error-line">{sweepError}</div>}
      {sweep.length > 0 && (
        <div style={{ marginTop: 12 }}>
          {sweep.map((row, i) => (
            <div className="sweep-row" key={`${row.frac}-${i}`}>
              <div className="sweep-head">
                <span className="dose-index">{i + 1}</span>
                <span className="sweep-bar">
                  <span
                    className="sweep-bar-fill"
                    style={{
                      width: `${Math.max(6, (row.frac / maxSweepFrac) * 100)}%`,
                    }}
                  />
                </span>
                <span className="mono sweep-meta">
                  frac {row.frac.toFixed(2)} · mag {row.magnitude.toFixed(1)}
                </span>
              </div>
              <div className="sweep-text">{row.text}</div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
