// Color-scale helpers for the Internals heatmaps.
//
// No external color library — a small hand-written RGB interpolation keeps the
// bundle dependency-free and maps the palette onto the app's *data* colors
// (--pos amber, --neg blue, --red). The identity --accent is reserved for
// interactive chrome (highlights / selection), never for data, per styles.css.

interface RGB {
  r: number;
  g: number;
  b: number;
}

function hexToRgb(hex: string): RGB {
  const h = hex.replace("#", "");
  return {
    r: parseInt(h.slice(0, 2), 16),
    g: parseInt(h.slice(2, 4), 16),
    b: parseInt(h.slice(4, 6), 16),
  };
}

function rgbToCss(c: RGB): string {
  return `rgb(${Math.round(c.r)}, ${Math.round(c.g)}, ${Math.round(c.b)})`;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpRgb(a: RGB, b: RGB, t: number): RGB {
  return { r: lerp(a.r, b.r, t), g: lerp(a.g, b.g, t), b: lerp(a.b, b.b, t) };
}

/** Interpolate a multi-stop hex ramp at t (clamped to [0, 1]). */
export function rampColor(stops: string[], t: number): string {
  const rgb = stops.map(hexToRgb);
  if (rgb.length === 1) return rgbToCss(rgb[0]);
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (rgb.length - 1);
  const i = Math.min(rgb.length - 2, Math.floor(scaled));
  return rgbToCss(lerpRgb(rgb[i], rgb[i + 1], scaled - i));
}

// ---- Sequential ramp (residual-norm magnitude): dark → amber "heat". --------
export const SEQ_STOPS = ["#12161f", "#3b3016", "#a9781f", "#f5a623"];

/** Map v within [min, max] onto the sequential ramp. */
export function sequential(v: number, min: number, max: number): string {
  const t = max > min ? (v - min) / (max - min) : 0;
  return rampColor(SEQ_STOPS, t);
}

// ---- Diverging ramp (concept projection): blue ← neutral → amber/red. -------
const DIV_NEUTRAL = "#171d27";
const DIV_NEG_STOPS = [DIV_NEUTRAL, "#3a63b8", "#4c8bf5"]; // neutral → blue (negative)
const DIV_POS_STOPS = [DIV_NEUTRAL, "#f5a623", "#f85149"]; // neutral → amber → red (positive)

/** Map v onto a symmetric diverging ramp centered at 0 with half-range absMax. */
export function diverging(v: number, absMax: number): string {
  if (absMax <= 0) return DIV_NEUTRAL;
  const s = Math.max(-1, Math.min(1, v / absMax));
  return s < 0 ? rampColor(DIV_NEG_STOPS, -s) : rampColor(DIV_POS_STOPS, s);
}

/** CSS gradient string previewing the sequential ramp (for legends). */
export function seqGradientCss(): string {
  return `linear-gradient(90deg, ${SEQ_STOPS.join(", ")})`;
}

/** CSS gradient string previewing the diverging ramp (for legends). */
export function divGradientCss(): string {
  const neg = [...DIV_NEG_STOPS].reverse(); // blue → neutral
  return `linear-gradient(90deg, ${neg.join(", ")}, ${DIV_POS_STOPS.slice(1).join(", ")})`;
}
