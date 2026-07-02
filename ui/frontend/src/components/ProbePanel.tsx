import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ProbeResult } from "../api";

interface Props {
  probe: ProbeResult | null;
  loading: boolean;
  error: string | null;
}

function gapClass(gap: number): string {
  if (gap > 0.3) return "gap-green";
  if (gap > 0.1) return "gap-amber";
  return "gap-red";
}

function verdict(gap: number): { text: string; cls: string } {
  if (gap > 0.3) return { text: "Yes — clearly represented", cls: "gap-green" };
  if (gap > 0.1) return { text: "Weak — only a partial signal", cls: "gap-amber" };
  return { text: "No — not a clean linear direction", cls: "gap-red" };
}

function pct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

export default function ProbePanel({ probe, loading, error }: Props) {
  const v = probe ? verdict(probe.gap) : null;
  return (
    <div className="panel">
      <h2>Is the concept really there?</h2>
      <p className="panel-lead">
        A small linear probe tries to spot the concept in the model&rsquo;s
        activations. We also train it on <em>shuffled</em> labels as a sanity
        check — the <strong>gap</strong> between the two is what tells us the
        concept is genuinely encoded, not just noise the probe memorized.
      </p>

      {loading && (
        <div className="state-line">
          <span className="spinner" /> reading the model&rsquo;s activations…
        </div>
      )}
      {error && !loading && <div className="error-line">{error}</div>}
      {!loading && !error && !probe && (
        <div className="state-line">Load a model to run the probe.</div>
      )}

      {!loading && !error && probe && v && (
        <>
          <div className={`verdict ${v.cls}`}>{v.text}</div>
          <div className="verdict-sub">
            The probe is right {pct(probe.real_acc)} of the time, versus{" "}
            {pct(probe.control_acc)} on shuffled labels — a selectivity gap of{" "}
            {probe.gap.toFixed(2)}.
          </div>

          <div className="readout">
            <div className="metric">
              <span className="label">Probe accuracy</span>
              <span className="value">{pct(probe.real_acc)}</span>
            </div>
            <div className="metric">
              <span className="label">Chance baseline</span>
              <span className="value">{pct(probe.control_acc)}</span>
            </div>
            <div className="metric big">
              <span className="label">Selectivity gap</span>
              <span className={`value ${gapClass(probe.gap)}`}>
                {probe.gap.toFixed(3)}
              </span>
            </div>
          </div>

          <div style={{ width: "100%", height: 130, marginTop: 12 }}>
            <ResponsiveContainer>
              <BarChart
                data={[
                  { name: "real labels", acc: probe.real_acc },
                  { name: "shuffled", acc: probe.control_acc },
                ]}
                margin={{ top: 4, right: 8, bottom: 0, left: -18 }}
              >
                <XAxis
                  dataKey="name"
                  tick={{ fill: "#8b95a5", fontSize: 11 }}
                  axisLine={{ stroke: "#242c3a" }}
                  tickLine={false}
                />
                <YAxis
                  domain={[0, 1]}
                  tick={{ fill: "#8b95a5", fontSize: 11 }}
                  axisLine={{ stroke: "#242c3a" }}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(value: unknown) => pct(Number(value))}
                  contentStyle={{
                    background: "#1a2029",
                    border: "1px solid #242c3a",
                    borderRadius: 6,
                    fontSize: 12,
                  }}
                  labelStyle={{ color: "#e6e9ef" }}
                />
                <Bar dataKey="acc" radius={[3, 3, 0, 0]}>
                  <Cell fill="#4c8bf5" />
                  <Cell fill="#8b95a5" />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="small-metrics">
            <div className="metric">
              <span className="label">Length-shortcut check</span>
              <span className="value" style={{ fontSize: 20 }}>
                {pct(probe.leakage_acc)}
              </span>
              <span className="caption">
                Around 50% is healthy — it means the probe can&rsquo;t cheat by
                using sentence <em>length</em> instead of meaning.
              </span>
            </div>
            <div className="metric">
              <span className="label">Direction agreement</span>
              <span className="value" style={{ fontSize: 20 }}>
                {probe.cosine.toFixed(3)}
              </span>
              <span className="caption">
                How closely the probe&rsquo;s learned direction matches the
                steering direction (1.0 = identical).
              </span>
            </div>
          </div>

          <div className="caption" style={{ marginTop: 10 }}>
            Based on {probe.n} examples · typical activation size at this layer{" "}
            <span className="mono">{probe.resid_norm.toFixed(1)}</span>.
          </div>
        </>
      )}
    </div>
  );
}
