// Token display helpers. Model tokens carry leading spaces / newlines that are
// invisible or break layout, so we make whitespace visible and keep labels short.

/** Human-readable token: whitespace made visible, empty string flagged. */
export function displayToken(tok: string): string {
  if (tok === "") return "∅";
  const visible = tok.replace(/\n/g, "⏎").replace(/\t/g, "⇥");
  if (visible.trim() === "") return "·".repeat(Math.max(1, visible.length));
  return visible.replace(/ /g, "·");
}

/** displayToken, truncated to n glyphs with an ellipsis. */
export function truncateToken(tok: string, n: number): string {
  const d = displayToken(tok);
  return d.length > n ? `${d.slice(0, n)}…` : d;
}
