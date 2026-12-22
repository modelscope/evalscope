/** Standalone styles for the downloaded document, independent of the dashboard CSS bundle. */
export const scoreMatrixStyles = `:root {
  --font-sans: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', 'DejaVu Sans Mono', 'Courier New', monospace;
}

[data-theme="dark"] {
  color-scheme: dark;
  --bg: #101722;
  --bg-card: #182231;
  --bg-card2: #212f41;
  --bg-deep: #111b29;
  --text: #edf2fa;
  --text-muted: #b1bfd1;
  --text-dim: #97a7bb;
  --border: #2d3b4f;
  --accent: #b7aaff;
  --success: #10b981;
  --danger: #ef4444;
  --score-fg-s: 70%;
  --score-fg-l: 45%;
  --score-bg-a-mul: 1;
  --compare-0-dot: #818cf8;
  --compare-1-dot: #34d399;
  --compare-2-dot: #fbbf24;
}

[data-theme="light"] {
  color-scheme: light;
  --bg: #f5f7fa;
  --bg-card: #ffffff;
  --bg-card2: #f0f4f9;
  --bg-deep: #e8edf3;
  --text: #18253b;
  --text-muted: #57677b;
  --text-dim: #657489;
  --border: #dfe5ed;
  --accent: #5c48ce;
  --success: #059669;
  --danger: #dc2626;
  --score-fg-s: 85%;
  --score-fg-l: 32%;
  --score-bg-a-mul: 1.6;
  --compare-0-dot: #6c57e8;
  --compare-1-dot: #0a8a6e;
  --compare-2-dot: #d97706;
}

body { margin: 0; background: var(--bg); color: var(--text); font: 1rem/1.5 var(--font-sans); }
main { margin: auto; max-width: 100rem; padding: clamp(1rem, 4vw, 3rem); }
h1 { margin: 0; font-size: 1.5rem; }
p { margin: .3rem 0; color: var(--text-muted); overflow-wrap: anywhere; }
.table-wrap { margin-top: 1.25rem; overflow-x: auto; border: 1px solid var(--border); border-radius: .5rem; }
table { width: 100%; border-collapse: collapse; background: var(--bg-card); }
th, td { padding: .65rem 1rem; border: 1px solid var(--border); }
thead th { background: var(--bg-card2); }
tbody th { font-weight: 500; }
th:first-child { text-align: left; overflow-wrap: anywhere; min-width: 12rem; }
td { text-align: center; font: 600 .875rem var(--font-sans); font-variant-numeric: tabular-nums; white-space: nowrap; }
.metric, .delta { display: block; margin-top: .2rem; }
.metric { font-size: .8em; color: var(--text-dim); }
.delta { font-size: .75rem; font-weight: 500; color: var(--text-muted); }
.record { display: block; margin-top: .15rem; font-size: .75rem; font-weight: 400; font-variant-numeric: tabular-nums; color: var(--text-muted); }
.score { color: var(--text); }
.score.missing { color: var(--text-muted); }
.dot { display: inline-block; vertical-align: middle; width: .5rem; height: .5rem; margin-right: .4rem; border-radius: 50%; background: currentColor; }
.dot.best { background: var(--accent); }
.index, .badge { padding: .1rem .4rem; border-radius: .25rem; background: var(--bg-deep); font-size: .75rem; }
.index { margin-right: .4rem; font-variant-numeric: tabular-nums; color: var(--text-muted); }
.badge { margin-left: .5rem; color: var(--accent); }
.legend { font-size: .875rem; }
footer { margin-top: 1.25rem; font-size: .875rem; color: var(--text-muted); }
footer h2 { margin: 0 0 .3rem; font-size: 1rem; color: var(--text); }
footer ul { margin: 0; padding-left: 1.25rem; }
code { font-family: var(--font-mono); overflow-wrap: anywhere; }
`
