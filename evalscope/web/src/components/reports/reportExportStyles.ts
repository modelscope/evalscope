/**
 * Standalone stylesheet for exported single-report offline HTML files.
 *
 * Colour tokens mirror `src/index.css` so exported files match the active
 * dashboard theme without loading any external stylesheet or font.
 */
export const SINGLE_REPORT_EXPORT_CSS = `
:root {
  color-scheme: dark;
  --bg: #101722;
  --bg-card: #182231;
  --bg-card2: #212f41;
  --text: #edf2fa;
  --text-muted: #b1bfd1;
  --border: #2d3b4f;
  --border-md: #40516a;
  --accent: #b7aaff;
  --warning-color: #f59e0b;
  --warning-bg: rgba(245, 158, 11, 0.08);
  --warning-border: rgba(245, 158, 11, 0.20);
  --warning-text: #ffd08b;
  --radius: 12px;
  --radius-sm: 8px;
}

:root[data-theme="light"] {
  color-scheme: light;
  --bg: #f5f7fa;
  --bg-card: #ffffff;
  --bg-card2: #f0f4f9;
  --text: #18253b;
  --text-muted: #57677b;
  --border: #dfe5ed;
  --border-md: #ccd6e2;
  --accent: #5c48ce;
  --warning-color: #d97706;
  --warning-bg: rgba(217, 119, 6, 0.08);
  --warning-border: rgba(217, 119, 6, 0.22);
  --warning-text: #92400e;
}

*, *::before, *::after {
  box-sizing: border-box;
}

html {
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
}

body {
  margin: 0;
  padding: 28px 20px 40px;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
}

.container {
  max-width: 1120px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 20px;
}

.card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 20px 22px;
}

.header-top {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: baseline;
  gap: 10px 16px;
}

.badge {
  display: inline-block;
  padding: 2px 10px;
  border-radius: 999px;
  background: var(--bg-card2);
  border: 1px solid var(--border-md);
  color: var(--text-muted);
  font-size: 12px;
  font-weight: 500;
}

h1 {
  margin: 0;
  font-size: 24px;
  font-weight: 700;
  letter-spacing: -0.02em;
  word-break: break-word;
}

h2 {
  margin: 0 0 12px;
  font-size: 16px;
  font-weight: 700;
}

.subtitle {
  margin: 6px 0 0;
  color: var(--text-muted);
  font-size: 13px;
}

.meta-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
  margin-top: 16px;
}

.meta-item {
  background: var(--bg-card2);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 10px 12px;
}

.meta-label {
  display: block;
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--text-muted);
}

.meta-value {
  display: block;
  margin-top: 3px;
  font-size: 14px;
  font-weight: 600;
  word-break: break-word;
}

.mono {
  font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", "DejaVu Sans Mono", monospace;
}

.table-wrap {
  overflow-x: auto;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
}

table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}

th, td {
  padding: 10px 12px;
  text-align: left;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}

th {
  background: var(--bg-card2);
  color: var(--text-muted);
  font-size: 12px;
  font-weight: 600;
  white-space: nowrap;
}

tbody tr:last-child td {
  border-bottom: none;
}

tbody tr:hover {
  background: var(--bg-card2);
}

.num {
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.score {
  font-weight: 600;
}

.muted {
  color: var(--text-muted);
}

.empty {
  margin: 0;
  color: var(--text-muted);
  font-size: 13px;
}

.notice {
  margin: 0 0 12px;
  padding: 10px 12px;
  border: 1px solid var(--border-md);
  border-radius: var(--radius-sm);
  font-size: 13px;
}

.notice strong {
  display: block;
}

.notice p {
  margin: 4px 0 0;
}

.notice-warning {
  background: var(--warning-bg);
  border-color: var(--warning-border);
  color: var(--warning-text);
}

.notice-warning strong {
  color: var(--warning-color);
}

.flag {
  display: inline-block;
  margin-left: 6px;
  padding: 1px 8px;
  border: 1px solid var(--border-md);
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  white-space: nowrap;
  vertical-align: middle;
}

.flag-warning {
  background: var(--warning-bg);
  border-color: var(--warning-border);
  color: var(--warning-text);
}

.dataset-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: baseline;
  gap: 8px 16px;
  margin-bottom: 12px;
}

.dataset-header h2 {
  margin: 0;
}

.footer {
  color: var(--text-muted);
  font-size: 12px;
  text-align: center;
  padding-top: 4px;
}

@media print {
  body {
    padding: 0;
    background: #ffffff;
    color: #18253b;
  }
  .card {
    break-inside: avoid;
    border-color: #dfe5ed;
    background: #ffffff;
  }
}
`.trim()
