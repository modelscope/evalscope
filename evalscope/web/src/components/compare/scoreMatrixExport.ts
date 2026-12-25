import type { ScoreMatrix } from '@/domain/compare/scoreMatrix'
import type { Theme } from '@/contexts/ThemeContext'
import type { Locale } from '@/i18n/translations'
import { MODEL_PALETTE, type Translate } from './compareSlots'
import { scoreMatrixStyles } from './scoreMatrixExportStyles'

function escapeHtml(value: string): string {
  return value.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;').replaceAll("'", '&#39;')
}

export function scoreMatrixFilename(date: Date): string {
  const timestamp = date.toISOString().slice(0, 19).replaceAll(/[-:]/g, '').replace('T', '-')
  return `evalscope-score-comparison-${timestamp}.html`
}

/** Serialize only the visible score table. All report data is emitted as escaped text or quoted attributes. */
export function scoreMatrixHtml(matrix: ScoreMatrix, locale: Locale, theme: Theme, date: Date, t: Translate): string {
  const title = escapeHtml(t('multi.modelScores'))
  const baselineLabel = escapeHtml(t('compare.baseline'))
  const bestLabel = escapeHtml(t('compare.best'))
  const baseline = matrix.rows.find(row => row.isBaseline)
  const mode = escapeHtml(matrix.mode === 'baseline' ? t('compare.vsBaseline') : t('compare.absoluteScores'))
  const legend = escapeHtml(t(matrix.mode === 'baseline' ? 'compare.exportLegendDelta' : 'compare.exportLegendAbsolute'))
  const exportedAt = date.toLocaleString(locale, { timeZoneName: 'short' })
  const sources = matrix.rows.map(row => `<li>${escapeHtml(row.label)}: <code>${escapeHtml(row.key)}</code></li>`)
  const headers = matrix.columns.map(column => {
    const hint = column.hintKey ? ` title="${escapeHtml(t(column.hintKey))}"` : ''
    return `<th scope="col" title="${escapeHtml(column.title)}">${escapeHtml(column.dataset)}<span class="metric"${hint}>${escapeHtml(column.metric)}</span></th>`
  })
  const rows = matrix.rows.map((row, index) => {
    const dot = MODEL_PALETTE[index]?.dot
    const marker = dot
      ? `<span class="dot" style="background:${escapeHtml(dot)}"></span>`
      : `<span class="index">${escapeHtml(String(index + 1))}</span>`
    const label = escapeHtml(row.label)
    const rowTitle = escapeHtml(row.title)
    const record = row.record
      ? `<span class="record" title="${escapeHtml(t('compare.recordHint'))}">${escapeHtml(t('compare.record', row.record))}</span>`
      : ''
    const badge = row.isBaseline ? `<span class="badge">${baselineLabel}</span>` : ''
    const cells = row.cells.map(({ primary, isMissing, best, style, delta }) => {
      const colors = escapeHtml(`background-color:${style.backgroundColor};color:${style.color}`)
      const bestDot = best
        ? `<span class="dot best" role="img" title="${bestLabel}" aria-label="${bestLabel}"></span>`
        : ''
      const score = `<span class="score${isMissing ? ' missing' : ''}">${bestDot}${escapeHtml(primary)}</span>`
      const change = delta ? `<span class="delta" style="color:var(--${escapeHtml(delta.tone)})">${escapeHtml(delta.text)}</span>` : ''
      return `<td style="${colors}">${score}${change}</td>`
    })
    return `<tr><th scope="row" title="${rowTitle}">${marker}${label}${record}${badge}</th>${cells.join('')}</tr>`
  })
  return `<!DOCTYPE html>
<html lang="${escapeHtml(locale)}" data-theme="${escapeHtml(theme)}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${title}</title>
<style>${scoreMatrixStyles}</style>
</head>
<body><main>
<header><h1>${title}</h1>
<p>${escapeHtml(t('compare.scoreComparison'))} · ${mode}${baseline ? ` · ${baselineLabel}: ${escapeHtml(baseline.label)}` : ''}</p>
<p>${escapeHtml(t('compare.exportedAt'))} <time datetime="${escapeHtml(date.toISOString())}">${escapeHtml(exportedAt)}</time></p>
<p class="legend">${legend}</p>
<p class="legend">${escapeHtml(t('compare.exportScope'))}</p></header>
<div class="table-wrap"><table aria-label="${title}">
<thead><tr><th scope="col">${escapeHtml(t('compare.model'))}</th>${headers.join('')}</tr></thead>
<tbody>${rows.join('\n')}</tbody>
</table></div>
<footer><h2>${escapeHtml(t('compare.exportReports'))}</h2><ul>${sources.join('')}</ul></footer>
</main></body></html>`
}
