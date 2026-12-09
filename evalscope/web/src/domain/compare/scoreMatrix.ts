/**
 * Score-matrix data logic (no rendering).
 *
 * The Compare view's score tab renders one row per dataset and one column per
 * report, optionally expressed as a delta against a chosen baseline. Deciding
 * how strong a delta is, how it reads as text and which direction counts as an
 * improvement is pure computation, so it lives here and is exercised directly by
 * unit tests rather than through the table.
 */

import {
  formatDifference,
  formatMetric,
  getBoundedQualityRatio,
  getComparisonVerdict,
  metricIdentityKey,
} from '@/domain/metric'
import type { MetricIdentity, MetricSemantics } from '@/domain/metric'
import { directionHintKey } from '@/domain/report/primaryMetrics'
import { scoreBg, scoreColor } from '@/utils/colorScale'

/** Weakest and strongest background tint applied to a non-zero delta. */
const MIN_TINT = 0.06
const MAX_EXTRA_TINT = 0.24

/**
 * Stable key for values that may share one comparison scale.
 *
 * Identity distinguishes metrics such as accuracy and WER. The complete semantics tuple also
 * prevents benchmark-specific overrides from sharing direction, formatting or range by accident.
 */
export function metricComparisonKey(
  identity: MetricIdentity,
  semantics: MetricSemantics | null | undefined,
): string {
  return JSON.stringify([
    metricIdentityKey(identity),
    semantics?.semantic_id ?? null,
    semantics?.metric_name ?? null,
    semantics?.kind ?? null,
    semantics?.direction ?? null,
    semantics?.raw_unit ?? null,
    semantics?.value_range?.min ?? null,
    semantics?.value_range?.max ?? null,
    semantics?.display_kind ?? null,
    semantics?.display_multiplier ?? null,
    semantics?.display_unit ?? null,
    semantics?.display_precision ?? null,
  ])
}

/**
 * Background tint for a delta cell, scaled by how large the delta is relative to
 * the largest one in its row.
 *
 * A metric with no direction (or an equal value) carries no verdict, so it gets
 * the plain surface rather than a colour that would imply one. `maxAbsoluteDelta`
 * of zero means every report scored the same and there is nothing to scale.
 *
 * @param delta - Candidate minus baseline.
 * @param maxAbsoluteDelta - Largest absolute delta in the same row.
 * @param semantics - Backend semantics of the row's metric.
 * @returns A CSS colour, always a `color-mix` against the deep surface.
 */
export function comparisonDeltaBackground(
  delta: number,
  maxAbsoluteDelta: number,
  semantics: MetricSemantics | undefined,
): string {
  const verdict = getComparisonVerdict(delta, semantics)
  if (verdict === 'equal' || verdict === 'incomparable' || maxAbsoluteDelta === 0) return 'var(--bg-deep)'
  const intensity = Math.min(1, Math.abs(delta) / maxAbsoluteDelta)
  const weight = Math.round((MIN_TINT + intensity * MAX_EXTRA_TINT) * 100)
  const semanticColor = verdict === 'better' ? 'var(--success)' : 'var(--danger)'
  return `color-mix(in srgb, ${semanticColor} ${weight}%, var(--bg-deep))`
}

/**
 * Format a delta with an explicit sign for the positive case.
 *
 * The metric's own formatter decides the unit and precision; only the leading `+`
 * is added here, because a negative value already carries its sign.
 */
export function signedDifference(delta: number, semantics: MetricSemantics | undefined): string {
  const formatted = formatDifference(delta, semantics).primary
  return delta > 0 ? `+${formatted}` : formatted
}

/**
 * Largest absolute delta per row, used to scale each row's tint independently.
 *
 * Scaling per row rather than across the whole table keeps a dataset with a wide
 * spread from flattening the colour of every other dataset.
 *
 * @param rows - Score rows, each keyed by report reference plus a `dataset_id`.
 * @param reportKeys - Report references that form the columns.
 * @param baselineKey - Report reference the deltas are measured against.
 * @returns Max absolute delta keyed by `dataset_id`; `0` when a row has no spread.
 */
export function computeDeltaRanges(
  rows: Record<string, unknown>[],
  reportKeys: string[],
  baselineKey: string,
): Record<string, number> {
  const ranges: Record<string, number> = {}
  for (const row of rows) {
    const baseline = row[baselineKey]
    if (typeof baseline !== 'number' || !Number.isFinite(baseline)) {
      ranges[String(row.dataset_id)] = 0
      continue
    }
    const deltas = reportKeys.flatMap((report) => {
      const score = row[report]
      return typeof score === 'number' && Number.isFinite(score) ? [Math.abs(score - baseline)] : []
    })
    ranges[String(row.dataset_id)] = Math.max(0, ...deltas)
  }
  return ranges
}

export type ComparisonMode = 'absolute' | 'baseline'

export type ComparisonRecord = { better: number; equal: number; worse: number }

export interface ScoreCell {
  primary: string
  isMissing: boolean
  best: boolean
  style: { backgroundColor: string; color: string }
  delta: { text: string; tone: 'success' | 'danger' | 'text-muted' } | null
}

function resolveComparisonRecord(
  data: Record<string, unknown>[],
  scoreSemantics: Record<string, MetricSemantics | undefined>,
  report: string,
  baseline: string,
  mode: ComparisonMode,
): ComparisonRecord | null {
  if (mode !== 'baseline' || report === baseline) return null
  const counts: ComparisonRecord = { better: 0, equal: 0, worse: 0 }
  for (const row of data) {
    const score = row[report]
    const baselineScore = row[baseline]
    if (typeof score !== 'number' || typeof baselineScore !== 'number') continue
    const verdict = getComparisonVerdict(score - baselineScore, scoreSemantics[String(row.dataset_id)])
    if (verdict !== 'incomparable') counts[verdict]++
  }
  if (!counts.better && !counts.equal && !counts.worse) return null
  return counts
}

function resolveScoreCell(
  row: Record<string, unknown>,
  report: string,
  baseline: string,
  mode: ComparisonMode,
  semantics: MetricSemantics | undefined,
  range: number,
  baselineLabel: string,
): ScoreCell {
  const score = typeof row[report] === 'number' ? row[report] : null
  const formatted = formatMetric(score, semantics)
  const cell: ScoreCell = {
    primary: formatted.primary,
    isMissing: formatted.isMissing,
    best: false,
    style: { backgroundColor: 'var(--bg-deep)', color: formatted.isMissing ? 'var(--text-muted)' : 'var(--text)' },
    delta: null,
  }
  if (score === null || formatted.isMissing) return cell
  if (mode === 'absolute') {
    cell.best = Boolean(row[`${report}_best`])
    const ratio = getBoundedQualityRatio(score, semantics)
    if (ratio != null) cell.style = { backgroundColor: scoreBg(ratio, 0.18), color: scoreColor(ratio) }
    return cell
  }

  const baselineScore = row[baseline]
  if (typeof baselineScore !== 'number' || !Number.isFinite(baselineScore)) {
    cell.delta = { text: formatMetric(null, semantics).primary, tone: 'text-muted' }
    return cell
  }

  const difference = score - baselineScore
  const verdict = getComparisonVerdict(difference, semantics)
  cell.delta = {
    text: report === baseline ? baselineLabel : signedDifference(difference, semantics),
    tone: verdict === 'better' ? 'success' : verdict === 'worse' ? 'danger' : 'text-muted',
  }
  cell.style.backgroundColor = comparisonDeltaBackground(difference, range, semantics)
  return cell
}

interface ScoreMatrixInput {
  data: Record<string, unknown>[]
  reportKeys: string[]
  scoreSemantics: Record<string, MetricSemantics | undefined>
  displayNames: Record<string, string>
  displayLabels: Record<string, string>
  mode: ComparisonMode
  baseline: string
  baselineLabel: string
}

export interface ScoreMatrix {
  mode: ComparisonMode
  columns: { key: string; dataset: string; metric: string; title: string; hintKey: string | null }[]
  rows: {
    key: string
    label: string
    title: string
    isBaseline: boolean
    record: ComparisonRecord | null
    cells: ScoreCell[]
  }[]
}

/** Resolve the displayed matrix once for both the interactive table and its offline snapshot. */
export function buildScoreMatrix({
  data, reportKeys, scoreSemantics, displayNames, displayLabels, mode, baseline, baselineLabel,
}: ScoreMatrixInput): ScoreMatrix {
  const ranges = mode === 'baseline' ? computeDeltaRanges(data, reportKeys, baseline) : {}
  const columns = data.map(row => ({
    key: String(row.dataset_id),
    dataset: String(row.dataset),
    metric: String(row.metric),
    title: `${row.source_dataset_id ?? row.dataset} · ${row.metric}`,
    hintKey: directionHintKey(scoreSemantics[String(row.dataset_id)]),
  }))
  const rows = reportKeys.map(key => {
    const title = displayLabels[key] ?? displayNames[key] ?? key
    return {
      key,
      label: displayNames[key] || title,
      title,
      isBaseline: mode === 'baseline' && key === baseline,
      record: resolveComparisonRecord(data, scoreSemantics, key, baseline, mode),
      cells: columns.map((column, index) => resolveScoreCell(
        data[index], key, baseline, mode, scoreSemantics[column.key], ranges[column.key] ?? 0, baselineLabel,
      )),
    }
  })
  return { mode, columns, rows }
}
