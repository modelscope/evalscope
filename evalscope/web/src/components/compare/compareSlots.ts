import type { PredictionRow, ReportData } from '@/api/types'

/**
 * One sample as answered by every report under comparison.
 *
 * `Input` and `Gold` come from whichever report was seen first: they describe the
 * sample, not the answer, so they are identical across reports by construction.
 */
export interface MergedPrediction {
  Index: string
  Input: string
  Gold: string | string[]
  /** Keyed by report reference; a sample is only shown when every report answered it. */
  models: Record<string, PredictionRow>
}

export function reportSubsets(metrics: ReportData['metrics']) {
  const names = new Set<string>()
  for (const metric of metrics) {
    for (const category of metric.categories) {
      if (category.name.join('/') === '-') continue
      for (const subset of category.subsets) {
        if (!subset.is_aggregate && subset.name !== 'overall_score') names.add(subset.name)
      }
    }
  }
  return names
}

export function metricsForDataset(reports: ReportData[], dataset: string) {
  return Object.fromEntries(reports.filter(r => r.dataset_name === dataset).map(r => [
    (r as ReportData & { _reportRef?: string })._reportRef ?? r.model_name, r.metrics,
  ]))
}

/** Compare the saved prompts, never a local row number or a model's generated answer. */
function promptKey(row: PredictionRow): string | null {
  const prompts = row.Messages?.filter(m => m.role === 'user' || m.role === 'system')
  const usable = prompts?.some(m => m.role === 'user' && (
    typeof m.content === 'string' ? m.content.trim() : m.content.length
  ))
  if (prompts?.length ? !usable : !row.Input?.trim()) return null
  const input = prompts?.length ? prompts.map(({ role, content }) => {
    const text = Array.isArray(content) && content.every(part => part.type === 'text')
      ? content.map(part => part.text).join('\n')
      : content
    return [role, text]
  }) : row.Input
  return JSON.stringify([input, row.Gold, row.GenerationIndex ?? 0])
}

export function mergePredictions(names: string[], predictions: PredictionRow[][]): MergedPrediction[] {
  const byPrompt = new Map<string, MergedPrediction | null>()
  predictions.forEach((rows, i) => {
    const name = names[i]
    for (const row of rows) {
      const key = promptKey(row)
      if (!key) continue
      const match = byPrompt.get(key)
      if (match?.models[name]) {
        byPrompt.set(key, null) // Ambiguous within one report, even when the other side is unique.
      } else if (match) {
        match.models[name] = row
      } else if (!i && match === undefined) {
        byPrompt.set(key, { Index: row.Index, Input: row.Input, Gold: row.Gold, models: { [name]: row } })
      }
    }
  })
  return [...byPrompt.values()].filter((row): row is MergedPrediction =>
    row !== null && names.every(name => row.models[name]))
}

/** Per-model view filter, relative to the score threshold. */
export type PerModelFilter = 'any' | 'above' | 'below'

export type PredictionFilter = 'split' | Record<string, PerModelFilter>

/** A split needs scored models on both sides. Missing scores never count as low. */
export function matchesPrediction(
  models: Record<string, Pick<PredictionRow, 'NScore'>>,
  names: string[],
  filter: PredictionFilter,
  threshold: number,
): boolean {
  let above = false
  let below = false
  for (const name of names) {
    const score = models[name]?.NScore
    const side = score == null ? null : score >= threshold ? 'above' : 'below'
    if (filter === 'split') {
      above ||= side === 'above'
      below ||= side === 'below'
    } else if (filter[name] && filter[name] !== 'any' && filter[name] !== side) {
      return false
    }
  }
  return filter !== 'split' || (above && below)
}

/** Locale translate contract, re-exported so compare modules keep one import site. */
export type { Translate } from '@/contexts/LocaleContext'

/** The colour tokens of one compare slot. */
export interface SlotPalette {
  dot: string
  border: string
  bg: string
  headerBg: string
}

/**
 * Distinct accent colour per model column — DESIGN.md §Compare Slots.
 *
 * Do NOT add a fourth entry: only three brand-colour slots exist, and extra
 * models must collapse to a numbered legend instead. Iteration paths use
 * `MODEL_PALETTE[i] ?? MODEL_PALETTE[0]` as a guard in case slicing is bypassed
 * upstream.
 */
export const MODEL_PALETTE: SlotPalette[] = [
  {
    dot: 'var(--compare-0-dot)',
    border: 'var(--compare-0-border)',
    bg: 'var(--compare-0-bg)',
    headerBg: 'var(--compare-0-bg-header)',
  },
  {
    dot: 'var(--compare-1-dot)',
    border: 'var(--compare-1-border)',
    bg: 'var(--compare-1-bg)',
    headerBg: 'var(--compare-1-bg-header)',
  },
  {
    dot: 'var(--compare-2-dot)',
    border: 'var(--compare-2-border)',
    bg: 'var(--compare-2-bg)',
    headerBg: 'var(--compare-2-bg-header)',
  },
]
