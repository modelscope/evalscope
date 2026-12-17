import type { PredictionRow } from '@/api/types'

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

/** Per-model view filter, relative to the score threshold. */
export type PerModelFilter = 'any' | 'above' | 'below'

/**
 * Pair the same sample across reports by input and gold, not by Index:
 * Index is assigned after dataset shuffling, so it can point at different
 * samples in different runs.
 */
export function alignPredictions(
  reportNames: string[],
  predictionsByReport: PredictionRow[][],
): MergedPrediction[] {
  const identity = (prediction: PredictionRow) => JSON.stringify([prediction.Input, prediction.Gold])
  const bucketsByReport = predictionsByReport.map((predictions) => {
    const buckets = new Map<string, PredictionRow[]>()
    for (const prediction of predictions) {
      const key = identity(prediction)
      const bucket = buckets.get(key)
      if (bucket) bucket.push(prediction)
      else buckets.set(key, [prediction])
    }
    return buckets
  })
  const seen = reportNames.map(() => new Map<string, number>())
  const merged: MergedPrediction[] = []

  for (const row of predictionsByReport[0] ?? []) {
    const key = identity(row)
    const models: Record<string, PredictionRow> = {}
    let complete = true
    for (let i = 0; i < reportNames.length; i++) {
      const occurrence = seen[i].get(key) ?? 0
      seen[i].set(key, occurrence + 1)
      const match = bucketsByReport[i]?.get(key)?.[occurrence]
      if (!match) {
        complete = false
        continue
      }
      models[reportNames[i]] = match
    }
    if (complete) {
      merged.push({ Index: row.Index, Input: row.Input, Gold: row.Gold, models })
    }
  }
  return merged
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
