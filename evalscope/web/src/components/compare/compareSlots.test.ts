import { describe, expect, it } from 'vitest'

import type { PredictionRow } from '@/api/types'
import { alignPredictions } from './compareSlots'

function makePrediction(index: string, input: string, gold: string, report: string): PredictionRow {
  return {
    Index: index,
    Input: input,
    Gold: gold,
    Generated: report,
    Pred: report,
    Metadata: {},
    NScore: null,
    Score: {},
  }
}

describe('alignPredictions', () => {
  it('pairs samples by input and gold when shuffling changes their indexes', () => {
    const original = [
      makePrediction('0', '2 + 2 = ?', 'A', 'original'),
      makePrediction('1', '3 + 3 = ?', 'B', 'original'),
    ]
    const shuffled = [
      makePrediction('0', '3 + 3 = ?', 'B', 'shuffled'),
      makePrediction('1', '2 + 2 = ?', 'A', 'shuffled'),
    ]

    const merged = alignPredictions(['original', 'shuffled'], [original, shuffled])

    expect(merged.map((row) => row.Input)).toEqual(['2 + 2 = ?', '3 + 3 = ?'])
    expect(merged.map((row) => [row.models.original.Index, row.models.shuffled.Index])).toEqual([
      ['0', '1'],
      ['1', '0'],
    ])
  })

  it('excludes samples whose input or gold differs between reports', () => {
    const left = [
      makePrediction('0', '2 + 2 = ?', 'A', 'left'),
      makePrediction('1', '3 + 3 = ?', 'B', 'left'),
    ]
    const right = [
      makePrediction('0', '2 + 2 = ?', 'C', 'right'),
      makePrediction('1', '4 + 4 = ?', 'B', 'right'),
    ]

    expect(alignPredictions(['left', 'right'], [left, right])).toEqual([])
  })
})
