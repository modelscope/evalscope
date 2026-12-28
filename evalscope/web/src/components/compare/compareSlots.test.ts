import { expect, it } from 'vitest'
import type { PredictionRow } from '@/api/types'
import { mergePredictions, matchesPrediction } from './compareSlots'

it('finds threshold splits only among scored models in the current selection', () => {
  const models = { a: { NScore: 0.5 }, b: { NScore: 0 }, c: { NScore: null } }
  expect(matchesPrediction(models, ['a', 'b'], 'split', 0.5)).toBe(true)
  expect(matchesPrediction(models, ['a', 'b', 'c'], 'split', 0.5)).toBe(true)
  expect(matchesPrediction(models, ['a', 'c'], 'split', 0.5)).toBe(false)
  expect(matchesPrediction(models, ['a', 'b'], 'split', 0.6)).toBe(false)
  expect(matchesPrediction(models, ['a', 'c'], { a: 'above', c: 'below' }, 0.5)).toBe(false)
  expect(matchesPrediction(models, ['a', 'b'], { a: 'above', b: 'below' }, 0.5)).toBe(true)
})

function row(Index: string, content: string, GenerationIndex = 0): PredictionRow {
  return {
    Index, GenerationIndex, Input: content, Gold: 'answer',
    Messages: [{ role: 'user', content }, { role: 'assistant', content: Index }],
  } as PredictionRow
}

it('joins shuffled prompts across three reports, preserving local indices and generation numbers', () => {
  const matches = mergePredictions(['a', 'b', 'c'], [
    [row('0', 'A'), row('1', 'B'), row('2', 'A', 1)],
    [row('0', 'B'), row('1', 'A', 1), row('2', 'A')],
    [row('6', 'A', 1), row('7', 'B'), row('8', 'A')],
  ])
  expect(matches.map(r => Object.values(r.models).map(p => p.Index))).toEqual([
    ['0', '2', '8'], ['1', '0', '7'], ['2', '1', '6'],
  ])
})

it('omits ambiguous, missing and changed references without falling back to the index', () => {
  const a = row('0', 'A')
  const b = row('1', 'B')
  const c = row('2', 'C')
  const d = { ...row('3', 'D'), Messages: null }
  const matches = mergePredictions(['a', 'b'], [
    [a, b, c, d], [a, row('3', 'A'), { ...b, Gold: 'different' }, { ...d, Index: '42' }],
  ])
  expect(matches.map(r => r.models.b.Index)).toEqual(['42'])
})

it('matches plain and structured text while ignoring generated answers and message IDs', () => {
  const a = row('0', 'line\ntwo')
  const b = row('5', 'test')
  b.Messages = [{ role: 'user', id: 'new', content: [{ type: 'text', text: 'line' }, { type: 'text', text: 'two' }] }]
  expect(mergePredictions(['a', 'b'], [[a], [b]])).toHaveLength(1)
})
