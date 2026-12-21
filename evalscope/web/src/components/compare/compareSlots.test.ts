import { expect, it } from 'vitest'
import { matchesPrediction } from './compareSlots'

it('finds threshold splits only among scored models in the current selection', () => {
  const models = { a: { NScore: 0.5 }, b: { NScore: 0 }, c: { NScore: null } }
  expect(matchesPrediction(models, ['a', 'b'], 'split', 0.5)).toBe(true)
  expect(matchesPrediction(models, ['a', 'b', 'c'], 'split', 0.5)).toBe(true)
  expect(matchesPrediction(models, ['a', 'c'], 'split', 0.5)).toBe(false)
  expect(matchesPrediction(models, ['a', 'b'], 'split', 0.6)).toBe(false)
  expect(matchesPrediction(models, ['a', 'c'], { a: 'above', c: 'below' }, 0.5)).toBe(false)
  expect(matchesPrediction(models, ['a', 'b'], { a: 'above', b: 'below' }, 0.5)).toBe(true)
})
