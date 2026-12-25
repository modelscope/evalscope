import { describe, expect, it } from 'vitest'
import type { BenchmarkEntry } from '@/api/types'
import { budgetCsv, defaults, estimate, FLASH, summarize } from './estimate'

function entry(name: string, total_samples: number, subset_sizes?: number[]) {
  return { name, total_samples, subset_sizes } as BenchmarkEntry
}

describe('benchmark budgeting', () => {
  it('keeps usage independent of prices and applies caching to model input only', () => {
    const gsm = entry('gsm8k', 1319)
    const on = estimate(gsm, defaults, FLASH.CNY)
    expect(on.tokens).toBe(1319 * (602 + 1850))
    expect(on.cost).toBeCloseTo(1319 * (602 + 4 * 1850) / 1e6, 8)
    const settings = { ...defaults, cache: 75, thinking: false }
    const off = estimate(gsm, settings, FLASH.USD)
    expect(off.tokens).toBe(1319 * (602 + 260))
    expect(off.cost).toBeCloseTo(1319 * (602 * (0.25 * 0.15 + 0.75 * 0.003) + 260 * 0.6) / 1e6, 8)
    expect(estimate(gsm, settings, { input: 0, cached: 0, output: 0 })).toMatchObject({ tokens: off.tokens, cost: 0 })
  })

  it('caps or floors each subset before repeating and falls back to the dataset for old catalogs', () => {
    const arc = entry('arc', 15, [3, 5, 7])
    const config = { ...defaults, limitMode: 'count', repeats: 2, limit: 5 } as const
    expect(estimate(arc, config, FLASH.CNY)).toMatchObject({ samples: 13, count: 26, tokens: 26 * (123 + 480) })
    expect(estimate(arc, { ...config, limitMode: 'percent', limit: 50 }, FLASH.CNY).count).toBe(12)
    expect(estimate(entry('arc', 15), config, FLASH.CNY).count).toBe(10)
    expect(estimate(arc, config, FLASH.CNY, { samples: 9 }).count).toBe(18)
  })

  it('accounts for uncached judge calls exactly once and supports a judge-free estimate', () => {
    const qa = entry('simple_qa', 2)
    const settings = { ...defaults, thinking: false, cache: 100 }
    const priced = estimate(qa, settings, FLASH.CNY)
    expect(priced.judgeCost).toBeCloseTo(2 * (678 + 4 * 64) / 1e6, 9)
    expect(priced.inputCost).toBeCloseTo(2 * 54 * 0.02 / 1e6, 9)
    expect(priced.outputCost).toBeCloseTo(2 * 128 * 4 / 1e6, 9)
    expect(priced.cost).toBeCloseTo(priced.inputCost + priced.outputCost + priced.judgeCost, 9)
    expect(priced.totalInput).toBe(2 * (54 + 678))
    const model = estimate(qa, { ...settings, judge: false }, FLASH.CNY)
    expect(model.tokens).toBe(2 * (54 + 128))
    expect(model.cost).toBeCloseTo(priced.cost - priced.judgeCost, 9)
    expect(summarize([model, priced]).tokens).toBe(model.tokens + priced.tokens)
  })

  it('excludes missing profiles until completed and scopes token edits by mode', () => {
    const unknown = entry('new', 0)
    const overrides = { samples: 4, thinkingInput: 5, thinking: 0 }
    const on = estimate(unknown, defaults, FLASH.CNY, overrides)
    const off = estimate(unknown, { ...defaults, thinking: false }, FLASH.CNY, overrides)
    expect(summarize([on, off])).toMatchObject({ missing: 1, count: 4, tokens: 20 })
    expect(summarize([off]).unavailable).toBe(true)
    expect(summarize([on, off]).unavailable).toBe(false)
  })

  it('applies only integer task limits to the Toolathlon remote job', () => {
    const job = entry('toolathlon', 1, [1])
    expect(estimate(job, defaults, FLASH.CNY)).toMatchObject({ samples: 108, input: 200000 })
    expect(estimate(job, { ...defaults, limitMode: 'count', limit: 5 }, FLASH.CNY).samples).toBe(5)
    expect(estimate(job, { ...defaults, limitMode: 'percent', limit: 5 }, FLASH.CNY).samples).toBe(108)
  })

  it('exports the effective estimates, judge cost and rate card', () => {
    const row = estimate(entry('arc', 10), defaults, FLASH.USD, { cache: 50 })
    const [header, values] = budgetCsv([row], defaults, 'USD', FLASH.USD).split('\r\n')
    const fields = values.split(',')
    const csv = Object.fromEntries(header.split(',').map((key, i) => [key, fields[i]]))
    expect(csv).toMatchObject({ cache_percent: '50', currency: 'USD', total_tokens: '6030', judge_cost: '0.00000000' })
    expect(Number(csv.total_cost)).toBeCloseTo(row.cost, 8)
  })
})
