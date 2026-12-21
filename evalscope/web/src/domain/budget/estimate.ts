import type { BenchmarkEntry } from '@/api/types'
import profiles from './profiles.json'

export const sources: Record<string, string> = {
  audio: 'https://ai.google.dev/gemini-api/docs/audio',
  vision: 'https://api-docs.deepseek.com/zh-cn/guides/vision/',
  media: 'https://api-docs.deepseek.com/zh-cn/quick_start/pricing/',
  toolathlon: 'https://arxiv.org/html/2510.25726v1',
  skillsbench: 'https://arxiv.org/html/2602.12670v1',
  selfsearch: 'https://arxiv.org/html/2609.37968v2#A4.T9',
  deepsearch: 'https://arxiv.org/html/2611.06445v1#S4.T1',
  math: 'https://arxiv.org/pdf/2510.06052#page=5',
  knowledge: 'https://arxiv.org/pdf/2603.16430#page=26',
  reasoning: 'https://arxiv.org/pdf/2611.32131#page=38',
  tools: 'https://github.com/rossoctl/autobench/blob/main/docs/BENCHMARKS_PRIMER.md',
  copious: 'https://huggingface.co/datasets/extraordinarylab/copious/tree/main/data',
  agent: 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf#page=49',
  report: 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf#page=50',
  code: 'https://openreview.net/pdf/bef9e961fda5d906a39dcbed94a0af574f288d42.pdf#page=7',
  mask: 'https://uniaibench.org/articles/deepseek-v4-flash-thinking',
  flash: 'https://www.reddit.com/r/LocalLLM/comments/1yois1n/deepseek_v41_flash_1214_trellismx_235_bpw/',
  bfcl: 'https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/Archive/EECS-2025-203.pdf#page=43',
}

export type Currency = 'CNY' | 'USD'
export type Prices = { input: number; cached: number; output: number }

// Independent DeepSeek V4.1 Flash reference rates per million tokens, 2026-12-21.
export const FLASH: Record<Currency, Prices> = {
  CNY: { input: 1, cached: 0.02, output: 4 },
  USD: { input: 0.15, cached: 0.003, output: 0.6 },
}

export interface Settings {
  thinking: boolean
  cache: number
  repeats: number
  judge: boolean
  limitMode: 'all' | 'count' | 'percent'
  limit: number
}

export const defaults: Settings = {
  thinking: true, cache: 0, repeats: 1, judge: true, limitMode: 'all', limit: 5,
}

type Profile = {
  input: number
  output: number
  thinking: number
  thinkingInput?: number
  samples?: number
  judge?: { calls: number; input: number; output: number }
  sandbox?: boolean
  custom?: boolean
  partial?: boolean
  basis: string
  source?: string
}
const byName: Record<string, Profile> = profiles

export type Overrides = Partial<Record<
  'samples' | 'input' | 'output' | 'thinkingInput' | 'thinking' | 'cache' | 'judgeCalls' | 'judgeInput' | 'judgeOutput',
  number
>>

/** Apply limits before repeats, per subset as in the standard EvalScope loader. */
function sampleCount(entry: BenchmarkEntry, profile: Profile | undefined, config: Settings) {
  // The Toolathlon wrapper represents 108 billable subtasks as one remote job.
  const total = entry.name === 'toolathlon' ? profile?.samples : entry.total_samples || profile?.samples
  if (!total) return undefined
  // Toolathlon only slices its remote task list for integer limits.
  if (entry.name === 'toolathlon' && config.limitMode === 'percent') return total
  const subsets = entry.subset_sizes
  const sizes = subsets?.reduce((a, b) => a + b, 0) === total ? subsets : [total]
  if (config.limitMode === 'count') return sizes.reduce((n, size) => n + Math.min(config.limit, size), 0)
  if (config.limitMode === 'percent') return sizes.reduce((n, size) => n + Math.floor(size * (config.limit / 100)), 0)
  return total
}

/** Per-sample usage includes all calls in a trajectory. Judge calls are uncached. */
export function estimate(entry: BenchmarkEntry, config: Settings, prices: Prices, edits: Overrides = {}) {
  const name = entry.name
  const profile = Object.hasOwn(byName, name) ? byName[name] : undefined
  const samples = edits.samples ?? sampleCount(entry, profile, config)
  const count = (samples ?? 0) * config.repeats
  const input = config.thinking ? edits.thinkingInput ?? profile?.thinkingInput ?? profile?.input : edits.input ?? profile?.input
  const output = config.thinking ? edits.thinking ?? profile?.thinking : edits.output ?? profile?.output
  const cache = edits.cache ?? config.cache
  const judgeCalls = edits.judgeCalls ?? profile?.judge?.calls ?? 0
  const judgeInput = edits.judgeInput ?? profile?.judge?.input ?? 0
  const judgeOutput = edits.judgeOutput ?? profile?.judge?.output ?? 0
  const ready = samples !== undefined && input !== undefined && output !== undefined
  const calls = config.judge ? judgeCalls * count : 0
  const totalInput = (input ?? 0) * count + calls * judgeInput
  const totalOutput = (output ?? 0) * count + calls * judgeOutput
  const cached = (input ?? 0) * count * cache / 100
  const inputCost = (((input ?? 0) * count - cached) * prices.input + cached * prices.cached) / 1e6
  const outputCost = (output ?? 0) * count * prices.output / 1e6
  const judgeCost = calls * (judgeInput * prices.input + judgeOutput * prices.output) / 1e6
  return {
    name, entry, profile, samples, count, input, output, cache, judgeCalls, judgeInput, judgeOutput, ready,
    totalInput, totalOutput, tokens: totalInput + totalOutput, inputCost, outputCost, judgeCost,
    cost: inputCost + outputCost + judgeCost,
  }
}

export type Estimate = ReturnType<typeof estimate>

export function summarize(rows: Estimate[]) {
  const sum = { count: 0, totalInput: 0, totalOutput: 0, tokens: 0, cost: 0, inputCost: 0, outputCost: 0, judgeCost: 0, missing: 0 }
  for (const row of rows) {
    if (!row.ready) {
      sum.missing++
      continue
    }
    sum.count += row.count
    sum.totalInput += row.totalInput
    sum.totalOutput += row.totalOutput
    sum.tokens += row.tokens
    sum.cost += row.cost
    sum.inputCost += row.inputCost
    sum.outputCost += row.outputCost
    sum.judgeCost += row.judgeCost
  }
  return { ...sum, unavailable: rows.length > 0 && sum.missing === rows.length }
}

export function budgetCsv(rows: Estimate[], config: Settings, currency: Currency, prices: Prices) {
  const header = 'benchmark,samples,repeats,thinking,input_per_sample,output_per_sample,cache_percent,include_judge,judge_calls_per_sample,judge_input_per_call,judge_output_per_call,total_input,total_output,total_tokens,currency,input_per_million,cached_per_million,output_per_million,judge_cost,total_cost,scope'
  const lines = rows.map(r => [
    '"' + r.name.replace(/^[=+@-]/, "'$&").replaceAll('"', '""') + '"',
    r.samples, config.repeats, config.thinking, r.input, r.output, r.cache, config.judge,
    r.judgeCalls, r.judgeInput, r.judgeOutput, r.totalInput, r.totalOutput, r.tokens, currency,
    prices.input, prices.cached, prices.output, r.judgeCost.toFixed(8), r.cost.toFixed(8),
    r.profile?.partial ? 'partial' : r.profile?.custom ? 'example' : 'estimate',
  ].join(','))
  return [header, ...lines].join('\r\n')
}
