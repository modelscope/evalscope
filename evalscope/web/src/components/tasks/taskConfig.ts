import {
  collectNumericErrors,
  FORM_MESSAGE_KEYS,
  parseNumericList,
  validateApiUrl,
  validateIntegerList,
  validatePositiveIntegerList,
  validateRequestRate,
} from '@/domain/form/validation'

import type { Translate } from '@/contexts/LocaleContext'
import type { PerfDatasetOption } from '@/api/types'

export const CONNECTION_APIS = {
  auto: 'Automatic',
  openai: 'OpenAI-compatible',
  openai_responses: 'OpenAI Responses',
  anthropic: 'Anthropic Messages',
  local: 'Local Transformers',
} as const

export type ConnectionApi = keyof typeof CONNECTION_APIS

// Performance tasks have no agent to infer a protocol from.
export function perfApi(api: ConnectionApi) {
  return api === 'auto' ? 'openai' : api
}

export function isConnectionApi(api: string): api is ConnectionApi {
  return Object.hasOwn(CONNECTION_APIS, api)
}

export const PERF_CONFIG_LABELS = {
  api: 'perf.task.apiType',
  dataset: 'perf.task.dataset',
  parallel: 'perf.task.concurrency',
  number: 'perf.task.totalRequests',
  rate: 'perf.task.rate',
  max_tokens: 'perf.task.maxTokens',
  min_tokens: 'perf.task.minTokens',
  max_prompt_length: 'perf.task.maxPromptLen',
  min_prompt_length: 'perf.task.minPromptLen',
}

export function configValue(key: string, value: string | number | (string | number)[] | Record<string, number>, t: Translate): string {
  if (typeof value === 'object' && !Array.isArray(value)) {
    return Object.entries(value).map(([name, steps]) => name + ' · ' + steps).join(', ')
  }
  const text = Array.isArray(value) ? value.join(', ') : String(value)
  if (key === 'api' && isConnectionApi(text)) return CONNECTION_APIS[text]
  if (key === 'rate' || key === 'parallel') {
    return text.replace(/^\[|\]$/g, '').split(',').map((part) => {
      if (Number(part) !== -1) return part.trim()
      return key === 'rate' ? t('perf.archive.unlimitedRate') : t('perf.archive.unlimitedConcurrency')
    }).join(', ')
  }
  if (key === 'e2b_provider') {
    if (text === 'official') return t('eval.official')
    if (text === 'aliyun') return 'Agent Sandbox'
    return t('eval.customConnection')
  }
  if (key === 'sandbox_engine' && text === 'e2b') return 'E2B'
  if (['sandbox_engine', 'agent_mode', 'judge_strategy'].includes(key)
      && ['local', 'docker', 'native', 'external', 'auto', 'rule', 'llm', 'llm_recall'].includes(text)) {
    return t(`eval.choice_${text}`)
  }
  return text
}

export function isRemoteApi(api: ConnectionApi): boolean {
  return api !== 'local'
}

export interface ModelConnection {
  model: string
  url: string
  apiKey: string
  alias: string
  api: ConnectionApi
}

const NUMERIC_FIELDS = {
  rate: 'rate',
  maxTokens: 'max_tokens',
  minTokens: 'min_tokens',
  maxPromptLen: 'max_prompt_length',
  minPromptLen: 'min_prompt_length',
}

export const PERF_FIELDS = {
  dataset: 'dataset',
  parallel: 'parallel',
  number: 'number',
  tokenizerPath: 'tokenizer_path',
  ...NUMERIC_FIELDS,
}

export type PerfField = keyof typeof PERF_FIELDS
export type PerfDraft = Record<PerfField, string> & { extra: Record<string, string> }

export function usesOpenLoop(draft: PerfDraft, option?: PerfDatasetOption) {
  return Boolean(option?.trace ||
    (option?.fields.includes('open_loop') !== false && draft.extra.open_loop === 'true'))
}

export function activePerfOption(option: PerfDatasetOption, draft: PerfDraft): PerfDatasetOption {
  const active = (key: string): boolean => {
    const parent = option.requires[key]
    if (parent && (!draft.extra[parent]?.trim() || !active(parent))) return false
    const exclusion = option.excluded_by[key]
    return !exclusion || !draft.extra[exclusion]?.trim()
  }
  return { ...option, fields: option.fields.filter(active), arguments: option.arguments.filter(active) }
}

export function perfRequires(option: PerfDatasetOption | undefined, draft: PerfDraft, field: string) {
  if (field === 'tokenizer_path' && (draft.extra.target_input_len?.trim() ||
    (option?.tokenizer_without_file && !draft.extra.dataset_path?.trim()))) return true
  return Boolean(option?.required.includes(field))
}

export function extraPerfFields(option: PerfDatasetOption) {
  return [...option.fields, ...option.arguments].filter(key => !Object.values(PERF_FIELDS).includes(key))
}

function parseOption(key: string, value: string, option: PerfDatasetOption) {
  if (typeof option.defaults[key] === 'boolean') return value === 'true'
  if (option.choices[key] || ['dataset_path', 'prefix_file', 'model_override'].includes(key)) return value
  if (key === 'model_mapping') return JSON.parse(value)
  if (key.endsWith('_turn_length') && value.includes(',')) return parseNumericList(value)
  return Number(value)
}

export const DEFAULT_CONNECTION: ModelConnection = { model: '', url: '', apiKey: '', alias: '', api: 'auto' }
export const DEFAULT_PERF: PerfDraft = {
  extra: {},
  parallel: '1',
  number: '10',
  rate: '',
  maxTokens: '512',
  minTokens: '',
  dataset: '',
  maxPromptLen: '',
  minPromptLen: '',
  tokenizerPath: '',
}

export type FieldErrors = Record<string, string>

export function validateConnection(connection: ModelConnection): FieldErrors {
  const errors: FieldErrors = {}
  if (!connection.model.trim()) errors.model = FORM_MESSAGE_KEYS.required
  if (isRemoteApi(connection.api)) {
    const error = validateApiUrl(connection.url, true)
    if (error) errors.url = error
  }
  return errors
}

export function validatePerfDraft(draft: PerfDraft, option?: PerfDatasetOption): FieldErrors {
  const open = usesOpenLoop(draft, option)
  const trace = option?.trace
  // Imports have no server rules yet. Defer dataset-specific count checks until selection.
  const unresolved = !option && Boolean(draft.dataset.trim())
  const enabled = (key: PerfField) => !option || option.fields.includes(PERF_FIELDS[key])
  const errors = collectNumericErrors([
    { id: 'maxTokens', value: draft.maxTokens, min: 1, step: 1 },
    { id: 'minTokens', value: draft.minTokens, min: 0, step: 1 },
  ])
  for (const field of ['parallel', 'number'] as const) {
    if ((field === 'parallel' && open) || (field === 'number' && (trace || unresolved) && !draft.number.trim())) continue
    const error = validatePositiveIntegerList(draft[field])
    if (error) errors[field] = error
  }
  for (const field of ['maxPromptLen', 'minPromptLen'] as const) {
    if (draft[field].trim()) {
      const error = validateIntegerList(draft[field], 0)
      if (error) errors[field] = error
    }
  }
  if (!trace && !unresolved) {
    if (open) {
      if (draft.rate.split(',').some(rate => !(Number(rate) > 0 && Number.isFinite(Number(rate)))) ||
        parseNumericList(draft.rate).length !== parseNumericList(draft.number).length) errors.rate = 'perf.openRate'
    } else {
      const rateError = validateRequestRate(draft.rate)
      if (rateError) errors.rate = rateError
      if (parseNumericList(draft.parallel).length !== parseNumericList(draft.number).length)
        errors.number = 'perf.task.sweepLengthMismatch'
    }
  }
  const resolved = (key: string, input?: string) => input?.trim() ? Number(input) : option?.defaults[key]
  const exceeds = (min: string, max: unknown) => min.trim() && typeof max === 'number' && Number(min) > max
  if (exceeds(draft.minTokens, resolved('max_tokens', draft.maxTokens))) errors.minTokens = 'perf.task.invalidTokenRange'
  if (!errors.maxPromptLen && !errors.minPromptLen && draft.minPromptLen.trim()) {
    const minPrompts = parseNumericList(draft.minPromptLen)
    const defaultMaxPrompt = typeof option?.defaults['max_prompt_length'] === 'number' ? option.defaults['max_prompt_length'] : 131072
    const maxPrompts = draft.maxPromptLen.trim() ? parseNumericList(draft.maxPromptLen) : [defaultMaxPrompt]
    if (minPrompts.length > 1 && maxPrompts.length > 1 && minPrompts.length !== maxPrompts.length) {
      errors.minPromptLen = 'perf.task.promptSweepLengthMismatch'
    } else {
      const count = Math.max(minPrompts.length, maxPrompts.length)
      for (let i = 0; i < count; i++) {
        const minVal = minPrompts[minPrompts.length === 1 ? 0 : i]
        const maxVal = maxPrompts[maxPrompts.length === 1 ? 0 : i]
        if (minVal > maxVal) {
          errors.minPromptLen = 'perf.task.invalidPromptRange'
          break
        }
      }
    }
  }
  for (const key of Object.keys(errors)) if (!enabled(key as PerfField)) delete errors[key]
  if (perfRequires(option, draft, 'tokenizer_path') && !draft.tokenizerPath.trim()) errors.tokenizerPath = FORM_MESSAGE_KEYS.required
  if (trace && draft.number.includes(',')) errors.number = 'perf.singleCount'
  if (!option) return errors
  for (const key of extraPerfFields(option)) {
    const raw = draft.extra[key]?.trim()
    if (!raw) {
      if (option.required.includes(key)) errors[key] = FORM_MESSAGE_KEYS.required
      continue
    }
    try {
      const value = parseOption(key, raw, option)
      if (key === 'model_mapping' && (!value || typeof value !== 'object' || Array.isArray(value) ||
        Object.values(value).some(v => typeof v !== 'string'))) errors[key] = 'eval.invalidJson'
      const min = ['prefix_length', 'dataset_offset', 'num_workers'].includes(key) ? 0 : 1
      if (typeof value === 'number' && (!Number.isFinite(value) ||
        (['speed', 'chars_per_token'].includes(key) ? value <= 0 : !Number.isSafeInteger(value) || value < min)))
        errors[key] = 'perf.invalidValue'
      if (key.endsWith('_turn_length') && Array.isArray(value) &&
          (value.length !== 2 || value[0] > value[1] || raw.split(',').some(v => !Number.isSafeInteger(Number(v)) || Number(v) < 1)))
        errors[key] = 'perf.rangeHint'
    } catch {
      errors[key] = 'eval.invalidJson'
    }
  }
  if (option.arguments.includes('prefix_file') && draft.extra.prefix_file?.trim() && draft.extra.input_len_mode === 'drop')
    errors.prefix_file = 'perf.prefixConflict'
  if (Number(draft.extra.prefix_count) > 1 && !(Number(draft.extra.prefix_length) > 0)) errors.prefix_length = 'perf.needPrefix'
  if (option.multi_turn && draft.extra.open_loop === 'true') errors.dataset = 'perf.turnConflict'
  const minTurns = resolved('min_turns', draft.extra.min_turns)
  if (option.multi_turn && draft.extra.max_turns && typeof minTurns === 'number' && Number(draft.extra.max_turns) < minTurns)
    errors.max_turns = 'perf.invalidTurns'
  return errors
}

/**
 * Eval-side `eval_type` value for each remote API. `openai` is omitted so the
 * backend applies its default (EvalType.OPENAI_API); the others must be sent
 * explicitly so TaskConfig picks the right model api.
 */
const EVAL_TYPE_BY_API: Partial<Record<ConnectionApi, string>> = {
  openai_responses: 'openai_responses_api',
  anthropic: 'anthropic_api',
}

/** Only explicit connection fields can become transport parameters. */
export function connectionPayload(connection: ModelConnection, kind: 'eval' | 'perf'): Record<string, unknown> {
  const payload: Record<string, unknown> = { model: connection.model.trim() }
  if (kind === 'perf') payload.api = perfApi(connection.api)
  if (kind === 'eval' && connection.api in EVAL_TYPE_BY_API) {
    payload.eval_type = EVAL_TYPE_BY_API[connection.api]
  }
  if (isRemoteApi(connection.api)) {
    payload[kind === 'eval' ? 'api_url' : 'url'] = connection.url.trim()
    if (connection.apiKey) payload.api_key = connection.apiKey
  }
  if (connection.alias.trim()) payload.alias = connection.alias.trim()
  return payload
}

export function buildPerfPayload(draft: PerfDraft, connection: ModelConnection, option: PerfDatasetOption): Record<string, unknown> {
  const payload = connectionPayload(connection, 'perf')
  const open = usesOpenLoop(draft, option)
  if (open) payload.open_loop = true
  else payload.parallel = parseNumericList(draft.parallel)
  if (draft.number.trim()) payload.number = parseNumericList(draft.number)
  if (option.multi_turn) payload.multi_turn = true
  for (const field of ['rate', 'maxTokens', 'minTokens'] as const) {
    const key = NUMERIC_FIELDS[field]
    if (!draft[field].trim() || !option.fields.includes(key)) continue
    payload[key] = field === 'rate' && open ? parseNumericList(draft.rate) : Number(draft[field])
  }
  for (const field of ['maxPromptLen', 'minPromptLen'] as const) {
    const key = NUMERIC_FIELDS[field]
    if (!draft[field].trim() || !option.fields.includes(key)) continue
    const items = parseNumericList(draft[field])
    payload[key] = items.length === 1 ? items[0] : items
  }
  if (draft.dataset.trim()) payload.dataset = draft.dataset.trim()
  if (draft.tokenizerPath.trim() && !option.trace) payload.tokenizer_path = draft.tokenizerPath.trim()
  if (option.trace) delete payload.model
  const nested: Record<string, unknown> = {}
  for (const key of extraPerfFields(option)) {
    const raw = draft.extra[key]?.trim()
    if (!raw) continue
    const target = option.arguments.includes(key) ? nested : payload
    target[key] = parseOption(key, raw, option)
  }
  if (Object.keys(nested).length) payload.dataset_args = nested
  return payload
}

function endpointTarget(url: string): string | null {
  try {
    const parsed = new URL(url.trim())
    return parsed.origin + parsed.pathname.replace(/\/+$/, '').replace(/\/v1\/(chat\/completions|responses|messages)$/, '/v1')
  } catch {
    return null
  }
}

export function displayEndpoint(url: string): string {
  try {
    return new URL(url.trim()).host
  } catch {
    return ''
  }
}

export function sameConnectionTarget(a: ModelConnection, b: ModelConnection): boolean {
  return a.api === b.api && endpointTarget(a.url) === endpointTarget(b.url)
}

/** Moving to another service must not carry credentials from the previous one. */
export function editConnection(connection: ModelConnection, patch: Partial<ModelConnection>): ModelConnection {
  const next = { ...connection, ...patch }
  if (!sameConnectionTarget(connection, next)) next.apiKey = ''
  return next
}

export * from './evalConfig'
