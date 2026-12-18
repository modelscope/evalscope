import {
  collectNumericErrors,
  FORM_MESSAGE_KEYS,
  parseNumericList,
  validateApiUrl,
  validateIntegerList,
  validatePositiveIntegerList,
  validateRequestRate,
} from '@/domain/form/validation'

export const CONNECTION_APIS = {
  openai: 'OpenAI-compatible',
  openai_responses: 'OpenAI Responses',
  anthropic: 'Anthropic Messages',
  local: 'Local Transformers',
} as const

export type ConnectionApi = keyof typeof CONNECTION_APIS

export function isConnectionApi(api: string): api is ConnectionApi {
  return Object.hasOwn(CONNECTION_APIS, api)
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

export type PerfDraft = Record<keyof typeof PERF_FIELDS, string>

export const DEFAULT_CONNECTION: ModelConnection = { model: '', url: '', apiKey: '', alias: '', api: 'openai' }
export const DEFAULT_PERF: PerfDraft = {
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

export function validatePerfDraft(draft: PerfDraft): FieldErrors {
  const errors = collectNumericErrors([
    { id: 'maxTokens', value: draft.maxTokens, min: 1, step: 1 },
    { id: 'minTokens', value: draft.minTokens, min: 0, step: 1 },
  ])
  for (const field of ['parallel', 'number'] as const) {
    const error = validatePositiveIntegerList(draft[field])
    if (error) errors[field] = error
  }
  for (const field of ['maxPromptLen', 'minPromptLen'] as const) {
    if (draft[field].trim()) {
      const error = validateIntegerList(draft[field], 0)
      if (error) errors[field] = error
    }
  }
  const rateError = validateRequestRate(draft.rate)
  if (rateError) errors.rate = rateError
  if (parseNumericList(draft.parallel).length !== parseNumericList(draft.number).length) {
    errors.number = 'perf.task.sweepLengthMismatch'
  }
  const maxTokens = draft.maxTokens.trim() ? Number(draft.maxTokens) : 2048
  if (draft.minTokens.trim() && Number(draft.minTokens) > maxTokens) errors.minTokens = 'perf.task.invalidTokenRange'
  if (!errors.maxPromptLen && !errors.minPromptLen && draft.minPromptLen.trim()) {
    const minPrompts = parseNumericList(draft.minPromptLen)
    const maxPrompts = draft.maxPromptLen.trim() ? parseNumericList(draft.maxPromptLen) : [131072]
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
  if (draft.dataset.trim() === 'random' && !draft.tokenizerPath.trim())
    errors.tokenizerPath = FORM_MESSAGE_KEYS.required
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
  if (kind === 'perf') payload.api = connection.api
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

export function buildPerfPayload(draft: PerfDraft, connection: ModelConnection): Record<string, unknown> {
  const payload: Record<string, unknown> = {
    ...connectionPayload(connection, 'perf'),
    parallel: parseNumericList(draft.parallel),
    number: parseNumericList(draft.number),
  }
  for (const field of ['rate', 'maxTokens', 'minTokens'] as const) {
    if (draft[field].trim()) payload[NUMERIC_FIELDS[field]] = Number(draft[field])
  }
  for (const field of ['maxPromptLen', 'minPromptLen'] as const) {
    if (draft[field].trim()) {
      const items = parseNumericList(draft[field])
      payload[NUMERIC_FIELDS[field]] = items.length === 1 ? items[0] : items
    }
  }
  if (draft.dataset.trim()) payload.dataset = draft.dataset.trim()
  if (draft.tokenizerPath.trim()) payload.tokenizer_path = draft.tokenizerPath.trim()
  return payload
}

function endpointOrigin(url: string): string | null {
  try {
    return new URL(url.trim()).origin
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
  return a.api === b.api && endpointOrigin(a.url) === endpointOrigin(b.url)
}

/** Moving to another service must not carry credentials from the previous one. */
export function editConnection(connection: ModelConnection, patch: Partial<ModelConnection>): ModelConnection {
  const next = { ...connection, ...patch }
  if (!sameConnectionTarget(connection, next)) next.apiKey = ''
  return next
}

export * from './evalConfig'
