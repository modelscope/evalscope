import {
  collectNumericErrors,
  FORM_MESSAGE_KEYS,
  parseNumericList,
  validateApiUrl,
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

export interface PerfDraft {
  parallel: string
  number: string
  rate: string
  maxTokens: string
  minTokens: string
  dataset: string
  maxPromptLen: string
  minPromptLen: string
  tokenizerPath: string
}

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
    { id: 'maxPromptLen', value: draft.maxPromptLen, min: 0, step: 1 },
    { id: 'minPromptLen', value: draft.minPromptLen, min: 0, step: 1 },
  ])
  for (const field of ['parallel', 'number'] as const) {
    const error = validatePositiveIntegerList(draft[field])
    if (error) errors[field] = error
  }
  const rateError = validateRequestRate(draft.rate)
  if (rateError) errors.rate = rateError
  if (parseNumericList(draft.parallel).length !== parseNumericList(draft.number).length) {
    errors.number = 'perf.task.sweepLengthMismatch'
  }
  const maxTokens = draft.maxTokens.trim() ? Number(draft.maxTokens) : 2048
  const maxPrompt = draft.maxPromptLen.trim() ? Number(draft.maxPromptLen) : 131072
  if (draft.minTokens.trim() && Number(draft.minTokens) > maxTokens) errors.minTokens = 'perf.task.invalidTokenRange'
  if (draft.minPromptLen.trim() && Number(draft.minPromptLen) > maxPrompt)
    errors.minPromptLen = 'perf.task.invalidPromptRange'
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

export function buildPerfPayload(draft: PerfDraft): Record<string, unknown> {
  const payload: Record<string, unknown> = {
    parallel: parseNumericList(draft.parallel),
    number: parseNumericList(draft.number),
  }
  for (const [field, key] of [
    ['rate', 'rate'],
    ['maxTokens', 'max_tokens'],
    ['minTokens', 'min_tokens'],
    ['maxPromptLen', 'max_prompt_length'],
    ['minPromptLen', 'min_prompt_length'],
  ] as const) {
    if (draft[field].trim()) payload[key] = Number(draft[field])
  }
  if (draft.dataset.trim()) payload.dataset = draft.dataset.trim()
  if (draft.tokenizerPath.trim()) payload.tokenizer_path = draft.tokenizerPath.trim()
  return payload
}

export function endpointOrigin(url: string): string | null {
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

/** Moving to another service must not carry credentials from the previous one. */
export function editConnection(connection: ModelConnection, patch: Partial<ModelConnection>): ModelConnection {
  const next = { ...connection, ...patch }
  const changedOrigin = patch.url !== undefined && endpointOrigin(connection.url) !== endpointOrigin(next.url)
  if (changedOrigin || (patch.api !== undefined && patch.api !== connection.api)) next.apiKey = ''
  return next
}

export * from './evalConfig'
