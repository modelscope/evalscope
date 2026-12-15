import {
  collectNumericErrors,
  FORM_MESSAGE_KEYS,
  parseNumericList,
  validateApiUrl,
  validateDatasetArgs,
  validateDatasetLimit,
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

export interface EvalDraft {
  datasets: string
  limit: string
  batchSize: string
  repeats: string
  timeout: string
  stream: boolean
  temperature: string
  topP: string
  maxTokens: string
  topK: string
  reasoningEffort: string
  reasoningTokens: string
  enableThinking: boolean
  datasetArgs: string
  extraConfig: string
  sandboxEnabled: boolean
  sandboxEngine: 'docker' | 'volcengine'
  sandboxUrl: string
  sandboxImage: string
  sandboxPool: string
}

/** TaskConfig keys allowed in Extra Config; unknown keys are ignored. */
const EXTRA_CONFIG_TOP_LEVEL_KEYS = [
  'agent_config',
  'judge',
  'sandbox',
  'generation_config',
  'model_args',
  'eval_config',
] as const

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
export const DEFAULT_EVAL: EvalDraft = {
  datasets: '',
  limit: '5',
  batchSize: '8',
  repeats: '1',
  timeout: '60',
  stream: false,
  temperature: '',
  topP: '',
  maxTokens: '',
  topK: '',
  reasoningEffort: '',
  reasoningTokens: '',
  enableThinking: false,
  datasetArgs: '',
  extraConfig: '',
  sandboxEnabled: false,
  sandboxEngine: 'docker',
  sandboxUrl: '',
  sandboxImage: '',
  sandboxPool: '',
}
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

function validateExtraConfig(
  rawText: string,
): { ok: true; value: Record<string, unknown> } | { ok: false; messageKey: string } {
  let parsed: unknown
  try {
    parsed = JSON.parse(rawText)
  } catch {
    return { ok: false, messageKey: FORM_MESSAGE_KEYS.extraConfigInvalidJson }
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return { ok: false, messageKey: FORM_MESSAGE_KEYS.extraConfigInvalidStructure }
  }

  const raw = parsed as Record<string, unknown>
  const value: Record<string, unknown> = {}
  for (const key of EXTRA_CONFIG_TOP_LEVEL_KEYS) {
    if (!(key in raw)) continue
    const item = raw[key]
    const nullable = key === 'agent_config' || key === 'sandbox' || key === 'eval_config'
    if (item === null ? !nullable : typeof item !== 'object' || Array.isArray(item)) {
      return {
        ok: false,
        messageKey: key === 'eval_config'
          ? FORM_MESSAGE_KEYS.extraConfigEvalConfigObject
          : FORM_MESSAGE_KEYS.extraConfigInvalidStructure,
      }
    }
    value[key] = item
  }
  return { ok: true, value }
}

export function validateEvalDraft(draft: EvalDraft): FieldErrors {
  const extra = draft.extraConfig.trim() ? validateExtraConfig(draft.extraConfig) : undefined
  const overrides = extra?.ok ? extra.value : {}
  const validateGeneration = !('generation_config' in overrides)
  const validateSandbox = draft.sandboxEnabled && !('sandbox' in overrides)
  const errors = collectNumericErrors([
    { id: 'batchSize', value: draft.batchSize, min: 1, step: 1 },
    { id: 'repeats', value: draft.repeats, min: 1, step: 1 },
    ...(validateGeneration ? [
      { id: 'timeout', value: draft.timeout, min: 0 },
      { id: 'temperature', value: draft.temperature, min: 0, max: 2 },
      { id: 'topP', value: draft.topP, min: 0, max: 1 },
      { id: 'maxTokens', value: draft.maxTokens, min: 1, step: 1 },
      { id: 'topK', value: draft.topK, step: 1 },
      { id: 'reasoningTokens', value: draft.reasoningTokens, min: 1, step: 1 },
    ] : []),
    ...(validateSandbox ? [{ id: 'sandboxPool', value: draft.sandboxPool, min: 1, step: 1 }] : []),
  ])
  if (!draft.datasets.split(',').some((name) => name.trim())) errors.datasets = FORM_MESSAGE_KEYS.required
  const limitError = validateDatasetLimit(draft.limit)
  if (limitError) errors.limit = limitError
  if (validateGeneration && draft.timeout.trim() && Number(draft.timeout) <= 0)
    errors.timeout = FORM_MESSAGE_KEYS.numericBelowMin
  if (validateSandbox && draft.sandboxEngine === 'docker' && draft.sandboxUrl.trim()) {
    const error = validateApiUrl(draft.sandboxUrl, false)
    if (error) errors.sandboxUrl = error
  }
  if (draft.datasetArgs.trim()) {
    const result = validateDatasetArgs(draft.datasetArgs)
    if (!result.ok) errors.datasetArgs = result.messageKey
  }
  if (extra && !extra.ok) errors.extraConfig = extra.messageKey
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

export function buildEvalPayload(draft: EvalDraft): Record<string, unknown> {
  const generation: Record<string, unknown> = { stream: draft.stream }
  for (const [field, key] of [
    ['timeout', 'timeout'],
    ['temperature', 'temperature'],
    ['topP', 'top_p'],
    ['maxTokens', 'max_tokens'],
    ['topK', 'top_k'],
  ] as const) {
    if (draft[field].trim()) generation[key] = Number(draft[field])
  }
  // Reasoning / thinking controls are forwarded as-is; the backend GenerateConfig
  // validates provider-specific values, so the form does not constrain them.
  if (draft.reasoningEffort.trim()) generation.reasoning_effort = draft.reasoningEffort.trim()
  if (draft.reasoningTokens.trim()) generation.reasoning_tokens = Number(draft.reasoningTokens)
  // enable_thinking is a Qwen-style switch delivered through extra_body.
  if (draft.enableThinking) generation.extra_body = { enable_thinking: true }
  const payload: Record<string, unknown> = {
    datasets: draft.datasets
      .split(',')
      .map((name) => name.trim())
      .filter(Boolean),
    limit: draft.limit.trim() ? Number(draft.limit) : undefined,
    eval_batch_size: draft.batchSize.trim() ? Number(draft.batchSize) : undefined,
    generation_config: generation,
  }
  if (draft.repeats.trim() && Number(draft.repeats) > 1) payload.repeats = Number(draft.repeats)
  if (draft.datasetArgs.trim()) {
    const parsed = validateDatasetArgs(draft.datasetArgs)
    if (parsed.ok) payload.dataset_args = parsed.value
  }
  if (draft.sandboxEnabled) {
    const sandbox: Record<string, unknown> = { enabled: true, engine: draft.sandboxEngine }
    if (draft.sandboxEngine === 'docker') {
      if (draft.sandboxUrl.trim()) sandbox.manager_config = { base_url: draft.sandboxUrl.trim() }
      if (draft.sandboxImage.trim()) sandbox.default_config = { image: draft.sandboxImage.trim() }
    }
    if (draft.sandboxPool.trim()) sandbox.pool_size = Number(draft.sandboxPool)
    payload.sandbox = sandbox
  }
  // Recognized Extra Config keys override form-built values wholesale.
  if (draft.extraConfig.trim()) {
    const parsed = validateExtraConfig(draft.extraConfig)
    if (parsed.ok) Object.assign(payload, parsed.value)
  }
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
  ] as const) {
    if (draft[field].trim()) payload[key] = Number(draft[field])
  }
  for (const [field, key] of [
    ['maxPromptLen', 'max_prompt_length'],
    ['minPromptLen', 'min_prompt_length'],
  ] as const) {
    if (draft[field].trim()) {
      const items = parseNumericList(draft[field])
      payload[key] = items.length === 1 ? items[0] : items
    }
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
