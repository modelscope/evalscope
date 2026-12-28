import { collectNumericErrors, FORM_MESSAGE_KEYS, validateApiUrl } from '@/domain/form/validation'
import type { EvalOptionsResponse } from '@/api/types'
import type { FieldErrors } from './taskConfig'

export const SANDBOX_ENGINES = { docker: 'Docker', e2b: 'E2B', volcengine: 'Volcengine' }
export const GROUPS = [
  'settings',
  'generation_config',
  'dataset_args',
  'model_args',
  'judge',
  'agent_config',
  'sandbox',
] as const
export type Group = (typeof GROUPS)[number]
export type Fields = Record<string, unknown>

export interface EvalDraft extends Record<Group, Fields> {
  datasets: string
  limitMode: 'count' | 'percent' | 'all'
  limit: string
  e2bProvider: string
  sandboxE2BKey: string
  judgeKey: string
  editor: { group: Group; text: string } | null
  omitted: string[]
}

export const DEFAULT_EVAL: EvalDraft = {
  datasets: '',
  limitMode: 'count',
  limit: '5',
  e2bProvider: '',
  sandboxE2BKey: '',
  judgeKey: '',
  editor: null,
  omitted: [],
  settings: {},
  generation_config: {},
  dataset_args: {},
  model_args: {},
  judge: {},
  agent_config: {},
  sandbox: {},
}

export function datasetNames(text: string): string[] {
  return [
    ...new Set(
      text
        .split(/[,，\n]/)
        .map((name) => name.trim())
        .filter(Boolean),
    ),
  ]
}

export function isObject(value: unknown): value is Fields {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

export function objectField(value: unknown): Fields {
  return isObject(value) ? value : {}
}

/** An absent key delegates to TaskConfig. Explicit false, zero and null survive. */
export function patchField(fields: Fields, key: string, value: unknown): Fields {
  const next = { ...fields }
  if (value === undefined || value === '' || (isObject(value) && !Object.keys(value).length)) delete next[key]
  else next[key] = value
  return next
}

export function environment(sandbox: Fields): string {
  if (sandbox.enabled === false) return 'host'
  return String(sandbox.engine ?? '')
}

export function datasetEnvironment(args: Fields, name: string): string {
  const value = objectField(objectField(args[name]).extra_params).environment_type
  return typeof value === 'string' ? value : ''
}

export function requirements(names: string[], args: Fields, options?: EvalOptionsResponse) {
  const known = options?.environments ?? {}
  const required = names.filter((name) => Object.hasOwn(known, name) && known[name].length)
  const choices = [...Object.keys(SANDBOX_ENGINES), 'host'].filter((key) =>
    required.every((name) => known[name].includes(key)),
  )
  const unknown = names.filter((name) => !Object.hasOwn(known, name))
  const environments = Object.entries(options?.dataset_environments ?? {}).filter(([name]) => names.includes(name))
  const useSandbox = required.length > 0 || unknown.length > 0 || (!environments.length && !options?.benchmarks)
  const rules = names.map(name => options?.benchmarks?.[name])
  const graders = names.flatMap(name => {
    const defaults = options?.benchmarks?.[name]?.grader_defaults
    if (!defaults) return []
    const extra = objectField(objectField(args[name]).extra_params)
    return [{ name, template: String(extra.grader_template ?? ''), agent: extra.agent_template ?? defaults.agent_template }]
  })
  const templatePattern = rules.find(rule => rule?.sandbox_template_pattern)?.sandbox_template_pattern
  const officialOnly = rules.some(rule => rule?.e2b_official_only)
  const allowsDefault = (key: string) => rules.every(rule => rule?.sandbox_default_fields?.includes(key) ?? true)
  return { required, choices, unknown, environments, useSandbox, officialOnly, allowsDefault, graders, templatePattern }
}

export const settingsKeys = [
  'model_id',
  'dataset_hub',
  'eval_batch_size',
  'repeats',
  'seed',
  'ignore_errors',
  'collect_perf',
  'analysis_report',
  'debug',
]
function containsSecret(value: unknown): boolean {
  if (Array.isArray(value)) return value.some(containsSecret)
  return (
    isObject(value) &&
    Object.entries(value).some(
      ([key, child]) =>
        /^(api[_-]?key|access[_-]?token|authorization|password|secret|__proto__|prototype|constructor)$/i.test(key) ||
        containsSecret(child),
    )
  )
}

export function groupError(group: Group, fields: Fields, options?: EvalOptionsResponse): string | undefined {
  if (containsSecret(fields)) return 'eval.useSecretField'
  const schema = group === 'agent_config' ? (fields.mode === 'external' || (!fields.mode && fields.framework) ? 'external' : 'native') : group
  const keys = group === 'settings' ? settingsKeys : options?.group_fields[schema]
  if (keys && Object.keys(fields).some((key) => !keys.includes(key))) return 'eval.unknownField'
  if (group === 'agent_config' && 'mode' in fields && fields.mode !== 'native' && fields.mode !== 'external')
    return 'eval.invalidGroup'
  if (
    group === 'dataset_args' &&
    !Object.values(fields).every((entry) => isObject(entry) && !('execution_environments' in entry))
  )
    return FORM_MESSAGE_KEYS.datasetArgsInvalidStructure
  if (group === 'sandbox' && Object.keys(fields).length) {
    if (fields.enabled === false && Object.keys(fields).length !== 1) return 'eval.invalidGroup'
    if (fields.enabled !== false && ((fields.enabled !== undefined && fields.enabled !== true) || !Object.hasOwn(SANDBOX_ENGINES, String(fields.engine))))
      return 'eval.invalidGroup'
    if (['manager_config', 'default_config'].some((key) => key in fields && !isObject(fields[key])))
      return 'eval.invalidGroup'
  }
  if (group === 'judge' && 'models' in fields) {
    if (
      !Array.isArray(fields.models) ||
      !fields.models.every((model) => isObject(model) && typeof model.model_id === 'string' && model.model_id.trim())
    )
      return 'eval.invalidGroup'
  }
  if (group === 'generation_config') {
    if ('n' in fields || 'batch_size' in fields) return 'eval.unknownField'
    if (fields.stream != null && typeof fields.stream !== 'boolean') return 'eval.invalidGroup'
    if (fields.extra_body != null && !isObject(fields.extra_body)) return 'eval.invalidGroup'
  }
  if (
    group === 'settings' &&
    'dataset_hub' in fields &&
    !['modelscope', 'huggingface', 'local'].includes(String(fields.dataset_hub))
  )
    return 'eval.invalidGroup'
  if (
    group === 'settings' &&
    'analysis_report' in fields &&
    typeof fields.analysis_report !== 'boolean' &&
    !isObject(fields.analysis_report)
  )
    return 'eval.invalidGroup'
}

function singleJudge(judge: Fields) {
  return Array.isArray(judge.models) && judge.models.length === 1 ? objectField(judge.models[0]) : undefined
}

export function e2bProvider(manager: Fields): string {
  const domain = String(manager.domain || '')
  if (manager.api_url === 'https://api.' + domain) {
    if (domain === 'e2b.app') return 'official'
    if (/^[a-z0-9-]+\.sandbox\.aliyuncs\.com$/.test(domain)) return 'aliyun'
  }
  return domain || manager.api_url ? 'custom' : ''
}

function normalizeAgent(agent: Fields): Fields {
  if (!agent.framework) return agent
  const framework = agent.framework === 'dsh' ? 'deepseek-harness' : agent.framework
  if (!agent.mode) return { mode: 'external', route: 'auto', ...agent, framework }
  return framework === agent.framework ? agent : { ...agent, framework }
}

export function updateGroup(draft: EvalDraft, group: Group, fields: Fields): EvalDraft {
  if (group === 'agent_config') fields = normalizeAgent(fields)
  if (group === 'sandbox' && fields.engine && fields.enabled === undefined) fields = { ...fields, enabled: true }
  const next = { ...draft, [group]: fields, omitted: draft.omitted.filter((name) => name !== group) }
  if (group === 'sandbox') {
    const before = objectField(draft.sandbox.manager_config)
    const after = objectField(fields.manager_config)
    if (fields.engine !== draft.sandbox.engine || before.api_url !== after.api_url || before.domain !== after.domain) {
      next.sandboxE2BKey = ''
    }
    if (fields.engine !== 'e2b') next.e2bProvider = ''
    else if (before.api_url !== after.api_url || before.domain !== after.domain)
      next.e2bProvider = draft.e2bProvider === 'custom' ? 'custom' : e2bProvider(after)
  }
  if (group === 'judge' && draft.judgeKey) {
    const before = singleJudge(draft.judge)
    const after = singleJudge(fields)
    if (
      !before ||
      !after ||
      before.api_url !== after.api_url ||
      before.eval_type !== after.eval_type ||
      before.model_id !== after.model_id ||
      JSON.stringify(before.model_args) !== JSON.stringify(after.model_args)
    ) {
      next.judgeKey = ''
    }
  }
  return next
}

/** Resolve the visible controls and submission together without mutating saved drafts. */
export function resolveEvalForm(draft: EvalDraft, options: EvalOptionsResponse | undefined, api: string) {
  const { generation_config: generation, judge } = draft
  const agent = normalizeAgent(draft.agent_config)
  const names = datasetNames(draft.datasets)
  const benchmarks = names.flatMap(name => {
    const rules = options?.benchmarks?.[name]
    return rules ? [{ ...rules, name }] : []
  })
  const modes = (benchmarks[0]?.modes ?? ['native', 'external']).filter(mode => benchmarks.every(item => item.modes.includes(mode)))
  const activeMode = Object.keys(agent).length ? String(agent.mode ?? 'native') : ''
  const incompatible = benchmarks.filter(item => activeMode && !item.modes.includes(activeMode))
  const fixedBenchmarks = benchmarks.filter(item => item.fixed_agent_fields.length > 0)
  const shared = Boolean(draft.sandbox.engine && draft.sandbox.enabled !== false && !agent.environment)
  const agentEnvironment = !shared && (!benchmarks.length || benchmarks.some(item => !item.owns_environment))
  const models = Array.isArray(judge.models) ? judge.models : []
  const strategy = String(judge.strategy ?? 'auto')
  const needsJudge = benchmarks.length
    ? benchmarks.some(item => item.judge_requirements[strategy] === 'required')
    : strategy === 'llm' || strategy === 'llm_recall'
  const judgeConflict = benchmarks.filter(item => item.judge_requirements[strategy] === 'conflict')
  const swap = benchmarks.filter(item => item.position_swap)
  const single = benchmarks.filter(item => item.single_judge)
  const invalidJudge = single.length > 0 && (models.length > 1 || Number(judge.repeats ?? 1) !== 1 ||
    Number(judge.min_valid_judges ?? 1) !== 1 || judge.position_swap === 'on')
  const fixedConflict = activeMode === 'native' && fixedBenchmarks.some(item =>
    item.fixed_agent_fields.some(key => agent[key] && Object.keys(agent[key]).length) ||
    (agent.strategy && agent.strategy !== item.strategy))
  const allowed = options?.generation_fields?.[api === 'auto' ? 'openai' : api]
  const thinking = allowed?.includes('reasoning_tokens') && generation.reasoning_tokens != null
  const supports = (field: string) => !(thinking && ['temperature', 'top_k'].includes(field)) &&
    (!allowed || allowed.includes(field))
  const active = { ...draft, agent_config: agent, generation_config: { ...generation } }
  if (allowed) {
    const managed = new Set(Object.values(options?.generation_fields ?? {}).flat())
    for (const key of managed) {
      if (!supports(key)) delete active.generation_config[key]
    }
    const body = objectField(generation.extra_body)
    if (!supports('enable_thinking') && body.enable_thinking !== undefined) {
      active.generation_config = patchField(active.generation_config, 'extra_body', patchField(body, 'enable_thinking', undefined))
    }
  }
  if (!swap.length && benchmarks.length && !single.length) active.judge = patchField(judge, 'position_swap', undefined)
  if (!agentEnvironment && agent.environment) active.agent_config = patchField(agent, 'environment', undefined)
  if (!needsJudge && benchmarks.length === names.length && benchmarks.length && !draft.editor) {
    active.judge = judge.strategy ? { strategy: judge.strategy } : {}
    active.judgeKey = ''
  }
  const errors = validateEvalDraft(active, options, true)
  if (incompatible.length || fixedConflict) errors.agent_config = 'eval.modeConflict'
  if (judgeConflict.length || invalidJudge) errors.judge = 'eval.judgeConflict'
  if (agent.mode === 'external' && agentEnvironment && !agent.environment) errors.environment = 'eval.needEnvironment'
  return {
    names, benchmarks, modes, activeMode, incompatible, fixed: fixedBenchmarks.length > 0, fixedConflict, agentEnvironment,
    models, strategy, needsJudge, judgeConflict, swap, single, invalidJudge, supports, active, errors,
  }
}

export function validateEvalDraft(draft: EvalDraft, options?: EvalOptionsResponse, submitting = false): FieldErrors {
  const { settings: s, generation_config: g, sandbox } = draft
  const manager = objectField(sandbox.manager_config)
  const defaults = objectField(sandbox.default_config)
  const numeric = (id: string, raw: unknown, min?: number, max?: number, step = 1) => ({
    id,
    value: String(raw ?? ''),
    min,
    max,
    step,
  })
  const errors = collectNumericErrors([
    numeric('batchSize', s.eval_batch_size, 1),
    numeric('repeats', s.repeats, 1),
    numeric('seed', s.seed),
    numeric('temperature', g.temperature, 0, 2, 0),
    numeric('timeout', g.timeout, 0, undefined, 0),
    numeric('topP', g.top_p, 0, 1, 0),
    numeric('topK', g.top_k),
    numeric('maxTokens', g.max_tokens, 1),
    numeric('reasoningTokens', g.reasoning_tokens, 1),
    numeric('retries', g.retries, 0),
    numeric('maxSteps', draft.agent_config.max_steps, 1),
    numeric('agentTimeout', draft.agent_config.timeout, 0, undefined, 0),
    numeric('sandboxPool', sandbox.pool_size, 1),
    numeric('sandboxE2BMax', manager.max_sandboxes, 1),
    numeric('sandboxE2BTimeout', defaults.sandbox_timeout, 1),
  ])
  const names = datasetNames(draft.datasets)
  if (!names.length) errors.datasets = FORM_MESSAGE_KEYS.required
  const limit = Number(draft.limit)
  if (
    draft.limitMode !== 'all' &&
    (!draft.limit.trim() ||
      !Number.isFinite(limit) ||
      limit < 0 ||
      (draft.limitMode === 'count' ? !Number.isSafeInteger(limit) : limit > 100))
  )
    errors.limit = 'eval.invalidLimit'
  if (draft.agent_config.timeout != null && Number(draft.agent_config.timeout) <= 0) errors.agentTimeout = FORM_MESSAGE_KEYS.numericBelowMin
  if (g.timeout != null && Number(g.timeout) <= 0) errors.timeout = FORM_MESSAGE_KEYS.numericBelowMin
  if (s.model_id && /[/\\]|^\.{1,2}$/.test(String(s.model_id))) errors.model_id = 'eval.invalidModelId'
  const { environments, choices, required, officialOnly, allowsDefault, graders, templatePattern } = requirements(names, draft.dataset_args, options)
  for (const [name, allowed] of environments) {
    const selected = datasetEnvironment(draft.dataset_args, name) || (draft.agent_config.framework && environment(sandbox))
    if (!allowed.includes(String(selected))) {
      errors['environment-' + name] = 'eval.chooseEnvironment'
    }
  }
  for (const { name, template, agent } of graders) {
    if (!template.trim()) errors['grader-' + name] = 'eval.needGrader'
    else if (template.trim() === agent) errors['grader-' + name] = 'eval.distinctGrader'
  }
  if (required.length && !choices.includes(environment(sandbox))) errors.sandboxEngine = 'eval.chooseEnvironment'
  if (sandbox.engine === 'docker' && manager.base_url) {
    const error = validateApiUrl(String(manager.base_url), false)
    if (error) errors.sandboxUrl = error
  }
  if (sandbox.engine === 'e2b') {
    const template = String(defaults.template ?? '')
    if (template && templatePattern && !new RegExp('^(?:' + templatePattern + ')$').test(template))
      errors.sandboxE2BTemplate = 'eval.invalidDesktopTemplate'
    const url = String(manager.api_url ?? '').trim()
    if (Object.keys(defaults).some(key => !allowsDefault(key)) ||
      (officialOnly && (sandbox.pool_size != null || manager.max_sandboxes != null ||
        (draft.e2bProvider && draft.e2bProvider !== 'official')))) errors.sandbox = 'eval.incompatibleSandbox'
    if (submitting && !draft.e2bProvider) errors.e2bConnection = 'eval.chooseProvider'
    if (submitting && draft.e2bProvider === 'custom' && !url) errors.sandboxE2BUrl = FORM_MESSAGE_KEYS.required
    if (submitting && draft.e2bProvider === 'custom' && !manager.domain) errors.sandboxE2BDomain = FORM_MESSAGE_KEYS.required
    if (submitting && draft.e2bProvider === 'aliyun' && e2bProvider(manager) !== 'aliyun') errors.region = 'eval.invalidRegion'
    const error = validateApiUrl(url, false)
    if (error || /[?#]/.test(url)) errors.sandboxE2BUrl = error ?? 'eval.sandboxE2BInvalidUrl'
    const domain = String(manager.domain ?? '').trim()
    if (domain && (!/^[a-z0-9.-]+(?::[0-9]+)?$/i.test(domain) || validateApiUrl('https://' + domain, true))) {
      errors.sandboxE2BDomain = 'eval.sandboxE2BInvalidDomain'
    }

  }
  for (const group of GROUPS) {
    const error = groupError(group, draft[group], options)
    if (error) errors[group] = error
  }
  const judge = singleJudge(draft.judge)
  if (judge) {
    const judgeUrl = String(judge.api_url ?? '')
    const error = validateApiUrl(judgeUrl, false)
    if (error) errors.judgeUrl = error
  }
  if (draft.agent_config.mode === 'external' && !draft.agent_config.framework)
    errors.framework = FORM_MESSAGE_KEYS.required
  if (draft.editor) errors.editor = 'eval.finishEdit'
  return errors
}

export function buildEvalPayload(draft: EvalDraft): Fields {
  const names = datasetNames(draft.datasets)
  const payload: Fields = { ...draft.settings, datasets: names }
  if (draft.limitMode === 'count') payload.limit = Number(draft.limit)
  if (draft.limitMode === 'percent') {
    // JSON serialization erases the distinction between 1 and 1.0.
    payload.limit = Number(draft.limit) === 100 ? '1.0' : Number(draft.limit) / 100
  }
  for (const group of GROUPS) {
    if (group !== 'settings' && Object.keys(draft[group]).length) payload[group] = draft[group]
  }
  const selected = Object.fromEntries(Object.entries(draft.dataset_args).filter(([name]) => names.includes(name)))
  if (Object.keys(selected).length) payload.dataset_args = selected
  else delete payload.dataset_args
  if (typeof draft.generation_config.reasoning_effort === 'string') {
    payload.generation_config = patchField(
      draft.generation_config,
      'reasoning_effort',
      draft.generation_config.reasoning_effort.trim(),
    )
  }
  if (draft.sandbox.engine === 'e2b' && draft.sandboxE2BKey.trim()) {
    payload.sandbox = {
      ...draft.sandbox,
      manager_config: { ...objectField(draft.sandbox.manager_config), api_key: draft.sandboxE2BKey.trim() },
    }
  }
  const agent = draft.agent_config
  if (agent.mode === 'external' && agent.route && ['docker', 'e2b'].includes(String(agent.environment)) &&
      (!payload.sandbox || draft.sandbox.engine === agent.environment)) {
    payload.sandbox ??= { enabled: true, engine: agent.environment }
    payload.agent_config = patchField(agent, 'environment', undefined)
  }
  const judge = singleJudge(draft.judge)
  if (draft.judgeKey && judge) {
    payload.judge = { ...draft.judge, models: [{ ...judge, api_key: draft.judgeKey }] }
  }
  return payload
}
