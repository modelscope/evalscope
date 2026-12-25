import {
  datasetEnvironment,
  e2bProvider,
  DEFAULT_CONNECTION,
  DEFAULT_EVAL,
  DEFAULT_PERF,
  sameConnectionTarget,
  isConnectionApi,
  GROUPS,
  settingsKeys,
  isObject,
  objectField,
  type Fields,
  validateConnection,
  validateEvalDraft,
  validatePerfDraft,
  type EvalDraft,
  type ModelConnection,
  type PerfDraft,
} from './taskConfig'

export const CONFIG_STORAGE_KEY = 'evalscope-task-workspace-v2'
export const MAX_IMPORT_BYTES = 1024 * 1024
export interface Preset<T> {
  id: string
  name: string
  value: T
}
export interface ConnectionPreset extends Preset<ModelConnection> {
  rememberKey: boolean
}
export interface ConfigLibrary {
  version: 2
  connections: ConnectionPreset[]
  evalTemplates: Preset<EvalDraft>[]
  perfTemplates: Preset<PerfDraft>[]
}
export interface Workspace extends ConfigLibrary {
  connection: ModelConnection
  eval: EvalDraft
  perf: PerfDraft
  selectedConnection: string
  selectedEval: string
  selectedPerf: string
  restoreSavedKey: boolean
}
export type StorageResult<T> = { ok: true; value: T } | { ok: false; error: 'invalidStorage' | 'storageFailed' }

export function emptyWorkspace(): Workspace {
  return {
    version: 2,
    connections: [],
    evalTemplates: [],
    perfTemplates: [],
    connection: { ...DEFAULT_CONNECTION },
    eval: { ...DEFAULT_EVAL },
    perf: { ...DEFAULT_PERF },
    selectedConnection: '',
    selectedEval: '',
    selectedPerf: '',
    restoreSavedKey: false,
  }
}

function object(value: unknown): Record<string, unknown> {
  if (!isObject(value)) throw new Error('Invalid object')
  return value
}

function exactKeys(value: Record<string, unknown>, keys: string[]): void {
  if (Object.keys(value).some((key) => !keys.includes(key))) throw new Error('Unknown field')
}

/** Local storage and imported JSON are untrusted; reconstruct only known fields. */
function parseDraft<T extends object>(value: unknown, defaults: T): T {
  const raw = object(value)
  exactKeys(raw, Object.keys(defaults))
  const result = { ...defaults }
  for (const key of Object.keys(defaults) as (keyof T)[]) {
    if (!(key in raw)) continue
    if (typeof raw[String(key)] !== typeof defaults[key]) throw new Error('Invalid field')
    if (typeof raw[String(key)] === 'string' && String(raw[String(key)]).length > MAX_IMPORT_BYTES)
      throw new Error('Field too large')
    result[key] = raw[String(key)] as T[keyof T]
  }
  return result
}

function parsePerf(value: unknown): PerfDraft {
  const draft = parseDraft(value, DEFAULT_PERF)
  if (!isObject(draft.extra) || Object.entries(draft.extra).some(([key, v]) =>
    !/^[a-z][a-z0-9_]*$/.test(key) || typeof v !== 'string' || (key !== 'chars_per_token' && /token$|key$|password|secret|authorization/.test(key))))
    throw new Error('Invalid dataset options')
  return draft
}

function parseConnection(value: unknown): ModelConnection {
  const connection = parseDraft(value, DEFAULT_CONNECTION)
  if (!isConnectionApi(connection.api)) throw new Error('Invalid protocol')
  return connection
}

function parseEval(value: unknown): EvalDraft {
  const { customE2B, ...fields } = object(value)
  const draft = parseDraft(fields, DEFAULT_EVAL)
  if (
    !['count', 'percent', 'all'].includes(draft.limitMode) ||
    !GROUPS.every((group) => isObject(draft[group])) ||
    !Array.isArray(draft.omitted) ||
    !draft.omitted.every((name) => [...GROUPS, 'sandboxE2BKey', 'judgeKey'].includes(name))
  ) {
    throw new Error('Invalid evaluation draft')
  }
  const manager = objectField(draft.sandbox.manager_config)
  if (draft.sandbox.engine === 'e2b') {
    draft.e2bProvider = customE2B === true || draft.e2bProvider === 'custom' ? 'custom' : e2bProvider(manager)
  }
  return persistableEvalDraft(draft)
}

function parsePresets<T>(value: unknown, parse: (value: unknown) => T, allowCredentialChoice = false): Preset<T>[] {
  if (!Array.isArray(value) || value.length > 200) throw new Error('Invalid presets')
  const ids = new Set<string>()
  return value.map((entry: unknown) => {
    const raw = object(entry)
    exactKeys(raw, allowCredentialChoice ? ['id', 'name', 'value', 'rememberKey'] : ['id', 'name', 'value'])
    if (typeof raw.id !== 'string' || !raw.id || ids.has(raw.id)) throw new Error('Invalid id')
    if (typeof raw.name !== 'string' || !raw.name.trim() || raw.name.length > 120) throw new Error('Invalid name')
    ids.add(raw.id)
    return { id: raw.id, name: raw.name.trim(), value: parse(raw.value) }
  })
}

function parseLibrary(raw: Record<string, unknown>): ConfigLibrary {
  if (raw.version !== 2) throw new Error('Unsupported version')
  const connections = parsePresets(raw.connections, parseConnection, true).map((entry, index) => {
    const source = object((raw.connections as unknown[])[index])
    if (typeof source.rememberKey !== 'boolean') throw new Error('Invalid credential choice')
    return {
      ...entry,
      rememberKey: source.rememberKey,
      value: { ...entry.value, apiKey: source.rememberKey ? entry.value.apiKey : '' },
    }
  })
  return {
    version: 2,
    connections,
    evalTemplates: parsePresets(raw.evalTemplates, parseEval),
    perfTemplates: parsePresets(raw.perfTemplates, parsePerf),
  }
}

export function parseImport(text: string): ConfigLibrary {
  if (new TextEncoder().encode(text).length > MAX_IMPORT_BYTES) throw new Error('Import too large')
  const raw = object(
    JSON.parse(text, (key, value: unknown) => {
      if (['__proto__', 'prototype', 'constructor'].includes(key)) throw new Error('Unsafe field')
      return value
    }),
  )
  exactKeys(raw, ['version', 'connections', 'evalTemplates', 'perfTemplates'])
  const library = parseLibrary(raw)
  if (
    library.connections.some((entry) => Object.keys(validateConnection(entry.value)).length > 0) ||
    library.evalTemplates.some((entry) => Object.keys(validateEvalDraft(entry.value)).length > 0) ||
    library.perfTemplates.some((entry) => Object.keys(validatePerfDraft(entry.value)).length > 0)
  ) {
    throw new Error('Invalid configuration values')
  }
  return library
}

export function readWorkspace(): StorageResult<Workspace> {
  try {
    const text = localStorage.getItem(CONFIG_STORAGE_KEY)
    if (!text) return { ok: true, value: emptyWorkspace() }
    try {
      const raw = object(JSON.parse(text))
      exactKeys(raw, Object.keys(emptyWorkspace()))
      const library = parseLibrary(raw)
      const state: Workspace = {
        ...library,
        connection: parseConnection(raw.connection),
        eval: parseEval(raw.eval),
        perf: parsePerf(raw.perf),
        selectedConnection: '',
        selectedEval: '',
        selectedPerf: '',
        restoreSavedKey: false,
      }
      for (const key of ['selectedConnection', 'selectedEval', 'selectedPerf'] as const) {
        if (typeof raw[key] !== 'string') throw new Error('Invalid selection')
        state[key] = raw[key]
      }
      if (typeof raw.restoreSavedKey !== 'boolean') throw new Error('Invalid credential restore')
      state.connection.apiKey = ''
      const selected = state.connections.find((entry) => entry.id === state.selectedConnection)
      if (raw.restoreSavedKey && selected?.rememberKey && sameConnectionTarget(selected.value, state.connection)) {
        state.connection.apiKey = selected.value.apiKey
      }
      return { ok: true, value: state }
    } catch {
      return { ok: false, error: 'invalidStorage' }
    }
  } catch {
    return { ok: false, error: 'storageFailed' }
  }
}

function sortedKeys(_key: string, value: unknown) {
  return isObject(value)
    ? Object.fromEntries(
        Object.keys(value)
          .sort()
          .map((key) => [key, value[key]]),
      )
    : value
}

/** Only values represented by safe controls belong in storage or exports. */
function pick(fields: Fields, keys: string[]): Fields {
  return Object.fromEntries(
    Object.entries(fields).filter(
      ([key, value]) =>
        keys.includes(key) && (value === null || ['boolean', 'number', 'string'].includes(typeof value)),
    ),
  )
}

export function persistableEvalDraft(draft: EvalDraft): EvalDraft {
  const { generation_config: generation, sandbox, agent_config: agent, judge } = draft
  const saved: EvalDraft = {
    ...draft,
    editor: null,
    sandboxE2BKey: '',
    judgeKey: '',
    settings: pick(draft.settings, settingsKeys),
    generation_config: pick(generation, [
      'timeout',
      'stream',
      'temperature',
      'top_p',
      'top_k',
      'max_tokens',
      'reasoning_effort',
      'reasoning_tokens',
      'retries',
    ]),
    sandbox: pick(sandbox, ['enabled', 'engine', 'pool_size']),
    judge: pick(judge, ['strategy', 'aggregation', 'position_swap', 'repeats', 'min_valid_judges']),
    agent_config: pick(agent, ['mode', 'strategy', 'framework', 'route', 'allow_sandbox_credentials', 'max_steps', 'environment', 'timeout']),
    model_args: {},
    dataset_args: {},
  }
  if (Array.isArray(agent.tools) && agent.tools.every(tool => typeof tool === 'string')) saved.agent_config.tools = agent.tools
  if (Array.isArray(judge.models) && judge.models.length === 1) {
    saved.judge.models = [pick(objectField(judge.models[0]), ['model_id', 'api_url'])]
  }
  for (const name of Object.keys(draft.dataset_args)) {
    const choice = datasetEnvironment(draft.dataset_args, name)
    const extra = pick(objectField(objectField(draft.dataset_args[name]).extra_params), ['grader_template', 'agent_template', 'grader_timeout'])
    if (['docker', 'daytona', 'e2b', 'modal'].includes(choice)) extra.environment_type = choice
    if (Object.keys(extra).length && /^[a-zA-Z0-9][\w.-]*$/.test(name)) saved.dataset_args[name] = { extra_params: extra }
  }
  const thinking = objectField(generation.extra_body).enable_thinking
  if (typeof thinking === 'boolean') saved.generation_config.extra_body = { enable_thinking: thinking }
  const manager = pick(objectField(sandbox.manager_config), ['api_url', 'domain', 'max_sandboxes', 'base_url'])
  const defaults = pick(objectField(sandbox.default_config), ['template', 'image', 'sandbox_timeout'])
  if (Object.keys(manager).length) saved.sandbox.manager_config = manager
  if (Object.keys(defaults).length) saved.sandbox.default_config = defaults
  const missing = new Set(draft.omitted)
  for (const group of GROUPS) {
    if (JSON.stringify(saved[group], sortedKeys) !== JSON.stringify(draft[group], sortedKeys)) missing.add(group)
  }
  if (draft.sandboxE2BKey) missing.add('sandboxE2BKey')
  if (draft.judgeKey) missing.add('judgeKey')
  saved.omitted = [...missing]
  return saved
}

function exportableEvalTemplate(entry: Preset<EvalDraft>): Preset<EvalDraft> {
  return { ...entry, value: persistableEvalDraft(entry.value) }
}

export function storageSnapshot(workspace: Workspace): Workspace {
  const selected = workspace.connections.find((entry) => entry.id === workspace.selectedConnection)
  return {
    ...workspace,
    connections: workspace.connections.map((entry) => ({
      ...entry,
      value: { ...entry.value, apiKey: entry.rememberKey ? entry.value.apiKey : '' },
    })),
    eval: persistableEvalDraft(workspace.eval),
    evalTemplates: workspace.evalTemplates.map(exportableEvalTemplate),
    connection: { ...workspace.connection, apiKey: '' },
    restoreSavedKey: Boolean(
      selected?.rememberKey &&
      selected.value.apiKey &&
      selected.value.apiKey === workspace.connection.apiKey &&
      sameConnectionTarget(selected.value, workspace.connection),
    ),
  }
}

export function writeWorkspace(workspace: Workspace): StorageResult<null> {
  try {
    if (
      [workspace.connections, workspace.evalTemplates, workspace.perfTemplates].some((entries) => entries.length > 200)
    ) {
      return { ok: false, error: 'invalidStorage' }
    }
    localStorage.setItem(CONFIG_STORAGE_KEY, JSON.stringify(storageSnapshot(workspace)))
    return { ok: true, value: null }
  } catch {
    return { ok: false, error: 'storageFailed' }
  }
}

export function exportLibrary(workspace: ConfigLibrary, includeKeys: boolean): string {
  return JSON.stringify(
    {
      version: 2,
      connections: workspace.connections.map((entry) => ({
        ...entry,
        rememberKey: includeKeys && entry.rememberKey,
        value: { ...entry.value, apiKey: includeKeys && entry.rememberKey ? entry.value.apiKey : '' },
      })),
      evalTemplates: workspace.evalTemplates.map(exportableEvalTemplate),
      perfTemplates: workspace.perfTemplates,
    },
    null,
    2,
  )
}

function uniqueName(name: string, existing: string[]): string {
  const base = name.slice(0, 110)
  let result = name
  let index = 2
  while (existing.includes(result)) result = `${base} (${index++})`
  return result
}

function createPresetId(): string {
  return Array.from(crypto.getRandomValues(new Uint32Array(4)), (part) => part.toString(16).padStart(8, '0')).join('')
}

export function savePreset<T extends Preset<object>>(entries: T[], preset: T, asNew: boolean) {
  const id = !asNew && entries.some((entry) => entry.id === preset.id) ? preset.id : createPresetId()
  const saved = { ...preset, id, value: { ...preset.value } }
  return { entries: [...entries.filter((entry) => entry.id !== id), saved], selectedId: id }
}

export function mergeLibrary(workspace: Workspace, imported: ConfigLibrary): Workspace {
  function append<T extends Preset<object>>(existing: T[], incoming: T[]): T[] {
    const result = [...existing]
    for (const entry of incoming) {
      result.push({
        ...entry,
        id: createPresetId(),
        name: uniqueName(
          entry.name,
          result.map((item) => item.name),
        ),
      })
    }
    return result
  }
  return {
    ...workspace,
    connections: append(workspace.connections, imported.connections),
    evalTemplates: append(workspace.evalTemplates, imported.evalTemplates),
    perfTemplates: append(workspace.perfTemplates, imported.perfTemplates),
  }
}
