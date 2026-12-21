import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  CONFIG_STORAGE_KEY,
  emptyWorkspace,
  exportLibrary,
  mergeLibrary,
  parseImport,
  readWorkspace,
  savePreset,
  storageSnapshot,
  writeWorkspace,
} from './configStorage'
import {
  DEFAULT_CONNECTION,
  DEFAULT_EVAL,
  editConnection,
  connectionPayload,
  validateConnection,
  validateEvalDraft,
  validatePerfDraft,
  DEFAULT_PERF,
} from './taskConfig'

afterEach(() => {
  localStorage.clear()
  vi.restoreAllMocks()
})

function savedWorkspace() {
  const state = emptyWorkspace()
  state.connection = {
    ...DEFAULT_CONNECTION,
    model: 'same-model',
    url: 'http://server-a:8000/v1',
    apiKey: 'fake-secret',
  }
  state.connections = [{ id: 'a', name: 'Server A', value: { ...state.connection }, rememberKey: true }]
  state.selectedConnection = 'a'
  state.eval.datasets = 'gsm8k'
  return state
}

describe('Browser configuration storage', () => {
  it('returns independent defaults when empty', () => {
    const result = readWorkspace()
    expect(result).toEqual({ ok: true, value: emptyWorkspace() })
  })
  it.each(['connection', 'eval', 'perf'] as const)('restores missing %s fields from defaults', (field) => {
    const expected = emptyWorkspace()
    for (const key of Object.keys(expected[field])) {
      const state = emptyWorkspace()
      delete (state[field] as unknown as Record<string, unknown>)[key]
      localStorage.setItem(CONFIG_STORAGE_KEY, JSON.stringify(state))
      expect(readWorkspace()).toEqual({ ok: true, value: expected })
    }
  })
  it('only explicitly saved connection keys survive refresh', () => {
    const state = savedWorkspace()
    expect(writeWorkspace(state).ok).toBe(true)
    expect(readWorkspace()).toMatchObject({
      ok: true,
      value: { connection: { apiKey: 'fake-secret' }, eval: { datasets: 'gsm8k' } },
    })
    const raw = JSON.parse(localStorage.getItem(CONFIG_STORAGE_KEY)!)
    expect(raw.connection.apiKey).toBe('')
    expect(raw.connections[0].value.apiKey).toBe('fake-secret')
  })
  it('never persists unsaved keys in automatic drafts', () => {
    const state = savedWorkspace()
    state.connections = []
    writeWorkspace(state)
    expect(localStorage.getItem(CONFIG_STORAGE_KEY)).not.toContain('fake-secret')
    expect(readWorkspace()).toMatchObject({ ok: true, value: { connection: { apiKey: '' } } })
  })
  it('strips keys from records that did not opt in', () => {
    const state = savedWorkspace()
    state.connections[0].rememberKey = false
    writeWorkspace(state)
    expect(localStorage.getItem(CONFIG_STORAGE_KEY)).not.toContain('fake-secret')
  })
  it.each(['openai_responses', 'anthropic'] as const)('round-trips %s connections through storage and import', (api) => {
    const state = savedWorkspace()
    state.connection.api = api
    state.connections[0].value.api = api
    expect(writeWorkspace(state).ok).toBe(true)
    expect(readWorkspace()).toMatchObject({
      ok: true,
      value: {
        connection: { api, apiKey: 'fake-secret' },
        connections: [{ value: { api, apiKey: 'fake-secret' } }],
      },
    })
    const exported = exportLibrary(state, false)
    expect(exported).not.toContain('fake-secret')
    expect(parseImport(exported).connections[0]).toMatchObject({
      rememberKey: false,
      value: { api, apiKey: '' },
    })
    expect(parseImport(exportLibrary(state, true)).connections[0]).toMatchObject({
      rememberKey: true,
      value: { api, apiKey: 'fake-secret' },
    })
  })
  it('does not restore a cleared or unsaved replacement key', () => {
    const state = savedWorkspace()
    state.connection.apiKey = 'new-unsaved-key'
    writeWorkspace(state)
    expect(readWorkspace()).toMatchObject({ ok: true, value: { connection: { apiKey: '' } } })
    state.connection.apiKey = ''
    writeWorkspace(state)
    expect(storageSnapshot(state).restoreSavedKey).toBe(false)
  })
  it('does not restore credentials to another origin or protocol', () => {
    const state = savedWorkspace()
    state.connection.url = 'http://server-b:8000/v1'
    writeWorkspace(state)
    expect(readWorkspace()).toMatchObject({ ok: true, value: { connection: { apiKey: '' } } })
    state.connection.api = 'local'
    expect(storageSnapshot(state).restoreSavedKey).toBe(false)
  })
  it.each(['broken-json', '{"version":2}', 'null', '[]'])('rejects damaged storage without overwriting %s', (text) => {
    localStorage.setItem(CONFIG_STORAGE_KEY, text)
    expect(readWorkspace()).toEqual({ ok: false, error: 'invalidStorage' })
    expect(localStorage.getItem(CONFIG_STORAGE_KEY)).toBe(text)
  })
  it('reports unavailable storage and write failures', () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('Denied')
    })
    expect(readWorkspace()).toEqual({ ok: false, error: 'storageFailed' })
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('Quota')
    })
    expect(writeWorkspace(emptyWorkspace())).toEqual({ ok: false, error: 'storageFailed' })
  })
  it('excludes credentials by default and exports them only explicitly', () => {
    const state = savedWorkspace()
    expect(exportLibrary(state, false)).not.toContain('fake-secret')
    expect(parseImport(exportLibrary(state, true)).connections[0].value.apiKey).toBe('fake-secret')
    expect(parseImport(exportLibrary(state, false)).connections[0].rememberKey).toBe(false)
  })
  it('keeps credentials and arbitrary extensions out of storage and both exports', () => {
    const state = savedWorkspace()
    state.eval = { ...state.eval, sandboxE2BKey: 'temporary', judgeKey: 'temporary', model_args: { args: ['temporary'] },
      generation_config: { temperature: 0, extra_body: { custom: 'temporary' } },
      sandbox: { enabled: true, engine: 'e2b', manager_config: { domain: 'example.org' } },
      editor: { group: 'settings', text: 'temporary' } }
    state.evalTemplates = [{ id: 'a', name: 'Example', value: state.eval }]
    expect(writeWorkspace(state).ok).toBe(true)
    expect(localStorage.getItem(CONFIG_STORAGE_KEY)).not.toContain('temporary')
    for (const include of [true, false]) {
      const text = exportLibrary(state, include)
      expect(text).not.toContain('temporary')
      const saved = parseImport(text).evalTemplates[0].value
      expect(saved.sandbox).toEqual(state.eval.sandbox)
      expect(saved.generation_config).toEqual({ temperature: 0 })
    }
    expect(state.eval.judgeKey).toEqual('temporary')
  })
  it.each([{ enabled: false }, ...['e2b', 'docker', 'volcengine'].map((engine) => ({ enabled: true, engine }))])(
    'restores explicit execution and sample choices from drafts and templates with %j', (sandbox) => {
      const state = savedWorkspace()
      state.eval = { ...state.eval, sandbox, limitMode: 'percent', limit: '100' }
      state.evalTemplates = [{ id: 'a', name: 'Sample', value: state.eval }]
      expect(writeWorkspace(state).ok).toBe(true)
      expect(readWorkspace()).toMatchObject({ ok: true, value: { eval: state.eval } })
      expect(parseImport(exportLibrary(state, false)).evalTemplates[0].value).toEqual(state.eval)
    })
  it('restores the Harbor environment without persisting arbitrary dataset parameters', () => {
    const state = savedWorkspace()
    state.eval.dataset_args = { terminal_bench_v4_1: { extra_params: { environment_type: 'e2b', token: 'private' } } }
    const saved = storageSnapshot(state).eval
    expect(saved.dataset_args).toEqual({ terminal_bench_v4_1: { extra_params: { environment_type: 'e2b' } } })
    expect(saved.omitted).toContain('dataset_args')
  })
  it('does not migrate or delete v1 libraries', () => {
    const raw = JSON.stringify({ version: 1, connections: [], evalTemplates: [], perfTemplates: [] })
    localStorage.setItem('evalscope-task-workspace-v1', raw)
    expect(readWorkspace()).toEqual({ ok: true, value: emptyWorkspace() })
    expect(() => parseImport(raw)).toThrow('Unsupported version')
    expect(localStorage.getItem('evalscope-task-workspace-v1')).toBe(raw)
  })
  it('imports as new ids without overwriting existing names and values', () => {
    const state = savedWorkspace()
    const merged = mergeLibrary(state, parseImport(exportLibrary(state, true)))
    expect(merged.connections).toHaveLength(2)
    expect(merged.connections[0]).toEqual(state.connections[0])
    expect(merged.connections[1].name).toBe('Server A (2)')
    expect(merged.connections[1].id).not.toBe('a')
    expect(state.connections).toHaveLength(1)
  })
  it('saves drafts as explicit independent templates', () => {
    const draft = { ...DEFAULT_EVAL, datasets: 'gsm8k' }
    const saved = savePreset([], { id: '', name: 'QA', value: draft }, false)
    draft.datasets = 'arc'
    expect(saved.entries[0].value.datasets).toBe('gsm8k')
    const replaced = savePreset(saved.entries, { id: saved.selectedId, name: 'QA2', value: draft }, false)
    expect(replaced.entries).toHaveLength(1)
    expect(replaced.selectedId).toBe(saved.selectedId)
    expect(savePreset(replaced.entries, { id: replaced.selectedId, name: 'Copy', value: draft }, true).entries).toHaveLength(2)
  })
  it.each(['api', 'value', 'id'])('rejects an invalid connection %s', (field) => {
    const raw = JSON.parse(exportLibrary(savedWorkspace(), true))
    if (field === 'api') raw.connections[0].value.api = 'unsupported'
    else raw.connections[0][field] = null
    expect(() => parseImport(JSON.stringify(raw))).toThrow()
  })
  it('rejects unexpected fields, dangerous keys and oversized imports', () => {
    const raw = JSON.parse(exportLibrary(savedWorkspace(), true))
    raw.connections[0].value.headers = { Authorization: 'secret' }
    expect(() => parseImport(JSON.stringify(raw))).toThrow()
    expect(() =>
      parseImport('{"version":1,"__proto__":{},"connections":[],"evalTemplates":[],"perfTemplates":[]}'),
    ).toThrow()
    expect(() => parseImport(' '.repeat(1024 * 1024 + 1))).toThrow()
  })
})

describe('Shared connection and template semantics', () => {
  it('maps the same connection into distinct backend contracts', () => {
    const connection = savedWorkspace().connection
    expect(connectionPayload(connection, 'eval')).toMatchObject({ api_url: connection.url, api_key: 'fake-secret' })
    expect(connectionPayload(connection, 'perf')).toMatchObject({
      url: connection.url,
      api: 'openai',
      api_key: 'fake-secret',
    })
    expect(connectionPayload({ ...connection, api: 'local' }, 'perf')).not.toHaveProperty('api_key')
  })
  it('maps openai_responses and anthropic connections to the right backend fields', () => {
    const connection = savedWorkspace().connection
    expect(connectionPayload({ ...connection, api: 'openai_responses' }, 'eval')).toMatchObject({
      eval_type: 'openai_responses_api',
      api_url: connection.url,
      api_key: 'fake-secret',
    })
    expect(connectionPayload({ ...connection, api: 'openai_responses' }, 'perf')).toMatchObject({
      api: 'openai_responses',
      url: connection.url,
      api_key: 'fake-secret',
    })
    expect(connectionPayload({ ...connection, api: 'anthropic' }, 'eval')).toMatchObject({
      eval_type: 'anthropic_api',
      api_url: connection.url,
      api_key: 'fake-secret',
    })
    expect(connectionPayload({ ...connection, api: 'anthropic' }, 'perf')).toMatchObject({
      api: 'anthropic',
      url: connection.url,
      api_key: 'fake-secret',
    })
    // The default openai connection must not send eval_type so the backend keeps its default.
    expect(connectionPayload(connection, 'eval')).not.toHaveProperty('eval_type')
  })
  it('clears credentials across services but keeps them for equivalent endpoints and other models', () => {
    const connection = savedWorkspace().connection
    expect(editConnection(connection, { url: 'http://server-b:8000/v1' }).apiKey).toBe('')
    expect(editConnection(connection, { api: 'local' }).apiKey).toBe('')
    expect(editConnection(connection, { url: 'http://server-a:8000/v1/chat/completions' }).apiKey).toBe('fake-secret')
    expect(editConnection(connection, { url: 'http://server-a:8000/other/v1' }).apiKey).toBe('')
    expect(editConnection(connection, { model: 'other-model' }).apiKey).toBe('fake-secret')
    expect(connection.apiKey).toBe('fake-secret')
  })
  it('requires a provider for legacy E2B defaults and preserves explicit targets through exports', () => {
    const state = savedWorkspace()
    state.eval = { ...state.eval, datasets: 'humaneval', sandbox: { enabled: true, engine: 'e2b' } }
    state.evalTemplates = [{ id: 'a', name: 'Sandbox', value: state.eval }]
    const old = JSON.parse(exportLibrary(state, false))
    delete old.evalTemplates[0].value.e2bProvider
    const imported = parseImport(JSON.stringify(old)).evalTemplates[0].value
    expect(validateEvalDraft(imported, undefined, true)).toHaveProperty('e2bConnection')
    old.evalTemplates[0].value.customE2B = true
    const migrated = parseImport(JSON.stringify(old)).evalTemplates[0].value
    expect(migrated.e2bProvider).toBe('custom')
    expect(migrated).not.toHaveProperty('customE2B')
    state.eval.sandbox.manager_config = { domain: 'e2b.app', api_url: 'https://api.e2b.app' }
    expect(parseImport(exportLibrary(state, false)).evalTemplates[0].value.e2bProvider).toBe('official')
  })

  it('restores a trace with an omitted cap separately from an explicit limit', () => {
    const state = savedWorkspace()
    state.perfTemplates = ['', '10'].map((number, i) => ({
      id: String(i), name: 'Trace ' + i, value: { ...DEFAULT_PERF, dataset: 'workload_trace', number,
        extra: { dataset_path: 'trace.jsonl', model_override: 'target', speed: '2' } },
    }))
    expect(parseImport(exportLibrary(state, false)).perfTemplates).toEqual(state.perfTemplates)
  })

  it('validates templates without requiring a model connection', () => {
    expect(validateEvalDraft({ ...DEFAULT_EVAL, datasets: 'gsm8k', limitMode: 'percent', limit: '25', generation_config: { top_p: 0.95 } })).toEqual({})
    expect(validatePerfDraft({ ...DEFAULT_PERF, parallel: '1,2', number: '4,8', rate: '2.5' })).toEqual({})
    expect(validatePerfDraft({ ...DEFAULT_PERF, parallel: '1,2' })).toHaveProperty('number')
    expect(validateEvalDraft({ ...DEFAULT_EVAL, datasets: 'gsm8k', generation_config: { timeout: 0 } })).toHaveProperty('timeout')
  })
  it('requires an API URL for every remote protocol, never for local', () => {
    const base = { ...DEFAULT_CONNECTION, model: 'm', apiKey: 'k' }
    for (const api of ['openai', 'openai_responses', 'anthropic'] as const) {
      expect(validateConnection({ ...base, api, url: '' })).toHaveProperty('url')
      expect(validateConnection({ ...base, api, url: 'http://localhost:8000/v1' })).not.toHaveProperty('url')
    }
    expect(validateConnection({ ...base, api: 'local', url: '' })).not.toHaveProperty('url')
  })
})
