import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { perfOptions } from '@/api/perf'
import { perfOptionsFixture } from '@/test/perfOptions'
import { LocaleProvider } from '@/contexts/LocaleContext'
import { EvalFormHarness as EvalConfigForm, PerfFormHarness as PerfConfigForm } from '@/test/TaskFormHarness'

vi.mock('@/api/eval', () => ({ evalOptions: vi.fn(() => new Promise(() => {})) }))

vi.mock('@/api/perf', () => ({ perfOptions: vi.fn(async () => perfOptionsFixture), previewPerf: vi.fn() }))

afterEach(() => { cleanup(); localStorage.clear() })

function change(id: string, value: string) {
  const element = document.getElementById(id)
  if (!element) throw new Error(`Missing field ${id}`)
  fireEvent.change(element, { target: { value } })
}

function evalForm() {
  const submit = vi.fn()
  render(<LocaleProvider><EvalConfigForm onSubmit={submit} /></LocaleProvider>)
  change('connection-model', ' same-model ')
  change('eval-datasets', ' general_qa, gsm8k ')
  change('connection-url', ' http://localhost:18101/v1 ')
  fireEvent.click(screen.getByRole('button', { name: 'More Parameters' }))
  return submit
}

async function perfForm() {
  const submit = vi.fn()
  render(<LocaleProvider><PerfConfigForm onSubmit={submit} /></LocaleProvider>)
  change('connection-model', ' same-model ')
  change('connection-url', ' http://localhost:18101/v1 ')
  await act(async () => {})
  return submit
}

function submitEval() { fireEvent.click(screen.getByRole('button', { name: 'Start Evaluation' })) }
function submitPerf() { fireEvent.click(screen.getByRole('button', { name: 'Start Performance Test' })) }

describe('Evaluation form → TaskConfig payload', () => {
  it('maps every displayed field, preserves false and uses generation_config', () => {
    const submit = evalForm()
    change('connection-apiKey', 'fake-key')
    change('connection-alias', ' server-A ')
    change('eval-limitMode', 'percent')
    change('eval-limit', '25')
    change('eval-batchSize', '2')
    change('eval-repeats', '3')
    change('eval-timeout', '2.5')
    change('eval-temperature', '.85')
    change('eval-topP', '.95')
    change('eval-maxTokens', '32')
    change('eval-topK', '-1')
    change('eval-reasoningEffort', ' high ')
    change('eval-reasoningTokens', '2048')
    change('eval-stream', 'false')
    fireEvent.click(document.getElementById('eval-dataset_args')!)
    change('eval-editor', '{"general_qa":{"local_path":"/tmp/qa.jsonl"}}')
    fireEvent.click(screen.getByText('Apply'))
    submitEval()
    expect(submit).toHaveBeenCalledWith({
      model: 'same-model', datasets: ['general_qa', 'gsm8k'], api_url: 'http://localhost:18101/v1',
      api_key: 'fake-key', alias: 'server-A', limit: .25, eval_batch_size: 2, repeats: 3,
      generation_config: {
        stream: false, timeout: 2.5, temperature: .85, top_p: .95, max_tokens: 32, top_k: -1,
        reasoning_effort: 'high', reasoning_tokens: 2048,
      },
      dataset_args: { general_qa: { local_path: '/tmp/qa.jsonl' } },
    })
    expect(submit.mock.calls[0][0]).not.toHaveProperty('timeout')
    expect(submit.mock.calls[0][0]).not.toHaveProperty('stream')
  })
  it.each([
    ['openai_responses', 'openai_responses_api'],
    ['anthropic', 'anthropic_api'],
  ] as const)('validates and maps the %s evaluation connection', (api, evalType) => {
    const submit = evalForm()
    change('connection-api', api)
    expect(screen.getByRole('textbox', { name: /Model API URL/ })).toBeVisible()
    expect(screen.getByLabelText('Model API Key')).toBeVisible()
    change('connection-url', '')
    submitEval()
    expect(submit).not.toHaveBeenCalled()
    change('connection-url', ' http://localhost:18101/v1 ')
    change('connection-apiKey', 'remote-key')
    submitEval()
    expect(submit).toHaveBeenCalledWith(expect.objectContaining({
      eval_type: evalType,
      api_url: 'http://localhost:18101/v1',
      api_key: 'remote-key',
    }))
  })
  it('routes the thinking switch into generation_config.extra_body', () => {
    const submit = evalForm()
    change('eval-enableThinking', 'true')
    submitEval()
    expect(submit.mock.calls[0][0].generation_config.extra_body).toEqual({ enable_thinking: true })
  })
  it('omits reasoning fields and extra_body when left untouched', () => {
    const submit = evalForm()
    submitEval()
    expect(submit.mock.calls[0][0]).not.toHaveProperty('generation_config')
  })
  it('synchronizes JSON and controls without losing nested keys', () => {
    const submit = evalForm()
    change('eval-temperature', '0.2')
    fireEvent.click(screen.getByRole('button', { name: 'Edit Generation JSON' }))
    expect(JSON.parse((document.getElementById('eval-editor') as HTMLTextAreaElement).value)).toEqual({ temperature: 0.2 })
    change('eval-editor', '{"temperature":0.5,"stop_seqs":["END"]}')
    fireEvent.click(screen.getByText('Apply'))
    expect(document.getElementById('eval-temperature')).toHaveValue(0.5)
    change('eval-temperature', '0')
    submitEval()
    expect(submit.mock.calls[0][0].generation_config).toEqual({ temperature: 0, stop_seqs: ['END'] })
    change('eval-temperature', '')
    submitEval()
    expect(submit.mock.calls[1][0].generation_config).toEqual({ stop_seqs: ['END'] })
  })
  it.each(['{', '[]', '{"work_dir":"service"}', '{"api_key":"secret"}'])('rejects invalid settings and never submits stale values', (raw) => {
    const submit = evalForm()
    fireEvent.click(document.getElementById('eval-settings')!)
    change('eval-editor', raw)
    fireEvent.click(screen.getByText('Apply'))
    submitEval()
    expect(submit).not.toHaveBeenCalled()
    fireEvent.click(screen.getByText('Cancel'))
    submitEval()
    expect(submit).toHaveBeenCalledOnce()
  })
  it('distinguishes omitted, true and explicit false', () => {
    const submit = evalForm()
    change('eval-stream', 'true')
    submitEval()
    change('eval-stream', 'false')
    submitEval()
    expect(submit.mock.calls[0][0].generation_config).toEqual({stream: true})
    expect(submit.mock.calls[1][0].generation_config).toEqual({stream: false})
  })
  it.each([['count', '0', 0], ['count', '1', 1], ['percent', '10', 0.1], ['percent', '100', '1.0'], ['all', '', undefined]])('handles %s %s', (mode, value, expected) => {
    const submit = evalForm()
    change('eval-limitMode', String(mode))
    if (value) change('eval-limit', String(value))
    submitEval()
    expect(submit.mock.calls[0][0].limit).toBe(expected)
  })
  it.each(['-1', '1.5', '2.5'])('rejects the unsupported limit %s', (value) => {
    const submit = evalForm()
    change('eval-limit', value)
    submitEval()
    expect(submit).not.toHaveBeenCalled()
    expect(document.getElementById('eval-limit')).toHaveAttribute('aria-invalid', 'true')
  })
  it.each(['eval-batchSize', 'eval-repeats', 'eval-maxTokens', 'eval-topK'])('rejects fractional integer field %s', (id) => {
    const submit = evalForm()
    change(id, '1.5')
    submitEval()
    expect(submit).not.toHaveBeenCalled()
    expect(document.getElementById(id)).toHaveAttribute('aria-invalid', 'true')
  })
  it('does not treat comma-only dataset input as a valid selection', () => {
    const submit = evalForm()
    for (const chip of screen.getAllByRole('button', { name: /^Remove / })) fireEvent.click(chip)
    change('eval-datasets', ', ,')
    submitEval()
    expect(submit).not.toHaveBeenCalled()
  })
  it('requires a positive timeout', () => {
    const submit = evalForm()
    change('eval-timeout', '0')
    submitEval()
    expect(submit).not.toHaveBeenCalled()
  })
  it.each(['{"general_qa":null}', '{"general_qa":[]}', '{"general_qa":2}'])('rejects non-object dataset configuration %s', (value) => {
    const submit = evalForm()
    fireEvent.click(document.getElementById('eval-dataset_args')!)
    change('eval-editor', value)
    fireEvent.click(screen.getByText('Apply'))
    submitEval()
    expect(submit).not.toHaveBeenCalled()
  })
  it('maps Docker configuration and omits it when disabled', () => {
    const submit = evalForm()
    change('eval-sandboxEngine', 'docker')
    change('eval-sandboxUrl', 'http://sandbox:8000')
    change('eval-sandboxImage', 'python:3.12')
    change('eval-sandboxPool', '2')
    submitEval()
    expect(submit.mock.calls[0][0].sandbox).toEqual({
      enabled: true, engine: 'docker', manager_config: { base_url: 'http://sandbox:8000' },
      default_config: { image: 'python:3.12' }, pool_size: 2,
    })
    change('eval-sandboxEngine', '')
    submitEval()
    expect(submit.mock.calls[1][0]).not.toHaveProperty('sandbox')
  })
  it('does not forward Docker-only fields after selecting Volcengine', () => {
    const submit = evalForm()
    change('eval-sandboxEngine', 'docker')
    change('eval-sandboxUrl', 'http://sandbox:8000')
    change('eval-sandboxImage', 'python:3.12')
    change('eval-sandboxEngine', 'volcengine')
    expect(screen.queryByLabelText('Manager URL')).not.toBeInTheDocument()
    expect(screen.queryByLabelText('Docker Image')).not.toBeInTheDocument()
    submitEval()
    expect(submit.mock.calls[0][0].sandbox).toEqual({ enabled: true, engine: 'volcengine' })
  })
})

describe('Performance form → Arguments payload', () => {
  it('maps every remote field and trims optional text', async () => {
    const submit = await perfForm()
    fireEvent.click(screen.getByRole('button', { name: 'More Parameters' }))
    change('connection-apiKey', 'fake-key')
    change('connection-alias', ' server-A ')
    change('perf-parallel', '1, 2')
    change('perf-number', '10, 20')
    change('perf-rate', '.5')
    change('perf-maxTokens', '32')
    change('perf-minTokens', '0')
    change('perf-dataset', ' openqa ')
    fireEvent.keyDown(document.getElementById('perf-dataset')!, { key: 'Enter' })
    change('perf-maxPromptLen', '100')
    change('perf-minPromptLen', '0')
    change('perf-tokenizerPath', ' /tmp/tokenizer ')
    submitPerf()
    expect(submit).toHaveBeenCalledWith({
      model: 'same-model', api: 'openai', url: 'http://localhost:18101/v1', api_key: 'fake-key', alias: 'server-A',
      parallel: [1, 2], number: [10, 20], rate: .5, max_tokens: 32, min_tokens: 0, dataset: 'openqa',
      max_prompt_length: 100, min_prompt_length: 0, tokenizer_path: '/tmp/tokenizer',
    })
  })
  it('offers every protocol and omits unused local connection fields', async () => {
    const submit = await perfForm()
    expect([...document.querySelectorAll('#connection-api option')].map((item) => (item as HTMLOptionElement).value)).toEqual(['openai', 'openai_responses', 'anthropic', 'local'])
    change('connection-apiKey', 'must-not-leak')
    change('connection-api', 'local')
    await act(async () => {})
    expect(screen.queryByRole('textbox', { name: /Model API URL/ })).not.toBeInTheDocument()
    expect(screen.queryByLabelText('Model API Key')).not.toBeInTheDocument()
    submitPerf()
    expect(submit.mock.calls[0][0].api).toBe('local')
    expect(submit.mock.calls[0][0]).not.toHaveProperty('url')
    expect(submit.mock.calls[0][0]).not.toHaveProperty('api_key')
  })
  it('maps Anthropic and OpenAI Responses performance connections', async () => {
    const submit = await perfForm()
    change('connection-api', 'anthropic')
    await act(async () => {})
    change('connection-apiKey', 'anthropic-key')
    expect(screen.getByRole('button', { name: 'Start Performance Test' })).toBeEnabled()
    submitPerf()
    expect(submit).toHaveBeenCalledWith(expect.objectContaining({
      api: 'anthropic',
      url: 'http://localhost:18101/v1',
      api_key: 'anthropic-key',
    }))
    change('connection-api', 'openai_responses')
    await act(async () => {})
    change('connection-apiKey', 'responses-key')
    submitPerf()
    expect(submit).toHaveBeenCalledWith(expect.objectContaining({
      api: 'openai_responses',
      url: 'http://localhost:18101/v1',
      api_key: 'responses-key',
    }))
  })
  it.each(['', '-1', '.1', '2.5'])('accepts supported rate %j', async (value) => {
    const submit = await perfForm()
    fireEvent.click(screen.getByRole('button', { name: 'More Parameters' }))
    change('perf-rate', value)
    submitPerf()
    expect(submit).toHaveBeenCalledOnce()
  })
  it.each(['0', '-2'])('rejects unsafe rate %j', async (value) => {
    const submit = await perfForm()
    fireEvent.click(screen.getByRole('button', { name: 'More Parameters' }))
    change('perf-rate', value)
    submitPerf()
    expect(submit).not.toHaveBeenCalled()
  })
  it('submits paired prompt lengths and rejects mismatched lists', async () => {
    const submit = await perfForm()
    fireEvent.click(screen.getByRole('button', { name: 'More Parameters' }))
    change('perf-minPromptLen', '0, 32')
    change('perf-maxPromptLen', '32, 64, 128')
    submitPerf()
    expect(submit).not.toHaveBeenCalled()
    change('perf-maxPromptLen', '32, 64')
    submitPerf()
    expect(submit).toHaveBeenCalledWith(expect.objectContaining({
      min_prompt_length: [0, 32], max_prompt_length: [32, 64],
    }))
  })
  it('rejects unequal sweep lengths', async () => {
    const submit = await perfForm()
    change('perf-parallel', '1, 2')
    submitPerf()
    expect(submit).not.toHaveBeenCalled()
  })
  it.each(['perf-maxTokens', 'perf-minTokens', 'perf-maxPromptLen', 'perf-minPromptLen'])('rejects fractional integer %s', async (id) => {
    const submit = await perfForm()
    fireEvent.click(screen.getByRole('button', { name: 'More Parameters' }))
    change(id, '1.5')
    submitPerf()
    expect(submit).not.toHaveBeenCalled()
  })
  it('rejects inverted token and prompt-length ranges', async () => {
    const submit = await perfForm()
    fireEvent.click(screen.getByRole('button', { name: 'More Parameters' }))
    change('perf-maxTokens', '8'); change('perf-minTokens', '10')
    submitPerf()
    expect(submit).not.toHaveBeenCalled()
    change('perf-minTokens', '0')
    change('perf-maxPromptLen', '10'); change('perf-minPromptLen', '20')
    submitPerf()
    expect(submit).not.toHaveBeenCalled()
  })
  it('checks minimums against backend defaults when maximums are blank', async () => {
    vi.mocked(perfOptions).mockResolvedValueOnce({
      default_dataset: 'openqa',
      datasets: { openqa: {
        fields: ['parallel', 'rate', 'number', 'min_tokens', 'max_tokens', 'min_prompt_length', 'max_prompt_length'],
        defaults: { max_tokens: 64, max_prompt_length: 1024 },
        arguments: [], required: [], choices: {}, requires: {}, excluded_by: {},
        trace: false, vision: false, multi_turn: false, tokenizer_without_file: false,
      } },
    })
    const submit = await perfForm()
    fireEvent.click(screen.getByRole('button', { name: 'More Parameters' }))
    change('perf-maxTokens', '')
    change('perf-minTokens', '65')
    submitPerf()
    expect(submit).not.toHaveBeenCalled()
    change('perf-minTokens', '0')
    change('perf-maxPromptLen', '')
    change('perf-minPromptLen', '1025')
    submitPerf()
    expect(submit).not.toHaveBeenCalled()
    change('perf-minPromptLen', '1024')
    change('perf-minTokens', '64')
    submitPerf()
    expect(submit).toHaveBeenCalledOnce()
    expect(submit.mock.calls[0][0]).not.toHaveProperty('max_tokens')
    expect(submit.mock.calls[0][0]).not.toHaveProperty('max_prompt_length')
  })
  it('requires and reveals tokenizer_path for the random dataset', async () => {
    const submit = await perfForm()
    change('perf-dataset', 'random')
    fireEvent.keyDown(document.getElementById('perf-dataset')!, { key: 'Enter' })
    submitPerf()
    expect(submit).not.toHaveBeenCalled()
    expect(screen.getByLabelText(/^Tokenizer Path/)).toHaveAttribute('aria-invalid', 'true')
  })
})
