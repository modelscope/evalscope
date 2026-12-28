import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { perfOptionsFixture } from '@/test/perfOptions'
import { LocaleProvider } from '@/contexts/LocaleContext'
import {
  CONFIG_STORAGE_KEY,
  emptyWorkspace,
  exportLibrary,
  readWorkspace,
  writeWorkspace,
} from '@/components/tasks/configStorage'
import TasksPage from './TasksPage'

vi.mock('@/api/eval', () => ({
  previewEval: vi.fn(),
  evalOptions: vi.fn(async () => ({ datasets: [], environments: {}, dataset_environments: {}, group_fields: {} })),
  submitEvalTask: vi.fn(() => new Promise(() => {})),
  stopEvalTask: vi.fn(),
  getEvalLog: vi.fn(() => new Promise(() => {})),
}))
vi.mock('@/api/perf', () => ({
  perfOptions: vi.fn(async () => perfOptionsFixture),
  previewPerf: vi.fn(),
  submitPerfTask: vi.fn(() => new Promise(() => {})),
  stopPerfTask: vi.fn(),
  getPerfLog: vi.fn(() => new Promise(() => {})),
}))
vi.mock('@/api/tasks', () => ({
  listActiveTasks: vi.fn(() => new Promise(() => {})),
  listRecentTasks: vi.fn(() => new Promise(() => {})),
  getTask: vi.fn(() => new Promise(() => {})),
}))

import { DomainError } from '@/api/errors'
import { evalOptions, submitEvalTask, previewEval } from '@/api/eval'
import { perfOptions, submitPerfTask } from '@/api/perf'

afterEach(async () => {
  await act(async () => {
    await Promise.resolve()
  })
  cleanup()
  localStorage.clear()
  sessionStorage.clear()
  vi.clearAllMocks()
  vi.restoreAllMocks()
})

function mount(search = '', expandConnection = true) {
  const view = render(
    <LocaleProvider>
      <MemoryRouter initialEntries={[`/tasks${search}`]}>
        <TasksPage />
      </MemoryRouter>
    </LocaleProvider>,
  )
  const edit = screen.queryByRole('button', { name: 'Model connection · Edit connection' })
  if (expandConnection && edit) fireEvent.click(edit)
  return view
}
function change(id: string, value: string) {
  fireEvent.change(document.getElementById(id)!, { target: { value } })
}
async function selectDataset(name: string) {
  change('eval-datasets', name)
  await act(async () => { await vi.advanceTimersByTimeAsync(150) })
}
function tab(kind: 'eval' | 'perf') {
  fireEvent.click(screen.getByRole('tab', { name: kind === 'eval' ? 'Evaluation' : 'Performance' }))
}
function fillConnection() {
  change('connection-model', 'same-model')
  change('connection-url', 'http://localhost:18101/v1')
  change('connection-apiKey', 'fake-key-for-tests')
}
function openSave(name: string, group: string) {
  const controls = within(screen.getByLabelText(group, { selector: 'div[role="group"]' }))
  fireEvent.click(controls.getByRole('button', { name: group === 'Model connection' ? 'Save connection' : 'Save template' }))
  const dialog = within(screen.getByRole('alertdialog'))
  fireEvent.change(dialog.getByRole('textbox'), { target: { value: name } })
  return dialog
}
function save(name: string, group: string) {
  const dialog = openSave(name, group)
  fireEvent.click(dialog.getByRole('button', { name: 'Save' }))
}
async function flushDraft() {
  await act(async () => {
    vi.advanceTimersByTime(400)
    await Promise.resolve()
  })
}

describe('Task workspace', () => {
  it('opens one header menu and closes the task menu from the keyboard or outside', () => {
    mount()
    const manage = screen.getByText('Manage configurations', { selector: 'summary' })
    const tasks = screen.getByText(/^Tasks · /, { selector: 'summary' })
    const manageMenu = manage.closest('details')
    const taskMenu = tasks.closest('details')

    fireEvent.click(tasks)
    expect(taskMenu).toHaveAttribute('open')
    fireEvent.click(manage)
    expect(taskMenu).not.toHaveAttribute('open')
    expect(manageMenu).toHaveAttribute('open')
    fireEvent.click(tasks)
    expect(manageMenu).not.toHaveAttribute('open')
    expect(taskMenu).toHaveAttribute('open')

    fireEvent.keyDown(tasks, { key: 'Escape' })
    expect(taskMenu).not.toHaveAttribute('open')
    expect(tasks).toHaveFocus()
    fireEvent.click(tasks)
    fireEvent.click(screen.getByRole('heading', { name: 'New task' }))
    expect(taskMenu).not.toHaveAttribute('open')
  })

  it('dismisses More actions on outside click or Escape', () => {
    mount()
    expect(screen.queryByLabelText(/ · More actions$/)).not.toBeInTheDocument()
    fillConnection()
    change('eval-datasets', 'gsm8k')
    const title = screen.getByRole('heading', { name: 'New task' })
    const triggers = screen.getAllByLabelText(/ · More actions$/)
    expect(triggers.length).toBeGreaterThan(1)

    for (const trigger of triggers) {
      const details = trigger.closest('details')
      fireEvent.click(trigger)
      expect(details).toHaveAttribute('open')
      fireEvent.click(title)
      expect(details).not.toHaveAttribute('open')

      fireEvent.click(trigger)
      expect(details).toHaveAttribute('open')
      fireEvent.keyDown(trigger, { key: 'Escape' })
      expect(details).not.toHaveAttribute('open')
    }
  })

  it('summarizes a saved connection and opens invalid fields when submitting', async () => {
    const state = emptyWorkspace()
    state.connection = { ...state.connection, model: 'saved-model', url: 'http://localhost/v1' }
    state.connections = [{ id: 'a', name: 'Saved server', value: { ...state.connection }, rememberKey: false }]
    state.selectedConnection = 'a'
    state.eval.datasets = 'gsm8k'
    writeWorkspace(state)
    await act(async () => { mount('', false) })
    expect(screen.getByRole('button', { name: 'Model connection · Edit connection' })).toHaveAttribute('aria-expanded', 'false')
    expect(document.getElementById('connection-model')).not.toBeVisible()
    fireEvent.click(screen.getByRole('button', { name: 'Model connection · Edit connection' }))
    change('connection-model', '')
    fireEvent.click(screen.getByRole('button', { name: 'Start Evaluation' }))
    expect(screen.getByRole('button', { name: 'Model connection · Collapse' })).toHaveAttribute('aria-expanded', 'true')
    expect(document.getElementById('connection-model')).toBeVisible()
    expect(submitEvalTask).not.toHaveBeenCalled()
    change('connection-model', 'review-model')
    expect(document.getElementById('connection-model')).toBeVisible()
    expect(screen.getByRole('button', { name: 'Model connection · Collapse' })).toBeEnabled()
  })
  it('submits evaluation and performance with one shared connection', async () => {
    mount()
    fillConnection()
    await selectDataset('gsm8k')
    fireEvent.click(screen.getByRole('button', { name: 'Start Evaluation' }))
    expect(submitEvalTask).toHaveBeenCalledWith(
      expect.objectContaining({
        model: 'same-model',
        api_url: 'http://localhost:18101/v1',
        api_key: 'fake-key-for-tests',
      }),
      expect.any(String),
    )
    fireEvent.click(screen.getByRole('button', { name: 'Back to create' }))
    tab('perf')
    await act(async () => {})
    change('perf-parallel', '1,2')
    change('perf-number', '4,8')
    fireEvent.click(screen.getByRole('button', { name: 'Start Performance Test' }))
    expect(submitPerfTask).toHaveBeenCalledWith(
      expect.objectContaining({
        model: 'same-model',
        url: 'http://localhost:18101/v1',
        api_key: 'fake-key-for-tests',
        parallel: [1, 2],
        number: [4, 8],
      }),
      expect.any(String),
    )
    expect(screen.queryByRole('textbox', { name: /Model Name/ })).not.toBeInTheDocument()
  })
  it('preserves independent task drafts and restores them after reload', async () => {
    const view = mount()
    fillConnection()
    change('eval-datasets', 'gsm8k')
    change('eval-limitMode', 'percent')
    change('eval-limit', '25')
    tab('perf')
    change('perf-number', '16')
    tab('eval')
    expect(document.getElementById('eval-limit')).toHaveValue(25)
    await flushDraft()
    view.unmount()
    mount()
    tab('perf')
    expect(document.getElementById('perf-number')).toHaveValue('16')
    expect(document.getElementById('connection-apiKey')).toHaveValue('')
    expect(document.getElementById('connection-model')).toHaveValue('same-model')
  })
  it('saves credentials only after opting in and confirming, then loads them', () => {
    const view = mount()
    fillConnection()
    const keyOption = 'Save API Key on this browser'
    expect(screen.queryByRole('checkbox', { name: keyOption })).not.toBeInTheDocument()
    let dialog = openSave('Server A', 'Model connection')
    fireEvent.click(dialog.getByRole('checkbox', { name: keyOption }))
    expect(dialog.getByText(/API Key is stored in plaintext/)).toBeVisible()
    expect(localStorage.getItem(CONFIG_STORAGE_KEY)).toBeNull()
    fireEvent.click(dialog.getByRole('button', { name: 'Cancel' }))
    dialog = openSave('Server A', 'Model connection')
    expect(dialog.getByRole('checkbox', { name: keyOption })).not.toBeChecked()
    fireEvent.click(dialog.getByRole('checkbox', { name: keyOption }))
    fireEvent.click(dialog.getByRole('button', { name: 'Save' }))
    expect(localStorage.getItem(CONFIG_STORAGE_KEY)).toContain('fake-key-for-tests')
    view.unmount()
    mount()
    expect(document.getElementById('connection-apiKey')).toHaveValue('fake-key-for-tests')
  })
  it('requires a new credential opt-in when switching a remembered OpenAI preset to Anthropic', () => {
    const state = emptyWorkspace()
    state.connection = { ...state.connection, model: 'm', url: 'http://localhost/v1', apiKey: 'fake-saved' }
    state.connections = [{ id: 'a', name: 'Saved server', value: { ...state.connection }, rememberKey: true }]
    state.selectedConnection = 'a'
    writeWorkspace(state)
    mount()
    change('connection-api', 'anthropic')
    change('connection-apiKey', 'fake-saved')
    expect(screen.getByRole('button', { name: 'Remove saved API Key' })).toBeEnabled()
    const dialog = openSave('Saved server', 'Model connection')
    const remember = dialog.getByRole('checkbox', { name: 'Save API Key on this browser' })
    expect(remember).not.toBeChecked()
    fireEvent.click(remember)
    fireEvent.click(dialog.getByRole('button', { name: 'Save' }))
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    expect(readWorkspace()).toMatchObject({
      ok: true,
      value: { connections: [{ rememberKey: true, value: { api: 'anthropic', apiKey: 'fake-saved' } }] },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Remove saved API Key' }))
    fireEvent.click(screen.getByRole('button', { name: 'Confirm' }))
    expect(localStorage.getItem(CONFIG_STORAGE_KEY)).not.toContain('fake-saved')
  })
  it('clears credentials on service changes without changing a saved profile', () => {
    mount()
    fillConnection()
    change('connection-url', 'http://localhost:18102/v1')
    expect(document.getElementById('connection-apiKey')).toHaveValue('')
    expect(screen.getByText(/previous API Key was cleared/)).toBeInTheDocument()
  })
  it('saves and loads templates without changing the model connection', () => {
    mount()
    fillConnection()
    change('eval-datasets', 'gsm8k')
    change('eval-limitMode', 'percent')
    change('eval-limit', '25')
    save('QA', 'Evaluation template')
    const selected = readWorkspace()
    if (!selected.ok) throw new Error('Expected saved workspace')
    const id = selected.value.selectedEval
    change('eval-limit', '5')
    const controls = within(screen.getByLabelText('Evaluation template', { selector: 'div[role="group"]' }))
    expect(controls.getByRole('combobox')).toHaveValue(id)
    fireEvent.click(controls.getByLabelText('Evaluation template · More actions'))
    fireEvent.click(controls.getByRole('button', { name: 'Restore saved version' }))
    expect(screen.getByRole('alertdialog')).toHaveTextContent('current draft will be replaced')
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(document.getElementById('eval-limit')).toHaveValue(5)
    fireEvent.click(controls.getByLabelText('Evaluation template · More actions'))
    fireEvent.click(controls.getByRole('button', { name: 'Restore saved version' }))
    fireEvent.click(screen.getByRole('button', { name: 'Confirm' }))
    expect(document.getElementById('eval-limit')).toHaveValue(25)
    expect(document.getElementById('connection-apiKey')).toHaveValue('fake-key-for-tests')
  })
  it('renames and deletes a saved preset from Manage configurations while retaining the draft', () => {
    const state = emptyWorkspace()
    state.eval = { ...state.eval, datasets: 'gsm8k' }
    state.selectedEval = 'saved'
    state.evalTemplates = [{ id: 'saved', name: 'Original', value: { ...state.eval } }]
    writeWorkspace(state)
    mount()

    const manage = screen.getByText('Manage configurations', { selector: 'summary' })
    fireEvent.click(manage)
    fireEvent.change(screen.getByRole('combobox', { name: 'Saved configuration' }), { target: { value: 'evalTemplates:saved' } })
    fireEvent.click(screen.getByRole('button', { name: 'Rename' }))
    const renameDialog = within(screen.getByRole('alertdialog'))
    fireEvent.change(renameDialog.getByRole('textbox'), { target: { value: 'Renamed' } })
    fireEvent.click(renameDialog.getByRole('button', { name: 'Confirm' }))
    expect(readWorkspace()).toMatchObject({ ok: true, value: { evalTemplates: [{ name: 'Renamed' }] } })

    if (!manage.closest('details')?.open) fireEvent.click(manage)
    fireEvent.click(screen.getByRole('button', { name: 'Delete configuration' }))
    fireEvent.click(within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Confirm' }))
    expect(readWorkspace()).toMatchObject({ ok: true, value: { evalTemplates: [], selectedEval: '' } })
    expect(document.getElementById('eval-datasets')).toHaveValue('gsm8k')
  })
  it('saves only the active environment and preserves the other draft when switching back', async () => {
    const name = 'terminal_bench_v4_1'
    vi.mocked(evalOptions).mockResolvedValueOnce({
      datasets: [name, 'humaneval'],
      environments: { [name]: [], humaneval: ['host', 'docker'] },
      group_fields: {},
      dataset_environments: { [name]: ['docker', 'e2b'] },
    })
    await act(async () => { mount() })
    change('eval-datasets', 'humaneval')
    change('eval-sandboxEngine', 'docker')
    change('eval-sandboxUrl', 'invalid')
    change('eval-datasets', name)
    change('eval-environment-' + name, 'e2b')
    save('Harbor', 'Evaluation template')
    const state = readWorkspace()
    if (!state.ok) throw new Error('Expected saved workspace')
    const template = state.value.evalTemplates[0].value
    expect(template.sandbox).toEqual({})
    expect(template.dataset_args[name]).toEqual({ extra_params: { environment_type: 'e2b' } })
    change('eval-datasets', 'humaneval')
    expect(document.getElementById('eval-sandboxUrl')).toHaveValue('invalid')
  })
  it('restores a failed template name after the form is corrected', () => {
    mount()
    save('First run', 'Evaluation template')
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    change('eval-datasets', 'gsm8k')
    fireEvent.click(screen.getByRole('button', { name: 'Save template' }))
    const dialog = within(screen.getByRole('alertdialog'))
    expect(dialog.getByRole('textbox')).toHaveValue('First run')
    fireEvent.click(dialog.getByRole('button', { name: 'Save' }))
    expect(readWorkspace()).toMatchObject({ ok: true, value: { evalTemplates: [{ name: 'First run' }] } })
  })
  it('keeps a temporary judge key across JSON edits until the destination changes', async () => {
    mount()
    fillConnection()
    await selectDataset('gsm8k')
    fireEvent.click(screen.getByRole('button', { name: 'More Parameters' }))
    fireEvent.click(screen.getByText('Judge and agent settings'))
    change('eval-judgeModel', 'judge')
    change('eval-judgeUrl', 'https://judge.example/v1')
    change('eval-judgeKey', 'temporary-test-key')
    fireEvent.click(document.getElementById('eval-judge')!)
    const text = (document.getElementById('eval-editor') as HTMLTextAreaElement).value
    expect(text).not.toContain('temporary-test-key')
    change('eval-editor', JSON.stringify({ ...JSON.parse(text), repeats: 2 }))
    fireEvent.click(screen.getByText('Apply'))
    fireEvent.click(screen.getByRole('button', { name: 'Start Evaluation' }))
    expect(submitEvalTask).toHaveBeenCalledWith(expect.objectContaining({
      judge: { models: [{ model_id: 'judge', api_url: 'https://judge.example/v1', api_key: 'temporary-test-key' }], repeats: 2 },
    }), expect.any(String))
    fireEvent.click(screen.getByRole('button', { name: 'Back to create' }))
    fireEvent.click(screen.getByRole('button', { name: /More Parameters/ }))
    change('eval-judgeUrl', 'https://another.example/v1')
    expect(document.getElementById('eval-judgeKey')).toHaveValue('')
    await flushDraft()
    expect(localStorage.getItem(CONFIG_STORAGE_KEY)).not.toContain('temporary-test-key')
  })
  it('keeps arbitrary dataset extensions in memory only and blocks unfinished template edits', async () => {
    mount()
    fillConnection()
    await selectDataset('gsm8k')
    fireEvent.click(screen.getByRole('button', { name: 'More Parameters' }))
    fireEvent.click(document.getElementById('eval-dataset_args')!)
    change('eval-editor', '{"gsm8k":{"few_shot_num":4}}')
    save('Pending', 'Evaluation template')
    expect(readWorkspace()).toMatchObject({ ok: true, value: { evalTemplates: [] } })
    fireEvent.click(screen.getByText('Apply'))
    save('QA', 'Evaluation template')
    expect(readWorkspace()).toMatchObject({ ok: true, value: { evalTemplates: [{ value: { dataset_args: {}, omitted: ['dataset_args'] } }] } })
    fireEvent.click(screen.getByRole('button', { name: 'Start Evaluation' }))
    expect(submitEvalTask).toHaveBeenCalledWith(expect.objectContaining({ dataset_args: { gsm8k: { few_shot_num: 4 } } }), expect.any(String))
  })
  it('waits for the selected protocol rules even if the previous protocol was ready', async () => {
    mount()
    fillConnection()
    tab('perf')
    const start = screen.getByRole('button', { name: 'Start Performance Test' })
    expect(start).toBeDisabled()
    await act(async () => {})
    expect(start).toBeEnabled()
    vi.mocked(perfOptions).mockImplementationOnce(() => new Promise(() => {}))
    change('connection-api', 'anthropic')
    expect(start).toBeDisabled()
    fireEvent.submit((start as HTMLButtonElement).form!)
    expect(submitPerfTask).not.toHaveBeenCalled()
  })

  it('keeps Local performance settings from being used for Evaluation', async () => {
    mount()
    fillConnection()
    change('connection-api', 'local')
    expect(screen.getByRole('button', { name: 'Start Evaluation' })).toBeDisabled()
    expect(screen.queryByRole('textbox', { name: /API URL/ })).not.toBeInTheDocument()
    tab('perf')
    await act(async () => {})
    fireEvent.click(screen.getByRole('button', { name: 'Start Performance Test' }))
    expect(submitPerfTask).toHaveBeenCalledWith(expect.objectContaining({ api: 'local' }), expect.any(String))
    expect(vi.mocked(submitPerfTask).mock.calls[0][0]).not.toHaveProperty('api_key')
  })
  it('uses accessible help icons that do not submit or toggle fields', () => {
    mount()
    fillConnection()
    const help = screen.getByRole('button', { name: 'Alias (optional) help' })
    fireEvent.mouseEnter(help)
    expect(screen.getByRole('tooltip')).toHaveTextContent('Optional run name')
    fireEvent.keyDown(help, { key: 'Escape' })
    expect(screen.queryByRole('tooltip')).not.toBeInTheDocument()
    fireEvent.click(help)
    expect(screen.getByRole('tooltip')).toBeInTheDocument()
    expect(submitEvalTask).not.toHaveBeenCalled()
    expect(document.getElementById('connection-alias')).toHaveValue('')
  })
  it('does not overwrite damaged stored data during editing', async () => {
    localStorage.setItem(CONFIG_STORAGE_KEY, '{"version":99}')
    mount()
    change('connection-model', 'new-model')
    await flushDraft()
    expect(localStorage.getItem(CONFIG_STORAGE_KEY)).toBe('{"version":99}')
    expect(screen.getByText(/Stored configuration is damaged/)).toHaveAttribute('role', 'alert')
  })
  it('reports a write failure instead of claiming a configuration was saved', () => {
    mount()
    fillConnection()
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('Quota')
    })
    save('Server', 'Model connection')
    expect(screen.getByText(/Could not save to browser storage/)).toHaveAttribute('role', 'alert')
    expect(screen.queryByText('Configuration saved on this browser.')).not.toBeInTheDocument()
  })
  it('clears local keys only after explicit confirmation', () => {
    const state = emptyWorkspace()
    state.connection = { ...state.connection, model: 'm', url: 'http://localhost/v1', apiKey: 'fake-saved' }
    state.connections = [{ id: 'a', name: 'A', value: { ...state.connection }, rememberKey: true }]
    state.selectedConnection = 'a'
    writeWorkspace(state)
    mount()
    fireEvent.click(screen.getByRole('button', { name: 'Remove saved API Key' }))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(document.getElementById('connection-apiKey')).toHaveValue('fake-saved')
    fireEvent.click(screen.getByRole('button', { name: 'Remove saved API Key' }))
    fireEvent.click(screen.getByRole('button', { name: 'Confirm' }))
    expect(document.getElementById('connection-apiKey')).toHaveValue('')
    expect(localStorage.getItem(CONFIG_STORAGE_KEY)).not.toContain('fake-saved')
  })
  it('previews imports without exposing their keys and adds only after confirmation', async () => {
    mount()
    fireEvent.click(screen.getByText('Manage configurations', { selector: 'summary' }))
    const state = emptyWorkspace()
    state.connections = [
      {
        id: 'a',
        name: 'Imported',
        value: { ...state.connection, model: 'm', url: 'http://localhost/v1', apiKey: 'fake-imported-key' },
        rememberKey: true,
      },
    ]
    const file = { size: 500, text: () => Promise.resolve(exportLibrary(state, true)) }
    await act(async () => {
      fireEvent.change(screen.getByLabelText('Import', { selector: 'input' }), { target: { files: [file] } })
      await Promise.resolve()
    })
    expect(screen.getByRole('alertdialog')).toHaveTextContent('1 model connections')
    expect(screen.getByRole('alertdialog')).not.toHaveTextContent('fake-imported-key')
    fireEvent.click(screen.getByRole('button', { name: 'Confirm' }))
    expect(readWorkspace()).toMatchObject({ ok: true, value: { connections: [{ name: 'Imported' }] } })
  })

  it('keeps an E2B key for returning to the draft and excludes it from storage', async () => {
    const view = mount()
    fillConnection()
    await selectDataset('humaneval')
    fireEvent.click(screen.getByText('Execution environment', { selector: 'summary' }))
    change('eval-sandboxEngine', 'e2b')
    change('eval-e2bConnection', 'custom')
    change('eval-sandboxE2BUrl', 'https://api.sandbox.example')
    change('eval-sandboxE2BDomain', 'sandbox.example')
    change('eval-sandboxE2BKey', 'temporary-e2b-fixture')
    save('E2B preset', 'Evaluation template')
    fireEvent.click(screen.getByRole('button', { name: 'Start Evaluation' }))
    expect(submitEvalTask).toHaveBeenCalledWith(expect.objectContaining({
      sandbox: { enabled: true, engine: 'e2b', manager_config: {
        api_url: 'https://api.sandbox.example', domain: 'sandbox.example', api_key: 'temporary-e2b-fixture',
      } },
    }), expect.any(String))
    fireEvent.click(screen.getByRole('button', { name: 'Back to create' }))
    expect(document.getElementById('eval-sandboxE2BKey')).toHaveValue('temporary-e2b-fixture')
    expect(localStorage.getItem(CONFIG_STORAGE_KEY)).not.toContain('temporary-e2b-fixture')
    const saved = readWorkspace()
    if (!saved.ok) throw new Error('Expected saved workspace')
    expect(exportLibrary(saved.value, true)).not.toContain('temporary-e2b-fixture')
    change('eval-sandboxE2BDomain', 'next.sandbox.example')
    expect(document.getElementById('eval-sandboxE2BKey')).toHaveValue('')
    change('eval-sandboxE2BKey', 'second-temporary-e2b-fixture')
    view.unmount()
    mount()
    expect(document.getElementById('eval-sandboxE2BKey')).toHaveValue('')
    expect(document.getElementById('eval-sandboxE2BDomain')).toHaveValue('next.sandbox.example')
  })

  it('waits for the selected benchmark before previewing or submitting a previous sandbox and judge', async () => {
    const state = emptyWorkspace()
    state.eval.datasets = 'humaneval'
    state.eval.sandbox = { enabled: true, engine: 'docker' }
    state.eval.judge = { models: [{ model_id: 'previous' }] }
    writeWorkspace(state)
    const options = { datasets: ['humaneval', 'gsm8k'], dataset_environments: {}, group_fields: {} }
    let resolve!: (value: Awaited<ReturnType<typeof evalOptions>>) => void
    vi.mocked(evalOptions)
      .mockResolvedValueOnce({ ...options, environments: { humaneval: ['docker'] }, benchmarks: {} })
      .mockImplementationOnce(() => new Promise(done => { resolve = done }))
    await act(async () => { mount() })
    fillConnection()
    change('eval-datasets', 'gsm8k')
    const start = screen.getByText('Start Evaluation')
    expect(start).toBeDisabled()
    await act(async () => { await vi.advanceTimersByTimeAsync(500) })
    expect(screen.getByText('Preview settings')).toBeDisabled()
    fireEvent.submit((start as HTMLButtonElement).form!)
    expect(submitEvalTask).not.toHaveBeenCalled()
    expect(previewEval).not.toHaveBeenCalled()
    await act(async () => resolve({
      ...options, environments: { gsm8k: [] },
      benchmarks: { gsm8k: {
        inference: 'single', modes: ['native', 'external'], steps: null, strategy: null,
        owns_environment: false, scoring: 'rule_default', judge_requirements: { auto: 'inactive' },
        fixed_agent_fields: [], single_judge: false, position_swap: false, swap_default: false,
      } },
    }))
    expect(start).toBeEnabled()
    fireEvent.click(start)
    const payload = vi.mocked(submitEvalTask).mock.calls[0][0]
    expect(payload).toMatchObject({ datasets: ['gsm8k'] })
    expect(payload).not.toHaveProperty('sandbox')
    expect(payload).not.toHaveProperty('judge')
  })

  it('requires distinct per-benchmark grading templates and saves them without credentials', async () => {
    mount()
    fillConnection()
    const name = 'nl2repobench'
    vi.mocked(evalOptions).mockResolvedValueOnce({
      datasets: [name], environments: { [name]: ['e2b'] }, group_fields: {}, dataset_environments: {},
      benchmarks: { [name]: {
        inference: 'loop', modes: ['native'], steps: 20, strategy: 'function_calling', owns_environment: false,
        scoring: 'rule_default', judge_requirements: { auto: 'inactive' }, fixed_agent_fields: ['tools'],
        single_judge: false, position_swap: false, swap_default: false, e2b_official_only: false,
        sandbox_default_fields: ['sandbox_timeout'], grader_defaults: { agent_template: 'base', grader_timeout: 600 },
      } },
    })
    await selectDataset(name)
    change('eval-sandboxEngine', 'e2b')
    change('eval-e2bConnection', 'official')
    change('eval-sandboxE2BKey', 'private-grading-key')
    const id = 'eval-grader-' + name
    const start = screen.getByText('Start Evaluation')
    fireEvent.click(start)
    expect(document.getElementById(id)).toHaveAttribute('aria-invalid', 'true')
    change(id, 'base')
    fireEvent.click(start)
    expect(screen.getByText(/grading and agent templates must be different/)).toBeVisible()
    expect(submitEvalTask).not.toHaveBeenCalled()
    change(id, 'docker-grader')
    save('Grading', 'Evaluation template')
    const args = { [name]: { extra_params: { grader_template: 'docker-grader' } } }
    expect(readWorkspace()).toMatchObject({ ok: true, value: { evalTemplates: [{ value: { dataset_args: args } }] } })
    expect(localStorage.getItem(CONFIG_STORAGE_KEY)).not.toContain('private-grading-key')
    fireEvent.click(start)
    expect(submitEvalTask).toHaveBeenCalledWith(expect.objectContaining({ dataset_args: args }), expect.any(String))
  })

  it('preserves a conflicting strategy and only offers the supported desktop connection', async () => {
    mount()
    fillConnection()
    const options = {
      datasets: ['gsm8k', 'osworld_verified'], environments: { gsm8k: [], osworld_verified: ['e2b'] },
      group_fields: {}, dataset_environments: {}, strategies: ['function_calling', 'react'], tools: ['bash'],
      benchmarks: {
        osworld_verified: {
          inference: 'loop', modes: ['native'], steps: 50, strategy: 'function_calling',
          owns_environment: false, scoring: 'rule_default', judge_requirements: { auto: 'inactive' as const },
          fixed_agent_fields: ['tools', 'kwargs'], single_judge: false,
          position_swap: false, swap_default: false, e2b_official_only: true,
          sandbox_default_fields: ['template', 'sandbox_timeout'], sandbox_template_pattern: 'desktop:build',
        },
      },
    }
    vi.mocked(evalOptions).mockResolvedValueOnce(options)
    await selectDataset('gsm8k')
    fireEvent.click(screen.getByText('More Parameters'))
    change('eval-agentMode', 'native')
    change('eval-agentStrategy', 'react')
    vi.mocked(evalOptions).mockResolvedValueOnce(options)
    await selectDataset('osworld_verified')
    expect(document.getElementById('eval-agentStrategy')).toBeNull()
    expect(screen.queryByText('bash')).toBeNull()
    expect(screen.getByText(/provides its own strategy/)).toBeVisible()
    change('eval-sandboxEngine', 'e2b')
    const connection = document.getElementById('eval-e2bConnection') as HTMLSelectElement
    expect(Array.from(connection.options, o => o.value)).toEqual(['', 'official'])
    expect(connection.value).toBe('')
    change('eval-e2bConnection', 'official')
    expect(document.getElementById('eval-sandboxE2BImage')).toBeNull()
    change('eval-sandboxE2BTemplate', 'desktop')
    fireEvent.click(screen.getByText('Start Evaluation'))
    expect(document.getElementById('eval-sandboxE2BTemplate')).toHaveAttribute('aria-invalid', 'true')
    expect(submitEvalTask).not.toHaveBeenCalled()
    vi.mocked(evalOptions).mockResolvedValueOnce(options)
    await selectDataset('gsm8k')
    expect(document.getElementById('eval-agentStrategy')).toHaveValue('react')
  })

  it.each([
    ['auto', undefined],
    ['openai', 'openai_api'],
    ['openai_responses', 'openai_responses_api'],
  ])('requires a runner environment and respects %s protocol selection', async (protocol, expected) => {
    mount()
    if (protocol !== 'auto') change('connection-api', protocol)
    fillConnection()
    vi.mocked(evalOptions).mockResolvedValueOnce({
      datasets: ['deepsearchqa'], environments: { deepsearchqa: [] }, group_fields: {}, dataset_environments: {},
      runners: ['codex'], agent_environments: ['local', 'docker'],
      benchmarks: { deepsearchqa: {
        inference: 'loop', modes: ['native', 'external'], steps: 100, strategy: 'function_calling',
        owns_environment: false, scoring: 'judge_only', judge_requirements: { auto: 'required' },
        fixed_agent_fields: [], single_judge: false, position_swap: false, swap_default: false,
      } },
    })
    await selectDataset('deepsearchqa')
    fireEvent.click(screen.getByText('More Parameters'))
    expect(screen.getAllByText(/Scoring uses the evaluated model by default/).length).toBeGreaterThan(0)
    change('eval-agentMode', 'external')
    change('eval-framework', 'codex')
    fireEvent.click(screen.getByText('Start Evaluation'))
    expect(submitEvalTask).not.toHaveBeenCalled()
    expect(document.getElementById('eval-sandboxEngine')).toBeNull()
    change('eval-environment', 'docker')
    fireEvent.click(screen.getByText('Start Evaluation'))
    expect(vi.mocked(submitEvalTask).mock.calls[0][0].eval_type).toBe(expected)
    expect(vi.mocked(submitEvalTask).mock.calls[0][0].judge).toBeUndefined()
    expect(vi.mocked(submitEvalTask).mock.calls[0][0].sandbox).toEqual({ enabled: true, engine: 'docker' })
    expect(vi.mocked(submitEvalTask).mock.calls[0][0].agent_config).toEqual({
      mode: 'external', framework: 'codex', route: 'auto',
    })
  })

  it('retries a failed lookup before allowing a custom benchmark', async () => {
    mount()
    fillConnection()
    vi.mocked(evalOptions).mockRejectedValueOnce(new Error('offline'))
    await selectDataset('custom')
    const start = screen.getByText('Start Evaluation')
    expect(start).toBeDisabled()
    await act(async () => { fireEvent.click(screen.getByText('Retry')) })
    expect(start).toBeEnabled()
    fireEvent.click(start)
    expect(submitEvalTask).toHaveBeenCalledWith(expect.objectContaining({ datasets: ['custom'] }), expect.any(String))
  })

  it('uses the same sparse payload for optional preview and launch', async () => {
    mount()
    fillConnection()
    await selectDataset('gsm8k')
    vi.mocked(previewEval).mockResolvedValueOnce({
      model: 'same-model', model_id: 'same-model', eval_type: 'openai_api', datasets: ['gsm8k'], limit: 5,
      eval_batch_size: 8, repeats: 1, environment: null, generation_config: {}, settings: {},
    })
    await act(async () => { fireEvent.click(screen.getByText('Preview settings')) })
    expect(screen.getByText('Effective settings')).toBeVisible()
    expect(screen.getByText(/Leave temperature blank to use the model provider/)).toBeVisible()
    act(() => { vi.advanceTimersToNextFrame() })
    expect(document.getElementById('eval-preview')).toHaveFocus()
    const more = screen.getByRole('button', { name: 'More Parameters' })
    more.focus()
    fireEvent.click(more)
    act(() => { vi.advanceTimersToNextFrame() })
    expect(more).toHaveFocus()
    expect(submitEvalTask).not.toHaveBeenCalled()
    fireEvent.click(screen.getByText('Start Evaluation'))
    expect(vi.mocked(submitEvalTask).mock.calls[0][0]).toEqual(vi.mocked(previewEval).mock.calls[0][0])
    expect(vi.mocked(submitEvalTask).mock.calls[0][0]).not.toHaveProperty('generation_config')
  })
  it('replaces a running automatic preview with a manual check for the current input', async () => {
    mount()
    vi.mocked(evalOptions).mockResolvedValueOnce({
      datasets: ['gsm8k'], environments: { gsm8k: [] }, dataset_environments: {}, group_fields: {}, benchmarks: {},
    })
    fillConnection()
    await selectDataset('gsm8k')
    vi.mocked(previewEval).mockImplementationOnce(() => new Promise(() => {}))
    await act(async () => { vi.advanceTimersByTime(300) })
    expect(previewEval).toHaveBeenCalledOnce()
    const pending = vi.mocked(previewEval).mock.calls[0][1]
    vi.mocked(previewEval).mockResolvedValueOnce({
      model: 'same-model', model_id: 'same-model', eval_type: 'openai_api', datasets: ['gsm8k'], limit: 5,
      eval_batch_size: 8, repeats: 1, environment: null, generation_config: {}, settings: {},
    })
    await act(async () => { fireEvent.click(screen.getByText('Preview settings')) })
    expect(pending.aborted).toBe(true)
    expect(screen.getByText('Effective settings')).toBeVisible()
    expect(previewEval).toHaveBeenCalledTimes(2)
  })

  it('invalidates stale previews and still allows launch after a service outage', async () => {
    mount()
    fillConnection()
    await selectDataset('gsm8k')
    let finish!: (value: Awaited<ReturnType<typeof previewEval>>) => void
    vi.mocked(previewEval).mockImplementationOnce(() => new Promise((resolve) => { finish = resolve }))
    fireEvent.click(screen.getByText('Preview settings'))
    change('eval-limit', '1')
    await act(async () => { finish({
      model: 'stale', model_id: 'm', eval_type: 'openai_api', datasets: ['gsm8k'], limit: 5,
      eval_batch_size: 8, repeats: 1, environment: null, generation_config: {}, settings: {},
    }) })
    expect(screen.queryByText('Effective settings')).not.toBeInTheDocument()
    vi.mocked(previewEval).mockRejectedValueOnce(new Error('offline'))
    await act(async () => { fireEvent.click(screen.getByText('Preview settings')) })
    expect(screen.getByText(/Preview unavailable/)).toBeVisible()
    fireEvent.click(screen.getByText('Start Evaluation'))
    expect(submitEvalTask).toHaveBeenCalledWith(expect.objectContaining({ limit: 1 }), expect.any(String))
  })
  it('blocks a rejected preview until the draft changes', async () => {
    mount()
    fillConnection()
    await selectDataset('gsm8k')
    vi.mocked(previewEval).mockRejectedValueOnce(new DomainError('http-4xx', 'Invalid field', 400, 'generation_config'))
    await act(async () => { fireEvent.click(screen.getByText('Preview settings')) })
    act(() => { vi.advanceTimersToNextFrame() })
    expect(document.getElementById('eval-generation_config')).toHaveFocus()
    fireEvent.click(screen.getByText('Start Evaluation'))
    expect(submitEvalTask).not.toHaveBeenCalled()
    change('eval-temperature', '0.2')
    fireEvent.click(screen.getByText('Start Evaluation'))
    expect(submitEvalTask).toHaveBeenCalledOnce()
  })
})
