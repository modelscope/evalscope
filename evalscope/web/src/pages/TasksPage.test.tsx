import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router-dom'
import { LocaleProvider } from '@/contexts/LocaleContext'
import { DomainError } from '@/api/errors'
import type { EvalInvokeResponse } from '@/api/types'
import TasksPage from './TasksPage'

const { submitEvalTask, submitPerfTask } = vi.hoisted(() => ({ submitEvalTask: vi.fn(), submitPerfTask: vi.fn() }))
vi.mock('@/api/eval', () => ({ evalOptions: vi.fn(async () => ({ datasets: [], environments: {} })), submitEvalTask, getEvalLog: vi.fn(), stopEvalTask: vi.fn() }))
vi.mock('@/api/perf', () => ({ submitPerfTask, getPerfLog: vi.fn(), stopPerfTask: vi.fn() }))
vi.mock('@/components/eval/EvalConfigForm', () => ({
  default: ({ selection: { draft }, onChange, onSubmit }: {
    selection: { draft: { datasets: string } }; onChange: (draft: { datasets: string }) => void; onSubmit: () => void
  }) => (
    <div data-testid="eval-panel">
      <input aria-label="Eval draft" value={draft.datasets} onChange={(event) => onChange({ ...draft, datasets: event.target.value })} />
      <button type="button" onClick={onSubmit}>Start</button>
    </div>
  ),
}))
vi.mock('@/components/perf/PerfConfigForm', () => ({ default: () => <div data-testid="perf-panel" /> }))
vi.mock('@/components/tasks/ActiveTasksPanel', () => ({
  default: ({ onAdopt }: { onAdopt: (kind: 'eval' | 'perf', taskId: string) => void }) => (
    <button data-testid="adopt-perf" onClick={() => onAdopt('perf', 'perf_1')} />
  ),
}))
vi.mock('@/components/tasks/TaskRunMonitor', () => ({
  default: ({ taskId, submission }: { taskId: string; submission?: string }) => (
    <div data-testid="monitor">{taskId} {submission}</div>
  ),
}))

function Address() {
  const { search, state } = useLocation()
  return <output data-testid="address" data-budget={Boolean(state?.budget)}>{search}</output>
}

function renderAt(search = '') {
  render(
    <LocaleProvider>
      <MemoryRouter initialEntries={[`/tasks${search}`]}>
        <TasksPage /><Address />
      </MemoryRouter>
    </LocaleProvider>,
  )
}

afterEach(() => {
  cleanup()
  localStorage.clear()
  vi.resetAllMocks()
})

describe('TasksPage', () => {
  it('prefills a selection from the cost estimator without starting a task', () => {
    const budget = { datasets: 'arc,gsm8k', limitMode: 'count', limit: '10', repeats: 2 }
    render(
      <LocaleProvider>
        <MemoryRouter initialEntries={[{ pathname: '/tasks', search: '?tab=eval', state: { budget } }]}>
          <TasksPage /><Address />
        </MemoryRouter>
      </LocaleProvider>,
    )
    expect(screen.getByLabelText('Eval draft')).toHaveValue('arc,gsm8k,')
    expect(submitEvalTask).not.toHaveBeenCalled()
    expect(screen.getByTestId('address')).toHaveAttribute('data-budget', 'true')
    fireEvent.change(screen.getByLabelText('Eval draft'), { target: { value: 'gsm8k,' } })
    expect(screen.getByTestId('address')).toHaveAttribute('data-budget', 'false')
  })

  it('opens the active task directly and keeps the draft on return', () => {
    renderAt()
    fireEvent.change(screen.getByLabelText('Eval draft'), { target: { value: 'draft' } })
    fireEvent.click(screen.getByTestId('adopt-perf'))
    expect(screen.getByTestId('monitor')).toHaveTextContent('perf_1')
    expect(screen.queryByTestId('eval-panel')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Back to create' }))
    expect(screen.getByRole('heading', { name: 'New task' })).toHaveFocus()
    expect(screen.getByTestId('perf-panel')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('tab', { name: 'Evaluation' }))
    expect(screen.getByLabelText('Eval draft')).toHaveValue('draft')
  })

  it('restores details from a fresh URL without invoking again', () => {
    renderAt('?tab=perf&task=perf_saved')
    expect(screen.getByTestId('monitor')).toHaveTextContent('perf_saved')
    expect(submitEvalTask).not.toHaveBeenCalled()
    expect(submitPerfTask).not.toHaveBeenCalled()
  })

  it('defaults to evaluation creation and reflects the type in the URL', () => {
    renderAt()
    expect(screen.getByTestId('eval-panel')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('tab', { name: 'Performance' }))
    expect(screen.getByTestId('address')).toHaveTextContent('tab=perf')
    expect(screen.getByTestId('perf-panel')).toBeInTheDocument()
  })

  it('can start a second evaluation before the first returns and keeps the second selected', async () => {
    let finishFirst!: (result: EvalInvokeResponse) => void
    submitEvalTask
      .mockImplementationOnce(() => new Promise((resolve) => { finishFirst = resolve }))
      .mockImplementationOnce(() => new Promise(() => {}))
    renderAt()
    fireEvent.change(screen.getByLabelText('Eval draft'), { target: { value: 'draft' } })
    await act(async () => { await vi.advanceTimersByTimeAsync(150) })
    fireEvent.click(screen.getByRole('button', { name: 'Start' }))
    const first = submitEvalTask.mock.calls[0][1]
    expect(screen.getByTestId('monitor')).toHaveTextContent(first)
    fireEvent.click(screen.getByRole('button', { name: 'Back to create' }))
    expect(screen.getByLabelText('Eval draft')).toHaveValue('draft')
    fireEvent.click(screen.getByRole('button', { name: 'Start' }))
    const second = submitEvalTask.mock.calls[1][1]
    expect(second).not.toBe(first)
    await act(async () => { finishFirst({ task_id: first, status: 'completed' }) })
    expect(screen.getByTestId('monitor')).toHaveTextContent(second)
  })

  it.each([400, 422])('returns to the editable draft on HTTP %i without leaving a phantom task URL', async (status) => {
    submitEvalTask.mockRejectedValue(new DomainError('http-4xx', 'Unknown dataset', status))
    renderAt()
    const draft = () => screen.getByLabelText('Eval draft')
    fireEvent.change(draft(), { target: { value: 'draft' } })
    await act(async () => { await vi.advanceTimersByTimeAsync(150) })
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Start' })) })
    expect(screen.getByText('Unknown dataset')).toHaveAttribute('role', 'alert')
    expect(screen.getByTestId('address')).toHaveTextContent(/^\?tab=eval$/)
    expect(screen.queryByTestId('monitor')).not.toBeInTheDocument()
    expect(draft()).toHaveValue('draft')
    fireEvent.change(draft(), { target: { value: 'gsm8k' } })
    expect(screen.queryByText('Unknown dataset')).not.toBeInTheDocument()
    expect(draft()).toHaveValue('gsm8k')
  })

  it('keeps the selected task when a previous submission is rejected late', async () => {
    let rejectFirst!: (error: Error) => void
    submitEvalTask.mockImplementationOnce(() => new Promise((_, reject) => { rejectFirst = reject }))
    renderAt()
    fireEvent.click(screen.getByRole('button', { name: 'Start' }))
    fireEvent.click(screen.getByTestId('adopt-perf'))
    await act(async () => { rejectFirst(new DomainError('http-4xx', 'Unknown dataset', 400)) })
    expect(screen.getByTestId('monitor')).toHaveTextContent('perf_1')
    expect(screen.queryByText('Unknown dataset')).not.toBeInTheDocument()
  })

  it('keeps the run ID for reconciliation after a network error', async () => {
    submitEvalTask.mockRejectedValue(new DomainError('network', 'Disconnected'))
    renderAt()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Start' })) })
    expect(screen.getByTestId('address')).toHaveTextContent(`task=${submitEvalTask.mock.calls[0][1]}`)
    expect(screen.getByTestId('monitor')).toHaveTextContent('unconfirmed')
  })
})
