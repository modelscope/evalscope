// Component tests for the active-tasks panel: it lists the service's running
// tasks (from any browser session) and hands one over to its runner panel.

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'

import { LocaleProvider } from '@/contexts/LocaleContext'

vi.mock('@/api/tasks', () => ({
  listActiveTasks: vi.fn(),
  listRecentTasks: vi.fn(),
}))

import { listActiveTasks, listRecentTasks } from '@/api/tasks'
import ActiveTasksPanel from './ActiveTasksPanel'

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  vi.useRealTimers()
})
beforeEach(() => { vi.mocked(listRecentTasks).mockResolvedValue({ tasks: [] }) })

async function settle(): Promise<void> {
  for (let i = 0; i < 8; i++) {
    await act(async () => {
      await Promise.resolve()
    })
  }
}

const RUNNING = {
  tasks: [
    {
      task_id: 'perf_1',
      kind: 'perf',
      model: 'Qwen3.8-27B',
      endpoint: '10.0.0.2:8000',
      alias: 'server-A',
      started_at: '2026-06-30T23:00:00',
      percent: 42,
      status: 'running' as const,
    },
  ],
  total: 1,
}

function renderPanel(onAdopt = vi.fn()) {
  render(
    <LocaleProvider>
      <ActiveTasksPanel onAdopt={onAdopt} />
    </LocaleProvider>,
  )
  openPanel()
  return onAdopt
}

function openPanel() {
  const details = screen.getByText(/^Tasks · (\d|—)/, { selector: 'summary' }).closest('details')!
  details.open = true
  fireEvent(details, new Event('toggle'))
}

describe('ActiveTasksPanel', () => {
  it('distinguishes loading, failure and retry recovery', async () => {
    vi.mocked(listActiveTasks).mockRejectedValueOnce(new Error('network')).mockResolvedValue(RUNNING)
    renderPanel()
    expect(screen.getAllByText('Loading...').length).toBeGreaterThan(0)
    await settle()
    expect(screen.getByText(/Cannot reach the task service/)).toBeInTheDocument()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Retry' })) })
    expect(screen.getByText('server-A')).toBeInTheDocument()
  })
  it('does not assert an empty service after polling loses connection', async () => {
    vi.useFakeTimers()
    vi.mocked(listActiveTasks).mockResolvedValueOnce({ tasks: [], total: 0 }).mockRejectedValue(new Error('network'))
    renderPanel()
    await settle()
    expect(screen.getByText('No running tasks on this service.')).toBeInTheDocument()
    await act(async () => { await vi.advanceTimersByTimeAsync(5000) })
    expect(screen.getByRole('alert')).toHaveTextContent('Connection lost')
    expect(screen.getByText('Tasks · — running', { selector: 'summary' })).toBeInTheDocument()
  })
  it('highlights the selected task and keeps unknown progress unknown', async () => {
    vi.mocked(listActiveTasks).mockResolvedValue({ ...RUNNING, tasks: [{ ...RUNNING.tasks[0], percent: null }] })
    render(<LocaleProvider><ActiveTasksPanel selectedTaskId="perf_1" onAdopt={vi.fn()} /></LocaleProvider>)
    openPanel()
    await settle()
    expect(screen.getByRole('button', { name: 'Viewing: server-A #perf_1' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByText('Running')).toBeInTheDocument()
    expect(screen.queryByText('0%')).not.toBeInTheDocument()
  })
  it('renders a compact empty state when no task is active', async () => {
    vi.mocked(listActiveTasks).mockResolvedValue({ tasks: [], total: 0 })
    const { container } = render(
      <LocaleProvider>
        <ActiveTasksPanel onAdopt={vi.fn()} />
      </LocaleProvider>,
    )
    await settle()
    expect(container).toHaveTextContent('No running tasks on this service.')
  })

  it('lists running tasks with alias, endpoint and progress', async () => {
    vi.mocked(listActiveTasks).mockResolvedValue(RUNNING)
    renderPanel()
    await settle()

    expect(screen.getByText('server-A')).toBeInTheDocument()
    expect(screen.getByText('10.0.0.2:8000')).toBeInTheDocument()
    expect(screen.getByText('Running 42%')).toBeInTheDocument()
  })

  it('distinguishes simultaneous runs of the same model by their visible and accessible IDs', async () => {
    const tasks = ['111111', '222222'].map((suffix) => ({
      ...RUNNING.tasks[0], task_id: `perf_1797314997845_995133574_${suffix}`,
    }))
    vi.mocked(listActiveTasks).mockResolvedValue({ tasks, total: 2 })
    const onAdopt = renderPanel()
    await settle()

    expect(screen.getByText('#111111')).toBeVisible()
    expect(screen.getByText('#222222')).toBeVisible()
    fireEvent.click(screen.getByRole('button', { name: 'View monitor: server-A #222222' }))
    expect(onAdopt).toHaveBeenCalledWith('perf', tasks[1].task_id)
  })

  it('opens a failed task from the recent service list', async () => {
    vi.mocked(listActiveTasks).mockResolvedValue({ tasks: [], total: 0 })
    vi.mocked(listRecentTasks).mockResolvedValue({
      tasks: [{ ...RUNNING.tasks[0], task_id: 'perf_failed', alias: 'Failed run', status: 'error' }],
    })
    const onAdopt = renderPanel()
    await settle()
    expect(screen.getByText('Failed')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'View monitor: Failed run #failed' }))
    expect(onAdopt).toHaveBeenCalledWith('perf', 'perf_failed')
  })

  it('shows an active task once and moves it to recent tasks when it finishes', async () => {
    vi.useFakeTimers()
    vi.mocked(listActiveTasks).mockResolvedValueOnce(RUNNING).mockResolvedValue({ tasks: [], total: 0 })
    vi.mocked(listRecentTasks).mockResolvedValueOnce({ tasks: RUNNING.tasks }).mockResolvedValue({
      tasks: [{ ...RUNNING.tasks[0], status: 'completed' }],
    })
    renderPanel()
    await settle()
    const recent = within(screen.getByRole('region', { name: 'Recent tasks' }))
    expect(recent.queryByText('server-A')).not.toBeInTheDocument()
    expect(screen.getByText('server-A')).toBeInTheDocument()
    await act(async () => { await vi.advanceTimersByTimeAsync(5000) })
    expect(recent.getByText('server-A')).toBeInTheDocument()
    expect(recent.getByText('Completed')).toBeInTheDocument()
  })
})
