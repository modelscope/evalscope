import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useState, type ComponentProps } from 'react'
import { MemoryRouter } from 'react-router-dom'
import type { ActiveTaskInfo } from '@/api/types'
import { LocaleProvider } from '@/contexts/LocaleContext'
import { DomainError } from '@/api/errors'
import TaskRunMonitor from './TaskRunMonitor'

vi.mock('@/api/tasks', () => ({ getTask: vi.fn() }))
import { getTask } from '@/api/tasks'

const LOG = { text: '', head_line: 0, tail_line: 0, total_lines: 0 }
const TASK: ActiveTaskInfo = { task_id: 'eval_A', kind: 'eval', alias: 'server-A', model: 'same-model', endpoint: 'host:8000', started_at: '', percent: 10, status: 'running', config: { eval_batch_size: 1 } }

beforeEach(() => { vi.mocked(getTask).mockImplementation(async (id) => ({ ...TASK, task_id: id })) })
afterEach(() => { cleanup(); vi.resetAllMocks(); sessionStorage.clear(); localStorage.clear() })

function Runner({ selectedTaskId, ...props }: Partial<ComponentProps<typeof TaskRunMonitor>> & { selectedTaskId?: string }) {
  const [taskId, setTaskId] = useState<string | null>(selectedTaskId ?? null)
  return <LocaleProvider><MemoryRouter>
    <button onClick={() => setTaskId('eval_A')}>View A</button><button onClick={() => setTaskId('eval_B')}>View B</button>
    {taskId && <TaskRunMonitor key={taskId} taskId={taskId}
      stopTask={vi.fn().mockResolvedValue({})} getLog={vi.fn().mockResolvedValue(LOG)} {...props} />}
  </MemoryRouter></LocaleProvider>
}
async function click(name: string) { await act(async () => { fireEvent.click(screen.getByRole('button', { name })) }) }

describe('selected task monitor', () => {
  it.each([
    ['count', 1, '1'],
    ['percent', 1, '100%'],
    ['percent', 0.29, '29%'],
    ['all', null, 'All samples'],
  ] as const)('shows %s sampling for limit %s', async (mode, limit, label) => {
    vi.mocked(getTask).mockResolvedValue({ ...TASK, config: { limit_mode: mode, limit } })
    render(<Runner />)
    await click('View A')
    expect(screen.getByText(label, { selector: 'dd' })).toBeInTheDocument()
  })
  it('labels an explicit replay cap separately from the number of requests sent', async () => {
    vi.mocked(getTask).mockResolvedValue({ ...TASK, kind: 'perf', config: { dataset: 'workload_trace', number: [10] } })
    render(<Runner />)
    await click('View A')
    expect(screen.getByText('Replay request limit').nextElementSibling).toHaveTextContent('10')
  })
  it('shows the saved execution settings in Chinese', async () => {
    localStorage.setItem('evalscope-locale', 'zh')
    vi.mocked(getTask).mockResolvedValue({ ...TASK, config: {
      model_id: 'result-A', sandbox_engine: 'e2b', e2b_provider: 'aliyun',
      agent_mode: 'native', agent_max_steps: 8, judge_strategy: 'auto', judge_models: ['judge-A'],
    } })
    render(<Runner />)
    await click('View A')
    for (const label of ['结果目录名', 'result-A', 'Agent Sandbox', '内置智能体（native）', '8', '自动判断', 'judge-A']) {
      expect(screen.getByText(label)).toBeInTheDocument()
    }
  })
  it('limits the displayed agent steps to benchmarks that use them', async () => {
    vi.mocked(getTask).mockResolvedValue({ ...TASK, config: {
      datasets: ['gsm8k', 'agentharm'], agent_mode: 'native', agent_max_steps: { agentharm: 20 },
    } })
    render(<Runner />)
    await click('View A')
    expect(screen.getByText('agentharm · 20')).toBeInTheDocument()
  })
  it('uses the selected task identity', async () => {
    render(<Runner />)
    await click('View A')
    expect(screen.getByRole('heading', { name: 'server-A' })).toBeInTheDocument()
    expect(screen.getByText('Running 10%')).toBeInTheDocument()
    expect(screen.getByText('ID: eval_A')).toBeInTheDocument()
    expect(screen.getByText(/Endpoint: host:8000/)).toBeInTheDocument()
    await click('View B')
    expect(screen.getByText('ID: eval_B')).toBeInTheDocument()
  })
  it('keeps clipboard feedback specific to the copied field and formats the start time', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal('navigator', { ...navigator, clipboard: { writeText } })
    vi.mocked(getTask).mockResolvedValue({ ...TASK, started_at: '2026-10-22T16:31:00.138643' })
    try {
      render(<Runner />)
      await click('View A')
      await click('Copy: host:8000')
      expect(writeText).toHaveBeenCalledWith('host:8000')
      expect(screen.getByRole('button', { name: 'Copy: host:8000' })).toHaveTextContent('Copied')
      expect(screen.getByLabelText('Copy: eval_A')).toHaveTextContent(/^Copy$/)
      expect(screen.getByText('2026-10-22 16:31:00')).toBeInTheDocument()
    } finally { vi.unstubAllGlobals() }
  })
  it('selects and monitors a task when browser storage is blocked', async () => {
    const storage = vi.spyOn(window, 'sessionStorage', 'get').mockImplementation(() => { throw new DOMException('blocked') })
    try {
      render(<Runner />)
      await click('View A')
      expect(screen.getByText('Running 10%')).toBeInTheDocument()
      await click('Stop')
      expect(screen.getByText('Stopped')).toBeInTheDocument()
    } finally { storage.mockRestore() }
  })
  it('does not show stopped or stop polling after a failed stop', async () => {
    render(<Runner stopTask={vi.fn().mockRejectedValue(new Error('network'))} />)
    await click('View A')
    await click('Stop')
    expect(screen.queryByText('Stopped')).not.toBeInTheDocument()
    expect(screen.getByText(/Stop was not confirmed/)).toBeInTheDocument()
    await act(async () => { await vi.advanceTimersByTimeAsync(5000) })
    expect(getTask).toHaveBeenCalledTimes(2)
  })
  it('shows stopping while the request is pending', async () => {
    let finish!: () => void
    const stopTask = vi.fn().mockImplementation(() => new Promise<void>((resolve) => { finish = resolve }))
    render(<Runner stopTask={stopTask} />)
    await click('View A'); await click('Stop')
    expect(screen.getByRole('button', { name: 'Stopping…' })).toBeDisabled()
    await act(async () => { finish() })
    expect(screen.getByText('Stopped')).toBeInTheDocument()
  })
  it('discards late status, logs and stop responses after selecting B', async () => {
    let status!: (value: ActiveTaskInfo) => void
    let log!: (value: typeof LOG) => void
    let stop!: () => void
    vi.mocked(getTask).mockResolvedValueOnce(TASK).mockImplementationOnce(() => new Promise((resolve) => { status = resolve }))
    const getLog = vi.fn().mockImplementationOnce(() => new Promise((resolve) => { log = resolve })).mockResolvedValue(LOG)
    render(<Runner getLog={getLog} stopTask={vi.fn().mockImplementation(() => new Promise<void>((resolve) => { stop = resolve }))} />)
    await click('View A'); await click('Stop')
    await act(async () => { await vi.advanceTimersByTimeAsync(5000) })
    await click('View B')
    await act(async () => { status({ ...TASK, status: 'completed' }); log({ ...LOG, text: 'Old log' }); stop() })
    expect(screen.getByText('ID: eval_B')).toBeInTheDocument()
    expect(screen.getByText('Running 10%')).toBeInTheDocument()
    expect(screen.queryByText('Stopped')).not.toBeInTheDocument()
    expect(screen.queryByText('Old log')).not.toBeInTheDocument()
  })
  it('does not mark a 100 percent active task as completed', async () => {
    vi.mocked(getTask).mockResolvedValue({ ...TASK, percent: 100, status: 'finalizing' })
    render(<Runner />); await click('View A')
    expect(screen.getByText('Finalizing report 100%')).toBeInTheDocument()
    expect(screen.queryByText('Completed')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Stop' })).toBeEnabled()
  })
  it('renders unknown progress without falsely showing zero', async () => {
    vi.mocked(getTask).mockResolvedValue({ ...TASK, percent: null, status: 'preparing' })
    render(<Runner />); await click('View A')
    expect(screen.getByText('Preparing')).toBeInTheDocument()
    expect(screen.queryByText(/0%/)).not.toBeInTheDocument()
    expect(screen.queryByRole('progressbar')).not.toBeInTheDocument()
  })
  it.each(['completed', 'error', 'unknown'] as const)('restores authoritative %s', async (status) => {
    vi.mocked(getTask).mockResolvedValue({ ...TASK, status, report_url: status === 'completed' ? '/reports/run/model' : null })
    await act(async () => { render(<Runner selectedTaskId="eval_A" />) })
    if (status === 'completed') expect(screen.getByRole('link', { name: 'View report' })).toHaveAttribute('href', '/reports/run/model')
    if (status === 'error') expect(screen.getByText('Task failed. See the task log for details.')).toBeInTheDocument()
    if (status === 'unknown') expect(screen.getByText('Running state unknown')).toBeInTheDocument()
  })
  it('classifies missing tasks by HTTP status rather than error wording', async () => {
    vi.mocked(getTask).mockRejectedValueOnce(new DomainError('http-4xx', 'Different server wording', 404))
    render(<Runner />)
    await click('View A')
    expect(screen.getByText(/This task is not available yet/)).toBeInTheDocument()
    expect(screen.queryByText(/Cannot reach the task service/)).not.toBeInTheDocument()
  })
  it('reports a connection problem and recovers on retry', async () => {
    vi.mocked(getTask).mockRejectedValueOnce(new Error('network'))
    render(<Runner />); await click('View A')
    expect(screen.getByText(/Cannot reach the task service/)).toBeInTheDocument()
    await click('Retry')
    expect(screen.queryByText(/Cannot reach the task service/)).not.toBeInTheDocument()
    expect(screen.getByText('Running 10%')).toBeInTheDocument()
  })
  it('localizes restored terminal outcomes', async () => {
    localStorage.setItem('evalscope-locale', 'zh')
    vi.mocked(getTask).mockResolvedValue({ ...TASK, status: 'error' })
    await act(async () => { render(<Runner selectedTaskId="eval_A" />) })
    expect(screen.getByText('任务失败，详情见任务日志。')).toBeInTheDocument()
  })
})

it('keeps monitoring when the submit transport outcome is uncertain', async () => {
  render(<Runner selectedTaskId="eval_A" submission="unconfirmed" />)
  await act(async () => {})
  expect(screen.getByText(/Submission could not be confirmed/)).toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'Stop' })).toBeInTheDocument()
})

it('drains every log page when restoring a finished task', async () => {
  vi.mocked(getTask).mockResolvedValue({ ...TASK, status: 'error' })
  const getLog = vi.fn()
    .mockResolvedValueOnce({ text: 'First page\n', head_line: 0, tail_line: 500, total_lines: 501 })
    .mockResolvedValue({ text: 'Final traceback\n', head_line: 500, tail_line: 501, total_lines: 501 })
  await act(async () => { render(<Runner selectedTaskId="eval_A" getLog={getLog} />) })
  await act(async () => { await vi.advanceTimersByTimeAsync(10000) })
  expect(screen.getByText(/Final traceback/)).toBeInTheDocument()
  expect(getLog).toHaveBeenLastCalledWith('eval_A', 500)
})

it('reads the log tail after a running task fails', async () => {
  vi.mocked(getTask).mockResolvedValueOnce(TASK).mockResolvedValue({ ...TASK, status: 'error' })
  const getLog = vi.fn()
    .mockResolvedValueOnce({ text: 'Started\n', head_line: 0, tail_line: 1, total_lines: 1 })
    .mockResolvedValue({ text: 'Final traceback\n', head_line: 1, tail_line: 2, total_lines: 2 })
  render(<Runner getLog={getLog} />)
  await click('View A')
  await act(async () => { await vi.advanceTimersByTimeAsync(10000) })
  expect(screen.getByText(/Final traceback/)).toBeInTheDocument()
})

it('stops status polling after completion even when no report was produced', async () => {
  vi.mocked(getTask).mockResolvedValue({ ...TASK, status: 'completed' })
  render(<Runner />)
  await click('View A')
  await act(async () => { await vi.advanceTimersByTimeAsync(15000) })
  expect(getTask).toHaveBeenCalledTimes(1)
})
