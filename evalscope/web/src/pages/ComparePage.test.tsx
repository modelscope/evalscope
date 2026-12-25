import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router-dom'

import { loadFixture } from '@/test/loadFixture'
import { getPredictions } from '@/api/reports'
import type { LoadReportResponse, PredictionsResponse, ReportData } from '@/api/types'
import { LocaleProvider } from '@/contexts/LocaleContext'
import { ThemeProvider } from '@/contexts/ThemeContext'

const useScanMock = vi.hoisted(() => vi.fn())
const useReportCacheMock = vi.hoisted(() => vi.fn())

vi.mock('@/api/reports', async (original) => ({
  ...(await original<typeof import('@/api/reports')>()),
  getPredictions: vi.fn(),
}))

vi.mock('@/contexts/ReportsContext', () => ({
  useScan: useScanMock,
  useReportCache: useReportCacheMock,
}))

vi.mock('@/components/charts/PlotlyChart', () => ({
  default: ({ src, title, action }: { src: string; title?: string; action?: ReactNode }) => (
    <div data-testid="comparison-chart" data-src={src}>{title}{action}</div>
  ),
}))

vi.mock('@/components/chat/ChatView', () => ({
  default: () => <div>Prediction</div>,
}))

import ComparePage from './ComparePage'

const runNames = [
  '20260811_144944/Qwen3-Max-Instruct',
  '20260811_143817/Qwen3-235B-A22B-Thinking-2507',
  '20260811_141102/DeepSeek-R1-Distill-Qwen-32B',
  '20260811_140000/Llama-3.1-70B-Instruct',
]

function makeReport(
  runName: string,
  score: number,
  direction: 'higher_is_better' | 'lower_is_better' = 'higher_is_better',
): ReportData {
  const modelName = runName.split('/')[1]
  const identity = { name: direction === 'lower_is_better' ? 'wer' : 'accuracy', aggregation: 'mean', dimensions: {} }
  return {
    schema_version: 2,
    name: `${modelName}@gsm8k`,
    dataset_name: 'gsm8k',
    model_name: modelName,
    analysis: '',
    metrics: [{
      identity,
      num: 100,
      score,
      categories: [],
      semantics: {
        semantic_id: direction === 'lower_is_better' ? 'quality.wer.ratio' : 'quality.accuracy.ratio',
        metric_name: direction === 'lower_is_better' ? 'WER' : 'Accuracy',
        kind: 'quality',
        direction,
        value_range: { min: 0, max: 1 },
        display_kind: 'percent',
        display_multiplier: 100,
        display_unit: '%',
        display_precision: 1,
      },
    }],
    primary_metric_identity: identity,
  }
}

const reports = [0.8, 0.9, 0.7, 0.85].map((score, index) => ({
  ...makeReport(runNames[index], score),
  _reportRef: runNames[index],
}))

const reportCache = Object.fromEntries(
  reports.map((report) => [report._reportRef, {
    report_list: [report],
    datasets: ['gsm8k'],
    task_config: {},
  } satisfies LoadReportResponse]),
)

async function renderPage(refs: string[] = runNames) {
  const params = new URLSearchParams()
  for (const ref of refs) params.append('report', ref)
  params.set('root_path', 'outputs')
  const view = render(
    <MemoryRouter initialEntries={[`/compare?${params.toString()}`]}>
      <LocaleProvider>
        <ThemeProvider><ComparePage /></ThemeProvider>
      </LocaleProvider>
    </MemoryRouter>,
  )
  await act(async () => {
    await Promise.resolve()
  })
  return view
}

beforeEach(() => {
  localStorage.setItem('evalscope-locale', 'en')
  useScanMock.mockReturnValue({ rootPath: 'outputs', scanToken: 0, setRootPath: vi.fn(), triggerScan: vi.fn() })
  useReportCacheMock.mockReturnValue({
    loadMultiReports: vi.fn(async () => reports),
    loading: false,
    reportCache,
  })
})

afterEach(() => {
  cleanup()
  vi.mocked(getPredictions).mockReset()
  vi.clearAllMocks()
  localStorage.clear()
})

describe('ComparePage', () => {
  it('keeps every selected report in score comparison and always requests radar', async () => {
    await renderPage()

    expect(screen.getByRole('tab', { name: 'Score Comparison · 4 reports' })).toBeInTheDocument()
    const chart = screen.getByTestId('comparison-chart')
    const chartUrl = new URL(chart.getAttribute('data-src')!, 'http://localhost')
    expect(chartUrl.pathname.endsWith('/charts/radar')).toBe(true)
    expect(chartUrl.searchParams.getAll('report')).toEqual(runNames)
    expect(screen.queryByRole('columnheader', { name: 'Average' })).not.toBeInTheDocument()
  })

  it('lets users choose a separate maximum of three reports for prediction comparison', async () => {
    await renderPage()
    fireEvent.click(screen.getByRole('tab', { name: 'Prediction Comparison · choose up to 3' }))

    const controls = screen.getByTestId('prediction-controls')
    expect(controls).toContainElement(screen.getByLabelText('Select Dataset'))
    expect(controls).toContainElement(screen.getByText('Filter'))
    expect(screen.getByTestId('prediction-model-filters').children).toHaveLength(3)
    expect(screen.getAllByRole('group', { name: /^Filter: / })).toHaveLength(3)
    expect(screen.getByRole('button', { name: 'All' })).toHaveAttribute('aria-pressed', 'true')

    fireEvent.click(screen.getByRole('button', { name: 'Split' }))
    expect(screen.getByRole('button', { name: 'Split' })).toHaveAttribute('aria-pressed', 'true')
    fireEvent.click(screen.getAllByRole('button', { name: 'Above filter' })[0])
    expect(screen.getByRole('button', { name: 'Split' })).toHaveAttribute('aria-pressed', 'false')
    fireEvent.click(screen.getByRole('button', { name: 'All Below' }))
    expect(screen.getByRole('button', { name: 'All Below' })).toHaveAttribute('aria-pressed', 'true')
    screen.getAllByRole('button', { name: 'Below filter' }).forEach((button) => {
      expect(button).toHaveAttribute('aria-pressed', 'true')
    })

    const first = screen.getByRole('checkbox', { name: /Prediction Comparison: Qwen3-Max-Instruct/ })
    const fourth = screen.getByRole('checkbox', { name: /Prediction Comparison: Llama-3.1-70B-Instruct/ })
    const slotStyle = (checkbox: HTMLElement) => (
      checkbox.querySelector<HTMLElement>('span[aria-hidden="true"][style*="--compare-"]')?.getAttribute('style') ?? ''
    )
    expect(first).toHaveAttribute('aria-checked', 'true')
    expect(fourth).toBeDisabled()
    expect(slotStyle(first)).toContain('var(--compare-0-dot)')
    expect(slotStyle(fourth)).toBe('')

    fireEvent.click(first)
    expect(fourth).toBeEnabled()
    fireEvent.click(fourth)

    expect(first).toHaveAttribute('aria-checked', 'false')
    expect(fourth).toHaveAttribute('aria-checked', 'true')
    expect(slotStyle(first)).toBe('')
    expect(slotStyle(fourth)).toContain('var(--compare-2-dot)')
    expect(screen.getAllByRole('checkbox').filter((checkbox) => checkbox.getAttribute('aria-checked') === 'true')).toHaveLength(3)
  })

  it('switches to shared datasets and subsets and clears old predictions after a failed read', async () => {
    const dataset = (run: number, name: string, subsets: string[]) => {
      const report = makeReport(runNames[run], 1)
      report.dataset_name = name
      report.metrics[0].categories = [{
        name: ['default'], score: 1, num: 1,
        subsets: subsets.map(name => ({ name, score: 1, num: 1 })),
      }]
      return { ...report, _reportRef: runNames[run] }
    }
    const groups = runNames.map((_, i) => i < 2
      ? [dataset(i, 'gsm8k', ['test', 'main']), dataset(i, 'gpqa', ['default'])]
      : [dataset(i, 'gsm8k', ['main'])])
    useReportCacheMock.mockReturnValue({
      loadMultiReports: vi.fn(async () => groups.flat()),
      loading: false,
      reportCache: Object.fromEntries(groups.map((group, i) => [
        runNames[i], { report_list: group, datasets: group.map(r => r.dataset_name) },
      ])),
    })
    const read = vi.mocked(getPredictions)
    read.mockResolvedValue(loadFixture<PredictionsResponse>('predictions-tool-trace'))
    await renderPage()
    await act(async () => { fireEvent.click(screen.getByRole('tab', { name: /Prediction Comparison/ })) })
    expect(screen.getAllByText('Prediction')).toHaveLength(3)
    expect(screen.getByLabelText('Select Subset')).toHaveValue('main')
    fireEvent.click(screen.getByRole('tab', { name: /Score Comparison/ }))
    await act(async () => { fireEvent.click(screen.getByRole('tab', { name: /Prediction Comparison/ })) })
    expect(read).toHaveBeenCalledTimes(3)
    const third = screen.getByRole('checkbox', { name: /Prediction Comparison: DeepSeek/ })
    fireEvent.click(third)
    await act(async () => { fireEvent.change(screen.getByLabelText('Select Dataset'), { target: { value: 'gpqa' } }) })
    expect(screen.getAllByText('Prediction')).toHaveLength(2)
    expect(screen.getByLabelText('Select Subset')).toHaveValue('default')
    read.mockClear()
    read.mockRejectedValue(new Error('Predictions unavailable'))
    await act(async () => { fireEvent.click(third) })
    expect(screen.getByText('Predictions unavailable')).toBeVisible()
    expect(screen.getByLabelText('Select Dataset')).toHaveValue('gsm8k')
    expect(screen.getByLabelText('Select Subset')).toHaveValue('main')
    expect(read.mock.calls.map(([, , ds, subset]) => ds + '/' + subset)).toEqual(Array(3).fill('gsm8k/main'))
    expect(screen.queryByText('Prediction')).toBeNull()
  })

  it('shows full model labels and recomputes signed baseline deltas', async () => {
    await renderPage()

    const longLabel = 'Qwen3-235B-A22B-Thinking-2507 · gsm8k'
    expect(screen.getAllByTitle(longLabel).length).toBeGreaterThan(0)
    expect(screen.getAllByText('1 better · 0 tied · 0 worse')).toHaveLength(2)
    const positiveDelta = screen.getAllByText('+10 pp')[0]
    expect(positiveDelta.closest('td')?.getAttribute('style')).toContain('var(--success)')
    expect(screen.getByText('Baseline mode')).toBeInTheDocument()
    expect(screen.getByLabelText('Higher is better')).toBeInTheDocument()

    fireEvent.change(screen.getByLabelText('Baseline'), { target: { value: runNames[1] } })
    expect(screen.getAllByText('0 better · 0 tied · 1 worse')).toHaveLength(3)
    expect(screen.getAllByText('-10 pp').length).toBeGreaterThan(0)

    fireEvent.click(screen.getByRole('button', { name: 'Absolute' }))
    expect(screen.getByLabelText('Baseline')).toBeDisabled()
    expect(screen.queryByText(/better ·/)).toBeNull()
  })

  it('colors a lower-is-better decrease as an improvement', async () => {
    const lowerReports = [0.8, 0.7, 0.9, 0.75].map((score, index) => ({
      ...makeReport(runNames[index], score, 'lower_is_better'),
      _reportRef: runNames[index],
    }))
    useReportCacheMock.mockReturnValue({
      loadMultiReports: vi.fn(async () => lowerReports),
      loading: false,
      reportCache: Object.fromEntries(lowerReports.map((report) => [report._reportRef, {
        report_list: [report],
        datasets: ['gsm8k'],
        task_config: {},
      }])),
    })

    await renderPage()

    const improvedDelta = screen.getAllByText('-10 pp')[0]
    expect(improvedDelta.closest('tr')).toHaveTextContent('1 better · 0 tied · 0 worse')
    expect(improvedDelta).toHaveClass('text-[var(--success)]')
    expect(improvedDelta.closest('td')?.getAttribute('style')).toContain('var(--success)')
  })

  it('separates different primary metrics for the same dataset', async () => {
    const mixedReports = [
      { ...makeReport(runNames[0], 0.8), _reportRef: runNames[0] },
      { ...makeReport(runNames[1], 0.9), _reportRef: runNames[1] },
      { ...makeReport(runNames[2], 0.2, 'lower_is_better'), _reportRef: runNames[2] },
      { ...makeReport(runNames[3], 0.1, 'lower_is_better'), _reportRef: runNames[3] },
    ]
    useReportCacheMock.mockReturnValue({
      loadMultiReports: vi.fn(async () => mixedReports),
      loading: false,
      reportCache: Object.fromEntries(mixedReports.map((report) => [report._reportRef, {
        report_list: [report],
        datasets: ['gsm8k'],
        task_config: {},
      }])),
    })

    await renderPage()

    expect(screen.getByRole('columnheader', { name: /gsm8k.*Accuracy ↑/ })).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: /gsm8k.*WER ↓/ })).toBeInTheDocument()
    expect(screen.getByText('20%')).toBeInTheDocument()
    expect(screen.getByText('10%')).toBeInTheDocument()
    expect(screen.getAllByText(/better ·/)).toHaveLength(1)
    expect(screen.queryByText(/80 pp/)).not.toBeInTheDocument()
    expect(screen.queryByText('0 pp')).not.toBeInTheDocument()
  })

  it('disables the HTML export when the score matrix has no rows', async () => {
    useReportCacheMock.mockReturnValue({ loadMultiReports: vi.fn(async () => []), loading: false, reportCache: {} })
    await renderPage()
    expect(screen.getByRole('button', { name: 'Export HTML' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Export radar HTML' })).toBeDisabled()
    expect(screen.getByText(/No comparable scores/)).toBeInTheDocument()
  })

  it('downloads only the requested radar and follows the current selection and theme', async ({ onTestFinished }) => {
    localStorage.setItem('evalscope-locale', 'zh')
    localStorage.setItem('evalscope-theme', 'light')
    const request = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => new Response('<html>radar</html>', {
      headers: { 'Content-Type': 'text/html', 'Content-Disposition': 'attachment; filename=evalscope-radar.html' },
    }))
    const create = vi.fn(() => 'blob:radar')
    const revoke = vi.fn()
    vi.stubGlobal('URL', class extends URL {
      static createObjectURL = create
      static revokeObjectURL = revoke
    })
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
      expect(this.download).toBe('evalscope-radar.html')
      expect(this.href).toBe('blob:radar')
    })
    onTestFinished(() => {
      request.mockRestore()
      click.mockRestore()
      vi.unstubAllGlobals()
    })
    await renderPage()
    expect(request).not.toHaveBeenCalled()
    for (const refs of [runNames, runNames.slice(1)]) {
      if (refs.length === 3) fireEvent.click(screen.getAllByRole('checkbox')[0])
      const button = screen.getByRole('button', { name: '导出雷达图 HTML' })
      await act(async () => { fireEvent.click(button) })
      const url = new URL(String(request.mock.lastCall![0]), 'http://localhost')
      expect(url.pathname).toBe('/api/v1/reports/charts/radar')
      expect(url.searchParams.getAll('report')).toEqual(refs)
      expect(Object.fromEntries(url.searchParams)).toMatchObject({
        root_path: 'outputs', offline: '1', theme: 'light', lang: 'zh',
      })
      expect(screen.getByTestId('comparison-chart').dataset.src).not.toContain('offline')
      expect(document.querySelector('a[download]')).toBeNull()
      act(() => vi.advanceTimersByTime(1000))
      expect(revoke).toHaveBeenLastCalledWith('blob:radar')
    }
    expect(click).toHaveBeenCalledTimes(2)
  })

  it('reports empty, failed and non-attachment responses without saving a file', async ({ onTestFinished }) => {
    const request = vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(new Response(null, { status: 422 }))
      .mockResolvedValueOnce(new Response(null, { status: 500 }))
      .mockResolvedValueOnce(new Response('online iframe', { headers: { 'Content-Type': 'text/html' } }))
      .mockRejectedValueOnce(new TypeError('Network error'))
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
    onTestFinished(() => {
      request.mockRestore()
      click.mockRestore()
    })
    await renderPage()
    const button = screen.getByRole('button', { name: 'Export radar HTML' })
    for (const message of [/No comparable scores/, /Could not export/, /Could not export/, /Could not export/]) {
      await act(async () => { fireEvent.click(button) })
      expect(screen.getByRole('alert')).toHaveTextContent(message)
      expect(button).toBeEnabled()
    }
    expect(click).not.toHaveBeenCalled()
  })

  it('cancels an unfinished download when the selected reports change', async ({ onTestFinished }) => {
    const request = vi.spyOn(globalThis, 'fetch').mockImplementation((_, init) => new Promise((_, reject) => {
      init?.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')))
    }))
    onTestFinished(() => { request.mockRestore() })
    await renderPage()
    fireEvent.click(screen.getByRole('button', { name: 'Export radar HTML' }))
    expect(screen.getByRole('button', { name: 'Exporting radar…' })).toBeDisabled()
    const signal = request.mock.lastCall![1]!.signal!
    expect(signal.aborted).toBe(false)
    await act(async () => { fireEvent.click(screen.getAllByRole('checkbox')[0]) })
    expect(signal.aborted).toBe(true)
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    const retry = screen.getByRole('button', { name: 'Export radar HTML' })
    fireEvent.click(retry)
    await act(async () => { await vi.advanceTimersByTimeAsync(30000) })
    expect(screen.getByRole('alert')).toHaveTextContent(/Could not export/)
    expect(retry).toBeEnabled()
  })

  it('downloads the visible scores after each baseline or mode change', async ({ onTestFinished }) => {
    const refs = ['run/A&B<lite>', ...runNames.slice(1, 3)]
    const data = refs.map((ref, index) => ({
      ...makeReport(ref, [0, 0.5, 0.3][index], index === 2 ? 'lower_is_better' : 'higher_is_better'),
      _reportRef: ref, dataset_pretty_name: 'Math & <Logic>',
    }))
    useReportCacheMock.mockReturnValue({ loadMultiReports: vi.fn(async () => data), loading: false, reportCache: {} })
    localStorage.setItem('evalscope-locale', 'zh')
    localStorage.setItem('evalscope-theme', 'light')
    await renderPage(refs)

    const create = vi.fn<(blob: Blob) => string>(() => 'blob:score-matrix')
    const revoke = vi.fn()
    const originalURL = URL
    vi.stubGlobal('URL', class extends originalURL {
      static createObjectURL = create
      static revokeObjectURL = revoke
    })
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
      expect(this.download).toMatch(/^evalscope-score-comparison-\d{8}-\d{6}\.html$/)
      expect(this.href).toBe('blob:score-matrix')
      expect(this.isConnected).toBe(true)
    })
    onTestFinished(() => {
      click.mockRestore()
      vi.stubGlobal('URL', originalURL)
    })

    const button = screen.getByRole('button', { name: '导出 HTML' })
    expect(button).toBeEnabled()
    const table = screen.getByRole<HTMLTableElement>('table')
    const contents = (table: HTMLTableElement): string[][] => Array.from(table.rows, row =>
      Array.from(row.cells, cell => cell.textContent),
    )

    async function download(): Promise<Document> {
      fireEvent.click(button)
      expect(document.querySelector('a[download]')).toBeNull()
      const blob = create.mock.lastCall![0]
      expect(blob).toBeInstanceOf(Blob)
      expect(blob.type).toBe('text/html;charset=utf-8')
      act(() => vi.advanceTimersByTime(999))
      expect(revoke).toHaveBeenCalledTimes(create.mock.calls.length - 1)
      act(() => vi.advanceTimersByTime(1))
      expect(revoke).toHaveBeenLastCalledWith('blob:score-matrix')
      expect(revoke).toHaveBeenCalledTimes(create.mock.calls.length)
      const doc = new DOMParser().parseFromString(await blob.text(), 'text/html')
      expect(contents(doc.querySelector('table')!)).toEqual(contents(table))
      expect(doc.documentElement.lang).toBe('zh')
      expect(doc.documentElement.dataset.theme).toBe('light')
      return doc
    }

    const initial = await download()
    expect(initial.querySelector('tbody th')?.getAttribute('title')).toBe('A&B<lite> · gsm8k')
    expect(initial.querySelector('tbody th')?.textContent).toBe('A&B<lite>基准')
    expect(initial.querySelectorAll('tbody th')[1]?.getAttribute('title')).toBe('Qwen3-235B-A22B-Thinking-2507 · gsm8k')
    expect(initial.querySelectorAll('tbody th')[1]?.textContent).toBe('Qwen3-235B-A22B-Thinking-25071 优 · 0 平 · 0 劣')
    expect(initial.querySelector('thead')?.textContent).toContain('Math & <Logic>')
    expect(initial.querySelector('tbody td')?.textContent).toBe('0%基准')
    expect(initial.querySelectorAll('tbody td')[1].textContent).toBe('—')
    expect(initial.body.textContent).toContain('+50 pp')
    fireEvent.change(screen.getByLabelText('基准'), { target: { value: refs[1] } })
    const switched = await download()
    expect(switched.querySelector('tbody th')?.getAttribute('title')).toBe('A&B<lite> · gsm8k')
    expect(switched.querySelector('tbody th')?.textContent).toBe('A&B<lite>0 优 · 0 平 · 1 劣')
    expect(switched.body.textContent).toContain('-50 pp')
    fireEvent.click(screen.getByRole('button', { name: '绝对分数' }))
    const absolute = await download()
    expect(within(table.rows[1]).getByText('0%')).toHaveClass('text-[var(--text)]')
    expect(within(table.rows[1]).getByText('—')).toHaveClass('text-[var(--text-muted)]')
    expect(absolute.body.textContent).not.toMatch(/基准| pp|优 ·/)
    expect(absolute.querySelector('tbody td')?.textContent).toBe('0%')
    expect(click).toHaveBeenCalledTimes(3)
  })
})
