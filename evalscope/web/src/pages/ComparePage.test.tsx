import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'

import { loadFixture } from '@/test/loadFixture'
import { DomainError } from '@/api/errors'
import { compareReports, getPredictions, getSampleDiagnoses, runDiagnosis } from '@/api/reports'
import type { LoadReportResponse, PredictionsResponse, ReportData } from '@/api/types'
import { LocaleProvider } from '@/contexts/LocaleContext'
import { ThemeProvider } from '@/contexts/ThemeContext'

const useScanMock = vi.hoisted(() => vi.fn())
const useReportCacheMock = vi.hoisted(() => vi.fn())

vi.mock('@/api/reports', async (original) => ({
  ...(await original<typeof import('@/api/reports')>()),
  getPredictions: vi.fn(),
  compareReports: vi.fn(),
  getSampleDiagnoses: vi.fn(),
  runDiagnosis: vi.fn(),
}))

vi.mock('@/contexts/ReportsContext', () => ({
  useScan: useScanMock,
  useReportCache: useReportCacheMock,
}))

vi.mock('@/components/charts/PlotlyChart', () => ({
  default: ({ src, title }: { src: string; title?: string }) => (
    <div data-testid="comparison-chart" data-src={src}>{title}</div>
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
  vi.mocked(compareReports).mockReset()
  vi.mocked(getSampleDiagnoses).mockReset()
  vi.mocked(runDiagnosis).mockReset()
  vi.clearAllMocks()
  localStorage.clear()
})

describe('ComparePage', () => {
  it('keeps every selected report in score comparison and always requests radar', async () => {
    await renderPage()

    expect(screen.getByRole('tab', { name: 'Score Comparison' })).toBeInTheDocument()
    const chart = screen.getByTestId('comparison-chart')
    const chartUrl = new URL(chart.getAttribute('data-src')!, 'http://localhost')
    expect(chartUrl.pathname.endsWith('/charts/radar')).toBe(true)
    expect(chartUrl.searchParams.getAll('report')).toEqual(runNames)
    expect(screen.queryByRole('columnheader', { name: 'Average' })).not.toBeInTheDocument()
  })

  it('lets users choose a separate maximum of three reports for prediction comparison', async () => {
    await renderPage()
    fireEvent.click(screen.getByRole('tab', { name: 'Answer Comparison' }))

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

    const first = screen.getByRole('checkbox', { name: /Answer Comparison: Qwen3-Max-Instruct/ })
    const fourth = screen.getByRole('checkbox', { name: /Answer Comparison: Llama-3.1-70B-Instruct/ })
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
    await act(async () => { fireEvent.click(screen.getByRole('tab', { name: /Answer Comparison/ })) })
    expect(screen.getAllByText('Prediction')).toHaveLength(3)
    expect(screen.getByLabelText('Select Subset')).toHaveValue('main')
    fireEvent.click(screen.getByRole('tab', { name: /Score Comparison/ }))
    await act(async () => { fireEvent.click(screen.getByRole('tab', { name: /Answer Comparison/ })) })
    expect(read).toHaveBeenCalledTimes(3)
    const third = screen.getByRole('checkbox', { name: /Answer Comparison: DeepSeek/ })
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

  it('keeps a manually selected pair when a different report becomes the score baseline', async () => {
    await renderPage()
    const answers = screen.getByRole('tab', { name: 'Answer Comparison' })
    fireEvent.click(answers)
    fireEvent.click(screen.getByRole('checkbox', { name: /Answer Comparison: DeepSeek/ }))
    fireEvent.click(screen.getByRole('tab', { name: 'Score Comparison' }))
    fireEvent.change(screen.getByLabelText('Baseline'), { target: { value: runNames[2] } })
    fireEvent.click(answers)
    expect(screen.getByRole('checkbox', { name: /Answer Comparison: Qwen3-Max/ })).toBeChecked()
    expect(screen.getByRole('checkbox', { name: /Answer Comparison: DeepSeek/ })).not.toBeChecked()
  })

  it('loads native outcomes on demand, opens both original indices and clears them on baseline change', async () => {
    const change = { common: 1, excluded: 2, baseline_score: 1, candidate_score: 0, delta: -1 }
    const compare = vi.mocked(compareReports)
    compare.mockResolvedValue({
      diagnosis_status: 'missing', regression_samples: {},
      details: {
        observed: change, both_passed: [], both_failed: [],
        comparison: {
          ...change, benchmark: 'gsm8k', baseline_model: 'a', candidate_model: 'b', subsets: { main: change },
          fixed: [], regressed: [{ subset: 'main', baseline_index: 8, candidate_index: 1 }],
        },
      },
    })
    const [row] = loadFixture<PredictionsResponse>('predictions-tool-trace').predictions
    vi.mocked(getPredictions).mockImplementation(async (_root, _ref, _dataset, _subset, _signal, index) => ({
      predictions: [{ ...row, Index: String(index) }],
    }))
    await renderPage(runNames.slice(0, 2))
    expect(compare).not.toHaveBeenCalled()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: /Question changes/ })) })
    const regression = screen.getByRole('button', { name: /Newly incorrect/ })
    expect(compare).toHaveBeenCalledWith('outputs', expect.objectContaining({
      baseline: runNames[0], candidate: runNames[1], dataset: 'gsm8k',
    }), expect.any(AbortSignal))
    expect(regression).toHaveAttribute('aria-pressed', 'true')
    expect(getPredictions).toHaveBeenCalledTimes(2)
    expect(screen.queryByRole('button', { name: 'Generate basic analysis' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'View diagnosis' }))
    expect(screen.getByRole('link', { name: '#8' })).toHaveAttribute('href', expect.stringContaining('sample=8'))
    expect(screen.getByRole('link', { name: '#1' })).toHaveAttribute('href', expect.stringContaining('sample=1'))
    expect(screen.getByRole('button', { name: 'Generate basic analysis' })).toBeVisible()
    fireEvent.click(screen.getByRole('tab', { name: /Score Comparison/ }))
    fireEvent.change(screen.getByLabelText('Baseline'), { target: { value: runNames[1] } })
    await act(async () => { fireEvent.click(screen.getByRole('tab', { name: 'Answer Comparison' })) })
    expect(compare).toHaveBeenLastCalledWith('outputs', expect.objectContaining({
      baseline: runNames[1], candidate: runNames[0],
    }), expect.any(AbortSignal))
    expect(screen.queryByRole('button', { name: 'Generate basic analysis' })).toBeNull()
  })

  it('filters regressions by diagnostic evidence only after the user opens diagnosis', async () => {
    const change = { common: 2, excluded: 0, baseline_score: 1, candidate_score: 0, delta: -1 }
    vi.mocked(compareReports).mockResolvedValue({
      diagnosis_status: 'ready', regression_samples: { truncated: [1] },
      details: {
        observed: change, both_passed: [], both_failed: [],
        comparison: {
          ...change, benchmark: 'gsm8k', baseline_model: 'a', candidate_model: 'b', subsets: { main: change },
          fixed: [], regressed: [
            { subset: 'main', baseline_index: 1, candidate_index: 2 },
            { subset: 'main', baseline_index: 4, candidate_index: 9 },
          ],
        },
      },
    })
    const [row] = loadFixture<PredictionsResponse>('predictions-tool-trace').predictions
    vi.mocked(getPredictions).mockImplementation(async (_root, _ref, _dataset, _subset, _signal, index) => ({
      predictions: [{ ...row, Index: String(index) }],
    }))
    vi.mocked(getSampleDiagnoses).mockResolvedValue({ status: 'ready', items: [], total: 0, page: 1, page_size: 200 })
    await renderPage(runNames.slice(0, 2))
    await act(async () => { fireEvent.click(screen.getByRole('tab', { name: /Answer Comparison/ })) })
    expect(getSampleDiagnoses).not.toHaveBeenCalled()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'View diagnosis' })) })
    expect(getSampleDiagnoses).toHaveBeenCalledTimes(1)
    vi.mocked(runDiagnosis).mockResolvedValue({ status: 'ready' })
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Update basic analysis' })) })
    expect(getSampleDiagnoses).toHaveBeenCalledTimes(2)
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: /· 1$/ })) })
    expect(screen.getByRole('link', { name: '#9' })).toBeVisible()
    expect(screen.queryByRole('link', { name: '#2' })).toBeNull()
    expect(getSampleDiagnoses).toHaveBeenLastCalledWith('outputs', runNames[1], 'gsm8k',
      { subset_name: 'main', index: 9 }, 1, expect.any(AbortSignal))
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Hide diagnosis' })) })
    expect(screen.getByRole('link', { name: '#2' })).toBeVisible()
  })

  it('falls back to the score filters when a pair lacks verifiable outcomes', async () => {
    vi.mocked(compareReports).mockRejectedValue(new DomainError('http-4xx', 'Different scoring versions', 409))
    vi.mocked(getPredictions).mockResolvedValue(loadFixture<PredictionsResponse>('predictions-tool-trace'))
    const two = reports.slice(0, 2).map(report => ({
      ...report, metrics: [{ ...report.metrics[0], categories: [{
        name: ['default'], score: 1, num: 1, subsets: [{ name: 'main', score: 1, num: 1 }],
      }] }],
    }))
    useReportCacheMock.mockReturnValue({ loadMultiReports: vi.fn(async () => two), loading: false, reportCache })
    await renderPage(runNames.slice(0, 2))
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: /Question changes/ })) })
    expect(screen.getByRole('button', { name: 'Filter by score' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByText('Different scoring versions')).toBeInTheDocument()
    expect(screen.getAllByText('Prediction')).toHaveLength(2)
    expect(screen.queryByRole('button', { name: 'Newly incorrect' })).toBeNull()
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
