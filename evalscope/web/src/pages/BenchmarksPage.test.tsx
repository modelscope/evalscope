// Benchmark catalog page.
//
// It loads the benchmark list once, normalises each entry's optional fields, and
// filters the grid by a debounced search. `listBenchmarks` is mocked so the page
// resolves a fixed catalog; these pin the load path, the search filter and the
// failure surface (a rejected load must not read as "no benchmarks match").

import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom'

import { LocaleProvider } from '@/contexts/LocaleContext'
import type { BenchmarkEntry } from '@/api/types'

vi.mock('@/api/eval', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/api/eval')>()),
  listBenchmarks: vi.fn(),
}))

import * as evalApi from '@/api/eval'
import BenchmarksPage from './BenchmarksPage'

function entry(name: string, prettyName: string): BenchmarkEntry {
  return {
    name,
    pretty_name: prettyName,
    tags: [],
    category: 'llm',
    subset_list: [],
    total_samples: 10,
    few_shot_num: 0,
    dataset_id: name,
    paper_url: null,
    metrics: ['accuracy'],
    meta: {},
    description: {},
  }
}

const CATALOG = { text: [entry('gsm8k', 'GSM8K'), entry('arc', 'ARC Challenge')] }

async function settle(): Promise<void> {
  for (let i = 0; i < 8; i++) {
    await act(async () => { await Promise.resolve() })
  }
}

function Destination() {
  return <output data-testid="task">{JSON.stringify(useLocation().state)}</output>
}

async function renderBenchmarks(): Promise<void> {
  render(
    <LocaleProvider>
      <MemoryRouter initialEntries={['/benchmarks']}>
        <Routes>
          <Route path="/benchmarks" element={<BenchmarksPage />} />
          <Route path="/tasks" element={<Destination />} />
        </Routes>
      </MemoryRouter>
    </LocaleProvider>,
  )
  await settle()
}

afterEach(() => {
  cleanup()
  localStorage.clear()
  vi.clearAllMocks()
})

describe('BenchmarksPage', () => {
  async function showBudget(catalog = CATALOG) {
    vi.mocked(evalApi.listBenchmarks).mockResolvedValue(catalog)
    await renderBenchmarks()
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Cost estimate' }))
      await import('@/components/benchmarks/CostEstimator')
    })
    await settle()
  }

  it('keeps hidden selections through search and view switches, then transfers only task parameters', async () => {
    await showBudget()
    fireEvent.click(screen.getByLabelText('Select gsm8k'))
    fireEvent.change(screen.getByPlaceholderText(/search/i), { target: { value: 'arc' } })
    await act(async () => { await vi.advanceTimersByTimeAsync(350) })
    fireEvent.click(screen.getByLabelText('Select filtered'))
    fireEvent.click(screen.getByText('Browse'))
    expect(screen.getByText('ARC Challenge')).toBeVisible()
    fireEvent.click(screen.getByText('Cost estimate'))
    fireEvent.change(screen.getByLabelText('Repeats'), { target: { value: '3' } })
    expect(screen.getByText(/2 selected · 60 samples/)).toBeVisible()
    fireEvent.click(screen.getByText('Configure task'))
    expect(JSON.parse(screen.getByTestId('task').textContent!)).toEqual({
      budget: { datasets: 'gsm8k,arc', limitMode: 'all', limit: '', repeats: 3 },
    })
  })

  it('distinguishes unavailable costs from free runs and sorts by visible name', async () => {
    await showBudget({ text: [entry('new', 'A new test'), entry('arc', 'Z challenge')] })
    fireEvent.click(screen.getByLabelText('Select new'))
    expect(screen.getByRole('status')).toHaveTextContent('1 incomplete')
    expect(screen.queryByText('¥0.00')).toBeNull()
    expect(screen.getByText('Export CSV')).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: 'Benchmark' }))
    expect(screen.getAllByRole('row')[1]).toHaveTextContent('Z challenge')
    fireEvent.click(screen.getByLabelText('Select arc'))
    expect(screen.getByText('1 of 2 selected benchmarks included')).toBeVisible()
  })

  it('separates stored prices by currency and lets a row use its own token assumptions', async () => {
    await showBudget()
    fireEvent.click(screen.getByLabelText('Edit rates'))
    fireEvent.change(screen.getByLabelText('Output'), { target: { value: '0' } })
    fireEvent.change(screen.getByLabelText('Preset name'), { target: { value: 'My rate' } })
    fireEvent.click(screen.getByText('Save preset'))
    fireEvent.click(screen.getByText('$ USD'))
    expect(screen.getByLabelText('Output')).toHaveValue(0.6)
    expect(screen.queryByText('My rate')).toBeNull()
    cleanup()
    await showBudget()
    fireEvent.change(screen.getByLabelText('Price preset'), { target: { value: 'saved:My rate' } })
    fireEvent.click(screen.getByLabelText('Edit rates'))
    expect(screen.getByLabelText('Output')).toHaveValue(0)
    fireEvent.click(screen.getByLabelText('Adjust arc'))
    fireEvent.change(screen.getByLabelText('Output / sample'), { target: { value: '500' } })
    fireEvent.click(screen.getByRole('switch', { name: 'Thinking' }))
    expect(screen.getByLabelText('Output / sample')).toHaveValue(8)
    fireEvent.click(screen.getByRole('switch', { name: 'Thinking' }))
    expect(screen.getByLabelText('Output / sample')).toHaveValue(500)
    fireEvent.click(screen.getByText('Reset row'))
    expect(screen.getByLabelText('Output / sample')).toHaveValue(480)
  })

  it('loads a complete starter set and recalculates when editing or replacing it', async () => {
    const names = ['arc', 'cmath', 'ceval', 'ifeval', 'gsm8k', 'truthful_qa', 'aime26', 'gpqa_diamond', 'math_500']
    vi.mocked(evalApi.listBenchmarks).mockResolvedValue({ text: names.map(name => entry(name, name)) })
    await renderBenchmarks()
    await act(async () => {
      fireEvent.click(screen.getByText('Cost estimate'))
      await import('@/components/benchmarks/CostEstimator')
    })
    await settle()
    expect(screen.getByText('6 / 9 selected')).toBeVisible()
    expect(screen.getByLabelText('Select filtered')).toHaveAttribute('aria-checked', 'mixed')
    fireEvent.change(screen.getByLabelText('Output per sample for arc'), { target: { value: '1000100' } })
    expect(screen.getByText('Model output ¥40.33')).toBeVisible()
    fireEvent.change(screen.getByLabelText('Collections'), { target: { value: 'extended' } })
    expect(screen.getByText('9 / 9 selected')).toBeVisible()
    fireEvent.click(screen.getByText('Clear'))
    expect(screen.getByText('Configure task')).toBeDisabled()
    expect(screen.getByText('Export CSV')).toBeDisabled()
  })

  it('lists every benchmark the catalog returns', async () => {
    vi.mocked(evalApi.listBenchmarks).mockResolvedValue(CATALOG)
    await renderBenchmarks()

    expect(screen.getByText('GSM8K')).toBeInTheDocument()
    expect(screen.getByText('ARC Challenge')).toBeInTheDocument()
  })

  it('shows LLM badges for text benchmarks', async () => {
    vi.mocked(evalApi.listBenchmarks).mockResolvedValue(CATALOG)
    await renderBenchmarks()

    expect(screen.getAllByText('LLM')).toHaveLength(2)
  })

  it('shows the LLM badge in a text benchmark detail', async () => {
    vi.mocked(evalApi.listBenchmarks).mockResolvedValue(CATALOG)
    await renderBenchmarks()

    const trigger = screen.getByRole('button', { name: 'GSM8K' })
    const card = within(trigger.closest('article')!)
    expect(card.getByText('gsm8k')).toBeVisible()
    expect(card.getByText('accuracy')).toBeVisible()
    trigger.focus()
    fireEvent.click(trigger)
    expect(within(screen.getByRole('dialog')).getByText('LLM')).toBeInTheDocument()
    expect(screen.getByLabelText('Close benchmark details')).toHaveFocus()
    fireEvent.keyDown(document, { key: 'Escape' })
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(trigger).toHaveFocus()
  })

  it('filters the grid by the debounced search', async () => {
    vi.mocked(evalApi.listBenchmarks).mockResolvedValue(CATALOG)
    await renderBenchmarks()

    // The search is debounced by 300 ms (timers are faked globally by setup.ts).
    fireEvent.change(screen.getByPlaceholderText(/search/i), { target: { value: 'gsm' } })
    await act(async () => { await vi.advanceTimersByTimeAsync(350) })

    expect(screen.getByText('GSM8K')).toBeInTheDocument()
    expect(screen.queryByText('ARC Challenge')).not.toBeInTheDocument()
  })

  it('surfaces a load failure rather than an empty catalog', async () => {
    vi.mocked(evalApi.listBenchmarks).mockRejectedValue(new Error('catalog down'))
    await renderBenchmarks()

    expect(screen.getByText(/catalog down/i)).toBeInTheDocument()
  })
})
