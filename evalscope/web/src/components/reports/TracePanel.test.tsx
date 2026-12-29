import { afterEach, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { LocaleProvider } from '@/contexts/LocaleContext'
import TracePanel from './TracePanel'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it('scores an explicit agent selection only after confirmation and forgets the token on unmount', async () => {
  vi.useRealTimers()
  const fetcher = vi.fn()
    .mockResolvedValueOnce(Response.json({ records: [{ key: 'record', source: 'otlp', trace_id: 'demo', spans: 2 }] }))
    .mockResolvedValueOnce(Response.json({ version: 'v1', nodes: [
      { kind: 'agent', id: 'a', name: 'root' }, { kind: 'agent', id: 'b', parent: 'a', name: 'worker' },
      { kind: 'tool', name: 'lookup', id: 's1', parent: 'b', success: true,
        data: { attributes: { 'input.value': 'query', 'output.value': 'matched' } } },
      { kind: 'tool', name: 'other', id: 's2', parent: 'a', success: false },
    ], agent_trace: { max_steps: 0, events: [
      { step: 1, type: 'tool_call', payload: { node_id: 's1', id: 's1', name: 'lookup', arguments: 'query' } },
      { step: 1, type: 'tool_result', payload: { node_id: 's1', id: 's1', output: 'matched', error: false } },
      { step: 2, type: 'tool_call', payload: { node_id: 's2', id: 's2', name: 'other' } },
    ] } }))
    .mockResolvedValueOnce(Response.json({ snapshot: 'immutable', reports: { recorded_agent: {
      metrics: [{ identity: { name: 'tool_coverage' }, score: 0.5 }],
    } } }))
  vi.stubGlobal('fetch', fetcher)
  const mount = () => render(<LocaleProvider><TracePanel /></LocaleProvider>)
  const first = mount()
  fireEvent.change(screen.getByPlaceholderText('EVALSCOPE_TRACE_TOKEN'), { target: { value: 'temporary' } })
  fireEvent.click(screen.getByText(/Load traces|加载轨迹/))
  fireEvent.click(await screen.findByText('demo'))
  fireEvent.change(await screen.findByRole('combobox'), { target: { value: 'b' } })
  expect(document.querySelectorAll('[data-tool-call]')).toHaveLength(1)
  expect(document.querySelector('[data-tool-call]')).toHaveTextContent(/lookup.*query.*matched/)
  expect(document.querySelector('[data-raw-trace]')).not.toHaveAttribute('open')
  expect(fetcher).toHaveBeenCalledTimes(2)
  fireEvent.click(screen.getByText(/Score selection|按选定范围评分/))
  await screen.findByText(/tool_coverage · 50%/)
  const [url, options] = fetcher.mock.calls[2]
  expect(url).toBe('/api/v1/traces/score')
  expect(JSON.parse(options.body).records[0]).toMatchObject({ key: 'record', version: 'v1', root: 'b' })
  expect(options.headers.Authorization).toBe('Bearer temporary')
  first.unmount()
  mount()
  expect(screen.getByPlaceholderText('EVALSCOPE_TRACE_TOKEN')).toHaveValue('')
})
