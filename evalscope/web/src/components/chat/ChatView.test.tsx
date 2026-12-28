import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import type { PredictionRow, PredictionsResponse } from '@/api/types'
import { LocaleProvider } from '@/contexts/LocaleContext'
import { loadFixture } from '@/test/loadFixture'
import ChatView from './ChatView'

const tracedPrediction = loadFixture<PredictionsResponse>('predictions-tool-trace').predictions[0]
const miniwobPrediction: PredictionRow = {
  ...tracedPrediction,
  Messages: [
    {
      id: 'browser-observation-0',
      role: 'user',
      content: [
        { type: 'text', text: 'Goal: Click OK\nStep: 0\nAccessibility tree:\n[1] button "OK"' },
        { type: 'image', image: '/tmp/miniwob/step-000.png' },
      ],
    },
    {
      id: 'model-response-0',
      role: 'assistant',
      content: 'I will click the OK button.',
      tool_calls: [
        {
          id: 'browser-call-0',
          function: 'browser_action',
          arguments: { action: 'click("1")' },
        },
      ],
    },
    {
      id: 'browser-tool-result-0',
      role: 'tool',
      content: 'Step: 1\nReward: 1.0\nDone: True',
      tool_call_id: 'browser-call-0',
      function: 'browser_action',
    },
    {
      id: 'browser-observation-1',
      role: 'user',
      content: [
        { type: 'image', image: '/tmp/miniwob/step-001.png' },
      ],
      tool_call_id: ['browser-call-0'],
    },
  ],
  AgentTrace: {
    strategy: 'function_calling',
    environment: 'browsergym',
    max_steps: 10,
    events: [
      {
        step: 0,
        timestamp: 1_700_000_000,
        type: 'env_reset',
        message_id: 'browser-observation-0',
        latency_ms: 120,
        payload: {
          backend: 'browsergym',
          reward: 0,
          done: false,
          screenshot_path: '/tmp/miniwob/step-000.png',
        },
      },
      {
        step: 0,
        timestamp: 1_700_000_001,
        type: 'model_generate',
        message_id: 'model-response-0',
        latency_ms: 500,
        payload: {},
      },
      {
        step: 0,
        timestamp: 1_700_000_002,
        type: 'tool_call',
        message_id: 'model-response-0',
        payload: {
          name: 'browser_action',
          arguments: { action: 'click("1")' },
          id: 'browser-call-0',
        },
      },
      {
        step: 0,
        timestamp: 1_700_000_003,
        type: 'tool_result',
        message_id: 'browser-tool-result-0',
        payload: {
          name: 'browser_action',
          id: 'browser-call-0',
          attachments: ['/tmp/miniwob/step-001.png'],
        },
      },
    ],
  },
}

function renderChatView(prediction: PredictionRow) {
  return render(
    <LocaleProvider>
      <ChatView prediction={prediction} />
    </LocaleProvider>,
  )
}

afterEach(cleanup)

describe('ChatView rendering modes', () => {
  it('pairs direct outputs by ID across steps, keeps orphaned evidence and never infers success', () => {
    const prediction = structuredClone(tracedPrediction)
    prediction.Messages = [{ id: 'initial', role: 'user', content: 'Find the file' }]
    prediction.AgentTrace = { max_steps: 10, strategy: 'direct', events: [
      { step: 1, timestamp: 1, type: 'tool_call', payload: { id: 'a', name: 'shell', command: 'ls' } },
      { step: 2, timestamp: 2, type: 'tool_call', payload: { id: 'b', name: 'shell', command: 'pwd' } },
      { step: 3, timestamp: 3, type: 'tool_result', payload: { tool_call_id: 'b', output: '/tmp', error: false } },
      { step: 4, timestamp: 4, type: 'tool_result', payload: { id: 'a', stderr: 'denied', exit_code: 2, error: true } },
      { step: 5, timestamp: 5, type: 'tool_call', payload: { id: 'c', name: 'unfinished' } },
      { step: 6, timestamp: 6, type: 'tool_result', payload: { id: 'orphan', output: 'partial', truncated: true } },
    ] }
    renderChatView(prediction)
    const cards = document.querySelectorAll('[data-tool-call]')
    expect(cards).toHaveLength(4)
    expect(cards[0]).toHaveTextContent(/Failed.*exit 2.*ls.*denied/)
    expect(cards[1]).toHaveTextContent(/Succeeded.*pwd.*[/]tmp/)
    expect(cards[2]).toHaveTextContent('No return recorded')
    expect(cards[3]).toHaveTextContent(/Status unknown.*partial.*Content truncated/)
    expect(screen.getAllByText('/tmp')).toHaveLength(1)
  })

  it('shows Bridge shell commands directly and keeps extra options visible', () => {
    const prediction = structuredClone(tracedPrediction)
    prediction.Messages = [{ id: 'initial', role: 'user', content: 'Inspect files' }]
    prediction.AgentTrace = { max_steps: 10, strategy: 'bridge', events: [
      { step: 1, timestamp: 1, type: 'tool_call', payload: { id: 'a', name: 'exec_command', arguments: { cmd: 'git status' } } },
      { step: 2, timestamp: 2, type: 'tool_call', payload: { id: 'b', name: 'bash', arguments: { command: 'ls', cwd: '/app' } } },
    ] }
    renderChatView(prediction)
    const cards = document.querySelectorAll('[data-tool-call]')
    expect(cards[0].querySelector('pre')?.textContent).toBe('git status')
    expect(cards[1]).toHaveTextContent('/app')
    expect(screen.getByRole('navigation', { name: 'Sample contents' })).toHaveAttribute('data-reader-toolbar')
    expect(screen.queryByRole('combobox', { name: 'Locate step' })).not.toBeInTheDocument()
  })

  it('shows one tool card and keeps an answer linked only by run_end', () => {
    const prediction = structuredClone(tracedPrediction)
    prediction.Messages = [
      { id: 'question-hidden', role: 'user', content: 'Calculate' },
      { id: 'answer-hidden', role: 'assistant', content: 'The answer is 42.' },
    ]
    prediction.AgentTrace = { max_steps: 10, strategy: 'direct', framework: 'codex', events: [
      { step: 0, timestamp: 0, type: 'run_start', payload: {} },
      { step: 1, timestamp: 1, type: 'tool_call', payload: { id: 'item_234', name: 'shell', command: 'echo 42' } },
      { step: 2, timestamp: 2, type: 'tool_result', payload: { id: 'item_234', output: '42', exit_code: 0, error: false } },
      { step: 3, timestamp: 3, type: 'env_exec', payload: { source: 'turn_usage' } },
      { step: 4, timestamp: 4, type: 'run_end', message_id: 'answer-hidden', payload: { returncode: 0 } },
    ] }
    const { container } = renderChatView(prediction)
    expect(container.querySelectorAll('[data-tool-call]')).toHaveLength(1)
    expect(screen.getAllByText('Tool Result')).toHaveLength(1)
    expect(screen.getByText('The answer is 42.')).toBeVisible()
    expect(screen.getAllByRole('button', { name: /^Step / })).toHaveLength(2)
    expect(container).not.toHaveTextContent(/Run Start|Run End|Tool Call|item_234|exit 0|question-hidden|answer-hidden/)
    expect(screen.queryByPlaceholderText('EVALSCOPE_TRACE_TOKEN')).not.toBeInTheDocument()
  })

  it('keeps failed tool exits and timeouts visible', () => {
    const prediction = structuredClone(tracedPrediction)
    prediction.Messages = [{ role: 'user', content: 'Inspect files' }]
    prediction.AgentTrace = { max_steps: 10, events: [
      { step: 1, timestamp: 1, type: 'tool_call', payload: { id: 'a', name: 'shell', command: 'ls' } },
      { step: 1, timestamp: 2, type: 'tool_result', payload: { id: 'a', exit_code: 2 } },
      { step: 2, timestamp: 3, type: 'run_end', payload: { timed_out: true } },
    ] }
    renderChatView(prediction)
    expect(screen.getByText('exit 2')).toBeVisible()
    expect(screen.getByText('Execution timed out')).toBeVisible()
  })

  it('renders one shared observation for a Terminus command batch', () => {
    const prediction = structuredClone(tracedPrediction)
    prediction.Messages = [{ id: 'initial', role: 'user', content: 'Run commands' }]
    prediction.AgentTrace = { framework: 'terminus-2', max_steps: 2, events: [
      { step: 1, timestamp: 1, type: 'tool_call', payload: { id: 'a', arguments: { keystrokes: 'ls' } } },
      { step: 1, timestamp: 1, type: 'tool_call', payload: { id: 'b', arguments: { keystrokes: 'pwd' } } },
      { step: 1, timestamp: 2, type: 'tool_result', payload: { id: 'b', output: 'terminal response' } },
    ] }
    renderChatView(prediction)
    expect(document.querySelectorAll('[data-tool-call]')).toHaveLength(1)
    expect(document.querySelector('[data-tool-call]')).toHaveTextContent(/shared output.*ls pwd.*terminal response/)
    expect(screen.queryByText('No return recorded')).toBeNull()
  })

  it('keeps full event payloads available beyond timeline previews', () => {
    const prediction = structuredClone(tracedPrediction)
    prediction.AgentTrace!.events[0].payload.raw_stdout = 'x'.repeat(1200) + 'trace tail retained'
    renderChatView(prediction)
    const disclosure = screen.getByRole('button', { name: 'Full Trace (JSON)' })
    expect(disclosure).toHaveAttribute('aria-expanded', 'false')
    expect(document.body.textContent).not.toContain('trace tail retained')
    fireEvent.click(disclosure)
    expect(document.body.textContent).toContain('trace tail retained')
  })

  it('keeps agent traces in the step-by-step chat timeline', () => {
    renderChatView(tracedPrediction)

    expect(screen.getAllByText('Let me calculate the total cost and the change.').length).toBeGreaterThan(0)
    expect(screen.getAllByRole('button', { name: /calculator/ }).length).toBeGreaterThan(0)
    expect(screen.getByText('The customer receives 29 dollars in change.')).toBeInTheDocument()
  })

  it('shows model, message ID and performance without opening a disclosure in the embedded reader', () => {
    const prediction: PredictionRow = {
      ...tracedPrediction, AgentTrace: null,
      Messages: [{ role: 'assistant', model: 'chat-model', id: 'answer-123', content: 'The answer is 42.',
        perf_metrics: { latency: 2, ttft: 0.25, tpot: 0.02, input_tokens: 24, output_tokens: 6 } }],
    }
    render(<LocaleProvider><ChatView prediction={prediction} navigation="toolbar" /></LocaleProvider>)
    for (const label of ['chat-model', 'answer-123', 'in 24', 'out 6', /^TTFT/, /^TPOT/, 'Evaluation Result']) {
      expect(screen.getByText(label)).toBeVisible()
    }
    expect(screen.queryByText('Record details')).not.toBeInTheDocument()
  })

  it('labels a terminal error without an assistant turn on a short trace', () => {
    const prediction = structuredClone(miniwobPrediction)
    prediction.AgentTrace!.events.push({
      type: 'error', step: 1, timestamp: 1_700_000_003, payload: { message: 'max_steps_exceeded' },
    })
    renderChatView(prediction)
    expect(screen.getByRole('navigation', { name: 'Sample contents' })).not.toHaveTextContent('Step 1')
    expect(screen.getByRole('button', { name: 'Step 1 Error', pressed: false })).toBeVisible()
    expect(screen.getByText('Maximum steps exceeded')).toBeVisible()
  })

  it('renders BrowserGym reset observations and screenshots in the traced timeline', () => {
    const { container } = renderChatView(miniwobPrediction)

    const step = screen.getByRole('button', { name: 'Step 0 browser_action' })
    expect(step).toHaveTextContent('Environment Reset')
    expect(step).not.toHaveTextContent('Tool Result')
    expect(screen.getByText(/Reward: 1.0/)).toBeVisible()
    fireEvent.click(step)
    expect(step).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByText(/Reward: 1.0/)).toBeVisible()
    const observation = screen.getByText(/Goal: Click OK/)
    const modelResponse = screen.getByText('I will click the OK button.')
    expect(observation.compareDocumentPosition(modelResponse) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(screen.getAllByText('Environment Observation')).toHaveLength(2)
    expect(screen.queryByText('User')).not.toBeInTheDocument()
    const images = container.querySelectorAll('img')
    expect(images).toHaveLength(2)
    expect(images[0]).toHaveAttribute(
      'src',
      '/api/v1/reports/media/file?path=%2Ftmp%2Fminiwob%2Fstep-000.png',
    )
    expect(images[1]).toHaveAttribute(
      'src',
      '/api/v1/reports/media/file?path=%2Ftmp%2Fminiwob%2Fstep-001.png',
    )
    for (const label of screen.getAllByText('Environment Observation')) {
      expect(label.closest('[style*="--bubble-environment-bg"]')).not.toBeNull()
    }
  })

  it('renders structured messages as distinct chat rows without an agent trace', () => {
    renderChatView({ ...tracedPrediction, AgentTrace: null })

    expect(screen.getByText('You are a helpful math assistant. Use the calculator tool when arithmetic is required.')).toBeInTheDocument()
    expect(screen.getByText('A store sells notebooks at 3 dollars each. If a customer buys 7 notebooks and pays with a 50 dollar bill, how much change do they receive?')).toBeInTheDocument()
    expect(screen.getByText('The customer receives 29 dollars in change.')).toBeInTheDocument()
  })

  it('retains the legacy input/generated fallback when messages are absent', () => {
    const legacyPrediction: PredictionRow = {
      ...tracedPrediction,
      Input: 'Legacy user prompt',
      Generated: 'Legacy model response',
      Messages: null,
      AgentTrace: null,
    }

    renderChatView(legacyPrediction)

    expect(screen.getByText('Legacy user prompt')).toBeInTheDocument()
    expect(screen.getByText('Legacy model response')).toBeInTheDocument()
  })
})

it('keeps the question and answer ahead of the result and collapsed diagnostic details', () => {
  render(<LocaleProvider><ChatView
    prediction={{ ...tracedPrediction, Input: 'Question first', Generated: 'Answer second', Messages: null, AgentTrace: null }}
    diagnosis={{
      llm: null, llm_status: 'not_selected', sources: [], context_omitted: false, observed_types: [], invalid_evidence: 0, recorded_error: null, evidence_errors: [],
      key: { subset: 'default', index: 0 }, task_success: false, safety_violation: null,
      score_status: 'success', stop_reason: 'stop', needs_attention: true,
      findings: [],
    }}
  /></LocaleProvider>)
  const summary = screen.getByText(/Related evidence/)
  expect(screen.getByText('Answer second').compareDocumentPosition(summary) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  expect(summary.closest('details')).not.toHaveAttribute('open')
  fireEvent.click(summary)
  expect(screen.getByRole('region', { name: 'Sample analysis' })).toBeInTheDocument()
})

it('opens the proposal from the embedded toolbar and marks only its referenced message', () => {
  const diagnosis = {
    key: { subset: 'default', index: 0 }, task_success: false, safety_violation: null,
    score_status: 'success', stop_reason: null, needs_attention: true,
    findings: [], observed_types: [], invalid_evidence: 0, recorded_error: null, evidence_errors: [], llm_status: 'ok',
    context_omitted: false, sources: [{ id: 'm:1', text: 'Shared quotation', message_index: 1, step: null, excerpted: false, original_start: 0 }],
    llm: { failure_type: 'reasoning_error', secondary_types: [], attribution: 'model', root_cause_step: null,
      explanation: 'A candidate explanation.', confidence: 'medium', gold_suspect: false,
      evidence: [{ source_id: 'm:1', start: 0, end: 16, quote: 'Shared quotation' }] },
  } as import('@/api/types').SampleDiagnosis
  const { container } = render(<LocaleProvider><ChatView prediction={{ ...tracedPrediction, AgentTrace: null,
    Messages: [{ id: 'user-quote', role: 'user', content: 'Shared quotation' },
      { id: 'answer-quote', role: 'assistant', content: 'Shared quotation' }] }} diagnosis={diagnosis} navigation="toolbar" /></LocaleProvider>)
  expect(container.querySelectorAll('.prose mark')).toHaveLength(1)
  expect(container.querySelector('mark')).toHaveTextContent('Shared quotation')
  fireEvent.click(screen.getByRole('button', { name: 'Review model proposal' }))
  expect(screen.getByText('A candidate explanation.').closest('details')).toHaveAttribute('open')
})


it.each(['fallback', 'degraded'])('preserves usable %s scoring in the shared reader', (status) => {
  render(<LocaleProvider><ChatView prediction={tracedPrediction} diagnosis={{
    llm: null, llm_status: 'not_selected', sources: [], context_omitted: false, observed_types: [], invalid_evidence: 0, recorded_error: null, evidence_errors: [],
    key: { subset: 'default', index: 0 }, task_success: true, safety_violation: null,
    score_status: status, stop_reason: 'stop', needs_attention: false,
    findings: [], }} /></LocaleProvider>)
  expect(screen.getByRole('navigation', { name: 'Sample contents' })).toHaveTextContent('Task passed')
  expect(screen.queryByText('Score unavailable')).not.toBeInTheDocument()
})

it('uses a top step selector in the embedded reader while keeping the standalone outline', () => {
  const { container, rerender } = render(<LocaleProvider><ChatView prediction={tracedPrediction} navigation="toolbar" focusStep={1} /></LocaleProvider>)
  const picker = screen.getByRole('combobox', { name: 'Locate step' })
  expect(picker).toHaveValue('1')
  const options = [...picker.querySelectorAll('option')].filter(option => option.value !== '')
  expect(options.length).toBeGreaterThan(0)
  fireEvent.change(picker, { target: { value: options.at(-1)!.value } })
  expect(picker).toHaveValue(options.at(-1)!.value)
  expect(within(screen.getByRole('navigation', { name: 'Sample contents' })).queryByRole('button', { name: /^Step 1/ })).not.toBeInTheDocument()
  expect(container.querySelector('[data-reader-toolbar]')).toBeInTheDocument()
  rerender(<LocaleProvider><ChatView prediction={tracedPrediction} /></LocaleProvider>)
  expect(screen.queryByRole('combobox', { name: 'Locate step' })).not.toBeInTheDocument()
  expect(screen.getByRole('navigation', { name: 'Sample contents' }).querySelector('[aria-current="step"]')).toBeInTheDocument()
})

it('presents only the answer with native scoring details and no view threshold in a matched pair', () => {
  const prediction: PredictionRow = {
    ...tracedPrediction,
    AgentTrace: null,
    Messages: [{ role: 'user', content: 'Shared question' }, { role: 'assistant', content: 'Candidate response' }],
    Gold: 'Reference value',
    NScore: 1,
  }
  render(<LocaleProvider><ChatView navigation="answer" prediction={prediction} /></LocaleProvider>)
  expect(screen.queryByText('Shared question')).toBeNull()
  expect(screen.getByText('Candidate response')).toBeVisible()
  expect(screen.getByText('Reference value')).not.toBeVisible()
  fireEvent.click(screen.getByText('Reference and scoring details'))
  expect(screen.getByText('Reference value')).toBeVisible()
  expect(screen.queryByText(/Above filter/)).toBeNull()
})
