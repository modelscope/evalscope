import { describe, expect, it } from 'vitest'
import type { PredictionRow } from '@/api/types'
import { alignPredictions } from './predictions'

function row(Index: string, Input: string, overrides: Partial<PredictionRow> = {}): PredictionRow {
  return { Index, Input, Gold: 'A', Generated: 'A', Pred: 'A', NScore: 1, Score: {}, Metadata: {}, ...overrides }
}

function align(...reports: PredictionRow[][]) {
  return alignPredictions(reports.map((_, i) => String(i)), reports.map(predictions => ({ predictions })))
}

describe('alignPredictions', () => {
  it('keeps the first report order for samples shared by three differently ordered runs', () => {
    const a = row('0', 'A')
    const b = row('1', 'B')
    const c = row('2', 'C')
    const reports = align(
      [b, a, c],
      [{ ...c, Index: '0' }, { ...a, Index: '1' }, { ...b, Index: '2' }],
      [{ ...a, Index: '1' }, { ...b, Index: '0' }],
    )
    expect(reports.map(r => Object.values(r.models).map(p => p.Input))).toEqual([['B', 'B', 'B'], ['A', 'A', 'A']])
  })

  it('matches the original prompt across generated answers and subsequent agent turns', () => {
    const left = row('0', 'Question\nA', {
      Messages: [
        { role: 'user', id: 'left', content: 'Question' },
        { role: 'assistant', source: 'generate', content: 'A' },
      ],
    })
    const right = row('2', 'Question\nB\nFeedback', {
      Messages: [
        { role: 'user', id: 'right', content: 'Question' },
        { role: 'assistant', source: 'generate', content: 'B' },
        { role: 'user', content: 'Feedback' },
      ],
      Generated: 'B', Pred: 'B', NScore: 0,
    })
    expect(align([left], [right])).toEqual([{ models: { 0: left, 1: right } }])
  })

  it('uses trace events to separate unmarked agent responses from assistant demonstrations', () => {
    const trial = (index: string, question: string) => row(index, question + '\nRun ' + index, {
      Generated: 'file:///trials/' + index,
      Messages: [
        { role: 'user', content: 'Example' },
        { role: 'assistant', content: 'Example answer' },
        { role: 'user', id: 'task', content: question },
        { role: 'assistant', id: 'reply-' + index, content: 'Run ' + index },
        { role: 'tool', content: 'Result ' + index },
      ],
      AgentTrace: {
        max_steps: 5,
        events: [
          { type: 'env_exec', message_id: 'task', step: 0, timestamp: 0, payload: {} },
          { type: 'model_generate', message_id: 'reply-' + index, step: 1, timestamp: 1, payload: {} },
        ],
      },
    })
    const left = trial('0', 'Question')
    const right = trial('1', 'Question')
    expect(align([left], [right])).toEqual([{ models: { 0: left, 1: right } }])
    expect(align([left], [trial('0', 'Different question')])).toEqual([])
  })

  it('matches BFCL turns across random tool call IDs but keeps the full multi-turn question', () => {
    const trial = (id: string, next: string) => {
      const first = { role: 'user', content: 'Find flights' } as const
      const last = { role: 'user', content: next } as const
      return row('0', 'Find flights', {
        Metadata: { id: 'multi_turn_base_0', question: [[first], [last]], ground_truth: [] },
        Messages: [
          first,
          { role: 'assistant', content: '', tool_calls: [{ id, function: 'search', arguments: {} }] },
          last,
        ],
      })
    }
    const a = trial('call_ab12', 'Book one')
    const b = trial('call_cd34', 'Book one')
    expect(align([a], [b])).toHaveLength(1)
    expect(align([a], [trial('call_ab12', 'Cancel')])).toEqual([])
    expect(align([a], [{ ...b, Gold: 'B' }])).toEqual([])
  })

  it('does not let arbitrary metadata replace a different input', () => {
    const Metadata = { id: '0', question: [['Shared table']], prompt: 'Shared title' }
    expect(align([row('0', 'First question', { Metadata })], [row('0', 'Other question', { Metadata })])).toEqual([])
  })

  it('distinguishes tau-bench tasks with the same greeting even when report indices are reassigned', () => {
    const trial = (index: string, task: number, reply: string) => row(index, 'Hello', {
      Metadata: { env_name: 'retail', task_index: task, task_result: { reply } },
      Messages: [{ role: 'user', content: 'Hello' }, { role: 'assistant', content: reply }],
      Generated: JSON.stringify({ reply }),
    })
    const a = trial('0', 0, 'First reply')
    expect(align([a], [trial('1', 0, 'Other reply')])).toHaveLength(1)
    expect(align([a], [trial('0', 1, 'First reply')])).toEqual([])
  })

  it('matches the original task and user scenario independently of the simulated conversation', () => {
    const trial = (id: string, reply: string, domain = 'retail') => row('0', 'Hello', {
      Metadata: { id, user_scenario: { instructions: { domain } }, task_result: { reply } },
      Messages: [{ role: 'user', content: 'Hello' }, { role: 'assistant', content: reply }],
      Generated: JSON.stringify({ reply }),
    })
    const a = trial('0', 'First reply')
    expect(align([a], [trial('0', 'Other reply')])).toHaveLength(1)
    expect(align([a], [trial('1', 'First reply')])).toEqual([])
    expect(align([a], [trial('0', 'First reply', 'airline')])).toEqual([])
  })

  it('recovers the original prompt from output-only media rows without requiring a stored file path', () => {
    const result = (prompt: string | undefined, image: string) => row('0', image, {
      Metadata: { prompt }, Generated: 'output.png',
      Messages: [{ role: 'assistant', content: [{ type: 'image', image }] }],
    })
    const a = result('A tree', 'first')
    const b = { ...result('A tree', 'second'), Index: '1', NScore: 0 }
    expect(align([a], [b])).toEqual([{ models: { 0: a, 1: b } }])
    expect(align([a], [row('2', 'A tree')])).toHaveLength(1)
    expect(align([a], [result('A lake', 'first')])).toEqual([])
    expect(align([a], [{ ...b, Gold: 'B' }])).toEqual([])
    const missing = result(undefined, 'first')
    expect(align([missing], [missing])).toEqual([])
  })

  it('keeps the reference audio while ignoring the generated audio', () => {
    const result = (reference: string, path: string) => row('0', path, {
      Generated: path,
      Messages: [
        { role: 'user', content: [{ type: 'audio', audio: reference }] },
        { role: 'assistant', content: [{ type: 'audio', audio: path }] },
      ],
    })
    const a = result('speaker.wav', 'a.wav')
    expect(align([a], [result('speaker.wav', 'b.wav')])).toHaveLength(1)
    expect(align([a], [result('other.wav', 'a.wav')])).toEqual([])
  })

  it('matches task screenshots across artifact directories without merging different episodes or input images', () => {
    const observation = (dir: string, seed: number, image = dir + '/step-000.png') => row('0', 'Click', {
      Metadata: { task_id: 'click', seed, artifact_dir: dir },
      Messages: [{ role: 'user', content: [{ type: 'text', text: 'Click' }, { type: 'image', image }] }],
    })
    const a = observation('/first', 0)
    const b = observation('/second', 0)
    expect(align([a], [b])).toHaveLength(1)
    expect(align([a], [observation('/second', 1)])).toEqual([])
    expect(align([a], [observation('/second', 0, '/second/other.png')])).toEqual([])
    const left = observation('/first', 0, '/first-inputs/1.png')
    const right = observation('/second', 0, '/second-inputs/1.png')
    expect(align([left], [right])).toEqual([])
    const desktop = (dir: string, id: string) => ({ ...observation(dir, 0), Metadata: { id, artifact_dir: dir } })
    expect(align([desktop('/first', 'a')], [desktop('/second', 'a')])).toHaveLength(1)
    expect(align([desktop('/first', 'a')], [desktop('/second', 'b')])).toEqual([])
  })

  it('uses the original simulator instructions instead of the generated opening line', () => {
    const trial = (question: string, opening: string, wifi = false) => row('0', opening, {
      Metadata: { id: 'task', question, initial_config: { wifi }, process: [opening] },
      Messages: [{ role: 'user', content: opening }],
    })
    const a = trial('Send a message', 'Hi')
    expect(align([a], [trial('Send a message', 'Hello')])).toHaveLength(1)
    expect(align([a], [trial('Make a call', 'Hi')])).toEqual([])
    expect(align([a], [trial('Send a message', 'Hi', true)])).toEqual([])
  })

  it('compares legacy input with the user turn before an unmarked synthetic answer', () => {
    const older = row('4', 'Question')
    const newer = row('3', 'Question\nB', {
      Messages: [{ role: 'user', content: 'Question' }, { role: 'assistant', content: 'B' }],
      Generated: 'B', Pred: 'B', NScore: null,
    })
    expect(align([older], [newer])).toEqual([{ models: { 0: older, 1: newer } }])
  })

  it('requires the same prompt and reference in every report, including image content', () => {
    const image = (path: string) => row('0', 'Describe', {
      Messages: [{ role: 'user', content: [{ type: 'text', text: 'Describe' }, { type: 'image', image: path }] }],
    })
    expect(align([image('a.png')], [image('a.png')], [image('b.png')])).toEqual([])
    expect(align([row('0', 'Q')], [row('0', 'Q', { Gold: 'B' })])).toEqual([])
    expect(align([row('0', '')], [row('0', '')])).toEqual([])
  })

  it('keeps assistant demonstrations in the prompt and rejects blank inputs', () => {
    const prompt = (answer: string) => row('0', 'Example', {
      Messages: [{ role: 'user', content: 'Example' }, { role: 'assistant', content: answer }],
      Generated: '',
    })
    expect(align([prompt('Yes')], [prompt('No')])).toEqual([])
    expect(align([row('0', '  ')], [row('0', '  ')])).toEqual([])
  })

  it('preserves repeated trials with matching indices without guessing across different indices', () => {
    const a = row('1', 'Repeat')
    const b = row('2', 'Repeat')
    const other = row('0', 'Other')
    expect(align([b, other, a], [a, b, other])).toEqual([
      { models: { 0: b, 1: b } },
      { models: { 0: other, 1: other } },
      { models: { 0: a, 1: a } },
    ])
    expect(align([a, b], [row('3', 'Repeat'), row('4', 'Repeat')])).toEqual([])
    expect(align([a, b], [b, row('3', 'Repeat')])).toEqual([])
    expect(align([a, b], [a])).toEqual([])
    expect(align([a, a], [a, a])).toEqual([])
  })
})
