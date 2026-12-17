import type { ChatMessage, PredictionRow, PredictionsResponse } from '@/api/types'

export interface MergedPrediction {
  models: Record<string, PredictionRow>
}

function sampleKey(row: PredictionRow, dataset: string): string | null {
  // These adapters reconstruct conversations without marking generated turns.
  // Use the original task, not random tool IDs or simulated user responses.
  const meta = row.Metadata
  if (dataset === 'bfcl_v4' && typeof meta?.id === 'string' && meta.id.trim()
    && Array.isArray(meta.question) && meta.question.length) {
    return JSON.stringify([dataset, meta.id, meta.question, row.Gold])
  }
  if (dataset === 'tau_bench' && typeof meta?.env_name === 'string' && meta.env_name.trim()
    && Number.isInteger(meta.task_index) && meta.task_index >= 0) {
    return JSON.stringify([dataset, meta.env_name, meta.task_index, row.Gold])
  }

  // Native Input renders the entire conversation, including the model's answer.
  const messages: ChatMessage[] = row.Messages?.length ? row.Messages : [{ role: 'user', content: row.Input }]
  // External traces link generated turns by ID and may leave message.source unset.
  // Earlier assistant turns can still be part of a few-shot prompt.
  const firstReplyId = row.AgentTrace?.events.find(e => e.type === 'model_generate' && e.message_id)?.message_id
  const prompt: ChatMessage[] = []
  for (const [i, message] of messages.entries()) {
    if (message.source === 'generate') break
    if (firstReplyId && message.role === 'assistant' && message.id === firstReplyId) break
    // Older caches may have a synthetic final assistant message with no source.
    const isLast = i === messages.length - 1
    if (isLast && message.role === 'assistant' && !message.source && message.content === row.Generated) break
    prompt.push(message)
  }
  if (!prompt.some(m => typeof m.content === 'string' ? m.content.trim() : m.content.length)) return null
  // Message IDs, model names and timing metadata vary even for identical requests.
  const turns = prompt.map(m => [m.role, m.content, m.tool_calls, m.tool_call_id, m.function, m.error])
  return JSON.stringify([turns, row.Gold])
}

function groupBySample({ predictions }: PredictionsResponse, dataset: string) {
  const groups = new Map<string, PredictionRow[]>()
  for (const row of predictions) {
    const key = sampleKey(row, dataset)
    if (key === null) continue
    const group = groups.get(key)
    if (group) group.push(row)
    else groups.set(key, [row])
  }
  return groups
}

// These groups are local to this comparison. Sorting them leaves each report's display order intact.
function alignTrials(groups: PredictionRow[][]): boolean {
  const first = groups[0]
  if (groups.some(group => group.length !== first.length)) return false
  if (first.length === 1) return true

  // Repeated trials can only be paired when every report has the same distinct indices.
  for (const group of groups) group.sort((a, b) => a.Index.localeCompare(b.Index))
  return groups.every(group => group.every((row, i) =>
    row.Index === first[i].Index && row.Index !== group[i - 1]?.Index,
  ))
}

/** Align the selected reports in the first report's order, before applying score filters. */
export function alignPredictions(names: string[], results: PredictionsResponse[], dataset: string): MergedPrediction[] {
  const reports = results.map(result => groupBySample(result, dataset))
  const matches = new Map<PredictionRow, MergedPrediction>()
  for (const [key, first] of reports[0]) {
    const groups = reports.map(report => report.get(key) ?? [])
    if (!alignTrials(groups)) continue
    first.forEach((row, i) => {
      const models = Object.fromEntries(names.map((name, j) => [name, groups[j][i]]))
      matches.set(row, { models })
    })
  }
  return results[0].predictions.flatMap(row => matches.get(row) ?? [])
}
