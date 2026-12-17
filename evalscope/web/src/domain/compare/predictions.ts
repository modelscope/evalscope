import type { ChatMessage, PredictionRow, PredictionsResponse } from '@/api/types'

export interface MergedPrediction {
  models: Record<string, PredictionRow>
}

function inputContent(content: ChatMessage['content'], meta: PredictionRow['Metadata']) {
  const dir = meta?.artifact_dir
  const task = meta?.task_id ?? meta?.id
  if (!Array.isArray(content) || typeof dir !== 'string' || typeof task !== 'string' || !task.trim()) return content

  // Only rebase screenshots inside this episode's artifact directory. A dataset
  // image with the same filename in a different directory is a distinct input.
  const root = dir.replaceAll('\\', '/').replace(/\/+$/, '')
  if (!root) return content
  return content.map(block => {
    if (block.type !== 'image' || !block.image) return block
    const path = block.image.replaceAll('\\', '/')
    if (!path.startsWith(root + '/') || path.includes('/../')) return block
    return { ...block, image: [task, meta.seed, meta.task_sha256, path.slice(root.length + 1)] }
  })
}

function inputIdentity(row: PredictionRow): unknown[] | null {
  // A reconstructed rollout may start with a simulated greeting. Prefer the
  // original task or full multi-turn question when the report preserves it.
  const meta = row.Metadata
  if (typeof meta?.id === 'string' && meta.id.trim()) {
    if (Array.isArray(meta.question) && meta.question.some((turn: unknown) =>
      Array.isArray(turn) && turn.some(m => m?.role === 'user'),
    )) {
      return ['question', meta.id, meta.question]
    }
    if (typeof meta.question === 'string' && meta.question.trim()
      && meta.initial_config && Array.isArray(meta.process)) {
      return [
        'simulation', meta.id, meta.question, meta.initial_config, meta.language, meta.involved_classes, meta.functions,
      ]
    }
    if (meta.user_scenario && meta.task_result) {
      return ['scenario', meta._domain, meta.id, meta.user_scenario]
    }
  }
  if (meta?.task_result && typeof meta.env_name === 'string' && meta.env_name.trim()
    && Number.isInteger(meta.task_index) && meta.task_index >= 0) {
    return ['task', meta.env_name, meta.task_index]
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
    // Unmarked replies may contain the generated media itself while Generated holds a path.
    if (i === messages.length - 1 && message.role === 'assistant' && !message.source) {
      if (message.content === row.Generated) break
      if (Array.isArray(message.content) && message.content.some(c => c.type === 'image' || c.type === 'audio')) break
    }
    prompt.push(message)
  }
  // Output-only reports store the original prompt separately.
  if (!prompt.length && typeof meta?.prompt === 'string') {
    prompt.push({ role: 'user', content: meta.prompt })
  }
  if (!prompt.some(m => typeof m.content === 'string' ? m.content.trim() : m.content.length)) return null
  // Message IDs, model names and timing metadata vary even for identical requests.
  return prompt.map(m => [m.role, inputContent(m.content, meta), m.tool_calls, m.tool_call_id, m.function, m.error])
}

function groupBySample({ predictions }: PredictionsResponse) {
  const groups = new Map<string, PredictionRow[]>()
  for (const row of predictions) {
    const input = inputIdentity(row)
    if (input === null) continue
    const key = JSON.stringify([input, row.Gold])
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
export function alignPredictions(names: string[], results: PredictionsResponse[]): MergedPrediction[] {
  const reports = results.map(groupBySample)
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
