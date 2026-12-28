/**
 * Agent-trace grouping (pure logic, no rendering).
 *
 * A trace arrives as a flat event list plus the messages those events refer to.
 * Turning that into the per-step structure the timeline renders — which
 * assistant turn opened a step, which tool results belong to it, and which
 * messages preceded the agent entirely — is pure data work, so it lives here
 * and is exercised directly rather than through the timeline component.
 */

import type { AgentTrace, AgentTraceEvent, ChatMessage } from '@/api/types'

/** Tool-call ids a message answers, normalised to an array. */
export function toolCallIds(message: ChatMessage): string[] {
  if (Array.isArray(message.tool_call_id)) return message.tool_call_id
  return message.tool_call_id ? [message.tool_call_id] : []
}

/**
 * Whether a message is an environment attachment rather than a user turn.
 *
 * Some recorders deliver a tool observation on the `user` role while still
 * tagging it with the call it answers; treating it as a user turn would break
 * the step it belongs to out of the timeline.
 */
export function isEnvironmentAttachment(message: ChatMessage): boolean {
  return message.role === 'user' && toolCallIds(message).length > 0
}

export function callId(event: AgentTraceEvent): string {
  const id = event.payload.tool_call_id || event.payload.id
  return typeof id === 'string' ? id : ''
}

export interface StepGroup {
  displayStep?: number
  terminalBatch?: boolean
  step: number
  /** Pre-agent messages (system/user) — only for step -1. */
  preAgentMessages: ChatMessage[]
  assistant: ChatMessage | null
  tools: ChatMessage[]
  traceEvents: AgentTraceEvent[]
  totalLatencyMs: number | null
}

/** Cross-step linkage built once from the full message list and trace.
 *
 * Some recorders (e.g. the Claude Code external bridge) emit a tool_call on
 * step N but the matching tool_result on step N+1 (when observed in the next
 * request). Per-step lookups would then fail to inline the result under the
 * call. These globals let StepBlock resolve results regardless of the step
 * the result event landed on.
 */
export interface TraceContext {
  /** All tool messages indexed by their tool_call_id. */
  toolMsgByCallId: Map<string, ChatMessage>
  /** All tool_result trace events indexed by payload.id (= tool_call id). */
  toolResultEvByCallId: Map<string, AgentTraceEvent>
  /** Tool message ids already consumed as a result inside some assistant's
   *  tool_calls — should be excluded from any step's residualTools. */
  consumedToolMsgIds: Set<string>
}

export function buildTraceContext(
  messages: ChatMessage[],
  trace: AgentTrace,
  groups: StepGroup[]
): TraceContext {
  const toolMsgByCallId = buildToolMessageIndex(messages)

  const toolResultEvByCallId = new Map<string, AgentTraceEvent>()
  for (const ev of trace.events) {
    if (ev.type !== 'tool_result') continue
    const id = callId(ev)
    if (id) toolResultEvByCallId.set(id, ev)
  }

  // Back-fill observations that name no call themselves. A `textual_block`
  // strategy returns its observation as a plain user message (the model does not
  // speak the `tool` role), so the only link to the call is the `tool_result`
  // event: its `payload.id` is the call and its `message_id` is the observation.
  // Without this the output renders as a user turn instead of the tool's result.
  const messageById = new Map<string, ChatMessage>()
  for (const m of messages) if (m.id) messageById.set(m.id, m)
  for (const [callId, ev] of toolResultEvByCallId) {
    if (toolMsgByCallId.has(callId) || !ev.message_id) continue
    const observation = messageById.get(ev.message_id)
    if (observation) toolMsgByCallId.set(callId, observation)
  }

  const consumedToolMsgIds = new Set<string>()
  for (const g of groups) {
    if (!g.assistant?.tool_calls) continue
    for (const tc of g.assistant.tool_calls) {
      const tm = toolMsgByCallId.get(tc.id)
      if (tm?.id) consumedToolMsgIds.add(tm.id)
    }
  }

  return { toolMsgByCallId, toolResultEvByCallId, consumedToolMsgIds }
}

// Bridge tools use either cmd or command. Keep the full arguments when a call carries other options.
export function singleCommand(args: unknown): string | undefined {
  if (!args || typeof args !== 'object' || Object.keys(args).length !== 1) return
  const command = 'cmd' in args ? args.cmd : 'command' in args ? args.command : undefined
  return typeof command === 'string' ? command : undefined
}

/** One tool call together with whatever answered it. */
export interface ToolCallEntry {
  id: string
  function: string
  arguments: unknown
  /** Resolved tool/observation message, if any. */
  result?: ChatMessage
  observation?: AgentTraceEvent
  command?: string
  truncated?: boolean
  /** `latency_ms` from the matching `tool_result` event, if any. */
  latencyMs?: number | null
}

/**
 * Where a call id's answer can be found.
 *
 * A subset of {@link TraceContext}, so a view with no trace at all can still link
 * calls to results using only the message list.
 */
export interface ToolCallLinks {
  toolMsgByCallId: Map<string, ChatMessage>
  toolResultEvByCallId?: Map<string, AgentTraceEvent>
}

/** Index tool messages by the call they answer. */
export function buildToolMessageIndex(messages: ChatMessage[]): Map<string, ChatMessage> {
  const byCallId = new Map<string, ChatMessage>()
  for (const message of messages) {
    if (message.role !== 'tool') continue
    for (const callId of toolCallIds(message)) byCallId.set(callId, message)
  }
  return byCallId
}

/**
 * Link an assistant turn's tool calls to the results that answered them.
 *
 * The assistant's own `tool_calls` are authoritative when present. Only when a
 * turn has none do the step's `tool_call` events stand in, which is what keeps a
 * recorder that reports calls solely as trace events from losing them.
 *
 * Resolution goes through `links` rather than the step's own events on purpose:
 * some recorders emit `tool_call` on one step and the matching `tool_result` on
 * the next, so a per-step lookup would fail to pair them.
 */
export function resolveToolCalls(
  assistant: ChatMessage | null,
  toolCallEvents: AgentTraceEvent[],
  links: ToolCallLinks,
): ToolCallEntry[] {
  const declared = assistant?.tool_calls ?? []
  const byId = new Map(toolCallEvents.map(e => [callId(e), e]))
  const calls = declared.length ? declared : toolCallEvents.map(event => ({
    id: callId(event),
    function: typeof event.payload.name === 'string' ? event.payload.name : '',
    arguments: event.payload.arguments,
  }))
  return calls.map(call => {
    const payload = byId.get(call.id)?.payload
    const observation = call.id ? links.toolResultEvByCallId?.get(call.id) : undefined
    return {
      id: call.id,
      function: call.function,
      arguments: call.arguments,
      ...(typeof payload?.command === 'string' ? { command: payload.command } : {}),
      ...(payload?.truncated ? { truncated: true } : {}),
      observation,
      result: call.id ? links.toolMsgByCallId.get(call.id) : undefined,
      latencyMs: observation?.latency_ms ?? null,
    }
  })
}

/**
 * Tool messages in a step that no call in that step claimed.
 *
 * A message is dropped when it is an environment reset (rendered separately),
 * when this step's own entries already inlined it, or when another step's
 * assistant claimed it — the last case being why cross-step consumption has to be
 * known here rather than decided per step.
 */
export function resolveResidualTools(
  group: StepGroup,
  entries: ToolCallEntry[],
  resetMessageIds: Set<string>,
  consumedToolMsgIds: Set<string> = new Set(),
): ChatMessage[] {
  const linked = new Set<string>()
  for (const entry of entries) if (entry.result?.id) linked.add(entry.result.id)

  return group.tools.filter((message) => {
    if (message.id && resetMessageIds.has(message.id)) return false
    // A message with no id cannot be matched to a call, so it is shown rather
    // than silently dropped.
    if (!message.id) return true
    if (linked.has(message.id)) return false
    return !consumedToolMsgIds.has(message.id)
  })
}

/** Message ids this step reset the environment with. */
export function resetMessageIdsOf(group: StepGroup): Set<string> {
  return new Set(
    group.traceEvents
      .filter((event) => event.type === 'env_reset' && event.message_id)
      .map((event) => event.message_id as string),
  )
}

export function buildStepGroups(messages: ChatMessage[], trace: AgentTrace): StepGroup[] {
  const messageById = new Map<string, ChatMessage>()
  for (const m of messages) if (m.id) messageById.set(m.id, m)

  // Pair by call ID, even when outputs arrive out of order. Keep the stored trace untouched.
  const stepByToolCallId = new Map<string, number>()
  for (const event of trace.events) {
    if (event.type === 'tool_call' && callId(event)) stepByToolCallId.set(callId(event), event.step)
  }
  const stepEvents = new Map<number, AgentTraceEvent[]>()
  const referencedIds = new Set<string>()
  let previous: AgentTraceEvent[] | undefined
  for (const event of trace.events) {
    let ev = event
    if (event.type === 'run_start' || event.type === 'run_end') {
      const { error, timed_out, returncode } = event.payload
      if (error || timed_out || returncode) {
        const message = timed_out ? 'timed_out' : error || `exit ${returncode}`
        ev = { ...event, type: 'error', payload: { ...event.payload, message } }
      } else if (event.type === 'run_start' || !event.message_id || referencedIds.has(event.message_id) ||
        !messageById.has(event.message_id)) {
        // Some imports only link the final answer from run_end.
        continue
      }
    }
    if (ev.message_id) referencedIds.add(ev.message_id)
    // Keep CLI usage summaries with the preceding turn.
    if (ev.type === 'env_exec' && ev.payload.source === 'turn_usage' && previous) {
      previous.push(ev)
      continue
    }
    const step = ev.type === 'tool_result' ? stepByToolCallId.get(callId(ev)) ?? ev.step : ev.step
    if (!stepEvents.has(step)) stepEvents.set(step, [])
    previous = stepEvents.get(step)!
    previous.push(ev)
  }

  const preAgent: ChatMessage[] = []
  for (const m of messages) {
    if (m.id && referencedIds.has(m.id)) break
    preAgent.push(m)
  }

  const groups: StepGroup[] = []
  if (preAgent.length > 0) {
    groups.push({
      step: -1,
      preAgentMessages: preAgent,
      assistant: null,
      tools: [],
      traceEvents: [],
      totalLatencyMs: null,
    })
  }

  const sortedSteps = Array.from(stepEvents.keys()).sort((a, b) => a - b)
  for (const [index, step] of sortedSteps.entries()) {
    const events = stepEvents.get(step)!
    let assistant: ChatMessage | null = null
    const tools: ChatMessage[] = []
    const seenToolIds = new Set<string>()
    for (const ev of events) {
      if (!ev.message_id) continue
      const msg = messageById.get(ev.message_id)
      if (!msg) continue
      if (msg.role === 'assistant') {
        if (!assistant) assistant = msg
      } else if (msg.role === 'tool' || msg.role === 'user') {
        if (msg.id && !seenToolIds.has(msg.id)) {
          seenToolIds.add(msg.id)
          tools.push(msg)
        }
      }
    }
    let totalLatency: number | null = null
    for (const e of events) {
      if (e.latency_ms != null) totalLatency = (totalLatency ?? 0) + e.latency_ms
    }
    groups.push({
      step,
      ...(trace.framework === 'terminus-2' && events.filter(e => e.type === 'tool_call').length > 1 &&
        events.filter(e => e.type === 'tool_result').length === 1 &&
        events.some(e => e.type === 'tool_result' && e.payload.shared !== false) ? { terminalBatch: true } : {}),
      ...(trace.strategy === 'direct' ? { displayStep: sortedSteps[0] + index } : {}),
      preAgentMessages: [],
      assistant,
      tools,
      traceEvents: events,
      totalLatencyMs: totalLatency,
    })
  }

  const groupByStep = new Map(groups.filter(group => group.step >= 0).map(group => [group.step, group]))
  for (const message of messages) {
    if (!isEnvironmentAttachment(message)) continue
    const step = toolCallIds(message)
      .map(callId => stepByToolCallId.get(callId))
      .find(candidate => candidate !== undefined)
    if (step === undefined) continue
    const group = groupByStep.get(step)
    if (!group || group.tools.some(tool => tool.id === message.id)) continue
    group.tools.push(message)
  }

  return groups
}
