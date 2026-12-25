import { scrollToContent } from './scrollToContent'
import React, { useEffect, useRef } from 'react'
import {
  AlertTriangle,
  Cpu,
  Sparkles,
  Wrench,
  Check,
  Play,
  Square,
} from 'lucide-react'
import type { ChatMessage, AgentTrace, AgentTraceEvent, Finding } from '@/api/types'
import { useLocale } from '@/contexts/LocaleContext'
import { fmtMs } from '@/utils/formatUtils'
import { contentToText } from '@/domain/chat/messageText'
import { type Role, stepLabel } from './roleConfig'
import { MessageRow, SystemPromptRow, HeaderPerfChip } from './MessageComponents'
import { ToolCallsGroup } from './ToolCallComponents'
import { bubbleAccent } from '@/components/ui/ChatBubble'
import VirtualList from '@/components/ui/VirtualList'
import {
  buildToolMessageIndex,
  callId,
  buildTraceContext,
  isEnvironmentAttachment,
  resetMessageIdsOf,
  resolveResidualTools,
  resolveToolCalls,
  type StepGroup,
  type TraceContext,
} from '@/domain/trace/stepGroups'

/* ─── EnvExecRow ───────────────────────────────────────────── */

export function EnvExecRow({ event }: { event: AgentTraceEvent }) {
  const cmd = typeof event.payload.command === 'string' ? event.payload.command : ''
  if (!cmd) return null
  return (
    <div className="flex items-start gap-2 px-[0.6rem] py-[0.35rem] bg-[var(--bg-deep)] border border-[var(--border)] rounded-[0.4rem] text-[0.72rem] font-mono text-[var(--text-muted)] mt-[0.4rem]">
      <Cpu size={12} className="text-[var(--text-muted)] mt-[2px] shrink-0" />
      <span className="whitespace-pre-wrap break-all flex-1">$ {cmd}</span>
      {event.latency_ms != null && (
        <span className="opacity-60 whitespace-nowrap">{fmtMs(event.latency_ms)}</span>
      )}
    </div>
  )
}

/* ─── LoopErrorRow ─────────────────────────────────────────── */

export function LoopErrorRow({ event }: { event: AgentTraceEvent }) {
  const { t } = useLocale()
  const msg = event.payload.message != null ? String(event.payload.message) : ''
  if (!msg) return null
  // Look up a human-readable label for known loop messages
  // (e.g. ``model_context_overflow``); fall back to the raw identifier
  // when no translation exists.
  const label = t(`trace.loopMessage.${msg}`)
  const display = label === `trace.loopMessage.${msg}` ? msg : label
  return (
    <div className="flex items-start gap-2 px-[0.6rem] py-[0.4rem] bg-[var(--danger-bg)] border border-[var(--danger-border)] rounded-[0.4rem] text-[0.72rem] font-mono text-[var(--danger)] mt-[0.4rem]">
      <AlertTriangle size={12} className="mt-[2px] shrink-0" />
      <span className="whitespace-pre-wrap break-all flex-1">{display}</span>
    </div>
  )
}

/* ─── NudgeRow ─────────────────────────────────────────────── */

/** Compact nudge reminder row (system-injected when model didn't call tools). */
export function NudgeRow({ msg, outcome }: { msg: ChatMessage; outcome?: string }) {
  const { t } = useLocale()
  const text = contentToText(msg.content)
  const outcomeLabel = outcome ? t(`trace.nudgeOutcome.${outcome}`) : ''
  return (
    <div className="flex items-center gap-[0.4rem] px-[0.6rem] py-[0.35rem] bg-[var(--warning-bg)] border border-[var(--warning-border)] rounded-[0.4rem] text-[0.72rem] font-mono text-[var(--warning-text)] mt-1">
      <AlertTriangle size={12} className="shrink-0" />
      {outcome && (
        <span className="shrink-0 px-[4px] rounded-[3px] border border-current opacity-80 text-[0.6rem]">
          {outcomeLabel === `trace.nudgeOutcome.${outcome}` ? outcome : outcomeLabel}
        </span>
      )}
      <span className="whitespace-pre-wrap break-all flex-1">{text}</span>
    </div>
  )
}

/* ─── StructuredMessages ───────────────────────────────────── */

export function StructuredMessages({
  messages,
  highlightId,
}: {
  messages: ChatMessage[]
  highlightId?: string
}) {
  // Link tool calls to their results through the same index the traced timeline
  // uses, so a call resolves identically whether or not a trace is present.
  const toolMsgByCallId = buildToolMessageIndex(messages)

  // Each entry pairs a stable key with its rendered node so the list can be
  // windowed by VirtualList (only visible rows mount) for long traces.
  const rendered: { key: string; node: React.ReactNode }[] = []
  const consumedToolIds = new Set<string>()

  messages.forEach((msg, idx) => {
    if (msg.role === 'system') {
      rendered.push({
        key: `system-${idx}`,
        node: <SystemPromptRow content={msg.content} msgId={msg.id} highlightId={highlightId} />,
      })
      return
    }

    if (msg.role === 'user') {
      rendered.push({
        key: `user-${idx}`,
        node: (
          <MessageRow
            role={isEnvironmentAttachment(msg) ? 'environment' : 'user'}
            content={msg.content}
            msgId={msg.id}
            highlightId={highlightId}
          />
        ),
      })
      return
    }

    if (msg.role === 'assistant') {
      const pm = msg.perf_metrics
      const headerPerf = pm ? (
        <HeaderPerfChip
          latency={pm.latency != null ? pm.latency * 1000 : null}
          ttft={pm.ttft}
          tpot={pm.tpot}
          inTok={pm.input_tokens}
          outTok={pm.output_tokens}
        />
      ) : undefined

      // Build tool call entries (resolve results via tool_call_id)
      const entries = resolveToolCalls(msg, [], { toolMsgByCallId })
      for (const entry of entries) {
        if (entry.result?.id) consumedToolIds.add(entry.result.id)
      }

      rendered.push({
        key: `assistant-${idx}`,
        node: (
          <MessageRow
            role="assistant"
            content={msg.content}
            msgId={msg.id}
            model={msg.model}
            highlightId={highlightId}
            headerExtra={headerPerf}
          >
            {entries.length > 0 && <ToolCallsGroup calls={entries} highlightId={highlightId} />}
          </MessageRow>
        ),
      })
      return
    }

    if (msg.role === 'tool') {
      // Skip tool messages already consumed by a ToolCallsGroup above
      if (msg.id && consumedToolIds.has(msg.id)) return
      rendered.push({
        key: `tool-${idx}`,
        node: (
          <MessageRow
            role="tool"
            content={msg.content}
            msgId={msg.id}
            highlightId={highlightId}
            toolError={msg.error ?? null}
            toolFunction={msg.function}
          />
        ),
      })
      return
    }
  })

  // Windowed rendering: short lists render in normal flow (gap-2 == 8px),
  // long lists mount only the visible rows.
  return (
    <VirtualList
      items={rendered}
      getKey={(r) => r.key}
      renderItem={(r) => r.node}
      gap={8}
      estimateHeight={140}
    />
  )
}

/* ─── TraceEventPill ───────────────────────────────────────── */

export function TraceEventPill({ event }: { event: AgentTraceEvent }) {
  const { t } = useLocale()
  const cfg = (() => {
    switch (event.type) {
      case 'model_generate':
        return { Icon: Sparkles, color: bubbleAccent('bot'), labelKey: 'trace.modelGenerate' }
      case 'tool_call':
        return { Icon: Wrench, color: bubbleAccent('user'), labelKey: 'trace.toolCall' }
      case 'tool_result':
        return { Icon: Wrench, color: bubbleAccent('tool'), labelKey: 'trace.toolResult' }
      case 'env_exec':
        return { Icon: Cpu, color: 'var(--text-muted)', labelKey: 'trace.envExec' }
      case 'env_reset':
        return { Icon: Play, color: 'var(--text-muted)', labelKey: 'trace.envReset' }
      case 'error':
        return { Icon: AlertTriangle, color: 'var(--danger)', labelKey: 'trace.error' }
      case 'nudge':
        return { Icon: AlertTriangle, color: 'var(--warning-color)', labelKey: 'trace.nudge' }
      case 'submit':
        return { Icon: Check, color: 'var(--success)', labelKey: 'trace.submit' }
      case 'run_start':
        return { Icon: Play, color: 'var(--text-muted)', labelKey: 'trace.runStart' }
      case 'run_end':
        return { Icon: Square, color: 'var(--text-muted)', labelKey: 'trace.runEnd' }
      default:
        return { Icon: Wrench, color: 'var(--text-muted)', labelKey: event.type }
    }
  })()
  const Icon = cfg.Icon
  const label = t(cfg.labelKey)
  // A submit event's ``source`` says how the episode ended (sentinel, post-tool,
  // no tool call, malformed output); surface it so the pill is diagnosable.
  const sourceKey = event.type === 'submit' && event.payload.source != null
    ? String(event.payload.source)
    : ''
  const sourceLabel = sourceKey ? t(`trace.submitSource.${sourceKey}`) : ''
  const sourceText = sourceKey
    ? (sourceLabel === `trace.submitSource.${sourceKey}` ? sourceKey : sourceLabel)
    : ''
  return (
    <span
      className="inline-flex items-center gap-[3px] px-[6px] py-[1px] rounded-[3px] bg-transparent border max-w-full text-[11px] font-mono font-medium"
      style={{ borderColor: cfg.color, color: cfg.color }}
    >
      <Icon size={9} />
      {label === cfg.labelKey ? event.type : label}
      {sourceText && <span className="opacity-70">· {sourceText}</span>}
    </span>
  )
}

/* ─── StepBlock ────────────────────────────────────────────── */

export function StepBlock({
  group,
  highlightId,
  highlighted,
  onStepClick,
  ctx,
  findings = [],
  anchorId,
}: {
  anchorId?: string
  group: StepGroup
  highlightId?: string
  highlighted: boolean
  onStepClick: (step: number) => void
  /** Cross-step linkage; required so results are resolved the same way on every step. */
  ctx: TraceContext
  findings?: Finding[]
}) {
  const { t } = useLocale()
  const stepRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (highlighted && !highlightId) scrollToContent(stepRef.current)
  }, [highlighted, highlightId])

  // Pre-agent messages (system/user) — render as-is, no wrapper
  if (group.step === -1) {
    return (
      <div className="flex flex-col gap-2">
        {group.preAgentMessages.map((msg, idx) =>
          msg.role === 'system' ? (
            <SystemPromptRow
              key={idx}
              content={msg.content}
              msgId={msg.id}
              highlightId={highlightId}
            />
          ) : (
            <MessageRow
              key={idx}
              role={msg.role as Role}
              content={msg.content}
              msgId={msg.id}
              highlightId={highlightId}
            />
          )
        )}
      </div>
    )
  }

  const modelGen = group.traceEvents.find(e => e.type === 'model_generate')
  const toolCallEvents = group.traceEvents.filter(e => e.type === 'tool_call')
  const envExecs = group.traceEvents.filter(e => e.type === 'env_exec')
  const loopErrors = group.traceEvents.filter(e => e.type === 'error')
  const resetMessageIds = resetMessageIdsOf(group)
  const resetMessages = group.tools.filter(m => m.id && resetMessageIds.has(m.id))

  // Build assistant header perf info from model_generate event (preferred)
  const mg = modelGen
  const stopReason = mg?.payload?.stop_reason ? String(mg.payload.stop_reason) : undefined
  const modelGenLatMs = mg?.latency_ms ?? null
  const inTok = mg?.token_usage?.input ?? null
  const outTok = mg?.token_usage?.output ?? null

  // Fallback to assistant.perf_metrics
  const ap = group.assistant?.perf_metrics
  const headerLat = modelGenLatMs ?? (ap?.latency != null ? ap.latency * 1000 : null)
  const headerIn = inTok ?? ap?.input_tokens ?? null
  const headerOut = outTok ?? ap?.output_tokens ?? null

  const headerPerf = (
    <HeaderPerfChip
      latency={headerLat}
      ttft={ap?.ttft}
      tpot={ap?.tpot}
      inTok={headerIn}
      outTok={headerOut}
      stopReason={stopReason}
    />
  )

  const entries = resolveToolCalls(group.assistant, toolCallEvents, ctx)
  // Tool-only CLI events carry a message ID for pairing but have no assistant reply.
  const assistant = group.assistant && (mg || group.assistant.content || !entries.length) ? group.assistant : null
  const unpaired = group.traceEvents.filter(e => e.type === 'tool_result' && !e.message_id &&
    (!callId(e) || !entries.some(entry => entry.id === callId(e))))
  // Terminus sends a batch of keystrokes and gets one terminal screen back.
  const shared = group.terminalBatch && entries.find(entry => entry.result || entry.observation)
  const displayCalls = shared ? [{
    ...shared, function: t('trace.terminalBatch') + ' × ' + entries.length,
    command: entries.map(entry => {
      const keys = (entry.arguments as { keystrokes?: unknown })?.keystrokes
      return typeof keys === 'string' ? keys.trimEnd() : entry.function
    }).join('\n'),
  }] : entries
  const tools = <ToolCallsGroup
    calls={[...displayCalls, ...unpaired.map(event => ({
      id: callId(event), function: String(event.payload.name || t('trace.toolResult')),
      arguments: undefined, observation: event, latencyMs: event.latency_ms,
    }))]}
    highlightId={highlightId}
    failedCallIds={findings.filter(f => f.category === 'tool_failure').flatMap(f => f.call_ids ?? [])}
  />
  const residualTools = resolveResidualTools(group, entries, resetMessageIds, ctx.consumedToolMsgIds)

  return (
    <div
      ref={stepRef}
      id={anchorId}
      className={[
        'rounded-[0.6rem] border-l-2 transition-[background-color,border-color] duration-300',
        highlighted
          ? 'bg-[var(--accent-dim)] border-[var(--accent)] py-[0.2rem] pl-[0.4rem] pr-0'
          : 'bg-transparent border-transparent py-[0.2rem] px-0',
      ].join(' ')}
    >
      <button
        type="button"
        onClick={() => onStepClick(group.step)}
        aria-label={[t('trace.step'), group.displayStep ?? group.step, stepLabel(group, t), ...findings.map(f => t(`diagnosis.finding.${f.category}`))].join(' ')}
        aria-pressed={highlighted}
        className="flex w-full cursor-pointer flex-wrap items-center gap-2 rounded border-b border-dashed border-[var(--border)] px-2 py-2 text-left hover:bg-[var(--bg-card2)]"
      >
        <span className="text-xs font-semibold">{t('trace.step')} {group.displayStep ?? group.step}</span>
        {group.totalLatencyMs != null && <span className="font-mono text-xs text-[var(--text-muted)]">{fmtMs(group.totalLatencyMs)}</span>}
        {group.traceEvents.filter(e => group.terminalBatch
          ? e.type !== 'tool_call' || e === toolCallEvents[0]
          : e.type !== 'tool_result' || e.message_id || !toolCallEvents.length).map((event, i) => <TraceEventPill key={i} event={event} />)}
        {findings.map((finding, i) => (
          <span key={i} className="text-xs text-[var(--danger)]">{t(`diagnosis.finding.${finding.category}`)}</span>
        ))}
      </button>

      <div className="mt-2 flex flex-col gap-2">
        {/* Initial environment observation precedes the first model turn. */}
        {resetMessages.map((m, i) => (
          <MessageRow
            key={`reset-${m.id ?? i}`}
            role="environment"
            content={m.content}
            msgId={m.id}
            highlightId={highlightId}
          />
        ))}

        {group.traceEvents.map((event, index) => {
          if (event.message_id) return null
          if (event.token_usage) return <div key={index} className="px-2">{event.type === 'model_generate' ? headerPerf :
            <HeaderPerfChip latency={null} ttft={null} tpot={null} inTok={event.token_usage.input ?? null}
              outTok={event.token_usage.output ?? null} />}</div>
          if (event.type === 'model_generate' && event.payload.model) return <small key={index}>{String(event.payload.model)}</small>
          return null
        })}
        {/* Assistant row */}
        {assistant && (
          <MessageRow
            role="assistant"
            content={assistant.content}
            msgId={assistant.id}
            model={assistant.model}
            highlightId={highlightId}
            headerExtra={headerPerf}
          >
            {tools}
          </MessageRow>
        )}
        {!assistant && tools}

        {/* env_exec entries */}
        {envExecs.map((ev, i) => (
          <EnvExecRow key={`env-${i}`} event={ev} />
        ))}

        {/* Loop-level errors (not tied to a tool_call) */}
        {loopErrors.map((ev, i) => (
          <LoopErrorRow key={`err-${i}`} event={ev} />
        ))}

        {/* Any residual tool messages not linked via tool_call_id */}
        {residualTools.map((m, i) => {
          // Nudge messages: role='user' AND confirmed by a 'nudge' trace event
          const isNudge = m.role === 'user' && group.traceEvents.some(
            ev => ev.type === 'nudge' && ev.message_id === m.id
          )
          if (isNudge) {
            const nudgeEvent = group.traceEvents.find(
              ev => ev.type === 'nudge' && ev.message_id === m.id
            )
            const outcome = nudgeEvent?.payload?.outcome
            return (
              <NudgeRow
                key={`nudge-${m.id ?? i}`}
                msg={m}
                outcome={outcome != null ? String(outcome) : undefined}
              />
            )
          }
          const role = isEnvironmentAttachment(m)
            ? 'environment'
            : m.role === 'tool' ? 'tool' : 'user'
          return (
            <MessageRow
              key={`residual-${m.id ?? i}`}
              role={role}
              content={m.content}
              msgId={m.id}
              highlightId={highlightId}
              toolError={m.error ?? null}
              toolFunction={m.function}
            />
          )
        })}
      </div>
    </div>
  )
}

/* ─── TracedTimeline ───────────────────────────────────────── */

export function TracedTimeline({
  groups,
  messages,
  trace,
  highlightStep,
  highlightId,
  onStepClick,
  findings = [],
  anchorPrefix,
}: {
  anchorPrefix?: string
  groups: StepGroup[]
  messages: ChatMessage[]
  trace: AgentTrace
  highlightStep: number | null
  highlightId?: string
  findings?: Finding[]
  onStepClick: (step: number) => void
}) {
  const preGroup = groups.find(g => g.step === -1)
  const agentGroups = groups.filter(g => g.step >= 0)
  const ctx = React.useMemo(
    () => buildTraceContext(messages, trace, groups),
    [messages, trace, groups]
  )

  const target = highlightId ? messages.find(m => m.id?.startsWith(highlightId)) : undefined
  const owner = target ? agentGroups.find(g => g.assistant?.id === target.id ||
    resolveToolCalls(g.assistant, g.traceEvents.filter(e => e.type === 'tool_call'), ctx).some(c => c.result?.id === target.id))
    ?? agentGroups.find(g => g.tools.some(m => m.id === target.id)) : undefined
  const focusedStep = owner?.step ?? highlightStep

  return (
    <div className="flex flex-col gap-[0.6rem]">
      {preGroup && (
        <StepBlock
          group={preGroup}
          highlightId={highlightId}
          highlighted={false}
          onStepClick={onStepClick}
          ctx={ctx}
        />
      )}
      {/* Windowed step list: short traces render in normal flow (gap 0.6rem),
          long traces mount only the visible step blocks. */}
      <VirtualList
        items={agentGroups}
        revealIndex={agentGroups.findIndex(g => g.step === focusedStep)}
        getKey={(g) => g.step}
        renderItem={(g) => (
          <StepBlock
            group={g}
            anchorId={anchorPrefix ? `${anchorPrefix}-step-${g.step}` : undefined}
            highlightId={highlightId}
            highlighted={focusedStep === g.step}
            onStepClick={onStepClick}
            ctx={ctx}
            findings={findings.filter(f => f.call_ids?.some(id =>
              g.assistant?.tool_calls?.some(call => call.id===id)
              || g.traceEvents.some(event => event.type==='tool_call' && event.payload.id===id)))}
          />
        )}
        gap={9.6}
        estimateHeight={220}
      />
    </div>
  )
}
