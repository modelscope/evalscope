import { scrollToContent } from './scrollToContent'
import { useContext, useEffect, useRef } from 'react'
import { EvidenceByMessage } from '@/contexts/EvidenceContext'
import { AlertTriangle, Wrench } from 'lucide-react'
import { useLocale } from '@/contexts/LocaleContext'
import { MsgIdChip } from './MessageComponents'
import { fmtMs } from '@/utils/formatUtils'
import { contentToText } from '@/domain/chat/messageText'
import type { ToolCallEntry } from '@/domain/trace/stepGroups'

/** Strip vendor prefixes (e.g. `toolu_` from Anthropic) and keep the unique tail. */
function shortToolId(id: string): string {
  const trimmed = id.replace(/^(toolu_|call_|tool_)/, '')
  return trimmed.slice(0, 8)
}

/** Render exact quotations as text nodes; evidence never introduces HTML. */
function EvidenceText({ text, quotes }: { text: string; quotes: string[] }) {
  const quote = quotes.filter((q) => q && text.includes(q)).sort((a, b) => text.indexOf(a) - text.indexOf(b))[0]
  if (!quote) return <>{text}</>
  const at = text.indexOf(quote)
  return (
    <>
      {text.slice(0, at)}
      <mark className="bg-[var(--warning-bg)] text-[var(--text)]">{quote}</mark>
      <EvidenceText text={text.slice(at + quote.length)} quotes={quotes} />
    </>
  )
}

/* ─── ToolCallEntry / ToolCallsGroup / ToolCallEntryRow ─────── */

/** Re-exported so call sites keep importing the entry type next to its renderer. */
export type { ToolCallEntry } from '@/domain/trace/stepGroups'

export function ToolCallsGroup({ calls, failedCallIds = [], highlightId }: { calls: ToolCallEntry[]; failedCallIds?: string[]; highlightId?: string }) {
  if (calls.length === 0) return null

  return (
    <div className="mt-2 space-y-2">
      {calls.map((call, i) => (
        <ToolCallEntryRow key={call.id || i} entry={call} failed={failedCallIds.includes(call.id)} highlightId={highlightId} />
      ))}
    </div>
  )
}

export function ToolCallEntryRow({ entry, failed = false, highlightId }: { entry: ToolCallEntry; failed?: boolean; highlightId?: string }) {
  const { t } = useLocale()
  const evidence = useContext(EvidenceByMessage)
  const hasError = failed || Boolean(entry.result?.error)
  const target = Boolean(highlightId && entry.result?.id?.startsWith(highlightId))
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => { if (target) scrollToContent(ref.current) }, [target])
  const quotes = entry.result?.id ? (evidence[entry.result.id] ?? []) : []

  return (
    <div ref={ref} className="min-w-0 rounded-md border border-[var(--border)] px-3 py-2">
      <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
        <Wrench size={12} className="shrink-0" />
        <span className="font-semibold">{entry.function}</span>
        {hasError && <span className="text-[var(--danger)]">{t('diagnosis.finding.tool_failure')}</span>}
        {entry.latencyMs != null && <span className="text-[var(--text-muted)]">{fmtMs(entry.latencyMs)}</span>}
        {entry.id && <span title={entry.id} className="text-[var(--text-muted)]">#{shortToolId(entry.id)}</span>}
      </div>
      {entry.arguments != null && (
        <div className="mt-2">
          <div className="mb-1 text-xs text-[var(--text-muted)]">{t('trace.arguments')}</div>
          <pre className="max-h-52 overflow-auto whitespace-pre-wrap rounded bg-[var(--bg-deep)] p-2 text-xs">
            {typeof entry.arguments === 'string' ? entry.arguments : JSON.stringify(entry.arguments, null, 2)}
          </pre>
        </div>
      )}
      {entry.result && (
        <div className="mt-2">
          <div className="mb-1 flex flex-wrap items-center gap-2 text-xs text-[var(--text-muted)]">
            {hasError && <AlertTriangle size={13} className="text-[var(--danger)]" />}
            {t('trace.toolResult')}
            {entry.result.id && <MsgIdChip msgId={entry.result.id} />}
          </div>
          <pre className={`overflow-auto whitespace-pre-wrap rounded p-2 text-sm leading-relaxed ${hasError
            ? 'bg-[var(--danger-bg)] text-[var(--danger)]' : 'bg-[var(--bg-deep)]'} ${target || quotes.length ? '' : 'max-h-64'}`}>
            <EvidenceText
              text={contentToText(entry.result.content) || entry.result.error?.message || ''}
              quotes={quotes}
            />
          </pre>
        </div>
      )}
    </div>
  )
}
