import React, { useState } from 'react'
import {
  ChevronDown,
  ChevronRight,
  ClipboardCheck,
  Scissors,
  Target,
  Gauge,
  FileJson,
  Database,
} from 'lucide-react'
import { useLocale } from '@/contexts/LocaleContext'
import MarkdownRenderer from '@/components/ui/MarkdownRenderer'
import ScoreBadge from '@/components/ui/ScoreBadge'
import JsonViewer from '@/components/ui/JsonViewer'
import { RATIO_PERCENT_SEMANTICS } from '@/domain/report/primaryMetrics'
import { formatMetric, formatMetricIdentityLabel } from '@/domain/metric'
import type { ReportMetric } from '@/domain/report/primaryMetrics'
import { decisionObservation } from '@/domain/report/decisionDiagnostics'

/* ─── CollapsibleJson ──────────────────────────────────────── */

export function CollapsibleJson({
  label,
  value,
  maxHeight = 200,
  defaultOpen = false,
  icon,
}: {
  label: string
  value: unknown
  maxHeight?: number
  defaultOpen?: boolean
  icon?: React.ReactNode
}) {
  const [open, setOpen] = useState(defaultOpen)
  const isEmpty =
    value == null ||
    (typeof value === 'object' && Object.keys(value as object).length === 0) ||
    value === '{}'
  if (isEmpty) return null
  return (
    <div className="mt-[0.4rem]">
      <button
        onClick={() => setOpen(v => !v)}
        aria-expanded={open}
        className="inline-flex min-h-8 items-center gap-1.5 bg-transparent px-0 py-1 text-xs font-medium text-[var(--text-muted)] hover:text-[var(--text)]"
      >
        {open ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
        {icon && <span className="inline-flex items-center">{icon}</span>}
        <span className="uppercase tracking-wide font-semibold">{label}</span>
      </button>
      {open && (
        <div className="mt-[0.3rem] rounded-[0.4rem] overflow-hidden border border-[var(--border)]">
          <JsonViewer value={value} maxHeight={maxHeight} />
        </div>
      )}
    </div>
  )
}

/* ─── EvalResultPanel ──────────────────────────────────────── */

export interface EvalResultPanelProps {
  pred: string
  gold: string | string[]
  /** ``null`` when the sample has no usable score. */
  nScore: number | null
  /** Mirrors ``ScoreStatus``; explains why a score is unavailable. */
  status?: string
  score: Record<string, unknown>
  metadata: unknown
  threshold: number
  showPred: boolean
  metrics?: ReportMetric[]
  compact?: boolean
  recordedError?: string | null
}

const STATUS_LABEL_KEYS: Record<string, string> = {
  transport_error: 'prediction.statusTransportError',
  parse_error: 'prediction.statusParseError',
  invalid_session: 'prediction.statusInvalidSession',
  excluded: 'prediction.statusExcluded',
}

const eyebrowBase = 'type-label-xs mb-2 flex items-center gap-1.5'

export function EvalResultPanel({
  pred,
  gold,
  nScore,
  status,
  score,
  metadata,
  threshold,
  showPred,
  metrics,
  compact = false,
  recordedError,
}: EvalResultPanelProps) {
  const { t } = useLocale()
  const decision = decisionObservation(score.metadata)
  const values = score.value as Record<string, unknown> | undefined
  const mainName = typeof score.main_score_name === 'string' ? score.main_score_name : Object.keys(values ?? {})[0]
  const metricFor = (name: string) => metrics?.find(m => m.identity.name === name && m.identity.aggregation === 'mean')
    ?? metrics?.find(m => m.identity.name === name)
  const mainMetric = mainName ? metricFor(mainName) : undefined
  const mainRaw = values?.[mainName]
  const mainValue = typeof mainRaw === 'boolean' ? Number(mainRaw) : typeof mainRaw === 'number' ? mainRaw : nScore
  const secondaryValues = Object.entries(values ?? {}).filter(([name, value]) =>
    name !== mainName && (typeof value === 'number' || typeof value === 'boolean'),
  )
  const decisionMae = decision?.continuous && typeof values?.mae === 'number' ? values.mae : null
  const isSameAsGenerated = pred === '*Same as Generated*' || pred === ''
  const metaStr = (() => {
    if (metadata == null) return ''
    if (typeof metadata === 'object') return JSON.stringify(metadata)
    return String(metadata)
  })()
  const hasMetadata = metaStr && metaStr !== '{}' && metaStr !== 'null'

  const goldAnswers = (Array.isArray(gold) ? gold : [gold]).filter(answer => answer.trim() && answer !== '*No Gold Provided*')
  const panel = (
    <section
      className="@container overflow-hidden rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)] shadow-[var(--shadow-sm)]"
      style={{ animation: 'fadeInUp 300ms ease-out 160ms both' }}
    >
      <div className="flex items-center gap-2 border-b border-[var(--border)] bg-[var(--bg-card2)] px-4 py-3">
        <ClipboardCheck size={15} className="text-[var(--text-muted)]" />
        <span className="type-label-xs">
          {t('prediction.evalResult')}
        </span>
      </div>

      <div
        className={`grid grid-cols-1 gap-0 px-4 py-4 ${
          decision || !goldAnswers.length ? '' : showPred
            ? '@xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_minmax(9rem,auto)]'
            : '@xl:grid-cols-[minmax(0,1fr)_minmax(9rem,auto)]'
        }`}
      >
        {!decision && showPred && (
          <div className="pb-4 @xl:border-r @xl:border-[var(--border)] @xl:pb-0 @xl:pr-4">
            <div className={eyebrowBase}>
              <Scissors size={13} />
              {t('prediction.extractedAnswer')}
            </div>
            {isSameAsGenerated ? (
              <span className="text-xs text-[var(--text-muted)] opacity-50 italic">
                = Generated
              </span>
            ) : (
              <div className="type-body-sm text-[var(--text)]">
                <MarkdownRenderer content={pred} />
              </div>
            )}
          </div>
        )}

        {!decision && goldAnswers.length > 0 && <div className={`${showPred ? 'border-t border-[var(--border)] py-4 @xl:border-t-0 @xl:px-4 @xl:py-0' : 'pb-4 @xl:border-r @xl:border-[var(--border)] @xl:pb-0 @xl:pr-4'} @xl:border-r`}>
          <div className={eyebrowBase}>
            <Target size={13} />
            {t('prediction.expectedAnswer')}
          </div>
          <div className="type-body-sm text-[var(--text)]">
            {Array.isArray(gold) ? (
              <ul className="list-disc space-y-1 pl-4">
                {goldAnswers.map((answer, index) => (
                  <li key={`${index}-${answer}`}>
                    <MarkdownRenderer content={answer} />
                  </li>
                ))}
              </ul>
            ) : (
              <MarkdownRenderer content={gold} />
            )}
          </div>
        </div>}

        <div className={decision ? '' : 'border-t border-[var(--border)] pt-4 @xl:border-t-0 @xl:pl-4 @xl:pt-0'}>
          <div className={eyebrowBase}>
            <Gauge size={13} />
            {t('prediction.score')}
          </div>
          <div className="flex flex-col gap-1">
            {nScore === null ? (
              <>
                <span
                  className="inline-block self-start px-2.5 py-0.5 rounded-full border text-sm font-bold"
                  style={{
                    backgroundColor: 'var(--warning-bg)',
                    borderColor: 'var(--warning-border)',
                    color: 'var(--warning-text)',
                  }}
                >
                  {t('prediction.unavailable')}
                </span>
                <span className="type-body-xs text-[var(--text-muted)]">
                  {status && STATUS_LABEL_KEYS[status] ? t(STATUS_LABEL_KEYS[status]) : t('prediction.unavailableHint')}
                </span>
              </>
            ) : (
              <>
                {decisionMae !== null ? (
                  <span className="font-mono tabular-nums">MAE ↓ · {formatMetric(decisionMae, null).primary}</span>
                ) : (
                  <>
                    {mainName && <span className="type-body-xs text-[var(--text-muted)]">
                      {mainMetric ? formatMetricIdentityLabel(mainMetric.identity, mainMetric.semantics) : mainName}
                    </span>}
                    <ScoreBadge score={mainMetric ? mainValue ?? nScore : nScore} semantics={mainMetric?.semantics ?? RATIO_PERCENT_SEMANTICS} className="self-start" />
                  </>
                )}
                <span className="type-body-xs text-[var(--text-muted)]">
                  {nScore >= threshold ? t('prediction.aboveFilter') : t('prediction.belowFilter')} · {threshold}
                </span>
              </>
            )}
          </div>
        </div>
      </div>

      {secondaryValues.length > 0 && <dl className="flex flex-wrap gap-x-6 gap-y-3 border-t border-[var(--border)] px-4 py-3">
        {secondaryValues.map(([name, value]) => {
          const metric = metricFor(name)
          return <div key={name} className="flex items-center gap-2 text-sm">
            <dt className="text-[var(--text-muted)]">
              {metric ? formatMetricIdentityLabel(metric.identity, metric.semantics) : name}
            </dt>
            <dd><ScoreBadge score={Number(value)} semantics={metric?.semantics} /></dd>
          </div>
        })}
      </dl>}

      {(Object.keys(score).length > 0 || hasMetadata) && (
        <div className="flex flex-col gap-1 border-t border-[var(--border)] px-4 py-3">
          {Object.keys(score).length > 0 && (
            <CollapsibleJson
              label={t(decision ? 'reportDetail.decisionScoreJson' : 'prediction.scoreJson')}
              value={score}
              maxHeight={200}
              icon={<FileJson size={11} />}
            />
          )}
          {hasMetadata && (
            <CollapsibleJson
              label={t('prediction.metadata')}
              value={metadata}
              maxHeight={250}
              icon={<Database size={11} />}
            />
          )}
        </div>
      )}
    </section>
  )
  const result = compact ? <details className="group rounded-[var(--radius)] border border-[var(--border)]">
    <summary className="flex cursor-pointer list-none flex-wrap items-center gap-x-4 gap-y-2 bg-[var(--bg-card2)] rounded-[var(--radius)] px-3 py-3 text-sm [&::-webkit-details-marker]:hidden">
      <span className="flex shrink-0 items-center gap-2 font-medium"><ChevronRight size={14} className="group-open:rotate-90" />{t('prediction.evalResult')}</span>
      <span className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-2">
        {showPred && pred && <span className="max-w-[min(100%,12rem)] truncate" title={pred}>{t('prediction.extractedAnswer')}: {pred}</span>}
        {goldAnswers.length > 0 && <span className="max-w-[min(100%,12rem)] truncate" title={goldAnswers.join(' / ')}>{t('prediction.expectedAnswer')}: {goldAnswers.join(' / ')}</span>}
        {nScore === null ? <span className="text-[var(--warning-text)]">{t('prediction.unavailable')}</span> : <>
          <span className="inline-flex max-w-full flex-wrap items-center gap-2"><span className="text-xs text-[var(--text-muted)]">{mainMetric ? formatMetricIdentityLabel(mainMetric.identity, mainMetric.semantics) : mainName}</span><ScoreBadge score={mainValue ?? nScore} semantics={mainMetric?.semantics ?? RATIO_PERCENT_SEMANTICS} /></span>
          {secondaryValues.map(([name, value]) => {
            const metric = metricFor(name)
            return <span key={name} className="inline-flex max-w-full flex-wrap items-center gap-2"><span className="text-xs text-[var(--text-muted)]">{metric ? formatMetricIdentityLabel(metric.identity, metric.semantics) : name}</span><ScoreBadge score={Number(value)} semantics={metric?.semantics} /></span>
          })}
        </>}
      </span>
    </summary>
    {panel}
  </details> : panel
  if (!recordedError) return result
  return <div className="space-y-2">
    <div className="rounded-lg border border-[var(--warning-border)] bg-[var(--warning-bg)] px-3 py-2">
      <p className="text-xs font-medium text-[var(--warning-text)]">{t('diagnosis.recordedError')}</p>
      <p className="whitespace-pre-wrap break-words text-sm">{recordedError}</p>
    </div>
    {result}
  </div>
}
