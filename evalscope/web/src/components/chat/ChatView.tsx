import { stepLabel } from './roleConfig'
import { scrollToContent } from './scrollToContent'
import { useState, useCallback, useMemo, useRef, useId, useEffect } from 'react'
import { AlertCircle, Flag, List, User, Star } from 'lucide-react'
import { useLocale } from '@/contexts/LocaleContext'
import type { PredictionRow, SampleDiagnosis } from '@/api/types'
import { EvidenceByMessage } from '@/contexts/EvidenceContext'
import SampleDiagnosisCard from '@/components/reports/SampleDiagnosisCard'
import { hasSystemPrompt, parseSystemUser, contentToText } from '@/domain/chat/messageText'
import { MessageRow, SystemPromptRow, HeaderPerfChip, MsgIdChip, CopyIconButton } from './MessageComponents'
import { StructuredMessages, TracedTimeline } from './AgentTraceView'
import { buildStepGroups } from '@/domain/trace/stepGroups'
import { CollapsibleJson, EvalResultPanel } from './EvalResultPanel'
import { JudgeReviewPanel } from './JudgeReviewPanel'
import { selectJudgeReview, scoreWithoutJudgeAttempts, isUsableStatus } from '@/domain/chat/judgeReview'
import DecisionPanel from './DecisionPanel'
import type { ReportMetric } from '@/domain/report/primaryMetrics'

type ChatPresentation = 'traced' | 'structured' | 'legacy'

function selectChatPresentation(prediction: Pick<PredictionRow, 'Messages' | 'AgentTrace'>): ChatPresentation {
  const hasMessages = Boolean(prediction.Messages?.length)
  const hasTrace = Boolean(prediction.AgentTrace?.events?.length)
  if (hasMessages && hasTrace) return 'traced'
  if (hasMessages) return 'structured'
  return 'legacy'
}

interface Props {
  prediction: PredictionRow
  threshold?: number
  highlightMsgId?: string
  metrics?: ReportMetric[]
  diagnosis?: SampleDiagnosis
  focusEvidence?: boolean
  focusStep?: number
  navigation?: 'sidebar' | 'toolbar' | 'answer'
}

/** Plain input/output rendering when no structured Messages or AgentTrace are available. */
function LegacyMessages({ prediction }: { prediction: PredictionRow }) {
  const isSystemMsg = hasSystemPrompt(prediction.Input)
  const { system, user } = isSystemMsg ? parseSystemUser(prediction.Input) : { system: '', user: prediction.Input }
  const headerPerf = prediction.PerfMetrics ? (
    <HeaderPerfChip
      latency={prediction.PerfMetrics.latency != null ? prediction.PerfMetrics.latency * 1000 : null}
      ttft={prediction.PerfMetrics.ttft}
      tpot={prediction.PerfMetrics.tpot}
      inTok={prediction.PerfMetrics.input_tokens}
      outTok={prediction.PerfMetrics.output_tokens}
    />
  ) : undefined
  return (
    <div className="flex flex-col gap-2">
      {system && <SystemPromptRow content={system} />}
      {/* When a system prompt was extracted but there is no user turn, `user` is
          empty; rendering the raw input here would repeat the system text. */}
      {(user || !system) && <MessageRow role="user" content={user || prediction.Input} />}
      {prediction.Generated && <MessageRow role="assistant" content={prediction.Generated} headerExtra={headerPerf} />}
    </div>
  )
}

export default function ChatView({
  prediction,
  threshold = 0.99,
  highlightMsgId,
  metrics,
  diagnosis,
  focusEvidence = false,
  focusStep,
  navigation = 'sidebar',
}: Props) {
  const { t } = useLocale()
  const showPred =
    prediction.Pred &&
    prediction.Pred !== '*Same as Generated*' &&
    prediction.Generated &&
    prediction.Pred.trim() !== prediction.Generated.trim()

  const messages = prediction.Messages
  const agentTrace = prediction.AgentTrace
  const presentation = selectChatPresentation(prediction)
  const readerRef = useRef<HTMLDivElement>(null)
  const prefix = useId()
  const hasProposal = diagnosis?.llm_status === 'ok' && Boolean(diagnosis.llm)
  const openProposal = () => {
    const details = readerRef.current?.querySelector<HTMLDetailsElement>('[data-model-proposal]')
    if (!details) return
    details.open = true
    const firstEvidence = details.querySelector('details')
    if (firstEvidence) firstEvidence.open = true
    scrollToContent(details)
  }
  const findingStep =
    agentTrace?.events.find(
      (e) => e.type === 'tool_call' && diagnosis?.findings?.some((f) => f.call_ids?.includes(String(e.payload.id))),
    )?.step ?? null
  const rootStep = focusStep ?? (
    diagnosis?.llm_status === 'ok' ? (diagnosis.llm?.root_cause_step ?? (focusEvidence ? findingStep : null)) : focusEvidence ? findingStep : null
  )
  useEffect(() => {
    if (!focusEvidence || presentation === 'traced') return
    const evidence = readerRef.current?.querySelector<HTMLElement>('[data-evidence-source]')
    scrollToContent(evidence ?? document.getElementById(`${prefix}-scoring`))
  }, [focusEvidence, presentation, diagnosis?.llm_status, prefix])
  const [pickedStep, setHighlightedStep] = useState<number | null | undefined>(undefined)
  const highlightedStep = pickedStep === undefined ? rootStep : pickedStep
  const activeMessageId = pickedStep === undefined ? highlightMsgId : undefined
  const evidenceByMessage = useMemo(() => {
    const result: Record<string, string[]> = {}
    if (diagnosis?.llm_status !== 'ok') return result
    for (const ref of diagnosis.llm?.evidence ?? []) {
      const source = diagnosis.sources?.find((s) => s.id === ref.source_id)
      const id = source?.message_index != null ? messages?.[source.message_index]?.id : null
      if (id && ref.source_id.startsWith('m:') && source?.message_index != null) {
        const original = contentToText(messages?.[source.message_index]?.content ?? '')
        if (original.split(ref.quote).length === 2) (result[id] ??= []).push(ref.quote)
      }
    }
    return result
  }, [diagnosis, messages])

  const judgeReview = useMemo(() => selectJudgeReview(prediction.Score), [prediction.Score])
  // The raw judge replies are rendered by the review panel below; drop them from the Score Detail
  // JSON so a rubric sample's 100 KB of attempts is not shown twice.
  const scoreForDetail = useMemo(() => scoreWithoutJudgeAttempts(prediction.Score), [prediction.Score])

  const stepGroups = useMemo(() => {
    if (presentation !== 'traced' || !messages || !agentTrace) return null
    return buildStepGroups(messages, agentTrace)
  }, [presentation, messages, agentTrace])

  const handleStepClick = useCallback(
    (step: number) => {
      setHighlightedStep(highlightedStep === step ? null : step)
    },
    [highlightedStep],
  )

  const goTo = (section: 'question' | 'answer' | 'scoring') => {
    if (section === 'scoring') scrollToContent(document.getElementById(`${prefix}-scoring`))
    else {
      const nodes = readerRef.current?.querySelectorAll(
        `[data-message-role="${section === 'question' ? 'user' : 'assistant'}"]`,
      )
      const node =
        section === 'question'
          ? (nodes?.[0] ?? readerRef.current?.querySelector('[data-message-role="environment"]'))
          : nodes?.[nodes.length - 1]
      scrollToContent(node as HTMLElement | undefined)
    }
  }
  const steps = stepGroups?.filter((g) => g.step >= 0) ?? []
  const answerStep = steps.filter((g) => g.assistant && contentToText(g.assistant.content).trim()).at(-1)?.step

  const answer = navigation === 'answer' && presentation === 'structured' ? messages?.at(-1) : undefined
  const perf = answer?.perf_metrics
  const toolbar = navigation === 'toolbar' || steps.length <= 4
  const traceInfo = agentTrace?.framework && (
    <div className="ml-auto text-xs text-[var(--text-muted)]">
      {[agentTrace.framework, agentTrace.environment, agentTrace.strategy].filter(Boolean).join(' · ')}
    </div>
  )
  const navButtonClass = `flex cursor-pointer items-center gap-1.5 rounded-[var(--radius-sm)] px-2 py-2 text-left font-medium text-[var(--text-muted)] hover:bg-[var(--accent-dim)] hover:text-[var(--accent)] focus-visible:text-[var(--accent)] ${toolbar ? 'shrink-0' : 'w-full'}`

  const scoring = (
    <>
      {answer && (
        <div className="mt-3 flex flex-wrap items-center gap-2">
          {answer.id && <MsgIdChip msgId={answer.id} />}
          {perf && <HeaderPerfChip latency={perf.latency != null ? perf.latency * 1000 : null}
            ttft={perf.ttft} tpot={perf.tpot} inTok={perf.input_tokens} outTok={perf.output_tokens} />}
        </div>
      )}
      <DecisionPanel metadata={prediction.Score.metadata} />

      <EvalResultPanel
        pred={prediction.Pred}
        gold={prediction.Gold}
        nScore={prediction.NScore}
        status={prediction.Status ?? undefined}
        score={scoreForDetail}
        metadata={prediction.Metadata}
        threshold={answer ? undefined : threshold}
        showPred={!!showPred}
        metrics={metrics}
        recordedError={diagnosis?.recorded_error}
      />

      {answer && judgeReview && <JudgeReviewPanel review={judgeReview} />}
    </>
  )

  return (
    <EvidenceByMessage.Provider value={evidenceByMessage}>
      <div data-sample-scroll
        className={`grid max-h-[var(--sample-reader-height,max(22rem,calc(100dvh-360px)))] ${toolbar ? 'grid-cols-1 gap-3' : 'grid-cols-1 gap-2 md:grid-cols-[150px_minmax(0,1fr)] md:gap-4'} items-start overflow-auto ${toolbar ? 'pb-2' : 'py-2'}`} ref={readerRef}>
        {!answer && <nav
          aria-label={t('trace.readingOutline')}
          data-reader-toolbar={toolbar || undefined}
          className={toolbar
            ? 'sticky top-0 z-10 flex min-w-0 flex-wrap items-center gap-1 border-b border-[var(--border)] bg-[var(--bg-card)] py-1.5 text-[13px]'
            : 'sticky top-0 z-10 flex max-h-[var(--sample-reader-height,max(22rem,calc(100dvh-380px)))] overflow-auto border-[var(--border)] bg-[var(--bg-card)] text-xs max-md:border-b max-md:[&>button]:w-auto max-md:[&>button]:max-w-36 max-md:[&>button]:shrink-0 md:block md:space-y-1 md:border-r md:pr-3'}
        >
          {diagnosis && (diagnosis.task_success !== null || !isUsableStatus(diagnosis.score_status)) && (
            <div
              className={`mr-1 shrink-0 rounded-md bg-[var(--bg-card2)] px-2 py-1 text-xs font-semibold ${diagnosis.task_success === false || !isUsableStatus(diagnosis.score_status) ? 'text-[var(--danger)]' : 'text-[var(--success)]'}`}
            >
              {t(
                !isUsableStatus(diagnosis.score_status)
                  ? 'trace.unscored'
                  : diagnosis.task_success
                    ? 'trace.passed'
                    : 'trace.failed',
              )}
            </div>
          )}
          <button
            onClick={() => goTo('question')}
            className={navButtonClass}
          >
            <User size={14} />
            {t('trace.question')}
          </button>
          {navigation === 'toolbar' && steps.length > 0 && <select
            aria-label={t('trace.locateStep')}
            className="order-last ml-auto min-w-0 max-w-full sm:max-w-64 rounded-[var(--radius-sm)] border border-[var(--border-md)] bg-[var(--field)] px-3 py-2 text-sm"
            value={highlightedStep == null ? '' : String(highlightedStep)}
            onChange={event => {
              const step = Number(event.target.value)
              setHighlightedStep(step)
              scrollToContent(document.getElementById(`${prefix}-step-${step}`))
            }}
          >
            <option value="" disabled>{t('trace.locateStep')}</option>
            {steps.map(group => <option key={group.step} value={group.step}>
              {t('trace.step')} {group.displayStep ?? group.step} · {stepLabel(group, t)}
            </option>)}
          </select>}
          {!toolbar && steps.map((g) => {
            const label = stepLabel(g, t)
            const flagged = diagnosis?.findings?.some((f) =>
              f.call_ids?.some(
                (id) =>
                  g.assistant?.tool_calls?.some((c) => c.id === id) ||
                  g.traceEvents.some((e) => e.type === 'tool_call' && e.payload.id === id),
              ),
            )
            return (
              <button
                key={g.step}
                onClick={() => {
                  setHighlightedStep(g.step)
                  scrollToContent(document.getElementById(`${prefix}-step-${g.step}`))
                }}
                aria-current={highlightedStep === g.step ? 'step' : undefined}
                className={`block w-full rounded p-2 text-left hover:bg-[var(--accent-dim)] ${highlightedStep === g.step ? 'bg-[var(--accent-dim)] text-[var(--accent)]' : 'text-[var(--text-muted)]'}`}
              >
                <span className="flex items-center gap-2">
                  {flagged ? <AlertCircle size={13} /> : <List size={13} />}
                  {t('trace.step')} {g.displayStep ?? g.step}
                </span>
                <span className="mt-1 block truncate pl-5 font-mono" title={label}>
                  {label}
                </span>
              </button>
            )
          })}
          <button
            onClick={() => {
              if (answerStep !== undefined) {
                setHighlightedStep(answerStep)
                scrollToContent(document.getElementById(`${prefix}-step-${answerStep}`))
              } else goTo('answer')
            }}
            className={navButtonClass}
          >
            <Flag size={14} />
            {t('trace.answer')}
          </button>
          <button
            onClick={() => goTo('scoring')}
            className={navButtonClass}
          >
            <Star size={14} />
            {t('trace.scoring')}
          </button>
          {toolbar && hasProposal && (
            <button onClick={openProposal} className={`${navButtonClass} diagnosis-link`}>
              {t('diagnosis.reviewModelProposal')}
            </button>
          )}
          {toolbar && traceInfo}
        </nav>}
        <div className="min-w-0 space-y-4 [overflow-wrap:anywhere]">
          {!toolbar && traceInfo}
          {presentation === 'traced' && stepGroups && messages && agentTrace ? (
            <TracedTimeline
              groups={stepGroups}
              anchorPrefix={prefix}
              messages={messages}
              trace={agentTrace}
              highlightStep={highlightedStep}
              highlightId={activeMessageId}
              onStepClick={handleStepClick}
              findings={diagnosis?.findings}
            />
          ) : presentation === 'structured' && messages ? (
            <div className="flex flex-col gap-2">
              {answer
                ? <MessageRow role="assistant" content={answer.content} msgId={answer.id} compact />
                : <StructuredMessages messages={messages} highlightId={activeMessageId} />}
            </div>
          ) : (
            <LegacyMessages prediction={prediction} />
          )}

          {agentTrace && <CollapsibleJson label={t('trace.rawTrace')} value={agentTrace} maxHeight={320} />}

          <div id={`${prefix}-scoring`} className="scroll-mt-24 border-t border-[var(--border)]" />

          {answer ? (
            <div className="text-sm">
              <span className="float-right"><CopyIconButton text={contentToText(answer.content)} /></span>
              <details>
                <summary className="cursor-pointer font-medium text-[var(--accent)]">{t('compare.scoringDetails')}</summary>
                {scoring}
              </details>
            </div>
          ) : scoring}

          {diagnosis && <SampleDiagnosisCard diagnosis={diagnosis} showFindings={!toolbar || presentation !== 'traced'} />}
          {!answer && judgeReview && <JudgeReviewPanel review={judgeReview} />}
        </div>
      </div>
    </EvidenceByMessage.Provider>
  )
}
