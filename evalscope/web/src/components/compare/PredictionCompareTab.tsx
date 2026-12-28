import type { SampleDiagnosis } from '@/api/types'
import { Link } from 'react-router-dom'
import { ArrowDown, ArrowUp } from 'lucide-react'
import { parseReportRef } from '@/domain/report/reportRef'
import { formatMetric } from '@/domain/metric'
import { RATIO_PERCENT_SEMANTICS } from '@/domain/report/primaryMetrics'
import type { ReportMetric } from '@/domain/report/primaryMetrics'
import Badge from '@/components/ui/Badge'
import Button from '@/components/ui/Button'
import Card from '@/components/ui/Card'
import Eyebrow from '@/components/ui/Eyebrow'
import ErrorAlert from '@/components/ui/ErrorAlert'
import ScoreBadge from '@/components/ui/ScoreBadge'
import Select from '@/components/ui/Select'
import Skeleton from '@/components/ui/Skeleton'
import SegmentedControl, { type SegmentedOption } from '@/components/ui/SegmentedControl'
import ScoreThresholdInput from '@/components/ui/ScoreThresholdInput'
import SampleNavigator from '@/components/reports/SampleNavigator'
import ChatView from '@/components/chat/ChatView'
import { MessageRow, SystemPromptRow } from '@/components/chat/MessageComponents'
import EmptyStateSystem from '@/components/common/EmptyStateSystem'
import {
  MODEL_PALETTE,
  type MergedPrediction,
  type PerModelFilter,
  type PredictionFilter,
  type Translate,
} from '@/components/compare/compareSlots'

export default function PredictionCompareTab({
  reportNames,
  metricsByReport,
  displayNames,
  displayLabels,
  predCommonDatasets,
  datasetLabels,
  selectedDs,
  setSelectedDs,
  subsets,
  selectedSubset,
  setSelectedSubset,
  perModelFilter,
  setPerModelFilter,
  threshold,
  setThreshold,
  aboveRates,
  partial,
  mergedPredictions,
  filtered,
  currentRow,
  page,
  setPage,
  totalPages,
  predictionsLoading,
  predictionsError,
  onRetryPredictions,
  t,
}: {
  reportNames: string[]
  metricsByReport?: Record<string, ReportMetric[]>
  displayNames: Record<string, string>
  displayLabels: Record<string, string>
  predCommonDatasets: string[]
  datasetLabels: Record<string, string>
  selectedDs: string
  setSelectedDs: (ds: string) => void
  subsets: string[]
  selectedSubset: string
  setSelectedSubset: (s: string) => void
  perModelFilter: PredictionFilter
  setPerModelFilter: (f: PredictionFilter) => void
  threshold: number
  setThreshold: (n: number) => void
  aboveRates: Record<string, number>
  partial?: boolean
  mergedPredictions: MergedPrediction[]
  filtered: MergedPrediction[]
  currentRow: MergedPrediction | null
  page: number
  setPage: (p: number) => void
  totalPages: number
  predictionsLoading: boolean
  predictionsError: string
  onRetryPredictions: () => void
  t: Translate
}) {
  // ── Filter helpers ──────────────────────────────────────────────
  const individual = perModelFilter === 'split' ? {} : perModelFilter
  const firstFilter = individual[reportNames[0]] ?? 'any'
  const uniform = reportNames.every(name => (individual[name] ?? 'any') === firstFilter)
  const presetValue = perModelFilter === 'split' ? 'split' : uniform ? firstFilter : ''

  if (predCommonDatasets.length === 0) {
    return (
      <Card>
        <EmptyStateSystem
          reason="no-match"
          context={{ view: 'compare' }}
          hint={t('compare.noCommon')}
        />
      </Card>
    )
  }

  // A split is a condition across reports, independent of each model's tri-state filter.
  type Preset = PerModelFilter | 'split'
  const presetOptions: SegmentedOption<Preset>[] = [
    { value: 'any', label: t('common.all') },
    { value: 'above', label: t('compare.allAbove') },
    { value: 'below', label: t('compare.allBelow') },
    { value: 'split', label: t('compare.split'), title: t('compare.splitHint') },
  ]
  const applyPreset = (next: Preset | '') => {
    if (!next) return
    if (next === 'split') setPerModelFilter('split')
    else if (next === 'any') setPerModelFilter({})
    else setPerModelFilter(Object.fromEntries(reportNames.map(name => [name, next])))
    setPage(1)
  }
  const modelColumns = reportNames.length === 2 ? 'md:grid-cols-2' : 'lg:grid-cols-3'
  const modelFilterOptions: SegmentedOption<PerModelFilter>[] = [
    { value: 'any', label: t('compare.any') },
    {
      value: 'above',
      label: t('prediction.above'),
      accessibleLabel: t('prediction.aboveFilter'),
      icon: <ArrowUp size={12} />,
    },
    {
      value: 'below',
      label: t('prediction.below'),
      accessibleLabel: t('prediction.belowFilter'),
      icon: <ArrowDown size={12} />,
    },
  ]

  return (
    <div className="flex flex-col gap-4">
      {/* ── Dataset controls + per-model filters ── */}
      <div
        data-testid="prediction-controls"
        className="flex flex-col gap-3 rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)] p-4"
      >
        <div className="grid grid-cols-2 items-end gap-3 max-sm:[&>div:first-child]:col-span-2 sm:grid-cols-[1fr_1fr_8rem]">
          <div className="min-w-0">
            <Select
              label={t('compare.selectDataset')}
              options={predCommonDatasets.map((ds) => ({ value: ds, label: datasetLabels[ds] || ds }))}
              value={selectedDs}
              onChange={(v) => { setSelectedDs(v); setSelectedSubset('') }}
              placeholder={`-- ${t('compare.selectDataset')} --`}
            />
          </div>
          {subsets.length > 0 && (
            <div className="min-w-0">
              <Select
                label={t('compare.selectSubset')}
                options={subsets.map((s) => ({ value: s, label: s }))}
                value={selectedSubset}
                onChange={setSelectedSubset}
                placeholder={`-- ${t('compare.selectSubset')} --`}
              />
            </div>
          )}
          {subsets.length === 0 && <div aria-hidden="true" className="hidden sm:block" />}
          <ScoreThresholdInput
            id="compare-score-threshold"
            value={threshold}
            onChange={(next) => { setThreshold(next); setPage(1) }}
            label={t('compare.scoreThreshold')}
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border)] pt-3">
          <Eyebrow as="span">{t('compare.filterByModel')}</Eyebrow>
          <SegmentedControl
            options={presetOptions}
            value={presetValue}
            className="flex-wrap [&>button]:shrink-0"
            onChange={applyPreset}
            ariaLabel={t('compare.filterByModel')}
            size="sm"
          />
        </div>

        {presetValue === 'split' && <p className="text-xs text-[var(--text-muted)]">{t('compare.splitHint')}</p>}

        {/* Per-model tri-state filters */}
        <div
          data-testid="prediction-model-filters"
          className={`grid grid-cols-1 gap-2 ${modelColumns}`}
        >
          {reportNames.map((name, idx) => {
            const palette = MODEL_PALETTE[idx] ?? MODEL_PALETTE[0]
            const cur = individual[name] ?? 'any'
            const rate = aboveRates[name]
            const modelLabel = displayLabels[name]
              ?? displayNames[name]
              ?? (parseReportRef(name).modelId || name)
            return (
              <div
                key={name}
                className="flex min-w-0 flex-col gap-2 rounded-[var(--radius-sm)] border border-[var(--border)] bg-[var(--bg-card2)] p-3"
              >
                <div className="flex min-w-0 items-center gap-2">
                  <span
                    className="inline-block h-2.5 w-2.5 shrink-0 rounded-full"
                    style={{ backgroundColor: palette.dot }}
                  />
                  <span
                    className="min-w-0 flex-1 truncate text-xs font-medium text-[var(--text)]"
                    title={modelLabel}
                  >
                    {displayNames[name] || modelLabel}
                  </span>
                  {rate !== undefined && mergedPredictions.length > 0 && (
                    <Badge variant="default" title={t('compare.aboveRate')} className="shrink-0">
                      {formatMetric(rate, RATIO_PERCENT_SEMANTICS).primary}
                    </Badge>
                  )}
                </div>

                {/* Tri-state chips. This is the model's filter group, so it
                    carries the per-model label. */}
                <SegmentedControl
                  options={modelFilterOptions}
                  value={cur}
                  onChange={(next) => { setPerModelFilter({ ...individual, [name]: next }); setPage(1) }}
                  ariaLabel={`${t('compare.filterByModel')}: ${modelLabel}`}
                  size="sm"
                  fullWidth
                />
              </div>
            )
          })}
        </div>
      </div>

      {partial && <p role="status" className="text-sm text-[var(--text-muted)]">{t('compare.partial')}</p>}

      {/* ── Stats Bar + Pagination ── */}
      {!predictionsLoading && mergedPredictions.length > 0 && (
        <div className="flex items-center justify-between px-4 py-2.5 rounded-[var(--radius)] bg-[var(--bg-card)] border border-[var(--border)] gap-2 flex-wrap">
          <span className="text-sm text-[var(--text-muted)]">
            {t('compare.showing')}{' '}
            <strong className="text-[var(--text)]">{filtered.length}</strong>{' '}
            {t('compare.of')}{' '}
            <strong className="text-[var(--text)]">{mergedPredictions.length}</strong>{' '}
            {t('compare.predictions')}
          </span>
          <SampleNavigator page={page} total={totalPages} onPageChange={setPage}>
            <span className="min-w-[5rem] text-center text-sm tabular-nums text-[var(--text-muted)]">
              {t('compare.sample')} {page} / {totalPages}
            </span>
          </SampleNavigator>
        </div>
      )}

      {/* ── Loading skeleton ── */}
      {predictionsLoading && <Skeleton height={400} />}

      {predictionsError && (
        <ErrorAlert className="flex items-center justify-between gap-3">
          <span className="type-body-sm break-words">{predictionsError}</span>
          <Button size="sm" variant="outline" onClick={onRetryPredictions}>
            {t('common.retry')}
          </Button>
        </ErrorAlert>
      )}

      {/* ── ChatView Columns ── */}
      {!predictionsLoading && currentRow && (
        <PredictionColumns reportNames={reportNames} metricsByReport={metricsByReport} displayNames={displayNames}
          displayLabels={displayLabels} selectedDs={selectedDs} selectedSubset={selectedSubset}
          models={currentRow.models} threshold={threshold} t={t} />
      )}

      {/* ── Empty state ── */}
      {!predictionsLoading && !predictionsError && mergedPredictions.length === 0 && (
        <Card>
          <EmptyStateSystem reason="no-data" context={{ view: 'compare' }} />
        </Card>
      )}

      {!predictionsLoading && !predictionsError && mergedPredictions.length > 0 && filtered.length === 0 && (
        <Card>
          <EmptyStateSystem reason="no-match" context={{ view: 'compare' }} />
        </Card>
      )}
    </div>
  )
}

export function PredictionColumns({
  reportNames, metricsByReport, displayNames, displayLabels, selectedDs, selectedSubset, models, threshold,
  rootPath, diagnosis, verdicts, t,
}: {
  reportNames: string[]
  metricsByReport?: Record<string, ReportMetric[]>
  displayNames: Record<string, string>
  displayLabels: Record<string, string>
  selectedDs: string
  selectedSubset: string
  models: MergedPrediction['models']
  threshold?: number
  rootPath?: string
  diagnosis?: SampleDiagnosis
  verdicts?: boolean[]
  t: Translate
}) {
  const modelColumns = reportNames.length === 2 ? 'md:grid-cols-2' : 'lg:grid-cols-3'
  // Only native, matched single-turn text reviews have a verified shared prompt.
  const shared = verdicts && reportNames.every(name => {
    const row = models[name]
    const messages = row?.Messages
    return !row?.AgentTrace && messages && messages.at(-1)?.role === 'assistant'
      && ['user,assistant', 'system,user,assistant'].includes(messages.map(m => m.role).join(','))
      && messages.every(m => !m.tool_calls?.length &&
        (typeof m.content === 'string' || m.content.every(part => part.type === 'text')))
  })
  return (
    <div className={`grid min-w-0 grid-cols-1 gap-3 ${modelColumns}`}>
      {shared && (
        <div className="col-span-full max-h-60 min-w-0 space-y-2 overflow-auto [overflow-wrap:anywhere]">
          {models[reportNames[0]].Messages?.slice(0, -1).map(m => m.role === 'system'
            ? <SystemPromptRow key={m.role} content={m.content} />
            : <MessageRow key={m.role} role="user" content={m.content} labelOverride={t('trace.question')} />)}
        </div>
      )}
      {reportNames.map((name, idx) => {
        const palette = MODEL_PALETTE[idx] ?? MODEL_PALETTE[0]
        const modelRow = models[name]
        if (!modelRow) return null
        const { runId, modelId } = parseReportRef(name)
        const params = new URLSearchParams({ root_path: rootPath ?? '', tab: 'predictions',
          dataset: selectedDs, subset: selectedSubset, sample: modelRow.Index })
        return (
          <div
            key={name}
            className="flex flex-col rounded-[var(--radius)] border overflow-hidden"
            style={{ borderColor: palette.border, background: palette.bg }}
          >
            {/* Column Header */}
            <div
              className="flex items-center justify-between px-4 py-2.5 border-b shrink-0"
              style={{ borderColor: palette.border, background: palette.headerBg }}
            >
              <div className="flex items-center gap-2 min-w-0">
                <span
                  className="inline-block w-2.5 h-2.5 rounded-full shrink-0"
                  style={{ backgroundColor: palette.dot }}
                />
                <span
                  className="text-sm font-semibold truncate"
                  style={{ color: palette.dot }}
                  title={displayLabels[name] ?? displayNames[name] ?? (parseReportRef(name).modelId || name)}
                >
                  {displayNames[name] ?? displayLabels[name] ?? (parseReportRef(name).modelId || name)}
                </span>
              </div>
              {verdicts && (
                <span className={`ml-2 shrink-0 text-xs font-medium ${verdicts[idx] ? 'text-[var(--success)]' : 'text-[var(--danger)]'}`}>
                  {t(verdicts[idx] ? 'trace.passed' : 'trace.failed')}
                </span>
              )}
              {rootPath ? (
                <Link className="ml-auto shrink-0 pl-2 text-xs underline" target="_blank" rel="noopener"
                  title={t('compare.openSample')}
                  to={`/reports/${encodeURIComponent(runId)}/${encodeURIComponent(modelId)}?${params}`}>
                  #{modelRow.Index}
                </Link>
              ) : <span className="ml-auto text-xs">#{modelRow.Index}</span>}
              {/*
                Native normalized score with a neutral gradient, independent
                of the view threshold. The threshold only filters
                rows in this view and is not a pass/fail verdict.
              */}
              {modelRow.NScore === null ? (
                <span className="ml-2 shrink-0 text-xs font-mono text-[var(--text-muted)]">
                  {t('prediction.unavailable')}
                </span>
              ) : (
                <ScoreBadge
                  score={modelRow.NScore}
                  semantics={metricsByReport?.[name]?.find(m => m.identity.name === modelRow.Score.main_score_name)?.semantics ?? RATIO_PERCENT_SEMANTICS}
                  className="ml-2 shrink-0 text-[var(--text)]!"
                />
              )}
            </div>

            {/* ChatView */}
            <div
              className="min-w-0 flex-1 bg-[var(--bg-card)] p-2 sm:px-3 [--sample-reader-height:max(23rem,60dvh)]"
            >
              <ChatView key={`${selectedDs}/${selectedSubset}/${modelRow.Index}`} navigation={shared ? 'answer' : 'toolbar'} prediction={modelRow} diagnosis={idx === 1 ? diagnosis : undefined} threshold={threshold} metrics={metricsByReport?.[name]} />
            </div>
          </div>
        )
      })}
    </div>
  )
}
