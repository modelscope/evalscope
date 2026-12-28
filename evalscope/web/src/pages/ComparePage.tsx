import { useCallback, useEffect, useMemo, useState } from 'react'
import { AlertCircle, ArrowLeftRight } from 'lucide-react'
import { useLocale } from '@/contexts/LocaleContext'
import { useReportCache, useScan } from '@/contexts/ReportsContext'
import { useAsyncResource } from '@/hooks/useAsyncResource'
import { useScopedState } from '@/hooks/useScopedState'
import { useQueryParams } from '@/hooks/useQueryParams'
import SegmentedControl from '@/components/ui/SegmentedControl'
import Select from '@/components/ui/Select'
import OutcomePanel from '@/components/compare/OutcomePanel'
import { isDomainError } from '@/api/errors'
import { compareReports, getPredictions } from '@/api/reports'
import type { ReportData } from '@/api/types'
import {
  buildDisplayLabels,
  compatibilityReason,
  getDisplayNames,
  MAX_COMPARE_SLOTS,
  togglePredictionSelection,
} from '@/domain/compare/selection'
import { metricComparisonKey } from '@/domain/compare/scoreMatrix'
import { datasetLabel, primaryMetricOf } from '@/domain/report/primaryMetrics'
import { formatMetricIdentityLabel } from '@/domain/metric'
import type { MetricSemantics } from '@/domain/metric'
import Breadcrumb from '@/components/ui/Breadcrumb'
import Button from '@/components/ui/Button'
import Callout from '@/components/ui/Callout'
import Card from '@/components/ui/Card'
import Tabs from '@/components/ui/Tabs'
import Skeleton from '@/components/ui/Skeleton'
import ErrorAlert from '@/components/ui/ErrorAlert'
import EmptyStateSystem from '@/components/common/EmptyStateSystem'
import CompareReportRail from '@/components/compare/CompareReportRail'
import ScoreMatrixTab from '@/components/compare/ScoreMatrixTab'
import PredictionCompareTab from '@/components/compare/PredictionCompareTab'
import { mergePredictions, matchesPrediction, metricsForDataset, reportSubsets, type MergedPrediction, type PredictionFilter } from '@/components/compare/compareSlots'

// ------------------------------------------------------------------ //
// Types                                                               //
// ------------------------------------------------------------------ //

/** Stable placeholders so an unresolved read keeps a single identity. */
const EMPTY_REPORT_LIST: ReportData[] = []
const EMPTY_MERGED: MergedPrediction[] = []

function commonNames(sets: Set<string>[]): string[] {
  const [first, ...rest] = sets
  return first ? [...first].filter(name => rest.every(set => set.has(name))) : []
}

// ------------------------------------------------------------------ //
// Main Component                                                      //
// ------------------------------------------------------------------ //

export default function ComparePage() {
  const { t } = useLocale()
  const qp = useQueryParams()
  const { rootPath: ctxRootPath, scanToken, setRootPath } = useScan()
  const { loadMultiReports, loading, reportCache } = useReportCache()

  // Score comparison consumes the complete URL selection. Prediction comparison
  // derives its own bounded subset below.
  const rootPath = qp.get('root_path') || ctxRootPath
  // Key the memo on a stable string: `useQueryParams` returns a fresh object each render, so a raw
  // `[qp]` dependency would rebuild the array every render and re-fire the load effect in a loop.
  const reportKey = qp.getList('report').filter(Boolean).join(';')
  const reportNames = useMemo(
    () => (reportKey ? reportKey.split(';') : []),
    [reportKey],
  )

  // State
  const [activeTab, setActiveTab] = useState<'score' | 'prediction'>('score')
  const [addInput, setAddInput] = useState('')
  const [showAddInput, setShowAddInput] = useState(false)
  const [pickedBaseline, setBaseline] = useState('')
  const scoreBaseline = reportNames.includes(pickedBaseline) ? pickedBaseline : reportNames[0]
  const [reportSearch, setReportSearch] = useState('')

  // Prediction tab state
  const [predictionSelection, setPredictionSelection] = useState<string[]>(
    () => reportNames.slice(0, MAX_COMPARE_SLOTS),
  )
  const predictionReportNames = useMemo(
    () => predictionSelection.filter((name) => reportNames.includes(name)),
    [predictionSelection, reportNames],
  )
  const [predictionVisited, setPredictionVisited] = useState(false)
  const [view, setView] = useState<'outcomes' | 'scores'>(reportNames.length === 2 ? 'outcomes' : 'scores')
  const [pickedDs, setSelectedDs] = useState('')
  const [pickedSubset, setSelectedSubset] = useState('')
  const [perModelFilter, setPerModelFilter] = useState<PredictionFilter>({})
  const [threshold, setThreshold] = useState(0.99)

  // Sync root path
  useEffect(() => {
    if (rootPath && rootPath !== ctxRootPath) setRootPath(rootPath)
  }, [rootPath, ctxRootPath, setRootPath])

  // Load score data and per-report cache (datasets/subsets) in one cache-aware pass
  const scores = useAsyncResource(
    (signal) => loadMultiReports(reportNames, rootPath, scanToken, signal),
    [reportNames, loadMultiReports, rootPath, scanToken],
    { enabled: reportNames.length >= 2, fallbackMessage: t('common.loadError') },
  )
  const reports = scores.data ?? EMPTY_REPORT_LIST
  // Resolved either way: a failure is still an answer, and the view stops waiting.
  const dataLoaded = !scores.loading && (scores.data !== undefined || Boolean(scores.error))
  const scoreLoadError = scores.error

  // ------------------------------------------------------------------ //
  // Score Tab Data                                                      //
  // ------------------------------------------------------------------ //

  const { scoreTableData, scoreTableColumns, displayNames, scoreSemantics } = useMemo(() => {
    const displayNames = getDisplayNames(reportNames)
    if (!reports.length) {
      return { scoreTableData: [], scoreTableColumns: [], displayNames, scoreSemantics: {} }
    }

    const byReport: Record<string, Record<string, number>> = {}
    const datasetsByReport: Record<string, Set<string>> = {}
    const labelsByDataset: Record<string, string> = {}
    const groups: Record<string, {
      id: string
      datasetId: string
      metricLabel: string
      semantics: MetricSemantics | undefined
    }> = {}
    for (const r of reports) {
      const key = (r as ReportData & { _reportRef?: string })._reportRef ?? r.model_name
      if (!byReport[key]) byReport[key] = {}
      if (!datasetsByReport[key]) datasetsByReport[key] = new Set()
      const primary = primaryMetricOf(r)
      if (!primary) continue
      const groupId = JSON.stringify([
        r.dataset_name,
        metricComparisonKey(primary.identity, primary.semantics),
      ])
      byReport[key][groupId] = primary.score
      datasetsByReport[key].add(r.dataset_name)
      labelsByDataset[r.dataset_name] = datasetLabel(r)
      groups[groupId] = {
        id: groupId,
        datasetId: r.dataset_name,
        metricLabel: formatMetricIdentityLabel(primary.identity, primary.semantics, primary.legacy_name),
        semantics: primary.semantics,
      }
    }

    const reportKeys = reportNames.filter((n) => byReport[n])
    const dsLists = reportKeys.map((k) => datasetsByReport[k])
    const commonSet = new Set(commonNames(dsLists))
    const scoreGroups = Object.values(groups)
      .filter((group) => commonSet.has(group.datasetId))
      .sort((left, right) => (
        left.datasetId.localeCompare(right.datasetId)
        || left.metricLabel.localeCompare(right.metricLabel)
        || left.id.localeCompare(right.id)
      ))
    const semanticsByGroup: Record<string, MetricSemantics | undefined> = {}

    const rows: Record<string, unknown>[] = scoreGroups.map((group) => {
      const row: Record<string, unknown> = {
        dataset: labelsByDataset[group.datasetId] || group.datasetId,
        dataset_id: group.id,
        source_dataset_id: group.datasetId,
        metric: group.metricLabel,
      }
      const availableScores = reportKeys.flatMap((key) => {
        const score = byReport[key][group.id]
        return typeof score === 'number' && Number.isFinite(score) ? [score] : []
      })
      const lowerIsBetter = group.semantics?.direction === 'lower_is_better'
      const bestScore = availableScores.length > 0
        ? lowerIsBetter ? Math.min(...availableScores) : Math.max(...availableScores)
        : null
      reportKeys.forEach((key) => {
        const score = byReport[key][group.id]
        if (typeof score !== 'number' || !Number.isFinite(score)) return
        row[key] = score
        row[`${key}_best`] = score === bestScore && availableScores.length > 1
      })
      semanticsByGroup[group.id] = group.semantics
      return row
    })

    const columns = [
      { key: 'dataset', label: t('compare.dataset') },
      ...reportKeys.map((k) => ({ key: k, label: displayNames[k] })),
    ]

    return { scoreTableData: rows, scoreTableColumns: columns, displayNames, scoreSemantics: semanticsByGroup }
  }, [reports, reportNames, t])

  // ------------------------------------------------------------------ //
  // Prediction Tab Data                                                 //
  // ------------------------------------------------------------------ //

  const predCommonDatasets = useMemo(() => {
    if (predictionReportNames.length < 2) return []
    return commonNames(predictionReportNames.map(name => new Set(reportCache[name]?.datasets)))
  }, [predictionReportNames, reportCache])

  const predictionDatasetLabels = useMemo(() => {
    const labels: Record<string, string> = {}
    for (const cached of Object.values(reportCache)) {
      for (const report of cached.report_list) labels[report.dataset_name] = datasetLabel(report)
    }
    return labels
  }, [reportCache])

  // Resolve both selectors before fetching. A newly added report may lack the previous dataset or subset.
  const selectedDs = predCommonDatasets.includes(pickedDs) ? pickedDs : predCommonDatasets[0] ?? ''
  const predictionMetricsByReport = useMemo(() => metricsForDataset(reports, selectedDs), [reports, selectedDs])
  const subsets = useMemo(() => commonNames(predictionReportNames.map(name =>
    reportSubsets(predictionMetricsByReport[name] ?? []),
  )), [predictionMetricsByReport, predictionReportNames])
  const selectedSubset = subsets.includes(pickedSubset) ? pickedSubset : subsets[0] ?? ''

  const [baseline, candidate] = predictionReportNames
  const canCompare = predictionReportNames.length === 2 && Boolean(selectedDs)
  const requested = activeTab === 'prediction' && canCompare && view === 'outcomes'
  const pairScope = JSON.stringify([scanToken, rootPath, baseline, candidate, selectedDs])
  const outcomes = useAsyncResource(async signal => {
    try {
      const result = await compareReports(rootPath, { baseline, candidate, dataset: selectedDs }, signal)
      return { pairScope, result }
    } catch (error) {
      if (!isDomainError(error) || error.kind !== 'http-4xx') throw error
      return { pairScope, reason: error.message }
    }
  }, [pairScope], { enabled: requested })
  const current = outcomes.data?.pairScope === pairScope ? outcomes.data : undefined
  const fallback = requested && !outcomes.loading && current?.reason
  const byOutcome = requested && !fallback

  function changeBaseline(from: string) {
    setBaseline(from)
    if (predictionReportNames.length !== 2) return
    if (from === candidate) setPredictionSelection([candidate, baseline])
    else if (activeTab === 'prediction') setPredictionSelection([from, candidate])
  }

  function inspectPair(from: string, to: string, dataset: string) {
    setPredictionSelection([from, to])
    setSelectedDs(dataset)
    setSelectedSubset('')
    setView('outcomes')
    setPredictionVisited(true)
    setActiveTab('prediction')
    document.querySelector<HTMLElement>('[aria-controls="compare-prediction-panel"]')?.focus()
  }

  const pageScope = `${scanToken}\0${rootPath}\0${selectedDs}\0${selectedSubset}\0${predictionReportNames.join(';')}`
  const predictionsResource = useAsyncResource(
    async (signal) => {
      const results = await Promise.all(
        predictionReportNames.map(
          (name) => getPredictions(rootPath, name, selectedDs, selectedSubset, signal),
        ),
      )
      const rows = mergePredictions(predictionReportNames, results.map(res => res.predictions))
      return { pageScope, rows, partial: results.some(res => res.predictions.length !== rows.length) }
    },
    [pageScope],
    {
      enabled: predictionVisited && (!canCompare || view === 'scores' || !!fallback) && Boolean(selectedDs && selectedSubset),
      fallbackMessage: t('common.loadError'),
    },
  )
  const { data, loading: predictionsLoading, error: predictionsError } = predictionsResource
  const mergedPredictions = !predictionsError && data?.pageScope === pageScope ? data.rows : EMPTY_MERGED

  // A fresh set of samples starts at the first one: the page number is scoped to
  // the sample set it was chosen in, so new data reverts to page 1 by comparison.
  const [page, setPage] = useScopedState(pageScope, 1)

  // Filtered predictions using per-model constraints
  const filtered = useMemo(() => {
    return mergedPredictions.filter(row => matchesPrediction(row, predictionReportNames, perModelFilter, threshold))
  }, [mergedPredictions, perModelFilter, threshold, predictionReportNames])

  // Fraction of samples per model that sit above the view filter (full set).
  const aboveRates = useMemo(() => {
    if (!mergedPredictions.length) return {} as Record<string, number>
    const rates: Record<string, number> = {}
    for (const name of predictionReportNames) {
      const scored = mergedPredictions.filter((r) => r[name]?.NScore != null)
      if (!scored.length) continue
      const above = scored.filter((r) => (r[name]!.NScore as number) >= threshold).length
      rates[name] = above / scored.length
    }
    return rates
  }, [mergedPredictions, predictionReportNames, threshold])

  const totalPages = filtered.length
  const currentRow = filtered.length > 0 ? filtered[Math.min(page - 1, filtered.length - 1)] : null

  // Datasets each selected report covers, keyed by report reference. Sourced from the loaded
  // reports (one report per dataset) rather than from the reference, which carries no datasets.
  const datasetsByRef = useMemo(() => {
    const map: Record<string, string[]> = {}
    for (const r of reports) {
      const key = (r as ReportData & { _reportRef?: string })._reportRef ?? r.model_name
      if (!map[key]) map[key] = []
      if (r.dataset_name && !map[key].includes(r.dataset_name)) map[key].push(r.dataset_name)
    }
    return map
  }, [reports])

  // Meaningful model + dataset display label per run, used for table headers and
  // column identifiers instead of the raw reference.
  const displayLabels = useMemo(
    () => buildDisplayLabels(reportNames, datasetsByRef),
    [reportNames, datasetsByRef],
  )

  const activeReportNames = activeTab === 'score' ? reportNames : predictionReportNames

  // Incompatibility follows the active comparison mode: all reports for score,
  // and only the user-selected columns for prediction.
  const incompatibilityReason = useMemo(() => {
    if (activeReportNames.length < 2) return null
    return compatibilityReason(activeReportNames.map((ref) => datasetsByRef[ref] ?? []))
  }, [activeReportNames, datasetsByRef])

  // ------------------------------------------------------------------ //
  // URL manipulation                                                    //
  // ------------------------------------------------------------------ //

  const removeReport = useCallback((name: string) => {
    qp.setList('report', reportNames.filter((n) => n !== name))
  }, [reportNames, qp])

  const addReport = useCallback(() => {
    if (!addInput.trim() || reportNames.includes(addInput.trim())) return
    qp.setList('report', [...reportNames, addInput.trim()])
    setAddInput('')
    setShowAddInput(false)
  }, [addInput, reportNames, qp])

  const togglePredictionReport = useCallback((name: string) => {
    setPredictionSelection((current) => togglePredictionSelection(
      current.filter((selectedName) => reportNames.includes(selectedName)),
      name,
    ))
  }, [reportNames])

  // ------------------------------------------------------------------ //
  // Render                                                              //
  // ------------------------------------------------------------------ //

  if (reportNames.length < 2) {
    return (
      <div className="page-enter">
        <Breadcrumb items={[{ label: t('reports.title'), href: '/reports' }, { label: t('compare.title') }]} />
        <div className="flex flex-col items-center justify-center gap-4 py-20">
          {/* text-dim allowed: empty-state alert icon (DESIGN.md §Text) */}
          <AlertCircle size={48} className="text-[var(--text-dim)]" />
          <p className="text-[var(--text-muted)] text-lg">{t('compare.needTwo')}</p>
        </div>
      </div>
    )
  }

  return (
    <div className="page-enter flex min-w-0 flex-col gap-4">
      <Breadcrumb items={[{ label: t('reports.title'), href: '/reports' }, { label: t('compare.title') }]} />

      <div className="grid min-w-0 grid-cols-1 items-start gap-4 lg:grid-cols-[16rem_minmax(0,1fr)]">
        <CompareReportRail
          activeTab={activeTab}
          reportNames={reportNames}
          predictionReportNames={predictionReportNames}
          displayLabels={displayLabels}
          reportSearch={reportSearch}
          setReportSearch={setReportSearch}
          onRemoveReport={removeReport}
          onTogglePredictionReport={togglePredictionReport}
          addInput={addInput}
          setAddInput={setAddInput}
          showAddInput={showAddInput}
          setShowAddInput={setShowAddInput}
          onAddReport={addReport}
          t={t}
        />

        <div className="flex min-w-0 flex-col gap-4">
          {/* Incompatible runs notice — selection is preserved */}
          {incompatibilityReason && (
            <Callout
              variant="warning"
              icon={<AlertCircle size={18} className="text-[var(--warning-text)]" />}
              className="gap-3"
            >
              <div className="flex flex-col gap-0.5">
                <p className="text-sm font-medium text-[var(--text)]">{t('compare.incompatible')}</p>
                <p className="text-xs text-[var(--text-muted)]">
                  {t(incompatibilityReason)} · {t('compare.incompatibleHint')}
                </p>
              </div>
            </Callout>
          )}

          {scoreLoadError && (
            <ErrorAlert className="flex items-center justify-between gap-3">
              <span className="type-body-sm break-words">{scoreLoadError}</span>
              <Button size="sm" variant="outline" onClick={scores.reload}>
                {t('common.retry')}
              </Button>
            </ErrorAlert>
          )}

          <Tabs
            keepMounted={['score']}
            className="w-fit max-sm:grid max-sm:w-full max-sm:grid-cols-2 max-sm:items-stretch max-sm:[&>button]:px-2 max-sm:[&>button]:text-xs"
            tabs={[
              {
                key: 'score',
                labelKey: 'compare.scoreComparison',
                panelId: 'compare-score-panel',
              },
              {
                key: 'prediction',
                labelKey: 'compare.predictionComparison',
                panelId: 'compare-prediction-panel',
              },
            ]}
            activeKey={activeTab}
            onChange={(key) => {
              if (key === 'prediction') setPredictionVisited(true)
              setActiveTab(key as 'score' | 'prediction')
            }}
            panels={{
              'compare-score-panel': loading && !dataLoaded ? (
                <div className="flex flex-col gap-4">
                  <Skeleton height={450} />
                  <Skeleton height={300} />
                </div>
              ) : (
                <ScoreMatrixTab
                  scope={JSON.stringify([scanToken, rootPath, reportKey])}
                  reports={reports}
                  baselineReport={scoreBaseline}
                  onBaselineChange={changeBaseline}
                  onInspect={inspectPair}
                  rootPath={rootPath}
                  reportNames={reportNames}
                  scoreTableColumns={scoreTableColumns}
                  scoreTableData={scoreTableData}
                  scoreSemantics={scoreSemantics}
                  displayNames={displayNames}
                  displayLabels={displayLabels}
                  t={t}
                />
              ),
              'compare-prediction-panel': loading && !dataLoaded ? (
                <div className="flex flex-col gap-4">
                  <Skeleton height={450} />
                  <Skeleton height={300} />
                </div>
              ) : predictionReportNames.length < 2 ? (
                <Card>
                  <EmptyStateSystem
                    reason="no-match"
                    context={{ view: 'compare' }}
                    hint={t('compare.chooseTwoForPrediction')}
                  />
                </Card>
              ) : (
                <div className="flex min-w-0 flex-col gap-3">
                  {predictionReportNames.length === 3 && (
                    <p className="text-xs text-[var(--text-muted)]">{t('compare.threeReports')}</p>
                  )}
                  {canCompare && (
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <SegmentedControl<'outcomes' | 'scores'>
                        ariaLabel={t('compare.view')}
                        value={byOutcome ? 'outcomes' : 'scores'}
                        options={[
                          { value: 'outcomes', label: t('compare.byOutcome') },
                          { value: 'scores', label: t('compare.byScore') },
                        ]}
                        onChange={next => {
                          if (next === 'outcomes' && fallback) outcomes.reload()
                          setView(next)
                        }}
                      />
                      <span className="text-xs text-[var(--text-muted)]">
                        {t(byOutcome ? 'compare.outcomeHint' : 'compare.scoreHint')}
                      </span>
                    </div>
                  )}
                  {fallback && (
                    <Callout variant="warning">
                      <details>
                        <summary className="cursor-pointer">{t('compare.unavailable')}</summary>
                        <p className="mt-1 break-words text-xs">{fallback}</p>
                      </details>
                    </Callout>
                  )}
                  {byOutcome ? (
                    <>
                      <div className="grid min-w-0 grid-cols-[1fr_auto_1fr] items-end gap-2 rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)] p-3 sm:grid-cols-[1fr_auto_1fr_1fr] [&>div]:min-w-0">
                        <Select label={t('compare.baseline')} value={baseline}
                          options={reportNames.filter(key => key !== candidate).map(key => ({ value: key, label: displayNames[key] }))}
                          onChange={changeBaseline} />
                        <Button size="sm" variant="outline" aria-label={t('compare.swap')} title={t('compare.swap')}
                          onClick={() => changeBaseline(candidate)}><ArrowLeftRight size={15} /></Button>
                        <Select label={t('compare.candidate')} value={candidate}
                          options={reportNames.filter(key => key !== baseline).map(key => ({ value: key, label: displayNames[key] }))}
                          onChange={key => setPredictionSelection([baseline, key])} />
                        <div className="max-sm:col-span-3">
                          <Select label={t('compare.selectDataset')} value={selectedDs}
                            options={predCommonDatasets.map(ds => ({ value: ds, label: predictionDatasetLabels[ds] || ds }))}
                            onChange={ds => { setSelectedDs(ds); setSelectedSubset('') }} />
                        </div>
                      </div>
                      {outcomes.error ? (
                        <ErrorAlert>{outcomes.error} <Button size="sm" onClick={outcomes.reload}>{t('common.retry')}</Button></ErrorAlert>
                      ) : current?.result ? (
                        <OutcomePanel key={pairScope} data={current.result} reload={outcomes.reload} rootPath={rootPath}
                          baseline={baseline} candidate={candidate} dataset={selectedDs} displayNames={displayNames} reports={reports} />
                      ) : <Skeleton height={200} />}
                    </>
                  ) : (
                    <PredictionCompareTab
                      partial={!predictionsError && data?.pageScope === pageScope && data.partial}
                      reportNames={predictionReportNames}
                      metricsByReport={predictionMetricsByReport}
                      displayNames={displayNames}
                      displayLabels={displayLabels}
                      predCommonDatasets={predCommonDatasets}
                      datasetLabels={predictionDatasetLabels}
                      selectedDs={selectedDs}
                      setSelectedDs={setSelectedDs}
                      subsets={subsets}
                      selectedSubset={selectedSubset}
                      setSelectedSubset={setSelectedSubset}
                      perModelFilter={perModelFilter}
                      setPerModelFilter={setPerModelFilter}
                      threshold={threshold}
                      setThreshold={setThreshold}
                      aboveRates={aboveRates}
                      mergedPredictions={mergedPredictions}
                      filtered={filtered}
                      currentRow={currentRow}
                      page={page}
                      setPage={setPage}
                      totalPages={totalPages}
                      predictionsLoading={predictionsLoading}
                      predictionsError={predictionsError}
                      onRetryPredictions={predictionsResource.reload}
                      t={t}
                    />
                  )}
                </div>
              ),
            }}
          />
        </div>
      </div>
    </div>
  )
}
