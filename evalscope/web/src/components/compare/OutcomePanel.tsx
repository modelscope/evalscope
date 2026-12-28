import { useState } from 'react'
import { X } from 'lucide-react'
import { compareReports, getPredictions, getSampleDiagnoses } from '@/api/reports'
import type { ComparisonResponse, SampleMatch, ScoreChange } from '@/api/generated/contracts'
import type { ReportData } from '@/api/types'
import { useLocale } from '@/contexts/LocaleContext'
import { useAsyncResource } from '@/hooks/useAsyncResource'
import { signedDifference } from '@/domain/compare/scoreMatrix'
import { formatMetric } from '@/domain/metric'
import { RATIO_PERCENT_SEMANTICS } from '@/domain/report/primaryMetrics'
import DiagnosisActions from '@/components/reports/DiagnosisActions'
import SampleNavigator from '@/components/reports/SampleNavigator'
import Button from '@/components/ui/Button'
import Card from '@/components/ui/Card'
import ErrorAlert from '@/components/ui/ErrorAlert'
import Skeleton from '@/components/ui/Skeleton'
import { FORM_INPUT_CLASS } from '@/components/ui/formStyles'
import { metricsForDataset, mergePredictions } from './compareSlots'
import { PredictionColumns } from './PredictionCompareTab'

type Pair = {
  rootPath: string
  baseline: string
  candidate: string
  dataset: string
  displayNames: Record<string, string>
  reports: ReportData[]
}

function Rates({ change }: { change: ScoreChange }) {
  const rate = (value: number) => formatMetric(value, RATIO_PERCENT_SEMANTICS).primary
  return (
    <span className="inline-flex flex-wrap gap-2 tabular-nums">
      {rate(change.baseline_score)} → {rate(change.candidate_score)}
      <strong className={change.delta < 0 ? 'text-[var(--danger)]' : change.delta > 0 ? 'text-[var(--success)]' : ''}>
        {signedDifference(change.delta, RATIO_PERCENT_SEMANTICS)}
      </strong>
    </span>
  )
}

const kinds = ['fixed', 'regressed', 'both_passed', 'both_failed'] as const
type Kind = typeof kinds[number]

export default function OutcomePanel({ onClose, ...pair }: Pair & { onClose: () => void }) {
  const { rootPath, baseline, candidate, dataset, displayNames } = pair
  const { t } = useLocale()
  const [weights, setWeights] = useState<Record<string, number>>()
  const [kind, setKind] = useState<Kind>()
  const [page, setPage] = useState(1)
  const { data, loading, error, reload } = useAsyncResource(
    signal => compareReports(rootPath, { baseline, candidate, dataset, subset_weights: weights }, signal),
    [rootPath, baseline, candidate, dataset, weights],
  )
  const comparison = data?.details.comparison
  const groups = data && comparison && {
    fixed: comparison.fixed, regressed: comparison.regressed,
    both_passed: data.details.both_passed, both_failed: data.details.both_failed,
  }
  const matches = kind && groups?.[kind]
  const sample = matches?.[page - 1]

  return (
    <section className="flex min-w-0 flex-col gap-3" aria-label={t('compare.changes')}>
      <Card>
        <div className="flex items-center justify-between gap-3">
          <h3 className="type-title-md break-words">{t('compare.changes')} · {dataset}</h3>
          <Button variant="outline" size="sm" onClick={onClose} aria-label={t('compare.closeChanges')}><X size={14} /></Button>
        </div>
        <p className="my-2 break-words text-sm">{displayNames[baseline]} → {displayNames[candidate]}</p>
        {loading && <Skeleton height={72} />}
        {error && <ErrorAlert>{t('compare.unavailable')} {error} <Button size="sm" onClick={weights ? () => setWeights(undefined) : reload}>{t('common.retry')}</Button></ErrorAlert>}
        {!error && !loading && data && comparison && groups && (
          <div className="space-y-3 text-sm">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
              <span>{t('compare.passRate')} <Rates change={data.details.observed} /></span>
              <span className="text-[var(--text-muted)]">{t('compare.coverage', { n: comparison.common, excluded: comparison.excluded })}</span>
            </div>
            <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
              {kinds.map(key => (
                <button key={key} type="button" aria-pressed={key === kind} disabled={!groups[key].length}
                  className="flex cursor-pointer flex-wrap items-center justify-between gap-2 rounded-[var(--radius-sm)] border border-[var(--border)] px-3 py-2 enabled:hover:border-[var(--accent)] disabled:cursor-default disabled:text-[var(--text-muted)] aria-pressed:border-[var(--accent)] aria-pressed:bg-[var(--accent-dim)]"
                  onClick={() => { setKind(key === kind ? undefined : key); setPage(1) }}>
                  {t(`compare.${key}`)}
                  <strong className="text-lg tabular-nums">{groups[key].length}</strong>
                </button>
              ))}
            </div>
            {Object.keys(comparison.subsets).length > 1 && (
              <SubsetWeights data={data} weights={weights} onApply={setWeights} />
            )}
            {kind === 'regressed' && groups.regressed.length > 0 && (
              <div className="space-y-2 border-t border-[var(--border)] pt-3">
                <h4 className="font-semibold">{t('compare.diagnoseRegressions')}</h4>
                {data.diagnosis_status === 'ready' ? (
                  <p className="flex flex-wrap gap-3">
                    {Object.entries(data.regression_issues).map(([issue, count]) => {
                      const key = `diagnosis.issue.${issue}`
                      return <span key={issue}>{t(key) === key ? issue : t(key)} · {count}</span>
                    })}
                  </p>
                ) : <p>{t('compare.needFacts')}</p>}
                <p className="text-xs text-[var(--text-muted)]">{t('compare.diagnosisScope')}</p>
                <DiagnosisActions rootPath={rootPath} datasetName={dataset} reportName={candidate}
                  ready={data.diagnosis_status === 'ready'} regressionBaseline={baseline} onFinished={reload} />
              </div>
            )}
          </div>
        )}
      </Card>
      {!loading && !error && sample && kind && matches && (
        <>
          <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
            <strong>{t(`compare.${kind}`)} · {sample.subset}</strong>
            <SampleNavigator page={page} total={matches.length} onPageChange={setPage}>{page} / {matches.length}</SampleNavigator>
          </div>
          <QuestionPair key={JSON.stringify(sample)} {...pair} sample={sample} diagnosed={data?.diagnosis_status === 'ready'} />
        </>
      )}
    </section>
  )
}

function SubsetWeights({ data, weights, onApply }: {
  data: ComparisonResponse
  weights?: Record<string, number>
  onApply: (weights?: Record<string, number>) => void
}) {
  const { t } = useLocale()
  const { comparison } = data.details
  const subsets = Object.entries(comparison.subsets)
  const available = subsets.every(([, change]) => change !== null)
  return (
    <details open={!!weights}>
      <summary className="cursor-pointer text-[var(--accent)]">{t('compare.targetMix')} {weights && <Rates change={comparison} />}</summary>
      <form className="mt-3 space-y-2" onSubmit={event => {
        event.preventDefault()
        const form = new FormData(event.currentTarget)
        onApply(Object.fromEntries(subsets.map(([key]) => [key, Number(form.get(key))])))
      }}>
        <p className="text-xs text-[var(--text-muted)]">{t(available ? 'compare.weightHelp' : 'compare.missingSubset')}</p>
        {subsets.map(([key, change]) => (
          <label key={key} className="flex flex-wrap items-center gap-3">
            <span className="min-w-20 flex-1 break-words">{key} · {change?.common ?? 0}</span>
            {change && <Rates change={change} />}
            {available && <span className="w-24"><input type="number" className={FORM_INPUT_CLASS} name={key}
              aria-label={`${t('compare.weight')} · ${key}`} min={0} step="any" required
              onInput={event => event.currentTarget.setCustomValidity(event.currentTarget.valueAsNumber > 0 ? '' : t('compare.weightHelp'))}
              defaultValue={weights?.[key] ?? change?.common} /></span>}
          </label>
        ))}
        {available && <Button size="sm" type="submit">{t('compare.applyMix')}</Button>}
        {weights && <Button size="sm" type="button" variant="outline" onClick={() => onApply()}>{t('compare.resetMix')}</Button>}
      </form>
    </details>
  )
}

function QuestionPair({ rootPath, baseline, candidate, dataset, displayNames, reports, sample, diagnosed }:
  Pair & { sample: SampleMatch; diagnosed: boolean }) {
  const { t } = useLocale()
  const { subset, baseline_index, candidate_index } = sample
  const { data, error, reload } = useAsyncResource(async signal => {
    const [left, right] = await Promise.all([
      getPredictions(rootPath, baseline, dataset, subset, signal, baseline_index),
      getPredictions(rootPath, candidate, dataset, subset, signal, candidate_index),
    ])
    if (left.predictions.length !== 1 || right.predictions.length !== 1 ||
        left.predictions[0].Index !== String(baseline_index) || right.predictions[0].Index !== String(candidate_index)) {
      throw new Error(t('compare.missingPair'))
    }
    const [match] = mergePredictions([baseline, candidate], [left.predictions, right.predictions])
    if (!match) throw new Error(t('compare.missingPair'))
    return match.models
  }, [rootPath, baseline, candidate, dataset, subset, baseline_index, candidate_index])
  const diagnosis = useAsyncResource(
    signal => getSampleDiagnoses(rootPath, candidate, dataset, { subset_name: subset, index: candidate_index }, 1, signal),
    [rootPath, candidate, dataset, subset, candidate_index],
    { enabled: diagnosed },
  )

  if (error) return <ErrorAlert>{error} <Button size="sm" onClick={reload}>{t('common.retry')}</Button></ErrorAlert>
  if (!data) return <Skeleton height={240} />
  return (
    <>
      {diagnosis.error && <ErrorAlert>{diagnosis.error}</ErrorAlert>}
      <PredictionColumns reportNames={[baseline, candidate]} models={data} rootPath={rootPath}
        metricsByReport={metricsForDataset(reports, dataset)} displayNames={displayNames} displayLabels={displayNames}
        selectedDs={dataset} selectedSubset={subset} t={t} diagnosis={diagnosis.data?.items[0]} />
    </>
  )
}
