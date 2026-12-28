import { useMemo, useState } from 'react'
import { Stethoscope } from 'lucide-react'
import { getPredictions, getSampleDiagnoses } from '@/api/reports'
import type { ComparisonResponse, SampleMatch } from '@/api/generated/contracts'
import type { ReportData } from '@/api/types'
import { useLocale } from '@/contexts/LocaleContext'
import { useAsyncResource } from '@/hooks/useAsyncResource'
import DiagnosisActions from '@/components/reports/DiagnosisActions'
import SampleNavigator from '@/components/reports/SampleNavigator'
import Button from '@/components/ui/Button'
import Card from '@/components/ui/Card'
import ErrorAlert from '@/components/ui/ErrorAlert'
import Skeleton from '@/components/ui/Skeleton'
import Rates from './Rates'
import SegmentedControl from '@/components/ui/SegmentedControl'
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

const kinds = ['regressed', 'fixed', 'both_failed', 'both_passed'] as const
type Kind = typeof kinds[number] | 'all'

export default function OutcomePanel({ data, reload, ...pair }: Pair & {
  data: ComparisonResponse
  reload: () => void
}) {
  const { t } = useLocale()
  const { comparison, both_failed, both_passed } = data.details
  const { fixed, regressed, common, excluded } = comparison
  const groups = { fixed, regressed, both_failed, both_passed }
  const [selected, setSelected] = useState<Kind>()
  const [page, setPage] = useState(1)
  const [diagnose, setDiagnose] = useState(false)
  const [revision, setRevision] = useState(0)
  const [issue, setIssue] = useState('')
  const kind = selected ?? (regressed.length ? 'regressed' : fixed.length ? 'fixed' : both_failed.length ? 'both_failed' : 'all')
  const showDiagnosis = diagnose && kind === 'regressed'
  const positions = showDiagnosis && issue && data.regression_samples?.[issue]
  const all = useMemo(() => kind === 'all'
    ? [...fixed, ...regressed, ...both_passed, ...both_failed]
      .sort((a, b) => a.subset.localeCompare(b.subset) || a.candidate_index - b.candidate_index)
    : [], [kind, fixed, regressed, both_passed, both_failed])
  const matches = positions ? positions.map(index => regressed[index]) : kind === 'all' ? all : groups[kind]
  const sample = matches[page - 1]
  const bothCorrect = both_passed.includes(sample)
  const summary = !fixed.length && !regressed.length ? 'unchanged'
    : !fixed.length ? 'lost' : !regressed.length ? 'gained'
    : fixed.length === regressed.length ? 'tied' : 'changed'

  return (
    <section className="flex min-w-0 flex-col gap-3" aria-label={t('compare.changes')}>
      <Card>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="type-title-md">{t(`compare.${summary}`, {
            fixed: fixed.length, regressed: regressed.length, changed: fixed.length + regressed.length,
            before: both_passed.length + regressed.length, after: both_passed.length + fixed.length,
          })}</h3>
          <span className="text-sm">{t('compare.passRate')} <Rates change={comparison} /></span>
        </div>
        <p className="mb-3 mt-1 text-xs text-[var(--text-muted)]">
          {t('compare.coverage', { n: common, excluded })}
        </p>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <SegmentedControl<Kind> value={kind} ariaLabel={t('compare.changes')}
            className="max-w-full flex-wrap max-sm:grid max-sm:w-full max-sm:grid-cols-2 max-sm:[&>button:first-child]:col-span-2"
            options={[
              { value: 'all', label: t('common.all'), count: common },
              ...kinds.map(key => ({
                value: key, label: t(`compare.${key}`), count: groups[key].length, disabled: !groups[key].length,
              })),
            ]}
            onChange={key => { setSelected(key); setPage(1); setIssue(''); setDiagnose(false) }} />
          {kind === 'regressed' && (
            <Button size="sm" variant="outline" aria-expanded={showDiagnosis}
              onClick={() => { setDiagnose(!diagnose); if (issue) { setIssue(''); setPage(1) } }}>
              <Stethoscope size={15} />{t(showDiagnosis ? 'compare.hideDiagnosis' : 'compare.diagnoseRegressions')}
            </Button>
          )}
        </div>
        {showDiagnosis && (
          <div className="mt-3 space-y-3 border-t border-[var(--border)] pt-3">
            {data.diagnosis_status === 'ready' ? (
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-sm">{t('compare.issues', { n: regressed.length })}</span>
                {Object.entries(data.regression_issues).map(([key, count]) => {
                  const label = key === 'unexplained' ? 'compare.noClue' : `diagnosis.issue.${key}`
                  return <Button key={key} size="sm" variant={key === issue ? 'primary' : 'outline'}
                    aria-pressed={key === issue} disabled={!data.regression_samples?.[key]?.length}
                    onClick={() => { setIssue(issue === key ? '' : key); setPage(1) }}>
                    {t(label) === label ? key : t(label)} · {count}
                  </Button>
                })}
              </div>
            ) : <p className="text-sm">{t('compare.needFacts')}</p>}
            <p className="text-xs text-[var(--text-muted)]">{t('compare.diagnosisScope')}</p>
            <DiagnosisActions rootPath={pair.rootPath} datasetName={pair.dataset} reportName={pair.candidate}
              ready={data.diagnosis_status === 'ready'} regressionBaseline={pair.baseline}
              onFinished={() => {
                if (issue) { setIssue(''); setPage(1) }
                setRevision(n => n + 1)
                reload()
              }} />
          </div>
        )}
      </Card>
      {sample && (
        <>
          <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
            <strong>{t(kind === 'all' ? 'common.all' : `compare.${kind}`)} · {sample.subset}</strong>
            <SampleNavigator page={page} total={matches.length} onPageChange={setPage}>
              {t('compare.sample')} {page} / {matches.length}
            </SampleNavigator>
          </div>
          <QuestionPair key={JSON.stringify(sample)} {...pair} sample={sample}
            verdicts={[bothCorrect || regressed.includes(sample), bothCorrect || fixed.includes(sample)]}
            revision={revision} diagnosed={showDiagnosis && data.diagnosis_status === 'ready'} />
        </>
      )}
    </section>
  )
}

function QuestionPair({ rootPath, baseline, candidate, dataset, displayNames, reports, sample, diagnosed, verdicts, revision }:
  Pair & { sample: SampleMatch; diagnosed: boolean; verdicts: boolean[]; revision: number }) {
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
    [rootPath, candidate, dataset, subset, candidate_index, revision],
    { enabled: diagnosed },
  )

  if (error) return <ErrorAlert>{error} <Button size="sm" onClick={reload}>{t('common.retry')}</Button></ErrorAlert>
  if (!data) return <Skeleton height={240} />
  return (
    <>
      {diagnosis.error && <ErrorAlert>{diagnosis.error}</ErrorAlert>}
      <PredictionColumns reportNames={[baseline, candidate]} models={data} rootPath={rootPath}
        metricsByReport={metricsForDataset(reports, dataset)} displayNames={displayNames} displayLabels={displayNames}
        selectedDs={dataset} selectedSubset={subset} t={t} verdicts={verdicts} diagnosis={diagnosed ? diagnosis.data?.items[0] : undefined} />
    </>
  )
}
