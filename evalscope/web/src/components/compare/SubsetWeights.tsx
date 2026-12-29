import { useMemo, useState } from 'react'
import { compareReports } from '@/api/reports'
import type { ReportData } from '@/api/types'
import { useLocale } from '@/contexts/LocaleContext'
import { useAsyncResource } from '@/hooks/useAsyncResource'
import Rates from './Rates'
import { datasetLabel } from '@/domain/report/primaryMetrics'
import Button from '@/components/ui/Button'
import ErrorAlert from '@/components/ui/ErrorAlert'
import Select from '@/components/ui/Select'
import Skeleton from '@/components/ui/Skeleton'
import { FORM_INPUT_CLASS } from '@/components/ui/formStyles'
import { reportSubsets } from './compareSlots'

export default function SubsetWeights({ rootPath, baseline, reportKeys, displayNames, reports }: {
  rootPath: string
  baseline: string
  reportKeys: string[]
  displayNames: Record<string, string>
  reports: ReportData[]
}) {
  const { t } = useLocale()
  const [open, setOpen] = useState(false)
  const [picked, setPicked] = useState('')
  const [target, setTarget] = useState('')
  const options = useMemo(() => {
    const datasets = new Map<string, { label: string; models: Set<string> }>()
    for (const report of reports) {
      if (reportSubsets(report.metrics).size < 2) continue
      const key = report.dataset_name
      if (!datasets.has(key)) datasets.set(key, { label: datasetLabel(report), models: new Set() })
      datasets.get(key)!.models.add((report as ReportData & { _reportRef?: string })._reportRef ?? report.model_name)
    }
    return [...datasets].filter(([, ds]) => ds.models.has(baseline) && ds.models.size > 1)
      .map(([value, ds]) => ({ value, label: ds.label, candidates: reportKeys.filter(k => k !== baseline && ds.models.has(k)) }))
  }, [reports, baseline, reportKeys])
  const dataset = options.find(d => d.value === picked) ?? options[0]
  if (!dataset) return null
  const candidate = dataset.candidates.includes(target) ? target : dataset.candidates[0]
  return (
    <details className="rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)] p-4"
      onToggle={event => setOpen(event.currentTarget.open)}>
      <summary className="cursor-pointer text-sm font-semibold">{t('compare.targetMix')}</summary>
      {open && (
        <div className="mt-4 space-y-3 text-sm">
          <div className="grid gap-3 sm:grid-cols-3 [&>div]:min-w-0">
            <Select label={t('compare.dataset')} options={options} value={dataset.value} onChange={setPicked} />
            <div className="flex flex-col justify-end gap-1 break-words">
              <span className="text-xs text-[var(--text-muted)]">{t('compare.baseline')}</span>
              <strong className="py-2">{displayNames[baseline]}</strong>
            </div>
            <Select label={t('compare.candidate')} value={candidate} onChange={setTarget}
              options={dataset.candidates.map(value => ({ value, label: displayNames[value] }))} />
          </div>
          <MixForm key={JSON.stringify([candidate, dataset.value])} rootPath={rootPath}
            baseline={baseline} candidate={candidate} dataset={dataset.value} />
        </div>
      )}
    </details>
  )
}

function MixForm({ rootPath, baseline, candidate, dataset }: {
  rootPath: string; baseline: string; candidate: string; dataset: string
}) {
  const { t } = useLocale()
  const [weights, setWeights] = useState<Record<string, number>>()
  const [invalid, setInvalid] = useState(false)
  const [edited, setEdited] = useState(false)
  const { data, loading, error, reload } = useAsyncResource(
    signal => compareReports(rootPath, { baseline, candidate, dataset, subset_weights: weights }, signal),
    [rootPath, baseline, candidate, dataset, weights],
  )
  if (error) return <ErrorAlert>{error} <Button size="sm" onClick={weights ? () => setWeights(undefined) : reload}>{t('common.retry')}</Button></ErrorAlert>
  if (!data || loading) return <Skeleton height={96} />
  const { comparison, observed } = data.details
  const subsets = Object.entries(comparison.subsets)
  const available = subsets.length > 1 && subsets.every(([, change]) => change)
  const share = (change: typeof observed | null) => (change?.common ?? 0) * 100 / observed.common
  return (
    <form className="space-y-3" onInput={() => { setInvalid(false); setEdited(true) }} onSubmit={event => {
      event.preventDefault()
      const values = new FormData(event.currentTarget)
      const next = Object.fromEntries(subsets.map(([key]) => [key, Number(values.get(key))]))
      const shares = Object.values(next)
      const valid = shares.every(v => v > 0) && Math.abs(shares.reduce((a, b) => a + b, 0) - 100) < 0.0001
      setInvalid(!valid)
      if (valid) { setEdited(false); setWeights(next) }
    }}>
      <p className="text-xs text-[var(--text-muted)]">{t(available ? 'compare.weightHelp' : 'compare.missingSubset')}</p>
      <div className="max-h-72 overflow-auto">
        <table className="w-full text-right tabular-nums">
          <thead className="sticky top-0 bg-[var(--bg-card2)] text-xs text-[var(--text-muted)]">
            <tr><th className="p-2 text-left">{t('compare.subset')}</th><th>{t('compare.samples')}</th>
              <th>{t('compare.passRate')}</th>{available && <th className="pr-2">{t('compare.weight')}</th>}</tr>
          </thead>
          <tbody>{subsets.map(([key, change]) => (
            <tr key={key} className="border-b border-[var(--border)]">
              <td className="p-2 text-left">{key}</td><td>{change?.common ?? 0}</td>
              <td className="pl-3">{change ? <Rates change={change} /> : '—'}</td>
              {available && <td className="w-32 p-2">
                <div className="flex items-center justify-end gap-1">
                  <input type="number" className={FORM_INPUT_CLASS} name={key}
                    aria-label={`${t('compare.weight')} · ${key}`} min={0} max={100} step="any" required
                    defaultValue={weights?.[key] ?? Number(share(change).toPrecision(7))} />%
                </div>
              </td>}
            </tr>
          ))}</tbody>
        </table>
      </div>
      {invalid && <ErrorAlert>{t('compare.invalidMix')}</ErrorAlert>}
      {available && (
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" type="submit">{t('compare.applyMix')}</Button>
          <Button size="sm" type="reset" variant="outline" onClick={() => { setInvalid(false); setEdited(false); setWeights(undefined) }}>{t('compare.resetMix')}</Button>
        </div>
      )}
      <div className="flex flex-wrap gap-x-8 gap-y-2 rounded-[var(--radius-sm)] bg-[var(--bg-card2)] p-3">
        <span>{t('compare.observed')} <Rates change={observed} /></span>
        {weights && !edited && <span>{t('compare.weighted')} <Rates change={comparison} /></span>}
      </div>
    </form>
  )
}
