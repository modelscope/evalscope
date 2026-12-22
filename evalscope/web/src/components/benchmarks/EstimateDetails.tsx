import { useLocale } from '@/contexts/LocaleContext'
import Button from '@/components/ui/Button'
import { sources, type Estimate, type Overrides } from '@/domain/budget/estimate'
import BudgetNumber from './BudgetNumber'

interface Props {
  row: Estimate
  thinking: boolean
  edited: boolean
  change: (patch: Overrides | null) => void
}

export default function EstimateDetails({ row, thinking, edited, change }: Props) {
  const { t } = useLocale()
  const source = row.profile?.source
  return (
    <div className="space-y-3 border-b border-[var(--border)] bg-[var(--bg-card2)] p-4">
      {row.ready && (
        <p className="text-xs tabular-nums">
          {t('benchmarks.totalInput')} {row.totalInput.toLocaleString()} · {t('benchmarks.totalOutput')} {row.totalOutput.toLocaleString()}
        </p>
      )}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <BudgetNumber field="samples" min={1} value={row.samples}
          onChange={samples => change({ samples })} />
        <BudgetNumber field="input" value={row.input}
          onChange={input => change(thinking ? { thinkingInput: input } : { input })} />
        <BudgetNumber field="output" value={row.output}
          onChange={output => change(thinking ? { thinking: output } : { output })} />
        <BudgetNumber field="cache" value={row.cache} max={100} onChange={cache => change({ cache })} />
        {row.profile?.judge && <>
          <BudgetNumber field="judgeCalls" value={row.judgeCalls} onChange={judgeCalls => change({ judgeCalls })} />
          <BudgetNumber field="judgeInput" value={row.judgeInput} onChange={judgeInput => change({ judgeInput })} />
          <BudgetNumber field="judgeOutput" value={row.judgeOutput} onChange={judgeOutput => change({ judgeOutput })} />
        </>}
      </div>
      <div className="flex flex-wrap items-center gap-3 text-xs text-[var(--text-muted)]">
        <strong>{t(`benchmarks.${row.profile?.basis ?? 'manual'}`)}</strong>
        <span>{t('benchmarks.overrideHint')}</span>
        {source && <a href={sources[source]} target="_blank" rel="noopener noreferrer"
          className="text-[var(--accent)] underline">{t('benchmarks.source')}</a>}
        {edited && <Button variant="outline" size="sm" onClick={() => change(null)}>{t('benchmarks.resetRow')}</Button>}
      </div>
    </div>
  )
}
