import type { ScoreChange } from '@/api/generated/contracts'
import { signedDifference } from '@/domain/compare/scoreMatrix'
import { formatMetric } from '@/domain/metric'
import { RATIO_PERCENT_SEMANTICS } from '@/domain/report/primaryMetrics'

export default function Rates({ change }: { change: ScoreChange }) {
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
