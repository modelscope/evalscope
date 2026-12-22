import { Info } from 'lucide-react'
import { useState, type Ref } from 'react'
import { useLocale } from '@/contexts/LocaleContext'
import type { Currency, summarize } from '@/domain/budget/estimate'

const integer = new Intl.NumberFormat('en-US')
const compact = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 2 })

interface Props {
  summaryRef: Ref<HTMLDListElement>
  total: ReturnType<typeof summarize>
  currency: Currency
  judge: boolean
  money: (cost: number) => string
}

export default function BudgetSummary({ summaryRef, total, currency, judge, money }: Props) {
  const { t } = useLocale()
  const [info, setInfo] = useState(false)
  const parts = [
    { label: t('benchmarks.modelInput'), cost: total.inputCost, color: 'var(--summary-input)' },
    { label: t('benchmarks.modelOutput'), cost: total.outputCost, color: 'var(--summary-output)' },
    { label: t('benchmarks.judge'), cost: total.judgeCost, color: 'var(--summary-judge)', excluded: !judge },
  ]
  const stats = [
    { label: t('benchmarks.tokens'), value: total.tokens },
    { label: t('benchmarks.totalInput'), value: total.totalInput },
    { label: t('benchmarks.totalOutput'), value: total.totalOutput },
    { label: t('benchmarks.cases'), value: total.count },
  ]
  return (
    <div className="bg-[var(--summary-bg)] px-4 py-3 text-[var(--summary-muted)] sm:px-6 sm:pt-5 sm:pb-4">
      <dl ref={summaryRef} aria-live="polite" className="grid grid-cols-2 gap-y-2 text-[13px] tabular-nums md:grid-cols-[1.2fr_1.12fr_1fr_1fr_1fr]">
        <div className="min-w-0 pr-2">
          <dt>{t('benchmarks.cost')} · {t(`benchmarks.currency_${currency}`)}</dt>
          <dd className="break-all text-2xl font-semibold tracking-tight text-[var(--summary-input)] lg:text-[clamp(26px,2.5vw,36px)] lg:leading-10">
            {total.unavailable ? '—' : money(total.cost)}
          </dd>
        </div>
        {stats.map(({ label, value }) => (
          <div key={label} className="min-w-0 border-white/15 even:border-l even:pl-3 max-md:last:hidden md:border-l md:pl-[2vw] md:even:pl-[2vw]">
            <dt>{label}</dt>
            <dd title={total.unavailable ? undefined : integer.format(value)} className="break-all text-xl font-semibold tracking-tight text-white lg:text-[clamp(20px,2vw,30px)] lg:leading-10">
              {total.unavailable ? '—' : value >= 100_000_000 ? compact.format(value) : integer.format(value)}
            </dd>
          </div>
        ))}
      </dl>
      <div aria-hidden="true" className="mt-3 mb-2.5 flex h-1.5 overflow-hidden rounded-full bg-white/10">
        {parts.map(({ label, cost, color }) => (
          <span key={label} style={{ width: total.cost ? cost / total.cost * 100 + '%' : 0, background: color }} />
        ))}
      </div>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 text-xs tabular-nums sm:gap-x-5">
        {parts.map(({ label, cost, color, excluded }) => (
          <span key={label} className="inline-flex items-center gap-1.5">
            <span className="size-2 rounded-xs" style={{ background: color }} />
            {excluded ? t('benchmarks.skipped') : label + ' ' + (total.unavailable ? '—' : money(cost))}
          </span>
        ))}
        <button type="button" aria-expanded={info} onClick={() => setInfo(!info)}
          className="ml-auto inline-flex cursor-pointer items-center gap-1.5 hover:text-white">
          <Info size={14} />{t('benchmarks.about')}
        </button>
      </div>
      {info && <p className="mt-3 border-t border-white/15 pt-3 text-[13px] leading-relaxed">
        {t('benchmarks.guide')} {t('benchmarks.hint')} {t('benchmarks.limitHint')} {t('benchmarks.transfer')}
      </p>}
    </div>
  )
}
