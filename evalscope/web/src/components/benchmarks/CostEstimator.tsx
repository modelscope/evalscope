import { useEffect, useRef, useState, type ReactNode } from 'react'
import { ArrowRight, ChevronDown, ChevronRight, Download, SlidersHorizontal, X } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import type { BenchmarkEntry } from '@/api/types'
import { useLocale } from '@/contexts/LocaleContext'
import Button from '@/components/ui/Button'
import BudgetSummary from './BudgetSummary'
import SelectionCheckbox from '@/components/ui/SelectionCheckbox'
import Switch from '@/components/ui/Switch'
import Table from '@/components/ui/Table'
import { inputClass, FORM_LABEL_CLASS } from '@/components/ui/formStyles'
import {
  budgetCsv, defaults, estimate, FLASH, summarize,
  type Currency, type Estimate, type Overrides, type Settings,
} from '@/domain/budget/estimate'
import BudgetNumber from './BudgetNumber'
import EstimateDetails from './EstimateDetails'
import Pricing from './Pricing'

interface Props {
  catalog: BenchmarkEntry[]
  items: BenchmarkEntry[]
  children: ReactNode
  heading: ReactNode
  clearFilters: () => void
  openDetail: (entry: BenchmarkEntry) => void
}

function exportCsv(csv: string) {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob(['\uFEFF', csv], { type: 'text/csv;charset=utf-8' }))
  link.download = 'evalscope-budget.csv'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}

const starter = ['truthful_qa', 'ifeval', 'cmath', 'arc', 'gsm8k', 'ceval']
const extended = [...starter, 'aime26', 'gpqa_diamond', 'math_500']
const pinned = new Map(extended.map((name, i) => [name, i]))
const names = new Intl.Collator(undefined, { numeric: true })
const number = new Intl.NumberFormat('en-US')
const regularPrice = new Intl.NumberFormat('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
const smallPrice = new Intl.NumberFormat('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 6 })
const compact = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 2 })
const numeric = { headerClassName: 'text-right whitespace-nowrap', cellClassName: 'text-right tabular-nums whitespace-nowrap' }

export default function CostEstimator({ catalog, items, heading, children, clearFilters, openDetail }: Props) {
  const { t } = useLocale()
  const navigate = useNavigate()
  const [currency, setCurrency] = useState<Currency>('CNY')
  const [rates, setRates] = useState(FLASH)
  const [settings, setSettings] = useState(defaults)
  const available = new Set(catalog.map(entry => entry.name))
  const hasStarter = starter.every(name => available.has(name))
  const [selected, setSelected] = useState(() => new Set<string>(hasStarter ? starter : []))
  const [more, setMore] = useState(false)
  const summary = useRef<HTMLDListElement>(null)
  const [pastSummary, setPastSummary] = useState(false)
  useEffect(() => {
    if (!summary.current || typeof IntersectionObserver === 'undefined') return
    const observer = new IntersectionObserver(([entry]) => {
      setPastSummary(entry.intersectionRatio < 0.5 && entry.boundingClientRect.top < 58 && entry.boundingClientRect.height > 0)
    }, { rootMargin: '-58px 0px 0px', threshold: 0.5 })
    observer.observe(summary.current)
    return () => observer.disconnect()
  }, [])
  const [onlySelected, setOnlySelected] = useState(false)
  const [filter, setFilter] = useState('all')
  const [expanded, setExpanded] = useState('')
  const [edits, setEdits] = useState(new Map<string, Overrides>())
  const prices = rates[currency]
  const { thinking, cache, judge, repeats, limitMode, limit } = settings
  const symbol = currency === 'CNY' ? '¥' : '$'
  const money = (cost: number) => symbol + (cost > 0 && cost < 0.01 ? smallPrice : regularPrice).format(cost)
  const rows = catalog.map(entry => estimate(entry, settings, prices, edits.get(entry.name)))
  const chosen = rows.filter(r => selected.has(r.name))
  const total = summarize(chosen)
  const matches = new Set(items.map(item => item.name))
  const visible = rows.filter(r => {
    if (!matches.has(r.name) || (onlySelected && !selected.has(r.name))) return false
    if (filter === 'judge') return !!r.profile?.judge
    if (filter === 'sandbox') return !!r.profile?.sandbox
    if (filter === 'rule') return !!r.profile && !r.profile.judge && !r.profile.sandbox && r.entry.category === 'llm'
    if (filter === 'ready') return r.ready
    return true
  })
  const allChecked = visible.length > 0 && visible.every(r => selected.has(r.name))
  visible.sort((a, b) => (pinned.get(a.name) ?? extended.length) - (pinned.get(b.name) ?? extended.length))
  const hasJudge = chosen.some(r => r.profile?.judge)
  const change = (patch: Partial<Settings>) => setSettings({ ...settings, ...patch })

  function toggle(targets: Estimate[], checked: boolean) {
    const next = new Set(selected)
    for (const row of targets) {
      if (checked) next.add(row.name)
      else next.delete(row.name)
    }
    setSelected(next)
    if (!next.size) setOnlySelected(false)
  }

  function edit(row: Estimate, patch: Overrides | null) {
    const next = new Map(edits)
    if (patch) next.set(row.name, { ...edits.get(row.name), ...patch })
    else next.delete(row.name)
    setEdits(next)
  }

  function createTask() {
    navigate('/tasks?tab=eval', { state: { budget: {
      datasets: chosen.map(row => row.name).join(','),
      limitMode, limit: limitMode === 'all' ? '' : String(limit), repeats,
    } } })
  }

  function selectCollection(names: string[]) {
    clearFilters()
    setFilter('all')
    setOnlySelected(false)
    setSelected(new Set(names))
  }

  const configure = (
    <Button onClick={createTask} disabled={!chosen.length} title={t('benchmarks.transfer')}>
      {t('benchmarks.create')}<ArrowRight size={15} />
    </Button>
  )
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        {heading}
        <div className="flex items-center gap-2">
          <Button variant="outline" disabled={!chosen.length || !!total.missing}
            onClick={() => exportCsv(budgetCsv(chosen, settings, currency, prices))}>
            <Download size={15} />{t('benchmarks.export')}
          </Button>
          {configure}
        </div>
      </div>
      <section className="overflow-hidden rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)]">
        <Pricing prices={prices} currency={currency} onCurrency={setCurrency}
          onChange={value => setRates({ ...rates, [currency]: value })}>
          <label className="flex items-center gap-2 font-medium">
            Thinking
            <Switch checked={thinking} onCheckedChange={value => change({ thinking: value })} aria-label="Thinking" />
          </label>
          <div className="flex items-center gap-2">
            <span>{t('benchmarks.cache')}</span>
            <input type="range" value={cache} min={0} max={100} aria-label={t('benchmarks.cacheSlider')}
              className="hidden w-24 accent-[var(--accent-fill)] xl:block" onChange={e => change({ cache: +e.target.value })} />
            <BudgetNumber field="cache" compactLabel={t('benchmarks.cache')} value={cache} max={100} className="w-14"
              onChange={value => change({ cache: value })} />
            %
          </div>
          <div className="flex items-center gap-2">
            {t('benchmarks.repeats')}
            <BudgetNumber field="repeats" compactLabel={t('benchmarks.repeats')} className="w-16" value={repeats}
              min={1} max={999} onChange={value => change({ repeats: value })} />
          </div>
          <Button variant="ghost" size="sm" aria-expanded={more} onClick={() => setMore(!more)}
            className="px-1 text-[var(--text-muted)]">
            <SlidersHorizontal size={15} />{t('benchmarks.more')}
            {limitMode !== 'all' && ' · ' + limit + (limitMode === 'percent' ? '%' : '')}
          </Button>
        </Pricing>
        {more && (
          <div className="flex flex-wrap items-end gap-4 border-t border-[var(--border)] px-5 py-3">
            <label>
              <span className={FORM_LABEL_CLASS}>{t('eval.sampleMode')}</span>
              <select className={inputClass()} value={limitMode} onChange={e => {
                const mode = e.target.value as Settings['limitMode']
                change({ limitMode: mode, limit: mode === 'percent' ? 10 : 5 })
              }}>
                {['all', 'count', 'percent'].map(v => <option key={v} value={v}>{t(`eval.${v}`)}</option>)}
              </select>
            </label>
            {limitMode !== 'all' && <BudgetNumber field={limitMode} value={limit} className="w-28"
              decimal={limitMode === 'percent'} min={limitMode === 'percent' ? 0.01 : 1}
              max={limitMode === 'percent' ? 100 : undefined} onChange={value => change({ limit: value })} />}
            <label className="flex items-center gap-2 text-sm">
              <Switch checked={judge} onCheckedChange={value => change({ judge: value })} aria-label={t('benchmarks.includeJudge')} />
              {t('benchmarks.includeJudge')}
            </label>
            <label>
              <span className={FORM_LABEL_CLASS}>{t('benchmarks.filter')}</span>
              <select value={filter} className={inputClass()} onChange={e => setFilter(e.target.value)}>
                {['all', 'rule', 'judge', 'sandbox', 'ready'].map(v =>
                  <option key={v} value={v}>{t(`benchmarks.filter_${v}`)}</option>)}
              </select>
            </label>
            <p className="text-xs text-[var(--text-muted)]">{t('benchmarks.hint')} {t('benchmarks.limitHint')}</p>
          </div>
        )}
        <BudgetSummary summaryRef={summary} total={total} currency={currency} money={money} judge={judge} />
      </section>
      {!!total.missing && <p role="status" className="text-sm text-[var(--warning-text)]">
        {t('benchmarks.missing', { n: total.missing })}
      </p>}
      {chosen.some(r => edits.get(r.name)?.samples != null) &&
        <p className="text-xs text-[var(--warning-text)]">{t('benchmarks.transfer')}</p>}
      {limitMode === 'percent' && selected.has('toolathlon') &&
        <p className="text-xs text-[var(--warning-text)]">{t('benchmarks.toolathlonLimit')}</p>}
      {chosen.some(r => r.profile?.partial || r.profile?.custom) &&
        <p className="text-xs text-[var(--warning-text)]">{t('benchmarks.partialHint')}</p>}

      <div className="flex flex-wrap items-center gap-2 text-[13px]">
        <h2 className="mr-1 text-lg font-semibold">{t('benchmarks.datasets')}</h2>
        <span aria-live="polite" className="text-[var(--text-muted)]">
          {t('benchmarks.picked', { n: chosen.length, total: catalog.length })}
        </span>
        <Button variant="ghost" size="sm" className="px-1 text-[var(--text-muted)]"
          disabled={!chosen.length} onClick={() => toggle(chosen, false)}>{t('benchmarks.clear')}</Button>
        {children}
        {hasStarter && (
          <select aria-label={t('benchmarks.combos')} value="" className={inputClass(undefined, 'w-auto text-[13px]')}
            onChange={event => selectCollection(event.target.value === 'base' ? starter : extended)}>
            <option value="" disabled>{t('benchmarks.combos')}</option>
            <option value="base">{t('benchmarks.base')}</option>
            {extended.every(name => available.has(name)) && <option value="extended">{t('benchmarks.extended')}</option>}
          </select>
        )}
        <Button size="sm" variant="outline" aria-pressed={onlySelected}
          className="h-9 aria-pressed:border-[var(--accent)] aria-pressed:bg-[var(--accent-dim)] aria-pressed:text-[var(--accent)]"
          disabled={!chosen.length} onClick={() => setOnlySelected(!onlySelected)}>
          {t('benchmarks.selected')}
        </Button>
        {filter !== 'all' && <Button size="sm" variant="ghost" onClick={() => setFilter('all')}>
          {t(`benchmarks.filter_${filter}`)} <X size={13} />
        </Button>}
      </div>

      <Table<Estimate> data={visible} rowKey={r => r.name}
        rowClassName={r => selected.has(r.name) ? 'bg-[color-mix(in_srgb,var(--accent-dim)_55%,transparent)]' : undefined}
        className="max-h-[70vh] max-md:[&_td]:px-1 max-md:[&_th]:px-1 [&_tbody_tr:hover]:bg-[var(--bg-card2)] [&_thead]:sticky [&_thead]:top-0 [&_thead]:z-10"
        columns={[
          { key: 'select', headerClassName: 'w-12 px-1 py-0', cellClassName: 'px-1 py-0',
            label: <SelectionCheckbox checked={allChecked} mixed={!allChecked && visible.some(r => selected.has(r.name))}
              label={t('benchmarks.pick')} disabled={!visible.length} onClick={() => toggle(visible, !allChecked)} />,
            render: r => <SelectionCheckbox label={t('benchmarks.choose', { name: r.name })} checked={selected.has(r.name)}
              onClick={() => toggle([r], !selected.has(r.name))} />,
          },
          { key: 'name', label: 'Benchmark', sortable: (a, b) => names.compare(a.entry.pretty_name, b.entry.pretty_name),
             headerClassName: 'pl-1', cellClassName: 'pl-1 py-1', render: r => (
            <div className="flex flex-wrap items-center gap-x-3">
              <button type="button" className="cursor-pointer text-left text-sm font-semibold break-all hover:text-[var(--accent)]"
                onClick={() => openDetail(r.entry)}>{r.entry.pretty_name}</button>
              <span className="hidden text-xs text-[var(--text-muted)] lg:inline">{r.entry.tags[0]}</span>
              <span className="text-xs text-[var(--text-muted)] empty:hidden">
                {[
                  !r.ready ? t('benchmarks.unknown') : r.profile?.partial ? t('benchmarks.partial') : r.profile?.custom ? t('benchmarks.example') : '',
                  r.profile?.judge && t('benchmarks.judge'),
                  edits.has(r.name) && t('benchmarks.edited'),
                ].filter(Boolean).join(' · ')}
              </span>
              <span className="w-full text-xs text-[var(--text-muted)] sm:hidden">
                {t('benchmarks.samples')} {r.samples == null ? '—' : number.format(r.samples)}
              </span>
            </div>
          ) },
          ...(['samples', 'input', 'output', 'tokens'] as const).map(k => {
            const visibility = k === 'input' || k === 'output' ? ' hidden md:table-cell' : ' hidden sm:table-cell'
            return {
              key: k, label: t(`benchmarks.${k}`), sortable: true,
              headerClassName: numeric.headerClassName + visibility,
              cellClassName: numeric.cellClassName + ' py-1' + visibility,
              render: (r: Estimate) => {
                if (k === 'output') return (
                  <BudgetNumber field="output" compactLabel={t('benchmarks.rowOutput', { name: r.name })}
                    className="inline-block w-24" value={r.output}
                    onChange={value => edit(r, thinking ? { thinking: value } : { output: value })} />
                )
                if (r[k] == null || (k === 'tokens' && !r.ready)) return '—'
                return <span title={number.format(r[k])}>{r[k] >= 1e8 ? compact.format(r[k]) : number.format(r[k])}</span>
              },
            }
          }),
          { key: 'cost', label: t('benchmarks.cost'), sortable: true, ...numeric, render: r => (
            <>
              <span className="font-semibold">{r.ready ? money(r.cost) : '—'}</span>
              {r.ready && <div className="text-xs text-[var(--text-muted)] sm:hidden">{compact.format(r.tokens)} tokens</div>}
            </>
          ) },
          { key: 'expand', label: '', headerClassName: 'p-0', cellClassName: 'w-11 p-0', render: r => (
            <Button variant="ghost" className="size-11 px-0" aria-expanded={expanded === r.name}
              aria-label={t('benchmarks.adjust', { name: r.name })} onClick={() => setExpanded(expanded === r.name ? '' : r.name)}>
              {expanded === r.name ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
            </Button>
          ) },
        ]}
        renderExpanded={r => r.name === expanded && <EstimateDetails row={r} thinking={thinking}
          edited={edits.has(r.name)} change={patch => edit(r, patch)} />}
      />

      {chosen.length > 0 && (
        <div className={pastSummary
          ? 'sticky bottom-0 z-30 flex flex-wrap items-center gap-3 rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)] px-4 py-2 shadow-[var(--shadow)]'
          : 'sr-only'}>
          <span className="text-sm font-semibold">{total.missing
            ? t('benchmarks.coverage', { n: chosen.length - total.missing, total: chosen.length })
            : t('benchmarks.summary', { n: chosen.length, samples: number.format(total.count) })}</span>
          {!total.unavailable && <span className="text-sm tabular-nums">{compact.format(total.tokens)} tokens · <b className="text-[var(--accent)]">{money(total.cost)}</b></span>}
          {!total.unavailable && hasJudge && judge && <span className="text-xs text-[var(--text-muted)]">{t('benchmarks.judgeCost', { cost: money(total.judgeCost) })}</span>}
          {pastSummary && <div className="ml-auto">{configure}</div>}
        </div>
      )}
    </div>
  )
}
