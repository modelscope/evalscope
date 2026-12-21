import { useState, type ReactNode } from 'react'
import { Settings2 } from 'lucide-react'
import Button from '@/components/ui/Button'
import SegmentedControl from '@/components/ui/SegmentedControl'
import { inputClass } from '@/components/ui/formStyles'
import { useLocale } from '@/contexts/LocaleContext'
import { FLASH, type Currency, type Prices } from '@/domain/budget/estimate'
import BudgetNumber from './BudgetNumber'

const storageKey = 'evalscope-budget-prices-v1'
const fields = ['input', 'cached', 'output'] as const
type Preset = { name: string; currency: Currency; prices: Prices }

function loadPresets(): Preset[] {
  try {
    const data = JSON.parse(localStorage.getItem(storageKey) ?? '[]')
    return Array.isArray(data) ? data.filter(p =>
      typeof p?.name === 'string' && p.name.trim() && ['CNY', 'USD'].includes(p.currency) &&
      fields.every(k => Number.isFinite(p.prices?.[k]) && p.prices[k] >= 0 && p.prices[k] <= 1e9)
    ) : []
  } catch {
    return []
  }
}

interface Props {
  children: ReactNode
  currency: Currency
  onCurrency: (c: Currency) => void
  prices: Prices
  onChange: (p: Prices) => void
}

export default function Pricing({ children, currency, onCurrency, prices, onChange }: Props) {
  const { t, locale } = useLocale()
  const [open, setOpen] = useState(false)
  const [presets, setPresets] = useState(loadPresets)
  const [name, setName] = useState('')
  const [failed, setFailed] = useState(false)
  const available = presets.filter(p => p.currency === currency)
  const active = available.find(p => p.prices === prices)
  const standard = prices === FLASH[currency]
  const duplicate = available.some(p => p.name === name.trim())

  function persist(next: Preset[], saved?: Prices) {
    try {
      localStorage.setItem(storageKey, JSON.stringify(next))
      setPresets(next)
      if (saved) onChange(saved)
      setName('')
      setFailed(false)
    } catch {
      setFailed(true)
    }
  }

  return (
    <div className="space-y-3 px-3 py-3 sm:px-5">
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2 text-[13px]">
        <select className={inputClass(undefined, 'w-auto max-w-44 cursor-pointer border-transparent bg-transparent pl-0 pr-1 text-[13px] font-semibold hover:border-[var(--border-md)]')} aria-label={t('benchmarks.pricing')}
          value={standard ? 'flash' : active ? 'saved:' + active.name : 'custom'}
          onChange={({ target }) => {
            if (target.value === 'custom') {
              setOpen(true)
              onChange({ ...prices })
            } else {
              onChange(available.find(p => 'saved:' + p.name === target.value)?.prices ?? FLASH[currency])
            }
          }}>
          <option value="flash">DeepSeek V4.1 Flash</option>
          {available.map(p => <option key={p.name} value={'saved:' + p.name}>{p.name}</option>)}
          <option value="custom">{t('benchmarks.custom')}</option>
        </select>
        <SegmentedControl<Currency> ariaLabel={t('benchmarks.currency')} value={currency}
          options={[{ value: 'CNY', label: '¥ CNY' }, { value: 'USD', label: '$ USD' }]}
          onChange={onCurrency} size="sm" />
        <Button variant="ghost" size="sm" aria-expanded={open} onClick={() => setOpen(!open)}
          className="size-8 px-0 text-[var(--text-muted)]" aria-label={t('benchmarks.editPrices')} title={t('benchmarks.editPrices')}>
          <Settings2 size={16} />
        </Button>
        <span className="hidden h-6 border-l border-[var(--border)] xl:block" />
        {children}
      </div>
      {open && (
        <div className="space-y-3 rounded-[var(--radius-sm)] bg-[var(--bg-deep)] p-3">
          <p className="text-xs tabular-nums text-[var(--text-muted)]">
            {t('benchmarks.priceLine', { ...prices, currency })}
          </p>
          <div className="grid gap-3 sm:grid-cols-3">
            {fields.map(k => (
              <BudgetNumber key={k} field={'price_' + k} decimal value={prices[k]}
                onChange={value => onChange({ ...prices, [k]: value })} />
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input aria-label={t('benchmarks.presetName')} placeholder={t('benchmarks.presetName')}
              value={name} maxLength={60} onChange={e => setName(e.target.value)}
              className={inputClass(undefined, 'max-w-64')} />
            <Button size="sm" variant="outline" disabled={!name.trim() || duplicate}
              onClick={() => {
                const saved = { ...prices }
                persist([...presets, { name: name.trim(), prices: saved, currency }], saved)
              }}>
              {t('benchmarks.savePreset')}
            </Button>
            {active && <Button size="sm" variant="ghost"
              onClick={() => persist(presets.filter(p => p !== active))}>{t('benchmarks.removePreset')}</Button>}
            <Button size="sm" variant="ghost" onClick={() => onChange(FLASH[currency])}>{t('benchmarks.resetPrices')}</Button>
          </div>
          {(failed || duplicate) && <p role="alert" className="text-xs text-[var(--danger)]">
            {t(failed ? 'benchmarks.storageError' : 'benchmarks.duplicate')}
          </p>}
          <p className="text-xs text-[var(--text-muted)]">
            {t('benchmarks.priceHint')}{' '}
            <a className="text-[var(--accent)] underline" href={'https://api-docs.deepseek.com/' + (locale === 'zh' ? 'zh-cn/' : '') + 'quick_start/pricing/'}
              target="_blank" rel="noopener noreferrer">{t('benchmarks.source')} · 2026-12-21</a>
          </p>
        </div>
      )}
    </div>
  )
}
