import { useEffect, useState } from 'react'
import Field from '@/components/ui/Field'
import { inputClass } from '@/components/ui/formStyles'
import { useLocale } from '@/contexts/LocaleContext'
import { ChevronDown } from 'lucide-react'

interface Props {
  names: string[]
  value: string
  placeholder: string
  error?: string
  status?: string
  onChange: (name: string) => void
}

export default function PerfDatasetPicker({ names, value, placeholder, error, status, onChange }: Props) {
  const { t } = useLocale()
  const [query, setQuery] = useState<string | null>(null)
  const open = query !== null
  const [cursor, setCursor] = useState(-1)
  const input = query ?? value
  const name = input.trim()
  const exact = !name || names.includes(name)
  const search = exact ? '' : name.toLowerCase()
  const title = (name: string) => {
    const key = 'perf.ds_' + name
    return t(key) === key ? name : name + ' · ' + t(key)
  }
  const matches = names.filter(name => title(name).toLowerCase().includes(search))
  const active = open && matches[cursor] ? 'perf-option-' + cursor : undefined
  useEffect(() => {
    if (active) document.getElementById(active)?.scrollIntoView?.({ block: 'nearest' })
  }, [active])
  function close(name = value) {
    if (name !== value) onChange(name)
    setQuery(null)
    setCursor(-1)
  }
  return (
    <Field id="perf-dataset" name="dataset" labelKey="perf.task.dataset" error={error}
      description={status || (value && names.includes(value) ? title(value) : t('perf.defaultDataset', { name: placeholder }))}>
      {aria => (
        <div className="relative">
          <input {...aria} role="combobox" aria-expanded={open} aria-controls={open ? 'perf-options' : undefined}
            aria-autocomplete="list" aria-activedescendant={active} autoComplete="off" value={input} placeholder={placeholder}
            className={inputClass(error)} onClick={() => setQuery(input)}
            onBlur={() => close(exact ? name : value)}
            onChange={event => { setQuery(event.target.value); setCursor(-1) }}
            onKeyDown={event => {
              if (event.nativeEvent.isComposing) return
              if (event.key === 'Escape') close()
              if (event.key === 'Enter' && open) {
                event.preventDefault()
                const match = matches[cursor] ?? (exact || !names.length ? name : matches[0])
                if (match !== undefined) close(match)
              }
              if (['ArrowDown', 'ArrowUp'].includes(event.key) && matches.length) {
                event.preventDefault()
                setQuery(input)
                setCursor(event.key === 'ArrowDown' ? (cursor + 1) % matches.length : cursor <= 0 ? matches.length - 1 : cursor - 1)
              }
            }} />
          <ChevronDown size={15} className="pointer-events-none absolute right-3 top-3" aria-hidden />
          {open && <div id="perf-options" role="listbox" className="absolute inset-x-0 top-full z-30 mt-1 max-h-60 overflow-auto rounded border border-[var(--border)] bg-[var(--bg-card)] shadow-[var(--shadow)]">
            {!matches.length && <p className="px-3 py-2 text-sm">{status || t('perf.noMatch')}</p>}
            {matches.map((name, index) => (
              <button key={name} id={'perf-option-' + index} role="option" type="button" aria-selected={value === name}
                className={'block w-full px-3 py-2 text-left text-sm hover:bg-[var(--bg-card2)] ' + (index === cursor ? 'bg-[var(--bg-card2)]' : '')}
                onMouseDown={event => event.preventDefault()} onClick={() => close(name)}>{title(name)}</button>
            ))}
          </div>}
        </div>
      )}
    </Field>
  )
}
