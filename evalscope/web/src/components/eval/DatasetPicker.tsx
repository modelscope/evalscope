import { useId, useLayoutEffect, useRef, useState } from 'react'
import { useLocale } from '@/contexts/LocaleContext'
import Field from '@/components/ui/Field'
import { inputClass } from '@/components/ui/formStyles'
import { datasetNames } from '@/components/tasks/evalConfig'

interface Props {
  value: string
  names: string[]
  error?: string
  onChange: (text: string) => void
}

export default function DatasetPicker({ value, names, error, onChange }: Props) {
  const { t } = useLocale()
  const listId = useId()
  const input = useRef<HTMLInputElement>(null)
  const [cursor, setCursor] = useState(-1)
  const [open, setOpen] = useState(false)
  const [above, setAbove] = useState(false)
  const tokens = value.split(',')
  const query = tokens.pop() ?? ''
  const selected = datasetNames(tokens.join(','))
  const text = query.trim()
  const search = text.toLowerCase()
  const rank = (name: string) => {
    const lower = name.toLowerCase()
    return lower === search ? 0 : lower.startsWith(search) ? 1 : 2
  }
  const matches = names
    .filter((name) => !selected.includes(name) && name.toLowerCase().includes(search))
    .sort((a, b) => rank(a) - rank(b))
    .slice(0, 30)
  const custom = text && !names.includes(text) && !selected.includes(text) ? text : undefined
  if (custom) matches.push(custom)
  const visible = open && matches.length > 0
  const active = cursor >= 0 && cursor < matches.length ? cursor : text ? 0 : -1
  useLayoutEffect(() => {
    if (!visible) return
    function place() {
      const rect = input.current?.getBoundingClientRect()
      if (rect) setAbove(rect.top > window.innerHeight - rect.bottom)
    }
    place()
    window.addEventListener('resize', place)
    window.addEventListener('scroll', place, true)
    return () => {
      window.removeEventListener('resize', place)
      window.removeEventListener('scroll', place, true)
    }
  }, [visible])

  useLayoutEffect(() => {
    if (visible && active >= 0) document.getElementById(listId + '-' + active)?.scrollIntoView?.({ block: 'nearest' })
  }, [visible, listId, active, query])

  const commit = (items: string[], text = '') => {
    onChange([...new Set(items), text].join(','))
    setCursor(-1)
    setOpen(false)
  }

  return (
    <Field
      id="eval-datasets"
      name="datasets"
      labelKey="eval.datasets"
      required
      error={error}
      autoComplete="off"
      className="min-w-0"
    >
      {(aria) => (
        <>
          {selected.length > 0 && (
            <div className="mb-2 flex flex-wrap gap-1">
              {selected.map((name) => (
                <button
                  key={name}
                  type="button"
                  className="max-w-full break-all rounded bg-[var(--bg-card2)] px-2 py-1 text-xs"
                  aria-label={t('eval.removeDataset', { name })}
                  onClick={() => {
                    commit(
                      selected.filter((item) => item !== name),
                      query,
                    )
                    input.current?.focus()
                  }}
                >
                  {name} ×
                </button>
              ))}
            </div>
          )}
          <div className="relative">
            <input
              {...aria}
              ref={input}
              role="combobox"
              aria-autocomplete="list"
              aria-expanded={visible}
              aria-controls={visible ? listId : undefined}
              aria-activedescendant={visible && matches[active] ? listId + '-' + active : undefined}
              className={inputClass(error)}
              placeholder={t('eval.searchDatasets')}
              value={query}
              onFocus={() => setOpen(true)}
              onBlur={() => {
                setOpen(false)
                setCursor(-1)
              }}
              onPaste={(event) => {
                const text = event.clipboardData.getData('text')
                if (!/[,，\n]/.test(text)) return
                event.preventDefault()
                commit([...selected, ...datasetNames(text)])
              }}
              onChange={({ target }) => {
                const value = target.value
                if (/[,，\n]/.test(value)) return commit([...selected, ...datasetNames(value)])
                onChange([...selected, value].join(','))
                setCursor(-1)
                setOpen(true)
              }}
              onKeyDown={(event) => {
                if (event.nativeEvent.isComposing) return
                if (event.key === 'Escape') {
                  setCursor(-1)
                  setOpen(false)
                  return
                }
                if (event.key === 'Backspace' && !query && selected.length) return commit(selected.slice(0, -1))
                if (event.key === 'Enter' && (text || (visible && matches[active]))) {
                  event.preventDefault()
                  commit([...selected, (visible && matches[active]) || text])
                  return
                }
                if (!matches.length || !['ArrowDown', 'ArrowUp'].includes(event.key)) return
                event.preventDefault()
                setOpen(true)
                const current = visible ? active : -1
                const index =
                  event.key === 'ArrowDown'
                    ? (current + 1) % matches.length
                    : (current <= 0 ? matches.length : current) - 1
                setCursor(index)
              }}
            />
            {visible && (
              <div
                role="listbox"
                id={listId}
                className={`absolute inset-x-0 z-30 max-h-[min(12rem,32dvh)] overflow-y-auto rounded border border-[var(--border)] bg-[var(--bg-card)] shadow-[var(--shadow)] ${above ? 'bottom-full mb-1' : 'top-full mt-1'}`}
              >
                {matches.map((name, index) => (
                  <button
                    key={name}
                    type="button"
                    role="option"
                    tabIndex={-1}
                    aria-selected={active === index}
                    id={listId + '-' + index}
                    onMouseDown={(event) => event.preventDefault()}
                    onClick={() => commit([...selected, name])}
                    className={
                      'block min-h-10 w-full break-all px-3 py-2 text-left text-sm hover:bg-[var(--bg-card2)] ' +
                      (index === active ? 'bg-[var(--accent-dim)] font-medium text-[var(--accent)]' : '')
                    }
                  >
                    {name === custom ? t('eval.useCustomDataset', { name }) : name}
                  </button>
                ))}
              </div>
            )}
          </div>
        </>
      )}
    </Field>
  )
}
