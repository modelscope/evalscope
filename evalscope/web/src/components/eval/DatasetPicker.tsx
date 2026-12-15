import { useId, useRef, useState } from 'react'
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
  const [active, setActive] = useState(-1)
  const [open, setOpen] = useState(false)
  const tokens = value.split(',')
  const query = tokens.pop() ?? ''
  const selected = datasetNames(tokens.join(','))
  const matches = names
    .filter((name) => !selected.includes(name) && name.toLowerCase().includes(query.trim().toLowerCase()))
    .slice(0, 30)
  const visible = open && matches.length > 0
  const commit = (items: string[], text = '') => {
    onChange([...new Set(items), text].join(','))
    setActive(-1)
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
      className="relative min-w-0"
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
              setActive(-1)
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
              setActive(-1)
              setOpen(true)
            }}
            onKeyDown={(event) => {
              if (event.nativeEvent.isComposing) return
              if (event.key === 'Escape') return setOpen(false)
              if (event.key === 'Backspace' && !query && selected.length) return commit(selected.slice(0, -1))
              if (event.key === 'Enter' && (query.trim() || (visible && matches[active]))) {
                event.preventDefault()
                commit([...selected, (visible && matches[active]) || query.trim()])
                return
              }
              if (!matches.length || !['ArrowDown', 'ArrowUp'].includes(event.key)) return
              event.preventDefault()
              setOpen(true)
              const index =
                event.key === 'ArrowDown' ? (active + 1) % matches.length : (active <= 0 ? matches.length : active) - 1
              setActive(index)
              document.getElementById(listId + '-' + index)?.scrollIntoView?.({ block: 'nearest' })
            }}
          />
          {visible && (
            <div
              role="listbox"
              id={listId}
              className="absolute inset-x-0 z-30 mt-1 max-h-48 overflow-y-auto rounded border border-[var(--border)] bg-[var(--bg-card)] shadow-[var(--shadow)]"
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
                    (index === active ? 'bg-[var(--bg-card2)]' : '')
                  }
                >
                  {name}
                </button>
              ))}
            </div>
          )}
        </>
      )}
    </Field>
  )
}
