import { useCallback, useRef, useState } from 'react'
import { ArrowUpDown, ChevronDown, Layers } from 'lucide-react'
import { cn } from '@/lib/utils'
import { useLocale } from '@/contexts/LocaleContext'
import { inputClass } from '@/components/ui/formStyles'
import SearchInput from '@/components/ui/SearchInput'
import FilterChip from '@/components/ui/FilterChip'
import Button from '@/components/ui/Button'

export interface ReportFilters {
  search: string
  models: string[]
  datasets: string[]
  sortBy: 'model' | 'dataset' | 'time'
  sortOrder: 'asc' | 'desc'
  /**
   * Roll same-model reports into one expandable row each. Display-only - no
   * report is read, written, or merged; every child report keeps its own
   * identity and its own honestly-attributed score underneath.
   */
  groupByModel: boolean
}

interface ReportFiltersProps {
  filters: ReportFilters
  availableModels: string[]
  availableDatasets: string[]
  onChange: (filters: ReportFilters) => void
}

// Multi-select dropdown with checkboxes
function MultiSelectDropdown({
  label,
  options,
  selected,
  onChange,
}: {
  label: string
  options: string[]
  selected: string[]
  onChange: (selected: string[]) => void
}) {
  const [open, setOpen] = useState(false)
  const button = useRef<HTMLButtonElement>(null)

  const toggle = (val: string) => {
    if (selected.includes(val)) onChange(selected.filter((s) => s !== val))
    else onChange([...selected, val])
  }

  return (
    <div className="relative" onKeyDown={(event) => {
      if (event.key === 'Escape' && open) {
        setOpen(false)
        button.current?.focus()
      }
    }}>
      <button
        type="button"
        ref={button}
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className={cn(
          'coarse-target flex items-center gap-1.5 px-3 py-2 text-sm rounded-[var(--radius-sm)]',
          'bg-[var(--field)] border border-[var(--border-md)] text-[var(--text)]',
          'hover:border-[var(--accent)] transition-all duration-[var(--transition)]',
          'cursor-pointer',
          selected.length > 0 && 'border-[var(--accent)] bg-[var(--accent-dim)] text-[var(--accent)]',
        )}
      >
        <span className="truncate max-w-[120px]">
          {selected.length > 0 ? `${label} (${selected.length})` : label}
        </span>
        {/* text-dim allowed: dropdown chevron icon (DESIGN.md §Text) */}
        <ChevronDown size={14} className={cn('text-[var(--text-dim)] transition-transform', open && 'rotate-180')} />
      </button>
      {open && (
        <>
          <div className="fixed inset-0 z-10" onClick={() => setOpen(false)} />
          <div className="absolute z-20 top-full mt-1 left-0 min-w-[200px] max-h-[240px] overflow-y-auto rounded-[var(--radius)] bg-[var(--bg-card)] border border-[var(--border)] shadow-[var(--shadow-lg)] py-1">
            {options.length === 0 ? (
              // text-dim allowed: decorative em-dash placeholder (DESIGN.md §Text)
              <div className="px-3 py-2 text-xs text-[var(--text-dim)]">—</div>
            ) : (
              options.map((opt) => (
                <label
                  key={opt}
                  className="flex items-center gap-2 px-3 py-1.5 text-sm text-[var(--text)] hover:bg-[var(--bg-card2)] cursor-pointer transition-colors"
                >
                  <input
                    type="checkbox"
                    checked={selected.includes(opt)}
                    onChange={() => toggle(opt)}
                    className="accent-[var(--accent-fill)] size-4"
                  />
                  <span className="truncate">{opt}</span>
                </label>
              ))
            )}
          </div>
        </>
      )}
    </div>
  )
}

export default function ReportFiltersBar({
  filters,
  availableModels,
  availableDatasets,
  onChange,
}: ReportFiltersProps) {
  const { t } = useLocale()

  const update = useCallback(
    (patch: Partial<ReportFilters>) => onChange({ ...filters, ...patch }),
    [filters, onChange],
  )

  const sortOptions: { value: ReportFilters['sortBy']; label: string }[] = [
    { value: 'time', label: t('reports.filters.time') },
    { value: 'model', label: t('reports.filters.model') },
    { value: 'dataset', label: t('reports.filters.dataset') },
  ]

  const activeFilters: { key: string; label: string; onRemove: () => void }[] = []
  filters.models.forEach((m) =>
    activeFilters.push({
      key: `model:${m}`,
      label: `model:${m}`,
      onRemove: () => update({ models: filters.models.filter((x) => x !== m) }),
    }),
  )
  filters.datasets.forEach((d) =>
    activeFilters.push({
      key: `dataset:${d}`,
      label: `dataset:${d}`,
      onRemove: () => update({ datasets: filters.datasets.filter((x) => x !== d) }),
    }),
  )
  return (
    <div className="flex flex-col gap-2">
      {/* Filter row */}
      <div className="flex flex-wrap items-center gap-2">
        <SearchInput
          value={filters.search}
          onChange={(v) => update({ search: v })}
          placeholder={t('reports.filters.search')}
          className="w-full sm:w-72"
        />

        <MultiSelectDropdown
          label={t('reports.filters.model')}
          options={availableModels}
          selected={filters.models}
          onChange={(models) => update({ models })}
        />

        <MultiSelectDropdown
          label={t('reports.filters.dataset')}
          options={availableDatasets}
          selected={filters.datasets}
          onChange={(datasets) => update({ datasets })}
        />

        <Button
          variant={filters.groupByModel ? 'outline' : 'ghost'}
          size="sm"
          onClick={() => update({ groupByModel: !filters.groupByModel })}
          className={cn('h-9 gap-1.5', filters.groupByModel && 'border-[var(--accent)] bg-[var(--accent-dim)] text-[var(--accent)]')}
          title={t('reports.filters.groupByModelHint')}
          aria-pressed={filters.groupByModel}
        >
          <Layers size={14} />
          {t('reports.filters.groupByModel')}
        </Button>

        {/* Sort */}
        <div className="flex items-center gap-1 ml-auto">
          <span className="text-[var(--text-muted)] text-xs">{t('reports.filters.sortBy')}:</span>
          <select
            aria-label={t('reports.filters.sortBy')}
            value={filters.sortBy}
            onChange={(e) => update({ sortBy: e.target.value as ReportFilters['sortBy'] })}
            className={inputClass(undefined, 'w-auto')}
          >
            {sortOptions.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => update({ sortOrder: filters.sortOrder === 'asc' ? 'desc' : 'asc' })}
            className="!px-1.5"
            title={filters.sortOrder === 'asc' ? 'Ascending' : 'Descending'}
          >
            <ArrowUpDown size={14} className={filters.sortOrder === 'desc' ? 'rotate-180' : ''} />
          </Button>
        </div>
      </div>

      {/* Active filter chips */}
      {activeFilters.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          {activeFilters.map((f) => (
            <FilterChip key={f.key} label={f.label} onRemove={f.onRemove} />
          ))}
        </div>
      )}
    </div>
  )
}
