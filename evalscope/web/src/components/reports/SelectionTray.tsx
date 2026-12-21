import { Eye, GitCompareArrows, Trash2, X } from 'lucide-react'
import { useLocale } from '@/contexts/LocaleContext'
import Button from '@/components/ui/Button'

interface SelectionTrayProps {
  count: number
  /**
   * Number of runs the target compare view can render. When set and exceeded,
   * a notice states that only the first `compareLimit` runs are compared.
   * Omit for surfaces that compare any number of runs.
   */
  compareLimit?: number
  canViewHtml: boolean
  onViewHtml: () => void
  onCompare: () => void
  onClear: () => void
  onDelete?: () => void
  deleting?: boolean
}

export default function SelectionTray({
  count,
  compareLimit,
  canViewHtml,
  onViewHtml,
  onCompare,
  onClear,
  onDelete,
  deleting,
}: SelectionTrayProps) {
  const { t } = useLocale()

  if (count < 1) return null

  return (
    <div className="sticky bottom-2 z-30">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)] px-3 py-2 shadow-[var(--shadow-lg)]">
        <span className="text-sm font-semibold text-[var(--text)]">
          {count} {t('reports.selected')}
        </span>

        {compareLimit != null && count > compareLimit && (
          <span className="text-xs text-[var(--warning-text)]" role="status" aria-live="polite">
            {t('compare.compareFirstN', { n: compareLimit })}
          </span>
        )}

        <div className="ml-auto flex max-w-full flex-wrap items-center justify-end gap-2">
          {onDelete && (
            <Button
              variant="outline"
              size="sm"
              disabled={deleting}
              onClick={onDelete}
              className="border-[var(--danger-border)] text-[var(--danger)] hover:border-[var(--danger)] hover:text-[var(--danger)]"
            >
              <Trash2 size={14} />
              {t('reports.delete')}
            </Button>
          )}
          <Button variant="outline" size="sm" disabled={!canViewHtml} onClick={onViewHtml}>
            <Eye size={14} />
            {t('reports.viewHtml')}
          </Button>
          <Button variant="primary" size="sm" disabled={count < 2} onClick={onCompare}>
            <GitCompareArrows size={14} />
            {t('reports.compare')}
          </Button>
          <button
            type="button"
            aria-label={t('reports.clearSelection')}
            onClick={onClear}
            className="flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-[var(--radius-sm)] text-[var(--text-muted)] transition-colors hover:bg-[var(--bg-card2)] hover:text-[var(--text)]"
          >
            <X size={16} />
          </button>
        </div>
      </div>
    </div>
  )
}
