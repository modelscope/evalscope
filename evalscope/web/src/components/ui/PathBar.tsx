import { type ReactNode } from 'react'
import { FolderInput, Search } from 'lucide-react'
import Button from '@/components/ui/Button'

interface PathBarProps {
  value: string
  onChange: (value: string) => void
  onSubmit: () => void
  placeholder?: string
  submitLabel: ReactNode
  scanningLabel?: ReactNode
  scanning?: boolean
  disabled?: boolean
  icon?: ReactNode
}

/**
 * PathBar — the dashboard "scan this directory" input row.
 * DESIGN.md `{components.path-bar}`: a compact, editable directory field and scan action.
 */
export default function PathBar({
  value,
  onChange,
  onSubmit,
  placeholder,
  submitLabel,
  scanningLabel,
  scanning,
  disabled,
  icon,
}: PathBarProps) {
  return (
    <div className="relative flex w-full items-center gap-2 sm:w-[min(68%,36rem)]">
      <span className="pointer-events-none absolute left-3 text-[var(--text-muted)]">
        {icon ?? <FolderInput size={16} />}
      </span>
      <input
        type="text"
        aria-label={placeholder}
        value={value}
        title={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => e.key === 'Enter' && onSubmit()}
        placeholder={placeholder}
        className="flex-1 min-w-0 pl-9 pr-3 py-2 type-body-sm rounded-[var(--radius-sm)] bg-[var(--field)] border border-[var(--border-md)] text-[var(--text)] placeholder:text-[var(--text-dim)] focus:outline-none focus:border-[var(--accent)] focus:ring-1 focus:ring-[var(--accent-dim)] transition-all duration-150"
      />
      <Button onClick={onSubmit} disabled={disabled || scanning} size="md" variant="outline">
        {scanning ? (
          <span className="flex items-center gap-1.5">
            <svg className="animate-spin w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={3}>
              <circle cx="12" cy="12" r="9" strokeOpacity={0.25} />
              <path d="M21 12a9 9 0 11-9-9" />
            </svg>
            {scanningLabel ?? submitLabel}
          </span>
        ) : (
          <span className="flex items-center gap-1.5">
            <Search size={14} />
            {submitLabel}
          </span>
        )}
      </Button>
    </div>
  )
}
