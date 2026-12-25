import type { MouseEvent, ReactNode } from 'react'
import { Check, Minus } from 'lucide-react'
import { cn } from '@/lib/utils'

interface SelectionCheckboxProps {
  checked: boolean
  mixed?: boolean
  label: string
  onClick: (event: MouseEvent<HTMLButtonElement>) => void
  disabled?: boolean
  children?: ReactNode
  className?: string
}

export default function SelectionCheckbox({
  checked,
  mixed = false,
  label,
  onClick,
  disabled = false,
  children,
  className,
}: SelectionCheckboxProps) {
  return (
    <button
      type="button"
      role="checkbox"
      aria-checked={mixed ? 'mixed' : checked}
      aria-label={label}
      onClick={onClick}
      disabled={disabled}
      className={cn(
        'inline-flex min-h-[44px] min-w-[44px] items-center justify-center',
        children && 'gap-2',
        disabled && 'cursor-not-allowed opacity-45',
        className,
      )}
    >
      <span
        aria-hidden="true"
        className={cn(
          'flex h-4.5 w-4.5 shrink-0 items-center justify-center rounded-[var(--radius-xs)] border-2 transition-all duration-150',
          (checked || mixed) && 'text-[var(--text-on-filled)]',
        )}
        style={{
          borderColor: checked || mixed ? 'var(--accent-fill)' : 'var(--border-strong)',
          background: checked || mixed ? 'var(--accent-fill)' : 'transparent',
        }}
      >
        {mixed ? <Minus size={12} strokeWidth={3} /> : checked && <Check size={10} strokeWidth={3} />}
      </span>
      {children}
    </button>
  )
}
