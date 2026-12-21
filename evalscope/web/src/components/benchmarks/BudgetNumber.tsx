import { useId, useState, type InputHTMLAttributes } from 'react'
import Field from '@/components/ui/Field'
import { inputClass } from '@/components/ui/formStyles'
import { useLocale } from '@/contexts/LocaleContext'

interface Props {
  compactLabel?: string
  field: string
  value?: number
  onChange: (value: number) => void
  max?: number
  min?: number
  decimal?: boolean
  className?: string
}

/** Allow transient edits (including an empty field) without propagating invalid estimates. */
export default function BudgetNumber({ compactLabel, field, value, onChange, min = 0, max = 1e9, decimal, className }: Props) {
  const { t } = useLocale()
  const [invalid, setInvalid] = useState<string>()
  const id = 'budget-' + field + '-' + useId()
  const renderInput = (aria: InputHTMLAttributes<HTMLInputElement>) => (
    <input {...aria} type="number" min={min} max={max} step={decimal ? 'any' : 1}
      className={inputClass(invalid === undefined ? undefined : 'invalid',
        compactLabel ? 'h-8 min-w-0 px-1 py-0 text-center text-[13px] tabular-nums' : 'min-w-0 tabular-nums')}
      value={invalid ?? value ?? ''} placeholder="—"
      onBlur={() => setInvalid(undefined)}
      onChange={({ target }) => {
        if (!Number.isFinite(target.valueAsNumber) || !target.validity.valid) {
          setInvalid(target.value)
          return
        }
        setInvalid(undefined)
        onChange(target.valueAsNumber)
      }} />
  )
  const error = invalid !== undefined ? t('benchmarks.invalid', { min, max }) : undefined
  if (compactLabel) {
    return (
      <span className={className}>
        {renderInput({ id, 'aria-label': compactLabel, 'aria-invalid': !!error, 'aria-describedby': error ? id + '-error' : undefined })}
        {error && <span id={id + '-error'} role="alert" className="block text-xs text-[var(--danger)]">{error}</span>}
      </span>
    )
  }
  return (
    <Field id={id} name={id} labelKey={'benchmarks.' + field} className={className}
      error={error}>
      {renderInput}
    </Field>
  )
}
