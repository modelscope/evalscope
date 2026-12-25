import { useRef, useState, type SyntheticEvent } from 'react'
import { useFormErrors } from '@/hooks/useFormErrors'
import { computeFirstInvalid } from '@/domain/form/validation'

interface TaskFormOptions {
  kind: 'eval' | 'perf'
  validate: () => Record<string, string>
  onValidateConnection: () => Record<string, string>
  /** Field ids in DOM order; drives submit-time first-invalid focus. */
  domOrder: string[]
  /**
   * Field ids that live inside the collapsible "more parameters" section. When
   * the first invalid field is one of these the section is expanded before focus
   * moves, so the user is never sent to a field they cannot see.
   */
  moreParamsIds: string[]
  /** Hide errors from an earlier draft after loading or resetting field values. */
  valueFor: (id: string) => unknown
}

export function useTaskForm({ kind, validate, onValidateConnection, domOrder, moreParamsIds, valueFor }: TaskFormOptions) {
  const submitted = useRef(false)
  const { setErrors, errorFor: storedErrorFor, clearError } = useFormErrors()
  const [validatedValues, setValidatedValues] = useState<Record<string, unknown>>({})
  const [showMore, setShowMore] = useState(false)
  const errorFor = (id: string) => {
    if (valueFor(id) !== validatedValues[id]) return undefined
    return storedErrorFor(id)
  }

  function toggleMore() {
    setShowMore((open) => !open)
  }

  async function submitHandler(event: SyntheticEvent<HTMLFormElement>, onValid: (action?: string) => void | Promise<void>) {
    event.preventDefault()
    if (submitted.current) return

    const errors = { ...onValidateConnection() }
    for (const [field, message] of Object.entries(validate())) errors[`${kind}-${field}`] = message
    const invalid = Object.keys(errors)
    setErrors(errors)
    setValidatedValues(Object.fromEntries(invalid.map((id) => [id, valueFor(id)])))
    if (invalid.length) {
      const first = computeFirstInvalid(domOrder, invalid)
      if (first) {
        if (moreParamsIds.includes(first)) setShowMore(true)
        requestAnimationFrame(() => focusField(first))
      }
      return
    }

    // A new form can start another run while this request is pending.
    submitted.current = true
    try {
      const button = (event.nativeEvent as SubmitEvent).submitter
      const pending = onValid(button?.getAttribute('value') ?? undefined)
      if (pending) await pending
    } finally {
      submitted.current = false
    }
  }

  return { errorFor, clearError, showMore, setShowMore, toggleMore, submitHandler }
}

/** Keep a focused control clear of the sticky toolbar and page header. */
export function focusField(id: string) {
  const field = document.getElementById(id)
  if (!field) return
  let details = field.closest('details')
  while (details) {
    details.open = true
    details = details.parentElement?.closest('details') ?? null
  }
  field.focus({ preventScroll: true })
  field.scrollIntoView?.({ block: 'center' })
}
