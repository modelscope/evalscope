/**
 * Task form validation orchestration (pure logic, no DOM / side effects).
 *
 * These helpers back the `Field_Primitive` form semantics for the Eval and
 * Performance task forms. They compute focus order for submit-time error
 * handling, validate the free-form `Dataset_Args` JSON input without
 * mutating it and enforce numeric min/max/step constraints.
 *
 * All user-facing text is referenced by locale `messageKey` rather than being
 * hard-coded, so the render layer can resolve strings through the locale system.
 * This module never resolves or hard-codes English copy.
 */

/** A validation error associated with a form field. */
interface FieldError {
  /**
   * Id of the offending field. Numeric validation cannot know the field id, so
   * `validateNumeric` returns an empty string here and the caller associates the
   * error with the concrete field.
   */
  fieldId: string
  /** Locale key describing the error; never a hard-coded, human-readable string. */
  messageKey: string
}

/** Result of validating the `Dataset_Args` JSON input. */
type DatasetArgsValidation =
  | { ok: true; value: Record<string, unknown> }
  | { ok: false; messageKey: string }

/**
 * Locale message keys emitted by this module.
 *
 * Centralized so the render layer and locale drift checks share a single source
 * of truth. Values are dot-notation keys, not display strings.
 */
export const FORM_MESSAGE_KEYS = {
  /** A required field is empty. */
  required: 'form.validation.required',
  /** `Dataset_Args` text is not parseable as JSON. */
  datasetArgsInvalidJson: 'form.validation.datasetArgs.invalidJson',
  /** `Dataset_Args` is valid JSON but not a JSON object. */
  datasetArgsInvalidStructure: 'form.validation.datasetArgs.invalidStructure',
  extraConfigInvalidJson: 'form.validation.extraConfig.invalidJson',
  extraConfigInvalidStructure: 'form.validation.extraConfig.invalidStructure',
  extraConfigEvalConfigObject: 'form.validation.extraConfig.evalConfigObject',
  /** Numeric value is below the allowed minimum. */
  numericBelowMin: 'form.validation.numeric.belowMin',
  /** Numeric value is above the allowed maximum. */
  numericAboveMax: 'form.validation.numeric.aboveMax',
  /** Numeric value is not aligned to the required step. */
  numericStepMismatch: 'form.validation.numeric.stepMismatch',
  /** Numeric value is not a finite number. */
  numericNotFinite: 'form.validation.numeric.notFinite',
} as const

/**
 * Determine the first invalid field in DOM order.
 *
 * Scans `order` (the fields as they appear in the DOM) and returns the id of the
 * earliest field that is also present in `invalidIds`. This drives submit-time
 * focus management so the user lands on the first problem field.
 *
 * The invalid set is looked up in `order`, not the other way around, so the
 * result always reflects DOM ordering regardless of how `invalidIds` was built.
 * Invalid ids that are not part of `order` are ignored.
 *
 * @param order - Field ids in DOM order.
 * @param invalidIds - The set of invalid field ids (accepts a `Set` or array).
 * @returns The first invalid id in DOM order, or `null` when none is invalid.
 */
export function computeFirstInvalid(order: string[], invalidIds: Set<string> | string[]): string | null {
  const invalid = invalidIds instanceof Set ? invalidIds : new Set(invalidIds)
  if (invalid.size === 0) {
    return null
  }
  for (const id of order) {
    if (invalid.has(id)) {
      return id
    }
  }
  return null
}

export function validateDatasetLimit(value: string): string | null {
  if (!value.trim()) return null
  const limit = Number(value)
  if (!Number.isFinite(limit) || limit < 0) return 'eval.invalidLimit'
  if (Number.isSafeInteger(limit) || limit > 0 && limit < 1) return null
  return 'eval.invalidLimit'
}

export function validateRequestRate(value: string): string | null {
  if (!value.trim()) return null
  const rate = Number(value)
  return Number.isFinite(rate) && (rate === -1 || rate > 0) ? null : 'perf.task.invalidRate'
}

export function validateApiUrl(value: string, required: boolean): string | null {
  if (!value.trim()) return required ? FORM_MESSAGE_KEYS.required : null
  try {
    const url = new URL(value.trim())
    if (!['http:', 'https:'].includes(url.protocol) || !url.hostname || /\s/.test(value.trim())) return 'tasks.invalidUrl'
    if (url.username || url.password) return 'tasks.urlCredentials'
    return null
  } catch {
    return 'tasks.invalidUrl'
  }
}

/**
 * Validate the free-form `Dataset_Args` JSON input.
 *
 * Parsing failures and structurally invalid input both block submission while
 * preserving the raw text (this function is pure and never mutates its input):
 * - Non-JSON text -> `{ ok: false, messageKey: datasetArgsInvalidJson }`.
 * - Valid JSON that is not a JSON object (array, `null` or a primitive) ->
 *   `{ ok: false, messageKey: datasetArgsInvalidStructure }`.
 * - An object mapping dataset names to configuration objects -> `{ ok: true, value }`.
 *
 * @param rawText - The raw `Dataset_Args` text exactly as typed by the user.
 * @returns A discriminated result carrying the parsed object or an error key.
 */
export function validateDatasetArgs(rawText: string): DatasetArgsValidation {
  let parsed: unknown
  try {
    parsed = JSON.parse(rawText)
  } catch {
    return { ok: false, messageKey: FORM_MESSAGE_KEYS.datasetArgsInvalidJson }
  }

  // Expected structure is a JSON object; reject arrays, null and primitives.
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return { ok: false, messageKey: FORM_MESSAGE_KEYS.datasetArgsInvalidStructure }
  }

  for (const value of Object.values(parsed)) {
    if (value === null || typeof value !== 'object' || Array.isArray(value)) {
      return { ok: false, messageKey: FORM_MESSAGE_KEYS.datasetArgsInvalidStructure }
    }
  }
  return { ok: true, value: parsed as Record<string, unknown> }
}

/** A numeric field and the constraints its value must satisfy. */
export interface NumericFieldCheck {
  /** Field id the resulting error is associated with. */
  id: string
  /** Raw input text; an empty value is treated as "not provided". */
  value: string
  min?: number
  max?: number
  step?: number
}

/**
 * Validate a set of optional numeric fields in one pass.
 *
 * An empty value means the optional field was left blank and is skipped; a
 * non-empty one is validated against its constraints. The result is keyed by
 * field id so it merges directly into a form's error map.
 *
 * @param checks - The numeric fields to validate.
 * @returns Message keys for the fields that violate a constraint.
 */
export function collectNumericErrors(checks: NumericFieldCheck[]): Record<string, string> {
  const errors: Record<string, string> = {}
  for (const check of checks) {
    if (check.value.trim() === '') continue
    const error = validateNumeric(Number(check.value), check.min, check.max, check.step)
    if (error) errors[check.id] = error.messageKey
  }
  return errors
}

/**
 * Validate a comma-separated list of positive integers (a parallelism or
 * request-count sweep, e.g. `1, 4, 8`).
 *
 * Every entry must be a whole number of at least one; an empty list, a blank
 * entry or a non-integer entry all fail. Returns a message key rather than a
 * boolean so the caller can surface it directly.
 *
 * @param value - Raw input text.
 * @returns A message key when the list is invalid, otherwise `null`.
 */
export function validateIntegerList(value: string, min = 1): string | null {
  const entries = value.split(',').map((part) => part.trim())
  const invalid = entries.length === 0
    || entries.some((entry) => !/^\d+$/.test(entry) || !Number.isSafeInteger(Number(entry)) || Number(entry) < min)
  return invalid ? FORM_MESSAGE_KEYS.numericBelowMin : null
}

export function validatePositiveIntegerList(value: string): string | null {
  return validateIntegerList(value, 1)
}

/**
 * Parse a comma-separated numeric list into the numbers it names.
 *
 * Blank entries are dropped, so a trailing separator does not contribute a
 * value. Pair with {@link validatePositiveIntegerList} to reject bad input
 * before submitting.
 */
export function parseNumericList(value: string): number[] {
  return value
    .split(',')
    .map((part) => part.trim())
    .filter((part) => part.length > 0)
    .map(Number)
}

/**
 * Validate a numeric field value against optional min/max/step constraints.
 *
 * A value outside the `[min, max]` range is a validation failure; a value within
 * the inclusive range is valid. When a positive `step` is provided the
 * value must also align to the step grid (anchored at `min`, or `0` when `min`
 * is omitted). Non-finite values (`NaN`, `Infinity`) are treated as invalid.
 *
 * The returned `FieldError.fieldId` is empty because this helper is field
 * agnostic; the caller associates the error with the concrete field id.
 *
 * @param value - The numeric value to validate.
 * @param min - Optional inclusive lower bound.
 * @param max - Optional inclusive upper bound.
 * @param step - Optional positive step the value must align to.
 * @returns A `FieldError` when the value violates a constraint, otherwise `null`.
 */
export function validateNumeric(value: number, min?: number, max?: number, step?: number): FieldError | null {
  if (!Number.isFinite(value)) {
    return { fieldId: '', messageKey: FORM_MESSAGE_KEYS.numericNotFinite }
  }
  if (min !== undefined && value < min) {
    return { fieldId: '', messageKey: FORM_MESSAGE_KEYS.numericBelowMin }
  }
  if (max !== undefined && value > max) {
    return { fieldId: '', messageKey: FORM_MESSAGE_KEYS.numericAboveMax }
  }
  if (step !== undefined && step > 0) {
    // Anchor the step grid at `min` when present, otherwise at 0.
    const anchor = min ?? 0
    const offset = value - anchor
    const remainder = offset - Math.round(offset / step) * step
    // Tolerance guards against floating-point drift in the modulo computation.
    const tolerance = 1e-9 * Math.max(1, Math.abs(step))
    if (Math.abs(remainder) > tolerance) {
      return { fieldId: '', messageKey: FORM_MESSAGE_KEYS.numericStepMismatch }
    }
  }
  return null
}
