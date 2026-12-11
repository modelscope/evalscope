import type { ReactNode } from 'react'
import { useLocale } from '@/contexts/LocaleContext'
import Field from '@/components/ui/Field'
import { inputClass } from '@/components/ui/formStyles'
import { buildPerfPayload, validatePerfDraft, type PerfDraft } from '@/components/tasks/taskConfig'
import TaskFormShell from '@/components/tasks/TaskFormShell'
import { useTaskForm } from '@/components/tasks/useTaskForm'

interface Props {
  formId?: string
  onSubmit: (config: Record<string, unknown>) => void
  disabled?: boolean
  draft: PerfDraft
  onChange: (draft: PerfDraft) => void
  toolbar?: ReactNode
  onValidateConnection: () => Record<string, string>
}

const ADVANCED = ['rate', 'minTokens', 'maxPromptLen', 'minPromptLen'] as const
const FORM_NAMES: Record<keyof PerfDraft, string> = {
  dataset: 'dataset',
  parallel: 'parallel',
  number: 'number',
  maxTokens: 'max_tokens',
  tokenizerPath: 'tokenizer_path',
  rate: 'rate',
  minTokens: 'min_tokens',
  maxPromptLen: 'max_prompt_length',
  minPromptLen: 'min_prompt_length',
}
const FIELD_LABELS: Record<keyof PerfDraft, string> = {
  dataset: 'perf.task.dataset',
  parallel: 'perf.task.parallel',
  number: 'perf.task.number',
  maxTokens: 'perf.task.maxTokens',
  tokenizerPath: 'perf.task.tokenizerPath',
  rate: 'perf.task.rate',
  minTokens: 'perf.task.minTokens',
  maxPromptLen: 'perf.task.maxPromptLen',
  minPromptLen: 'perf.task.minPromptLen',
}
const ADVANCED_IDS = ADVANCED.map((key) => `perf-${key}`)
const DOM_ORDER = [
  'connection-model', 'connection-url',
  'perf-dataset', 'perf-tokenizerPath', 'perf-parallel', 'perf-number', 'perf-maxTokens',
  ...ADVANCED_IDS,
]

export default function PerfConfigForm({ formId, onSubmit, disabled, draft, onChange, toolbar, onValidateConnection }: Props) {
  const { t } = useLocale()
  const random = draft.dataset.trim() === 'random'
  const { errorFor, clearError, showMore, toggleMore, submitHandler } = useTaskForm({
    domOrder: DOM_ORDER,
    moreParamsIds: random ? ADVANCED_IDS : [...ADVANCED_IDS, 'perf-tokenizerPath'],
    values: Object.fromEntries(Object.entries(draft).map(([field, value]) => [`perf-${field}`, value])),
  })

  function field(key: keyof PerfDraft, options: { placeholder?: string; type?: 'text' | 'number'; min?: number } = {}) {
    const id = `perf-${key}`
    const error = errorFor(id)
    return (
      <Field
        id={id}
        name={FORM_NAMES[key]}
        labelKey={FIELD_LABELS[key]}
        hintKey={key === 'rate' ? 'perf.task.rateHint' : undefined}
        required={key === 'tokenizerPath' && random}
        error={error}
      >
        {(aria) => (
          <input
            {...aria}
            {...options}
            step={key === 'rate' ? 'any' : undefined}
            inputMode={key === 'parallel' || key === 'number' ? 'numeric' : undefined}
            value={draft[key]}
            onChange={(event) => {
              onChange({ ...draft, [key]: event.target.value })
              clearError(id)
            }}
            className={inputClass(error)}
          />
        )}
      </Field>
    )
  }

  const validate = () => ({
    ...onValidateConnection(),
    ...Object.fromEntries(Object.entries(validatePerfDraft(draft)).map(([field, error]) => [`perf-${field}`, error])),
  })
  const tokenizer = field('tokenizerPath', { placeholder: '/path/to/tokenizer' })

  return (
    <TaskFormShell
      formId={formId}
      onSubmit={submitHandler(validate, () => onSubmit(buildPerfPayload(draft)))}
      moreParamsColumns={2}
      moreParamsLabel={t('perf.task.moreParams')}
      showMore={showMore}
      onToggleMore={toggleMore}
      submitLabel={t('perf.task.startPerf')}
      disabled={disabled}
      toolbar={toolbar}
      moreParams={
        <>
          {field('rate', { type: 'number' })}
          {field('minTokens', { type: 'number', min: 0 })}
          {field('maxPromptLen', { type: 'number', min: 0 })}
          {field('minPromptLen', { type: 'number', min: 0 })}
          {!random && tokenizer}
        </>
      }
    >
      {field('dataset', { placeholder: 'openqa' })}
      {random && tokenizer}
      {field('parallel', { placeholder: '1, 4, 8' })}
      {field('number', { placeholder: '10, 100' })}
      {field('maxTokens', { type: 'number', min: 1 })}
    </TaskFormShell>
  )
}
