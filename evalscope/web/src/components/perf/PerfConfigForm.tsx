import type { ReactNode } from 'react'
import { useLocale } from '@/contexts/LocaleContext'
import Field from '@/components/ui/Field'
import { inputClass } from '@/components/ui/formStyles'
import {
  buildPerfPayload,
  PERF_FIELDS,
  validatePerfDraft,
  type ModelConnection,
  type PerfDraft,
} from '@/components/tasks/taskConfig'
import TaskFormShell from '@/components/tasks/TaskFormShell'
import { useTaskForm } from '@/components/tasks/useTaskForm'

interface Props {
  formId: string
  toolbar?: ReactNode
  onSubmit: (config: Record<string, unknown>) => void | Promise<void>
  connection: ModelConnection
  draft: PerfDraft
  onChange: (draft: PerfDraft) => void
  onValidateConnection: () => Record<string, string>
}

const ADVANCED = ['rate', 'minTokens', 'maxPromptLen', 'minPromptLen'] as const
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

export default function PerfConfigForm({ formId, onSubmit, toolbar, connection, draft, onChange, onValidateConnection }: Props) {
  const { t } = useLocale()
  const random = draft.dataset.trim() === 'random'
  const { errorFor, clearError, showMore, toggleMore, submitHandler } = useTaskForm({
    kind: 'perf',
    validate: () => validatePerfDraft(draft),
    onValidateConnection,
    domOrder: DOM_ORDER,
    moreParamsIds: random ? ADVANCED_IDS : [...ADVANCED_IDS, 'perf-tokenizerPath'],
    valueFor: (id) => draft[id.slice('perf-'.length) as keyof PerfDraft],
  })

  function field(key: keyof PerfDraft, options: { placeholder?: string; type?: 'text' | 'number'; min?: number } = {}) {
    const id = `perf-${key}`
    const error = errorFor(id)
    return (
      <Field
        id={id}
        name={PERF_FIELDS[key]}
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
            inputMode={
              key === 'parallel' || key === 'number' || key === 'maxPromptLen' || key === 'minPromptLen'
                ? 'numeric'
                : undefined
            }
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

  const tokenizer = field('tokenizerPath', { placeholder: '/path/to/tokenizer' })

  return (
    <TaskFormShell
      formId={formId}
      onSubmit={(event) => submitHandler(event, () => onSubmit(buildPerfPayload(draft, connection)))}
      title={t('perf.task.config')}
      toolbar={toolbar}
      moreParamsLabel={t('perf.task.moreParams')}
      showMore={showMore}
      onToggleMore={toggleMore}
      moreParams={
        <>
          {field('rate', { type: 'number' })}
          {field('minTokens', { type: 'number', min: 0 })}
          {field('maxPromptLen', { placeholder: '1024, 4096' })}
          {field('minPromptLen', { placeholder: '1024, 4096' })}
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
