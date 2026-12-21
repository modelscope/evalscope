import type { ReactNode } from 'react'
import { previewPerf } from '@/api/perf'
import type { usePerfSelection } from '@/components/tasks/usePerfSelection'
import { usePreview } from '@/components/tasks/usePreview'
import PerfDatasetPicker from './PerfDatasetPicker'
import { useLocale } from '@/contexts/LocaleContext'
import Field from '@/components/ui/Field'
import { inputClass } from '@/components/ui/formStyles'
import {
  buildPerfPayload,
  PERF_FIELDS,
  validatePerfDraft,
  type ModelConnection,
  perfRequires,
  usesOpenLoop,
  validateConnection,
  type PerfField,
  type PerfDraft,
} from '@/components/tasks/taskConfig'
import TaskFormShell from '@/components/tasks/TaskFormShell'
import { useTaskForm } from '@/components/tasks/useTaskForm'

interface Props {
  selection: ReturnType<typeof usePerfSelection>
  formId: string
  toolbar?: ReactNode
  onSubmit: (config: Record<string, unknown>) => void | Promise<void>
  connection: ModelConnection
  draft: PerfDraft
  onChange: (draft: PerfDraft) => void
  onValidateConnection: (skipModel?: boolean) => Record<string, string>
}

const fetchPreview = (payload: Record<string, unknown>, signal: AbortSignal) => previewPerf(payload, signal)
const ADVANCED = ['rate', 'minTokens', 'maxPromptLen', 'minPromptLen'] as const
const FIELD_LABELS: Record<PerfField, string> = {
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

export default function PerfConfigForm({ formId, selection, onSubmit, toolbar, connection, draft, onChange, onValidateConnection }: Props) {
  const { t } = useLocale()
  const { lookup, options, dataset, option } = selection
  const open = usesOpenLoop(draft, option)
  const requiredTokenizer = perfRequires(option, draft, 'tokenizer_path')
  const extra = [...(option?.fields ?? []), ...(option?.arguments ?? [])].filter(key => !Object.values(PERF_FIELDS).includes(key))
  const errors = validatePerfDraft(draft, option)
  if (!option && (options || lookup.error || (draft.dataset.trim() && dataset !== 'openqa') || Object.keys(draft.extra).length))
    errors.dataset = options ? 'perf.noMatch' : 'perf.unavailable'
  const connectionErrors = validateConnection(connection)
  if (option?.trace) delete connectionErrors.model
  const valid = !Object.keys(errors).length && !Object.keys(connectionErrors).length
  const preview = usePreview(valid && option ? buildPerfPayload(draft, connection, option) : null, fetchPreview)
  const { errorFor, clearError, showMore, toggleMore, submitHandler } = useTaskForm({
    kind: 'perf',
    validate: () => errors,
    onValidateConnection: () => onValidateConnection(option?.trace),
    domOrder: [...DOM_ORDER, ...extra.map(key => 'perf-' + key)],
    moreParamsIds: [...ADVANCED_IDS, ...extra.filter(key => !option?.required.includes(key) && key !== 'open_loop').map(key => 'perf-' + key), ...(requiredTokenizer ? [] : ['perf-tokenizerPath'])],
    valueFor: () => draft,
  })

  function optionField(key: string) {
    const id = 'perf-' + key
    const error = errorFor(id)
    const value = draft.extra[key] ?? ''
    const choices = option?.choices[key]
    const set = (input: string) => onChange({ ...draft, extra: { ...draft.extra, [key]: input } })
    const fallback = option?.defaults[key]
    const label = (v: string) => {
      if (key === 'open_loop') return t(v === 'true' ? 'perf.openMode' : 'perf.closedMode')
      const translated = t(`perf.value_${v}`)
      return translated.startsWith('perf.') ? v : translated
    }
    const placeholder = option?.required.includes(key) ? t('perf.enter') : fallback == null ? t('eval.unset') : t('eval.resolved', { value: label(String(fallback)) })
    const description = key === 'dataset_path' ? t(['custom','custom_multi_turn','line_by_line','workload_trace','swe_smith'].includes(dataset) ? 'perf.path_' + dataset : 'perf.pathHint') : key === 'model_mapping' ? t('perf.mappingHint') :
      key === 'prefix_file' ? t('perf.prefixHint') : key === 'target_input_len' ? t('perf.targetHint') : key === 'open_loop' ? t('perf.openHint') : key.endsWith('_turn_length') ? t('perf.rangeHint') : undefined
    return <Field key={key} id={id} labelKey={'perf.' + key} name={key} error={error}
      description={description} required={option?.required.includes(key)}>
      {aria => choices ? (
        <select {...aria} value={value} className={inputClass(error)} onChange={e => set(e.target.value)}>
          <option value="">{placeholder}</option>
          {choices.map(v => <option key={v} value={v}>{label(v)}</option>)}
        </select>
      ) : (
        <input {...aria} value={value} className={inputClass(error)} placeholder={placeholder} onChange={e => set(e.target.value)} />
      )}
    </Field>
  }

  function field(key: PerfField, options: { placeholder?: string; type?: 'text' | 'number'; min?: number } = {}) {
    const id = `perf-${key}`
    if (option && !option.fields.includes(PERF_FIELDS[key])) return null
    if (open && key === 'parallel') return null
    const error = errorFor(id)
    const fallback = option?.defaults[PERF_FIELDS[key]]
    const unit = ['maxPromptLen', 'minPromptLen'].includes(key) ? t(draft.tokenizerPath.trim() ? 'perf.tokens' : 'perf.characters') + ' · ' : ''
    const hint = key === 'number' && option?.trace ? t('perf.traceHint')
      : key === 'rate' && open ? t('perf.openRate')
        : !draft[key] && fallback != null ? t('eval.resolved', { value: String(fallback) }) : undefined
    return (
      <Field
        id={id}
        name={PERF_FIELDS[key]}
        labelKey={FIELD_LABELS[key]}
        description={unit ? unit + (hint ?? t('perf.filterLength')) : hint}
        hintKey={key === 'maxTokens' ? 'perf.archive.maxTokensHint' : key === 'rate' && !open ? 'perf.task.rateHint' : undefined}
        required={key === 'tokenizerPath' && requiredTokenizer}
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

  const tokenizer = field('tokenizerPath', { placeholder: '/path/to/tokenizer' })

  return (
    <TaskFormShell
      formId={formId}
      onSubmit={(event) => submitHandler(event, () => {
        if (preview?.invalid) return
        return onSubmit(buildPerfPayload(draft, connection, option))
      })}
      summary={(preview || lookup.error || (options && !option)) && (
        <section className="space-y-1 rounded bg-[var(--bg-card2)] p-3 text-sm" role="status">
          {lookup.error && <button type="button" onClick={lookup.reload} className="text-[var(--accent)]">{t('perf.retry')}</button>}
          {options && !option && <p className="text-[var(--danger)]">{t('perf.noMatch')}</p>}
          {preview?.error ? <p role="alert" className="text-[var(--danger)]">
            {preview.invalid ? preview.error : t('perf.unavailable')}
          </p> : preview?.value ? <>
            <strong>{t('eval.effective')} · {dataset} · {connection.api}{!option?.trace && ' · ' + connection.model}</strong>
            <p>{option?.trace ? t('perf.traceMode') : option?.multi_turn ? t('perf.multiMode') : open ? t('perf.openMode') : t('perf.closedMode')}</p>
            <div className="flex flex-wrap gap-x-4 gap-y-1 break-all text-xs">
              {Object.entries(preview.value.values).map(([key, value]) => {
                if (value == null || key === 'open_loop') return null
                const field = (Object.keys(PERF_FIELDS) as PerfField[]).find(k => PERF_FIELDS[k] === key)
                return <span key={key}>{field ? t(FIELD_LABELS[field]) : t(`perf.${key}`)}{['max_prompt_length','min_prompt_length'].includes(key) && ' (' + t(draft.tokenizerPath.trim() ? 'perf.tokens' : 'perf.characters') + ')'} · {typeof value === 'boolean' ? t(`eval.${value}`) : String(value)}
                  {!preview.value?.supplied.includes(key) && ' (' + t('perf.inherited') + ')'}</span>
              })}
            </div>
            {draft.extra.prefix_file && option?.arguments.includes('prefix_file') && <p>{t('perf.prefix_file')} · {draft.extra.prefix_file}</p>}
            {draft.extra.dataset_path && option?.fields.includes('dataset_path') && <p>{t('perf.dataset_path')} · {draft.extra.dataset_path}</p>}
            {draft.tokenizerPath && !option?.trace && <p>{t('perf.task.tokenizerPath')} · {draft.tokenizerPath}</p>}
            {option?.trace && draft.extra.model_override && <p>{t('perf.model_override')} · {draft.extra.model_override}</p>}
            {option?.trace && draft.extra.model_mapping && <p>{t('perf.mappingHint')}</p>}
            {option?.trace && !draft.number.trim() && <p>{t('perf.allRecords')}</p>}
          </> : preview && t('eval.checking')}
        </section>
      )}
      title={t('perf.task.config')}
      toolbar={toolbar}
      moreParamsLabel={t('perf.task.moreParams')}
      showMore={showMore}
      onToggleMore={toggleMore}
      moreParams={
        <>
          {!open && field('rate', { type: 'number' })}
          {field('minTokens', { type: 'number', min: 0 })}
          {field('maxPromptLen', { type: 'number', min: 0 })}
          {field('minPromptLen', { type: 'number', min: 0 })}
          {!requiredTokenizer && tokenizer}
          {extra.filter(key => !option?.required.includes(key) && key !== 'open_loop').map(optionField)}
        </>
      }
    >
      <PerfDatasetPicker value={draft.dataset} names={Object.keys(options?.datasets ?? {})}
        placeholder={options?.default_dataset ?? 'openqa'} error={errorFor('perf-dataset')}
        status={lookup.error ? t('perf.unavailable') : lookup.loading ? t('eval.checking') : undefined}
        onChange={value => onChange({ ...draft, dataset: value, extra: value === draft.dataset ? draft.extra : draft.extra.open_loop ? { open_loop: draft.extra.open_loop } : {} })} />
      {errors.dataset === 'perf.turnConflict' && <button type="button" className="text-[var(--danger)]" onClick={() => onChange({...draft, extra: {...draft.extra, open_loop: ''}})}>{t('perf.turnConflict')}</button>}
      {option && !option.trace && <p className="text-xs text-[var(--text-muted)] md:col-span-2">{t('perf.initialValues')}</p>}
      {option?.vision && <p className="text-sm text-[var(--text-muted)]">{t('perf.visionHint')}</p>}
      {option?.multi_turn && <p className="text-sm text-[var(--text-muted)]">{t('perf.multiMode')}</p>}
      {requiredTokenizer && tokenizer}
      {extra.filter(key => option?.required.includes(key) || key === 'open_loop').map(optionField)}
      {open && field('rate', { type: 'text' })}
      {field('parallel', { placeholder: '1, 4, 8' })}
      {field('number', { placeholder: '10, 100' })}
      {field('maxTokens', { type: 'number', min: 1 })}
    </TaskFormShell>
  )
}
