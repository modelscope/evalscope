import { useEffect, useRef, useState, type ReactNode } from 'react'
import { useLocale } from '@/contexts/LocaleContext'
import { useAsyncResource } from '@/hooks/useAsyncResource'
import { evalOptions, previewEval } from '@/api/eval'
import type { EvalPreviewResponse } from '@/api/types'
import { isDomainError } from '@/api/errors'
import Field from '@/components/ui/Field'
import { inputClass } from '@/components/ui/formStyles'
import {
  buildEvalPayload,
  connectionPayload,
  datasetEnvironment,
  datasetNames,
  DEFAULT_CONNECTION,
  GROUPS,
  objectField,
  patchField,
  updateGroup,
  validateEvalDraft,
  type EvalDraft,
  type Fields,
  type Group,
  type ModelConnection,
} from '@/components/tasks/taskConfig'
import TaskFormShell from '@/components/tasks/TaskFormShell'
import { focusField, useTaskForm } from '@/components/tasks/useTaskForm'
import DatasetPicker from './DatasetPicker'
import EvalGroup from './EvalGroup'
import EvalSandboxFields from './EvalSandboxFields'

interface Props {
  formId?: string
  onSubmit: (config: Fields) => void
  disabled?: boolean
  draft: EvalDraft
  connection?: ModelConnection
  rejection?: { rejection: string; field?: string }
  onChange: (draft: EvalDraft) => void
  toolbar?: ReactNode
  onValidateConnection: () => Record<string, string>
}

const MORE = [
  'settings',
  'model_id',
  'batchSize',
  'repeats',
  'seed',
  'generation_config',
  'temperature',
  'topP',
  'maxTokens',
  'topK',
  'timeout',
  'retries',
  'reasoningTokens',
  'dataset_args',
  'model_args',
  'judge',
  'agent_config',
  'maxSteps',
  'framework',
  'judgeUrl',
].map((key) => 'eval-' + key)
const ORDER = [
  'connection-model',
  'connection-url',
  'eval-datasets',
  'eval-limit',
  'eval-editor',
  'eval-sandboxEngine',
  'eval-sandboxUrl',
  'eval-sandboxE2BUrl',
  'eval-sandboxE2BDomain',
  'eval-sandboxE2BKey',
  'eval-sandboxPool',
  'eval-sandboxE2BTimeout',
  'eval-sandboxE2BMax',
  ...MORE,
]

interface Preview {
  draft: EvalDraft
  connection: ModelConnection
  result?: EvalPreviewResponse
  error?: string
  field?: string
  invalid?: boolean
}

export default function EvalConfigForm({
  formId,
  onSubmit,
  disabled,
  draft,
  connection = DEFAULT_CONNECTION,
  rejection,
  onChange,
  toolbar,
  onValidateConnection,
}: Props) {
  const { t } = useLocale()
  const { settings, generation_config: generation, agent_config: agent, judge } = draft
  const datasets = datasetNames(draft.datasets)
  const names = datasets.join(',')
  const [lookup, setLookup] = useState(names)
  useEffect(() => {
    const timer = window.setTimeout(() => setLookup(names), 150)
    return () => window.clearTimeout(timer)
  }, [names])
  const { data: options, error: lookupError } = useAsyncResource((signal) => evalOptions(lookup, signal), [lookup])
  const environments = Object.entries(options?.dataset_environments ?? {}).filter(([name]) => datasets.includes(name))
  const order = [...ORDER, ...environments.map(([name]) => 'eval-environment-' + name)]
  const { errorFor, showMore, setShowMore, toggleMore, submitHandler } = useTaskForm({
    domOrder: order,
    moreParamsIds: MORE,
    values: Object.fromEntries(order.map((id) => [id, draft])),
  })
  const [response, setResponse] = useState<Preview>()
  const preview = response?.draft === draft && response.connection === connection ? response : undefined
  const result = preview?.result
  const request = useRef<AbortController | null>(null)
  useEffect(() => () => request.current?.abort(), [draft, connection])
  const field = preview ? preview.field : rejection?.field
  const target = field === 'sandbox' ? 'sandboxEngine' : field
  const focusId = target && ORDER.includes('eval-' + target) ? 'eval-' + target : undefined
  useEffect(() => {
    if (!focusId && !preview) return
    if (focusId && MORE.includes(focusId)) setShowMore(true)
    const frame = requestAnimationFrame(() => focusField(focusId ?? 'eval-preview'))
    return () => cancelAnimationFrame(frame)
  }, [focusId, preview, setShowMore])
  function error(id: string) {
    return id === focusId ? (preview?.error ?? rejection?.rejection) : errorFor(id)
  }

  async function check(payload: Fields) {
    request.current?.abort()
    const controller = new AbortController()
    request.current = controller
    const state = { draft, connection }
    setResponse(state)
    const timeout = window.setTimeout(() => controller.abort(), 10000)
    try {
      const result = await previewEval({ ...payload, ...connectionPayload(connection, 'eval') }, controller.signal)
      if (!controller.signal.aborted) setResponse({ ...state, result })
    } catch (err) {
      if (controller !== request.current) return
      const invalid = isDomainError(err) && (err.status === 400 || err.status === 422)
      setResponse({
        ...state,
        invalid,
        field: invalid ? err.field : undefined,
        error: invalid ? err.message : t('eval.unavailable'),
      })
    } finally {
      window.clearTimeout(timeout)
    }
  }
  function validate() {
    const errors = validateEvalDraft(draft, options)
    return {
      ...onValidateConnection(),
      ...Object.fromEntries(Object.entries(errors).map(([id, msg]) => ['eval-' + id, msg])),
    }
  }
  const submit = (previewOnly: boolean) =>
    submitHandler(validate, () => {
      const payload = buildEvalPayload(draft)
      if (previewOnly) void check(payload)
      else if (preview?.invalid) {
        if (focusId && MORE.includes(focusId)) setShowMore(true)
        requestAnimationFrame(() => focusField(focusId ?? 'eval-preview'))
      } else onSubmit(payload)
    })
  const group = (key: Group, children?: ReactNode) => (
    <EvalGroup issue={error('eval-' + key)} group={key} {...{ draft, options, onChange }}>
      {children}
    </EvalGroup>
  )
  const update = (key: Group, value: Fields) => onChange(updateGroup(draft, key, value))
  function control(
    group: Group,
    key: string,
    id = key,
    kind: 'number' | 'text' | 'bool' | string[] = 'number',
    value = draft[group][key],
    change = (v: unknown) => update(group, patchField(draft[group], key, v)),
  ) {
    const fieldId = 'eval-' + id
    const issue = error(fieldId)
    const choices = kind === 'bool' ? ['true', 'false'] : kind
    const hint = ['topK', 'reasoningTokens', 'reasoningEffort', 'enableThinking', 'seed'].includes(id)
      ? 'eval.' + id + 'Hint'
      : undefined
    return (
      <Field id={fieldId} name={key} labelKey={`eval.${id}`} hintKey={hint} error={issue}>
        {(aria) =>
          Array.isArray(choices) ? (
            <select
              {...aria}
              className={inputClass(issue)}
              value={String(value ?? '')}
              onChange={({ target }) =>
                change(kind === 'bool' && target.value ? target.value === 'true' : target.value)
              }
            >
              <option value="">{t('eval.unset')}</option>
              {choices.map((v) => (
                <option key={v} value={v}>
                  {kind === 'bool' ? t(`eval.${v}`) : v}
                </option>
              ))}
            </select>
          ) : (
            <input
              {...aria}
              className={inputClass(issue)}
              type={choices}
              step={kind === 'number' ? 'any' : undefined}
              value={String(value ?? '')}
              placeholder={t('eval.unset')}
              onChange={({ target }) => change(kind === 'number' && target.value ? Number(target.value) : target.value)}
            />
          )
        }
      </Field>
    )
  }
  const body = objectField(generation.extra_body)
  const models = Array.isArray(judge.models) ? judge.models : []
  const model = objectField(models[0])
  const advanced = (
    <>
      {group(
        'settings',
        <>
          {control('settings', 'eval_batch_size', 'batchSize')}
          {control('settings', 'repeats')}
          <details className="md:col-span-2">
            <summary className="cursor-pointer text-sm text-[var(--accent)]">{t('eval.dataAndResults')}</summary>
            <div className="mt-3 grid gap-3 md:grid-cols-2">
              {control('settings', 'seed')}
              {control('settings', 'dataset_hub', 'datasetHub', ['modelscope', 'huggingface', 'local'])}
              {control('settings', 'model_id', 'model_id', 'text')}
              {control('settings', 'ignore_errors', 'ignoreErrors', 'bool')}
              {control('settings', 'collect_perf', 'collectPerf', 'bool')}
              {control(
                'settings',
                'analysis_report',
                'analysisReport',
                'bool',
                typeof settings.analysis_report === 'object' ? true : settings.analysis_report,
              )}
              {control('settings', 'debug', 'debug', 'bool')}
            </div>
          </details>
        </>,
      )}
      {group(
        'generation_config',
        <>
          {control('generation_config', 'temperature')}
          {control('generation_config', 'max_tokens', 'maxTokens')}
          <details className="md:col-span-2">
            <summary className="cursor-pointer text-sm text-[var(--accent)]">{t('eval.sampling')}</summary>
            <div className="mt-3 grid gap-3 md:grid-cols-2">
              {control('generation_config', 'top_p', 'topP')}
              {control('generation_config', 'top_k', 'topK')}
              {control('generation_config', 'timeout')}
              {control('generation_config', 'retries')}
              {control('generation_config', 'stream', 'stream', 'bool')}
              {control('generation_config', 'enable_thinking', 'enableThinking', 'bool', body.enable_thinking, (v) =>
                update(
                  'generation_config',
                  patchField(generation, 'extra_body', patchField(body, 'enable_thinking', v)),
                ),
              )}
              {control('generation_config', 'reasoning_effort', 'reasoningEffort', 'text')}
              {control('generation_config', 'reasoning_tokens', 'reasoningTokens')}
            </div>
          </details>
        </>,
      )}
      {group('dataset_args')}
      {group('model_args')}
      <details className="md:col-span-2">
        <summary className="cursor-pointer text-sm font-semibold">{t('eval.scoring')}</summary>
        <div className="mt-3 space-y-4">
          {group(
            'judge',
            <>
              {control('judge', 'strategy', 'judgeStrategy', ['auto', 'rule', 'llm', 'llm_recall'])}
              {control('judge', 'aggregation', 'aggregation', ['mean', 'median', 'majority_vote'])}
              {models.length <= 1 ? (
                <>
                  {control('judge', 'model_id', 'judgeModel', 'text', model.model_id, (v) =>
                    update('judge', patchField(judge, 'models', v ? [{ ...model, model_id: v }] : undefined)),
                  )}
                  {models.length === 1 && (
                    <>
                      {control('judge', 'api_url', 'judgeUrl', 'text', model.api_url, (v) =>
                        update('judge', { ...judge, models: [patchField(model, 'api_url', v)] }),
                      )}
                      <Field id="eval-judgeKey" name="judgeKey" labelKey="eval.judgeKey">
                        {(aria) => (
                          <input
                            {...aria}
                            className={inputClass()}
                            type="password"
                            autoComplete="new-password"
                            value={draft.judgeKey}
                            onChange={({ target }) =>
                              onChange({
                                ...draft,
                                judgeKey: target.value,
                                omitted: draft.omitted.filter((key) => key !== 'judgeKey'),
                              })
                            }
                          />
                        )}
                      </Field>
                    </>
                  )}
                </>
              ) : (
                <p className="text-sm">{t('eval.multipleJudges', { count: models.length })}</p>
              )}
            </>,
          )}
          {group(
            'agent_config',
            <>
              {control(
                'agent_config',
                'mode',
                'agentMode',
                ['native', 'external'],
                Object.keys(agent).length ? (agent.mode ?? 'native') : '',
                (mode) => update('agent_config', mode ? { mode } : {}),
              )}
              {agent.mode === 'external'
                ? control('agent_config', 'framework', 'framework', 'text')
                : Object.keys(agent).length > 0 && (
                    <>
                      {control('agent_config', 'strategy', 'agentStrategy', 'text')}
                      {control('agent_config', 'max_steps', 'maxSteps')}
                    </>
                  )}
            </>,
          )}
        </div>
      </details>
    </>
  )
  const changes = GROUPS.filter((key) => key !== 'sandbox' && Object.keys(draft[key]).length)
  const summary = [
    settings.eval_batch_size != null && t('eval.batchSize') + ' ' + settings.eval_batch_size,
    settings.repeats != null && t('eval.repeats') + ' ' + settings.repeats,
    generation.temperature != null && t('eval.temperature') + ' ' + generation.temperature,
    generation.max_tokens != null && 'Max Tokens ' + generation.max_tokens,
  ].filter(Boolean)
  const changedLabels = [
    ...summary,
    ...changes
      .filter(
        (key) =>
          !(key === 'settings' && (settings.eval_batch_size != null || settings.repeats != null)) &&
          !(key === 'generation_config' && (generation.temperature != null || generation.max_tokens != null)),
      )
      .map((key) => t(`eval.${key}`)),
  ].join(' · ')
  const editing = draft.editor && draft.editor.group !== 'sandbox'
  return (
    <TaskFormShell
      formId={formId}
      onSubmit={(event) =>
        submit((event.nativeEvent as SubmitEvent).submitter?.getAttribute('value') === 'preview')(event)
      }
      moreParamsLabel={t('eval.moreParams') + (changes.length ? ' · ' + changedLabels : '')}
      showMore={showMore || Boolean(editing)}
      onToggleMore={toggleMore}
      submitLabel={t('eval.startEval')}
      disabled={disabled}
      moreParams={advanced}
      moreParamsColumns={2}
      toolbar={toolbar}
    >
      <DatasetPicker
        value={draft.datasets}
        names={options?.datasets ?? []}
        error={error('eval-datasets')}
        onChange={(datasets) => onChange({ ...draft, datasets })}
      />
      <Field id="eval-limit" name="limit" labelKey="eval.limit" error={error('eval-limit')} hintKey="eval.limitHint">
        {(aria) => (
          <div className="flex gap-2">
            <select
              id="eval-limitMode"
              aria-label={t('eval.sampleMode')}
              className={inputClass(undefined, 'min-w-0')}
              value={draft.limitMode}
              onChange={({ target }) => {
                const limitMode = target.value as EvalDraft['limitMode']
                onChange({
                  ...draft,
                  limitMode,
                  limit: limitMode === 'count' ? '5' : limitMode === 'percent' ? '10' : '',
                })
              }}
            >
              {['count', 'percent', 'all'].map((mode) => (
                <option key={mode} value={mode}>
                  {t(`eval.${mode}`)}
                </option>
              ))}
            </select>
            {draft.limitMode !== 'all' && (
              <input
                {...aria}
                type="number"
                min={0}
                step={draft.limitMode === 'count' ? 1 : 'any'}
                value={draft.limit}
                onChange={({ target }) => onChange({ ...draft, limit: target.value })}
                className={inputClass(error('eval-limit'), 'min-w-0')}
              />
            )}
          </div>
        )}
      </Field>
      {environments.map(([name, choices]) => {
        const id = 'eval-environment-' + name
        const entry = objectField(draft.dataset_args[name])
        const extra = objectField(entry.extra_params)
        return (
          <Field key={id} id={id} name={name} labelKey="eval.datasetEnvironment" error={error(id)} required>
            {(aria) => (
              <>
                <span className="block break-all text-xs" id={id + '-name'}>
                  {name}
                </span>
                <select
                  {...aria}
                  aria-labelledby={id + '-label ' + id + '-name'}
                  className={inputClass(error(id))}
                  value={datasetEnvironment(draft.dataset_args, name)}
                  disabled={draft.editor?.group === 'dataset_args'}
                  onChange={({ target }) => {
                    const updated = patchField(
                      entry,
                      'extra_params',
                      patchField(extra, 'environment_type', target.value),
                    )
                    update('dataset_args', patchField(draft.dataset_args, name, updated))
                  }}
                >
                  <option value="">{t('eval.chooseEnvironment')}</option>
                  {choices.map((value) => (
                    <option key={value} value={value}>
                      {value}
                    </option>
                  ))}
                </select>
              </>
            )}
          </Field>
        )
      })}
      {(!environments.length || environments.length !== datasets.length || Object.keys(draft.sandbox).length > 0) && (
        <EvalSandboxFields {...{ draft, options, onChange }} errorFor={error} lookupFailed={Boolean(lookupError)} />
      )}
      {draft.omitted.length > 0 && (
        <p className="break-words text-xs md:col-span-2">
          {t('eval.omitted')} {draft.omitted.join(', ')}
        </p>
      )}
      {errorFor('eval-editor') && (
        <p role="alert" className="text-sm text-[var(--danger)] md:col-span-2">
          {errorFor('eval-editor')}
        </p>
      )}
      {preview && (
        <section
          id="eval-preview"
          tabIndex={-1}
          role="status"
          className="min-w-0 space-y-2 rounded bg-[var(--bg-card2)] p-3 text-sm md:col-span-2"
        >
          {result ? (
            <>
              <h3 className="font-semibold">{t('eval.effective')}</h3>
              <p className="break-all">
                {result.model} · {result.datasets.join(', ')} · {t('eval.limit')}{' '}
                {result.limit === null || draft.limitMode === 'all'
                  ? t('eval.all')
                  : draft.limitMode === 'percent'
                    ? draft.limit + '%'
                    : result.limit}{' '}
                ·{' '}
                {result.environment === 'host'
                  ? t('eval.host')
                  : result.environment ||
                    (environments.length
                      ? environments.map(([name]) => result.settings[name + '.environment_type']).join(', ')
                      : t('eval.sandboxOff'))}
              </p>
              <p>
                {t('eval.batchSize')} {result.eval_batch_size} · {t('eval.repeats')} {result.repeats} ·{' '}
                {t('eval.temperature')} {result.generation_config.temperature ?? t('eval.unset')}
              </p>
              <details>
                <summary className="cursor-pointer">{t('eval.details')}</summary>
                <pre className="mt-2 whitespace-pre-wrap break-all text-xs">{JSON.stringify(result, null, 2)}</pre>
              </details>
            </>
          ) : (
            preview.error || t('eval.checking')
          )}
        </section>
      )}
    </TaskFormShell>
  )
}
