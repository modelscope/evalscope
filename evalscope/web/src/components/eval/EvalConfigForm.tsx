import { useEffect, useRef, useState, type ReactNode } from 'react'
import { useLocale } from '@/contexts/LocaleContext'
import type { EvalSelection } from '@/components/tasks/useEvalSelection'
import { previewEval } from '@/api/eval'
import type { EvalPreviewResponse } from '@/api/types'
import { usePreview } from '@/components/tasks/usePreview'
import { isDomainError } from '@/api/errors'
import Field from '@/components/ui/Field'
import { inputClass } from '@/components/ui/formStyles'
import {
  buildEvalPayload,
  connectionPayload,
  datasetEnvironment,
  datasetNames,
  validateConnection,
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
  formId: string
  toolbar?: ReactNode
  onSubmit: (config: Fields) => void | Promise<void>
  selection: EvalSelection
  connection: ModelConnection
  rejection?: { rejection: string; field?: string }
  onChange: (draft: EvalDraft) => void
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
  'judgeModel',
  'environment',
].map((key) => 'eval-' + key)
const ORDER = [
  'connection-model',
  'connection-url',
  'eval-datasets',
  'eval-limit',
  'eval-editor',
  'eval-sandboxEngine',
  'eval-e2bConnection',
  'eval-region',
  'eval-sandboxUrl',
  'eval-sandboxE2BUrl',
  'eval-sandboxE2BDomain',
  'eval-sandboxE2BKey',
  'eval-sandboxPool',
  'eval-sandboxE2BTimeout',
  'eval-sandboxE2BMax',
  ...MORE,
]

const fetchPreview = (body: Fields, signal: AbortSignal) => previewEval(body, signal)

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
  toolbar,
  onSubmit,
  selection,
  connection,
  rejection,
  onChange,
  onValidateConnection,
}: Props) {
  const { t } = useLocale()
  const { draft, options, execution, effective } = selection
  const { environments, useSandbox } = execution
  const { settings, generation_config: generation, agent_config: agent, judge } = draft
  const names = datasetNames(draft.datasets)
  const benchmarks = names.flatMap(name => {
    const rules = options?.benchmarks?.[name]
    return rules ? [{ ...rules, name }] : []
  })
  const modes = ['native', 'external'].filter(mode => benchmarks.every(item => item.modes.includes(mode)))
  const activeMode = Object.keys(agent).length ? String(agent.mode ?? 'native') : ''
  const incompatible = benchmarks.filter(item => activeMode && !item.modes.includes(activeMode))
  const fixed = benchmarks.some(item => item.fixed_tools)
  const agentEnvironment = !benchmarks.length || benchmarks.some(item => !item.owns_environment)
  const judges = Array.isArray(judge.models) ? judge.models : []
  const strategy = judge.strategy ?? 'auto'
  const needsJudge = strategy === 'llm' || strategy === 'llm_recall' ||
    (strategy === 'auto' && benchmarks.some(item => item.scoring !== 'rule_default'))
  const judgeConflict = benchmarks.filter(item => item.scoring === 'judge_only' && ['rule', 'llm_recall'].includes(String(strategy)))
  const swap = benchmarks.filter(item => item.position_swap)
  const single = benchmarks.filter(item => item.single_judge)
  const invalidJudge = single.length > 0 && (judges.length > 1 || Number(judge.repeats ?? 1) !== 1 ||
    Number(judge.min_valid_judges ?? 1) !== 1 || judge.position_swap === 'on')
  const fixedConflict = activeMode === 'native' && benchmarks.some(item => item.fixed_tools &&
    ((Array.isArray(agent.tools) && agent.tools.length) || (agent.strategy && agent.strategy !== item.strategy)))
  const allowed = options?.generation_fields?.[connection.api]
  const thinking = allowed?.includes('reasoning_tokens') && generation.reasoning_tokens != null
  const supports = (field: string) => !(thinking && ['temperature', 'top_k'].includes(field)) &&
    (field === 'temperature' || !allowed || allowed.includes(field))
  const submittedGeneration = { ...generation }
  if (allowed) {
    for (const field of ['reasoning_effort', 'reasoning_tokens', 'top_k', 'temperature']) {
      if (!supports(field)) delete submittedGeneration[field]
    }
    if (!supports('enable_thinking') && objectField(generation.extra_body).enable_thinking !== undefined) {
      const body = patchField(objectField(generation.extra_body), 'enable_thinking', undefined)
      if (Object.keys(body).length) submittedGeneration.extra_body = body
      else delete submittedGeneration.extra_body
    }
  }
  const active = { ...effective, generation_config: submittedGeneration }
  if (!swap.length && benchmarks.length && !single.length) active.judge = patchField(judge, 'position_swap', undefined)
  if (!agentEnvironment && agent.environment) active.agent_config = patchField(agent, 'environment', undefined)
  if (!needsJudge && benchmarks.length === names.length && benchmarks.length && !draft.editor) {
    active.judge = judge.strategy ? { strategy: judge.strategy } : {}
    active.judgeKey = ''
  }
  const errors = validateEvalDraft(active, options, true)
  if (incompatible.length || fixedConflict) errors.agent_config = 'eval.modeConflict'
  if (judgeConflict.length || invalidJudge) errors.judge = 'eval.judgeConflict'
  if (needsJudge && !judges.length) errors.judgeModel = 'eval.needJudge'
  if (agent.mode === 'external' && agentEnvironment && !agent.environment) errors.environment = 'eval.needEnvironment'
  const order = [...ORDER, ...environments.map(([name]) => 'eval-environment-' + name)]
  const { errorFor, showMore, setShowMore, toggleMore, submitHandler } = useTaskForm({
    kind: 'eval',
    validate: () => errors,
    onValidateConnection,
    domOrder: order,
    moreParamsIds: MORE,
    valueFor: () => draft,
  })
  const [response, setResponse] = useState<Preview>()
  const preview = response?.draft === draft && response.connection === connection ? response : undefined
  const payload = { ...buildEvalPayload(active), ...connectionPayload(connection, 'eval') }
  const live = usePreview(!preview && options?.benchmarks && !Object.keys(errors).length &&
    !Object.keys(validateConnection(connection)).length && connection.api !== 'local' ? payload : null, fetchPreview)
  const result = preview?.result ?? live?.value
  const issue = (preview?.field ?? live?.field) === 'sandboxE2BKey' ? t('eval.needE2BKey') : preview?.error ?? (live?.error === 'unavailable' ? t('eval.unavailable') : live?.error)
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
      const result = await previewEval(payload, controller.signal)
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
  function submit(action?: string) {
    if (action !== 'preview' && (preview?.invalid || live?.invalid)) {
      if (focusId && MORE.includes(focusId)) setShowMore(true)
      requestAnimationFrame(() => focusField(focusId ?? 'eval-preview'))
      return
    }
    if (action === 'preview') void check(payload)
    else return onSubmit(payload)
  }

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
    const hint = ['topK', 'reasoningTokens', 'reasoningEffort', 'enableThinking', 'seed', 'retries', 'batchSize', 'repeats', 'ignoreErrors', 'collectPerf', 'analysisReport', 'debug', 'judgeUrl', 'positionSwap', 'minJudges', 'temperature', 'topP', 'timeout'].includes(id)
      ? 'eval.' + id + 'Hint'
      : undefined
    const parsed = group === 'generation_config' ? (key === 'max_tokens' ? result?.settings['request.max_tokens'] ?? result?.generation_config[key] :
      result?.generation_config[key === 'enable_thinking' ? 'extra_body.enable_thinking' : key])
      : group === 'settings' ? (key === 'model_id' ? result?.model_id : key === 'eval_batch_size' ? result?.eval_batch_size
        : key === 'repeats' ? result?.repeats : result?.settings[key]) : result?.settings[group + '.' + key]
    const display = typeof parsed === 'boolean' ? t(`eval.${parsed}`) :
      ['judgeStrategy','aggregation','positionSwap'].includes(id) ? t(`eval.choice_${parsed}`) : String(parsed)
    const inherited = value == null || value === ''
    const auto = id === 'agentMode' ? t('eval.byBenchmark')
      : id === 'framework' || (id === 'environment' && activeMode === 'external') ? t('eval.selectRequired')
      : !inherited ? t('eval.clearValue')
      : parsed != null ? t('eval.resolved', { value: display })
        : group === 'generation_config' && result ? t('eval.notSpecified') : t('eval.unset')
    const description = id === 'model_id' ? t('eval.modelIdHint') + (inherited && result ? ' ' + auto : '')
      : id === 'agentMode' ? t(`eval.mode_${(activeMode || 'default')}`)
        : undefined
    return (
      <Field description={description} required={id === 'framework' || (id === 'environment' && activeMode === 'external') || (id === 'judgeModel' && needsJudge)} id={fieldId} name={key} labelKey={`eval.${id}`} hintKey={hint} error={issue}>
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
              <option value="">{auto}</option>
              {id === 'agentMode' && activeMode && !choices.includes(activeMode) && (
                <option disabled value={activeMode}>{t(`eval.choice_${activeMode}`)}</option>
              )}
              {choices.map((v) => (
                <option key={v} value={v}>
                  {kind === 'bool' ? t(`eval.${v}`) : ['agentMode', 'judgeStrategy', 'aggregation', 'positionSwap', 'environment'].includes(id)
                    ? t(`eval.choice_${v}`) : v}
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
              placeholder={auto}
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
          {supports('temperature') ? control('generation_config', 'temperature') : <p className="text-xs">{t('eval.thinkingActive')}</p>}
          {control('generation_config', 'max_tokens', 'maxTokens')}
          <details className="md:col-span-2">
            <summary className="cursor-pointer text-sm text-[var(--accent)]">{t('eval.sampling')}</summary>
            <div className="mt-3 grid gap-3 md:grid-cols-2">
              {control('generation_config', 'top_p', 'topP')}
              {supports('top_k') && control('generation_config', 'top_k', 'topK')}
              {control('generation_config', 'timeout')}
              {control('generation_config', 'retries')}
              {control('generation_config', 'stream', 'stream', 'bool')}
              {supports('enable_thinking') && control('generation_config', 'enable_thinking', 'enableThinking', 'bool', body.enable_thinking, (v) =>
                update(
                  'generation_config',
                  patchField(generation, 'extra_body', patchField(body, 'enable_thinking', v)),
                ),
              )}
              {supports('reasoning_effort') && control('generation_config', 'reasoning_effort', 'reasoningEffort', 'text')}
              {supports('reasoning_tokens') && control('generation_config', 'reasoning_tokens', 'reasoningTokens')}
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
              {benchmarks.length > 0 && <p className="text-xs leading-5 text-[var(--text-muted)]">
                {benchmarks.map(item => item.name + ' · ' + t(`eval.${item.scoring}`)).join(' / ')}
              </p>}
              {(needsJudge || !benchmarks.length) && <>
              {(!single.length || invalidJudge) && <>
              {control('judge', 'aggregation', 'aggregation', ['mean', 'median', 'majority_vote'])}
              {control('judge', 'repeats', 'judgeRepeats')}
              {(swap.length > 0 || invalidJudge || !benchmarks.length) && control('judge', 'position_swap', 'positionSwap', ['auto', 'on', 'off'])}
              {models.length > 1 && control('judge', 'min_valid_judges', 'minJudges')}
              </>}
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
                      <Field id="eval-judgeKey" name="judgeKey" labelKey="eval.judgeKey" hintKey="eval.judgeKeyHint">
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
              </>}
            </>,
          )}
          {(modes.length > 0 || activeMode || draft.editor?.group === 'agent_config') && group(
            'agent_config',
            <>
              {control(
                'agent_config',
                'mode',
                'agentMode',
                modes,
                Object.keys(agent).length ? (agent.mode ?? 'native') : '',
                (mode) => update('agent_config', mode ? { mode } : {}),
              )}
              {incompatible.length > 0 && <button className="text-sm text-[var(--accent)]" type="button"
                onClick={() => update('agent_config', {})}>{t('eval.resetAgent')}</button>}
              {agent.mode === 'external' ? (
                <>
                  {control('agent_config', 'framework', 'framework', options?.runners ?? 'text')}
                  {agentEnvironment && control('agent_config', 'environment', 'environment', options?.agent_environments ?? 'text')}
                  {control('agent_config', 'timeout', 'agentTimeout')}
                  <p className="text-xs text-[var(--text-muted)]">{t(agentEnvironment ? 'eval.externalHint' : 'eval.managedEnvironment')}</p>
                </>
              ) : activeMode && (
                <>
                  {!fixed && control('agent_config', 'strategy', 'agentStrategy', options?.strategies ?? 'text')}
                  {control('agent_config', 'max_steps', 'maxSteps')}
                  {!fixed && benchmarks.some(item => item.inference === 'single') &&
                    control('agent_config', 'environment', 'environment', options?.agent_environments ?? 'text')}
                  {!fixed && options?.tools && <fieldset className="space-y-1 text-sm md:col-span-2">
                    <legend>{t('eval.tools')}</legend>
                    {options.tools.map(tool => {
                      const tools = Array.isArray(agent.tools) ? agent.tools : []
                      return <label key={tool} className="mr-4 inline-flex items-center gap-1">
                        <input type="checkbox" checked={tools.includes(tool)} onChange={e => update('agent_config',
                          { ...agent, tools: e.target.checked ? [...tools, tool] : tools.filter(item => item !== tool) })} />
                        {tool}
                      </label>
                    })}
                  </fieldset>}
                </>
              )}
            </>,
          )}
        </div>
      </details>
    </>
  )
  const changes = GROUPS.filter((key) => key !== 'sandbox' && Object.keys(active[key]).length)
  const summary = [
    settings.eval_batch_size != null && t('eval.batchSize') + ' ' + settings.eval_batch_size,
    settings.repeats != null && t('eval.repeats') + ' ' + settings.repeats,
    submittedGeneration.temperature != null && t('eval.temperature') + ' ' + generation.temperature,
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
      onSubmit={(event) => submitHandler(event, submit)}
      moreParamsLabel={t('eval.moreParams') + (changes.length ? ' · ' + changedLabels : '')}
      showMore={showMore || Boolean(editing)}
      onToggleMore={toggleMore}
      title={t('eval.config')}
      toolbar={toolbar}
      moreParams={advanced}
      summary={(preview || live || selection.lookupFailed || incompatible.length > 0 || judgeConflict.length > 0 || needsJudge || benchmarks.length > 0) && (
        <section id="eval-preview" tabIndex={-1} role="status" className="space-y-2 rounded bg-[var(--bg-card2)] p-3 text-sm">
          {benchmarks.map(item => {
            const mode = activeMode || item.inference
            const steps = result?.settings[item.name + '.max_steps'] ?? agent.max_steps ?? item.steps
            return <p key={item.name} className="break-words">
              <strong>{item.name}</strong> · {t(`eval.inference_${mode}`)}
              {['loop','native'].includes(mode) && steps != null && ' · ' + t('eval.steps', { count: Number(steps) })}
              {result?.settings[item.name + '.strategy'] && ' · ' + result.settings[item.name + '.strategy']}
              {item.position_swap && needsJudge && ' · ' + t('eval.positionSwap') + ' ' + t((judge.position_swap && judge.position_swap !== 'auto' ? judge.position_swap === 'on' : item.swap_default) ? 'eval.true' : 'eval.false')}
              {result?.settings[item.name + '.environment_type'] && ' · ' + result.settings[item.name + '.environment_type']}
              {' · '}{t(`eval.${(strategy === 'auto' ? item.scoring : 'choice_' + strategy)}`)}
            </p>
          })}
          {!needsJudge && models.length > 0 && benchmarks.length === names.length && <p>{t('eval.judgeInactive')}</p>}
          {selection.lookupFailed && <p role="alert">{t('eval.rulesUnavailable')}</p>}
          {incompatible.length > 0 && <p role="alert" className="text-[var(--danger)]">
            {incompatible.map(i => i.name).join(', ')} · {t('eval.modeConflict')}{' '}
            <button type="button" className="underline" onClick={() => update('agent_config', {})}>{t('eval.resetAgent')}</button>
          </p>}
          {(fixedConflict || errors.sandboxEngine === 'eval.externalE2B') && <p className="text-[var(--danger)]" role="alert">
            {fixedConflict ? t('eval.fixedConflict') : t('eval.externalE2B')}{' '}
            <button type="button" className="underline" onClick={() => update('agent_config', {})}>{t('eval.resetAgent')}</button>
          </p>}
          {invalidJudge && <p role="alert" className="text-[var(--danger)]">
            {single.map(item => item.name).join(', ')} · {t('eval.singleJudge')}
          </p>}
          {judgeConflict.length > 0 && <p role="alert" className="text-[var(--danger)]">
            {judgeConflict.map(i => i.name).join(', ')} · {t('eval.judgeConflict')}{' '}
            <button type="button" className="underline" onClick={() => update('judge', patchField(judge, 'strategy', undefined))}>{t('eval.choice_auto')}</button>
          </p>}
          {needsJudge && !judges.length && <button type="button" className="text-[var(--accent)]"
            onClick={() => { setShowMore(true); requestAnimationFrame(() => focusField('eval-judgeModel')) }}>{t('eval.needJudge')} →</button>}
          {issue && <p role="alert" className="break-words text-[var(--danger)]">{issue}</p>}
          {(preview || live) && !issue && !result && t('eval.checking')}
          {result && <>
            <h3 className="font-semibold">{t('eval.effective')}</h3>
            <p className="text-xs text-[var(--text-muted)]">{t(result.settings['request.omit_sampling'] ? 'eval.omitSampling' :
              connection.api === 'anthropic' ? 'eval.anthropicHelp' : 'eval.defaultHelp')}</p>
            <p className="break-all">{result.model} · {t('eval.model_id')} reports/{result.model_id}/ · {t('eval.limit')}{' '}
              {result.limit === null ? t('eval.all') : draft.limitMode === 'percent' ? draft.limit + '%' : result.limit}
              {useSandbox && ' · ' + (result.environment === 'host' ? t('eval.host') : result.environment ?? t('eval.sandboxOff'))}
              {draft.e2bProvider && result.environment === 'e2b' && ' · ' + (draft.e2bProvider === 'aliyun' ? 'Agent Sandbox' : t(draft.customE2B ? 'eval.customConnection' : 'eval.official'))}
            </p>
            <p>{t('eval.batchSize')} {result.eval_batch_size} · {t('eval.repeats')} {result.repeats}</p>
            {activeMode === 'external' && <p>{t('eval.framework')} · {String(agent.framework)} · {String(active.agent_config.environment ?? t('eval.managedEnvironment'))}</p>}
            {Array.isArray(agent.tools) && agent.tools.length > 0 && <p>{t('eval.tools')} · {agent.tools.join(', ')}</p>}
            {submittedGeneration.reasoning_effort != null && <p>{t('eval.reasoningEffort')} · {String(submittedGeneration.reasoning_effort)}</p>}
            {needsJudge && <p>{t('eval.judgeModel')} · {models.map(m => String(objectField(m).model_id)).join(', ')}</p>}
            <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs">
              {Object.entries({ temperature: 'temperature', max_tokens: 'maxTokens', top_p: 'topP', top_k: 'topK', stream: 'stream',
                timeout: 'timeout', retries: 'retries', reasoning_tokens: 'reasoningTokens', 'extra_body.enable_thinking': 'enableThinking' })
                .map(([key,label]) => {
                  if (result.settings['request.omit_sampling'] && ['temperature','top_p'].includes(key)) return null
                  if (['temperature','top_k','reasoning_tokens'].includes(key) && !supports(key)) return null
                  const v = result.settings['request.' + key] ?? result.generation_config[key]
                  if (v == null && key !== 'temperature') return null
                  return <span key={key}>{t(`eval.${label}`)} · {v == null ? t('eval.notSpecified') : typeof v === 'boolean' ? t(`eval.${v}`) : String(v)}
                    {v != null && !result.supplied?.includes('generation_config.' + key) && ' (' + t('perf.inherited') + ')'}</span>
                })}
            </div>
            <p className="flex flex-wrap gap-x-4 gap-y-1 text-xs">
              {Object.entries({ dataset_hub: 'datasetHub', seed: 'seed', collect_perf: 'collectPerf', ignore_errors: 'ignoreErrors',
                analysis_report: 'analysisReport', debug: 'debug', ...(needsJudge ? {'judge.repeats':'judgeRepeats', 'judge.position_swap':'positionSwap', 'judge.aggregation':'aggregation'} : {}) })
                .map(([key,label]) => {
                  const v = result.settings[key]
                  if (v == null || (key === 'judge.position_swap' && !swap.length)) return null
                  return <span key={key}>{t(`eval.${label}`)} · {typeof v === 'boolean' ? t(`eval.${v}`) :
                    ['judge.position_swap','judge.aggregation'].includes(key) ? t(`eval.choice_${v}`) : String(v)}
                    {!result.supplied?.includes(key) && ' (' + t('perf.inherited') + ')'}</span>
                })}
            </p>
            <details>
              <summary className="cursor-pointer">{t('eval.details')}</summary>
              <pre className="mt-2 whitespace-pre-wrap break-all text-xs">{JSON.stringify(result, null, 2)}</pre>
            </details>
          </>}
        </section>
      )}
    >
      <DatasetPicker
        value={draft.datasets}
        names={options?.datasets ?? []}
        error={error('eval-datasets')}
        onChange={(datasets) => onChange({ ...draft, datasets })}
      />
      <Field description={t('eval.limitHint')} id="eval-limit" name="limit" labelKey="eval.limit" error={error('eval-limit')}>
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
          <Field
            key={id}
            id={id}
            name={name}
            labelKey={choices.length === 1 ? 'eval.sandbox' : 'eval.datasetEnvironment'}
            error={error(id)}
            required
          >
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
      {(useSandbox || draft.editor?.group === 'sandbox') && (
        <EvalSandboxFields selection={selection} onChange={onChange} errorFor={error} />
      )}
      {effective.omitted.length > 0 && (
        <p className="break-words text-xs md:col-span-2">
          {t('eval.omitted')} {effective.omitted.map(key => t(`eval.${key}`)).join(', ')}
        </p>
      )}
      {errorFor('eval-editor') && (
        <p role="alert" className="text-sm text-[var(--danger)] md:col-span-2">
          {errorFor('eval-editor')}
        </p>
      )}
    </TaskFormShell>
  )
}
