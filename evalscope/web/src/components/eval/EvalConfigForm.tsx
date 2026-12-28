import { useEffect, type ReactNode } from 'react'
import { useLocale } from '@/contexts/LocaleContext'
import type { EvalSelection } from '@/components/tasks/useEvalSelection'
import { previewEval } from '@/api/eval'
import { usePreview } from '@/components/tasks/usePreview'
import Field from '@/components/ui/Field'
import { inputClass } from '@/components/ui/formStyles'
import {
  buildEvalPayload,
  connectionPayload,
  datasetEnvironment,
  resolveEvalForm,
  validateConnection,
  GROUPS,
  objectField,
  patchField,
  updateGroup,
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
  'eval-sandboxE2BTemplate',
  'eval-sandboxPool',
  'eval-sandboxE2BTimeout',
  'eval-sandboxE2BMax',
  ...MORE,
]

const fetchPreview = (body: Fields, signal: AbortSignal) => previewEval(body, signal)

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
  const { environments, useSandbox, graders } = execution
  const { settings, generation_config: generation, agent_config: agent, judge } = draft
  const {
    names, benchmarks, modes, activeMode, incompatible, fixed, fixedConflict, agentEnvironment,
    models, strategy, needsJudge, judgeConflict, swap, single, invalidJudge, supports, active, errors,
  } = resolveEvalForm(effective, options, connection.api)
  const order = [...ORDER, ...environments.map(([name]) => 'eval-environment-' + name), ...graders.map(({ name }) => 'eval-grader-' + name)]
  const { errorFor, showMore, setShowMore, toggleMore, submitHandler } = useTaskForm({
    kind: 'eval',
    validate: () => errors,
    onValidateConnection,
    domOrder: order,
    moreParamsIds: MORE,
    valueFor: () => draft,
  })
  const payload = { ...buildEvalPayload(active), ...connectionPayload(connection, 'eval') }
  // Only an explicit Chat selection should override automatic harness routing.
  if (activeMode === 'external' && connection.api === 'openai') payload.eval_type = 'openai_api'
  const valid = !Object.keys(errors).length && !Object.keys(validateConnection(connection)).length && connection.api !== 'local'
  const { preview, check } = usePreview(valid && !selection.pending ? payload : null, fetchPreview, Boolean(options?.benchmarks))
  const result = preview?.value
  const cliGeneration = result?.settings['agent_config.cli_generation'] === true
  const harborAgent = agent.framework === 'terminus-2' || String(agent.framework).startsWith('harbor:')
  const issue = preview?.field === 'sandboxE2BKey' ? t('eval.needE2BKey')
    : preview?.field === 'apiKey' ? t('eval.needModelKey')
    : preview?.error === 'unavailable' ? t('eval.unavailable') : preview?.error
  const manual = preview?.manual ? preview : undefined
  const field = manual ? manual.field : rejection?.field
  const target = field === 'sandbox' ? 'sandboxEngine' : field
  const focusId = target && ORDER.includes('eval-' + target) ? 'eval-' + target : undefined
  useEffect(() => {
    if (!focusId && !manual) return
    if (focusId && MORE.includes(focusId)) setShowMore(true)
    const frame = requestAnimationFrame(() => focusField(focusId ?? 'eval-preview'))
    return () => cancelAnimationFrame(frame)
  }, [focusId, manual, setShowMore])
  function error(id: string) {
    return id === focusId ? (issue ?? rejection?.rejection) : errorFor(id)
  }

  function submit(action?: string) {
    if (action !== 'preview' && preview?.invalid) {
      if (focusId && MORE.includes(focusId)) setShowMore(true)
      requestAnimationFrame(() => focusField(focusId ?? 'eval-preview'))
      return
    }
    if (action === 'preview') void check()
    else return onSubmit(cliGeneration ? { ...payload, generation_config: undefined } : payload)
  }

  const group = (key: Group, children?: ReactNode) => (
    <EvalGroup issue={error('eval-' + key)} group={key} {...{ draft, options, onChange }}>
      {children}
    </EvalGroup>
  )
  const update = (key: Group, value: Fields) => onChange(updateGroup(draft, key, value))
  function updateExtra(name: string, key: string, value: string) {
    const entry = objectField(draft.dataset_args[name])
    const extra = patchField(objectField(entry.extra_params), key, value)
    update('dataset_args', patchField(draft.dataset_args, name, patchField(entry, 'extra_params', extra)))
  }
  const resolved: Fields | undefined = result && { ...result.settings, model_id: result.model_id, eval_batch_size: result.eval_batch_size, repeats: result.repeats }
  const generationValue = (key: string) => result?.settings['request.' + key] ?? result?.generation_config[key]
  function display(id: string, value: unknown) {
    if (value == null) return t('eval.notSpecified')
    if (typeof value === 'boolean') return t(`eval.${value}`)
    return ['judgeStrategy', 'aggregation', 'positionSwap'].includes(id) ? t(`eval.choice_${value}`) : String(value)
  }
  function summaryField(key: string, label: string, value: unknown) {
    if (value == null && key !== 'generation_config.temperature') return null
    const inherited = value != null && !result?.supplied?.includes(key)
    return <span key={key}>{t(`eval.${label}`)} · {display(label, value)}{inherited && ' (' + t('perf.inherited') + ')'}</span>
  }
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
    const parsed = group === 'generation_config'
      ? generationValue(key === 'enable_thinking' ? 'extra_body.enable_thinking' : key)
      : resolved?.[group === 'settings' ? key : group + '.' + key]
    const inherited = value == null || value === ''
    const auto = id === 'agentMode' ? t('eval.byBenchmark')
      : id === 'framework' || (id === 'environment' && activeMode === 'external') ? t('eval.selectRequired')
      : !inherited ? t('eval.clearValue')
      : parsed != null ? t('eval.resolved', { value: display(id, parsed) })
        : group === 'generation_config' && result ? t('eval.notSpecified') : t('eval.unset')
    const description = id === 'model_id' ? t('eval.modelIdHint') + (inherited && result ? ' ' + auto : '')
      : id === 'agentMode' ? t(`eval.mode_${(activeMode || 'default')}`)
        : undefined
    return (
      <Field description={description} required={id === 'framework' || (id === 'environment' && activeMode === 'external')} id={fieldId} name={key} labelKey={`eval.${id}`} hintKey={hint} error={issue}>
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
      {!cliGeneration && group(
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
                (mode) => update('agent_config', mode === 'external' ? { mode, route: 'auto' } : mode ? { mode } : {}),
              )}
              {incompatible.length > 0 && <button className="text-sm text-[var(--accent)]" type="button"
                onClick={() => update('agent_config', {})}>{t('eval.resetAgent')}</button>}
              {agent.mode === 'external' ? (
                <>
                  {control('agent_config', 'framework', 'framework', options?.runners ?? 'text',
                    agent.framework === 'harbor:terminus-2' ? 'terminus-2' : agent.framework, (value) => {
                      const changed = patchField(agent, 'framework', value)
                      if (value !== agent.framework) delete changed.kwargs
                      if (value === 'terminus-2' || String(value).startsWith('harbor:')) {
                        changed.route = 'auto'
                        for (const key of ['timeout', 'bridge', 'skills_dir', 'skill_prompt_nudge']) delete changed[key]
                      }
                      update('agent_config', changed)
                    })}
                  {!harborAgent && control('agent_config', 'route', 'agentRoute', ['auto', 'direct', 'bridge'], agent.route ?? 'bridge')}
                  {!harborAgent && !agent.route && <p className="text-xs">{t('eval.legacyBridge')}</p>}
                  {agentEnvironment && control('agent_config', 'environment', 'environment', options?.agent_environments ?? 'text')}
                  {!harborAgent && control('agent_config', 'timeout', 'agentTimeout')}
                  <p className="text-xs text-[var(--text-muted)]">{t(agentEnvironment ? 'eval.externalHint' : 'eval.managedEnvironment')}</p>
                </>
              ) : activeMode && (
                <>
                  {!fixed && control('agent_config', 'strategy', 'agentStrategy', options?.strategies ?? 'text')}
                  {control('agent_config', 'max_steps', 'maxSteps')}
                  {!fixed && agentEnvironment && benchmarks.some(item => item.inference === 'single') &&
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
  const changes = GROUPS.filter(key => key !== 'sandbox' && !(cliGeneration && key === 'generation_config') && Object.keys(active[key]).length)
  const summary = [
    settings.eval_batch_size != null && t('eval.batchSize') + ' ' + settings.eval_batch_size,
    settings.repeats != null && t('eval.repeats') + ' ' + settings.repeats,
    !cliGeneration && active.generation_config.temperature != null && t('eval.temperature') + ' ' + generation.temperature,
    !cliGeneration && generation.max_tokens != null && 'Max Tokens ' + generation.max_tokens,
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
      summary={(preview || selection.pending || selection.lookupFailed || needsJudge || benchmarks.length > 0) && (
        <section id="eval-preview" tabIndex={-1} role="status" className="space-y-2 rounded bg-[var(--bg-card2)] p-3 text-sm">
          {benchmarks.map(item => {
            const mode = activeMode || item.inference
            const steps = result?.settings[item.name + '.max_steps'] ?? agent.max_steps ?? item.steps
            return <p key={item.name} className="break-words">
              <strong>{item.name}</strong> · {t(`eval.inference_${mode}`)}
              {['loop','native'].includes(mode) && steps != null && ' · ' + t('eval.steps', { count: Number(steps) })}
              {result?.settings[item.name + '.strategy'] && ' · ' + result.settings[item.name + '.strategy']}
              {item.position_swap && needsJudge && ' · ' + t('eval.positionSwap') + ' ' + t((judge.position_swap && judge.position_swap !== 'auto' ? judge.position_swap === 'on' : item.swap_default) ? 'eval.true' : 'eval.false')}
              {result?.settings[item.name + '.agent_environment'] &&
                ' · ' + t('eval.agentExecution') + ' ' + result.settings[item.name + '.agent_environment']}
              {result?.settings[item.name + '.environment_type'] && !result.settings[item.name + '.agent_environment'] &&
                ' · ' + result.settings[item.name + '.environment_type']}
              {result?.settings[item.name + '.grader_template'] && ' · ' + t('eval.graderTemplate') + ' ' + result.settings[item.name + '.grader_template']}
              {' · '}{t(`eval.${(strategy === 'auto' ? item.scoring : 'choice_' + strategy)}`)}
            </p>
          })}
          {!needsJudge && models.length > 0 && benchmarks.length === names.length && <p>{t('eval.judgeInactive')}</p>}
          {selection.lookupFailed ? <p role="alert">
            {t('eval.rulesUnavailable')} <button type="button" className="text-[var(--accent)]" onClick={selection.reload}>{t('common.retry')}</button>
          </p> : selection.pending && t('eval.checking')}
          {incompatible.length > 0 && <p role="alert" className="text-[var(--danger)]">
            {incompatible.map(i => i.name).join(', ')} · {t('eval.modeConflict')}{' '}
            <button type="button" className="underline" onClick={() => update('agent_config', {})}>{t('eval.resetAgent')}</button>
          </p>}
          {fixedConflict && <p className="text-[var(--danger)]" role="alert">
            {t('eval.fixedConflict')}{' '}
            <button type="button" className="underline" onClick={() => update('agent_config', {})}>{t('eval.resetAgent')}</button>
          </p>}
          {errors.sandbox === 'eval.incompatibleSandbox' && <p role="alert" className="text-[var(--danger)]">
            {t('eval.incompatibleSandbox')}{' '}
            <button type="button" className="underline" onClick={() => update('sandbox', {})}>{t('eval.resetSandbox')}</button>
          </p>}
          {invalidJudge && <p role="alert" className="text-[var(--danger)]">
            {single.map(item => item.name).join(', ')} · {t('eval.singleJudge')}
          </p>}
          {judgeConflict.length > 0 && <p role="alert" className="text-[var(--danger)]">
            {judgeConflict.map(i => i.name).join(', ')} · {t('eval.judgeConflict')}{' '}
            <button type="button" className="underline" onClick={() => update('judge', patchField(judge, 'strategy', undefined))}>{t('eval.choice_auto')}</button>
          </p>}
          {needsJudge && !models.length && <p className="text-xs">{t('eval.defaultJudge')}</p>}
          {issue && <p role="alert" className="break-words text-[var(--danger)]">{issue}</p>}
          {preview && !issue && !result && t('eval.checking')}
          {result && <>
            <h3 className="font-semibold">{t('eval.effective')}</h3>
            <p className="text-xs text-[var(--text-muted)]">{t(cliGeneration ? 'eval.cliGeneration' : result.settings['request.omit_sampling'] ? 'eval.omitSampling' :
              connection.api === 'anthropic' ? 'eval.anthropicHelp' : 'eval.defaultHelp')}</p>
            <p className="break-all">{result.model} · {t('eval.model_id')} reports/{result.model_id}/ · {t('eval.limit')}{' '}
              {result.limit === null ? t('eval.all') : draft.limitMode === 'percent' ? draft.limit + '%' : result.limit}
              {useSandbox && ' · ' + (result.environment === 'host' ? t('eval.host') : result.environment ?? t('eval.sandboxOff'))}
              {draft.e2bProvider && result.environment === 'e2b' && ' · ' + (draft.e2bProvider === 'aliyun' ? 'Agent Sandbox' : t(draft.e2bProvider === 'custom' ? 'eval.customConnection' : 'eval.official'))}
            </p>
            <p>{t('eval.batchSize')} {result.eval_batch_size} · {t('eval.repeats')} {result.repeats}</p>
            {activeMode === 'external' && <>
              <p>{[t('eval.framework'), agent.framework, result.settings['agent_config.route'], result.settings['agent_config.protocol']].filter(Boolean).join(' · ')}</p>
              {(result.settings['agent_config.route'] === 'direct' || ['harbor:codex', 'harbor:claude-code'].includes(String(agent.framework))) &&
                <p className="text-xs">{t('eval.directNotice')}</p>}
            </>}
            {Array.isArray(agent.tools) && agent.tools.length > 0 && <p>{t('eval.tools')} · {agent.tools.join(', ')}</p>}
            {!cliGeneration && active.generation_config.reasoning_effort != null && <p>{t('eval.reasoningEffort')} · {String(active.generation_config.reasoning_effort)}</p>}
            {needsJudge && <p>{t('eval.judgeModel')} · {!models.length ? result.model : models.map(m => String(objectField(m).model_id)).join(', ')}</p>}
            {!cliGeneration && <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs">
              {Object.entries({ temperature: 'temperature', max_tokens: 'maxTokens', top_p: 'topP', top_k: 'topK', stream: 'stream',
                timeout: 'timeout', retries: 'retries', reasoning_tokens: 'reasoningTokens', 'extra_body.enable_thinking': 'enableThinking' })
                .map(([key,label]) => {
                  if (result.settings['request.omit_sampling'] && ['temperature','top_p'].includes(key)) return null
                  if (['temperature','top_k','reasoning_tokens'].includes(key) && !supports(key)) return null
                  return summaryField('generation_config.' + key, label, generationValue(key))
                })}
            </div>}
            <p className="flex flex-wrap gap-x-4 gap-y-1 text-xs">
              {Object.entries({ dataset_hub: 'datasetHub', seed: 'seed', collect_perf: 'collectPerf', ignore_errors: 'ignoreErrors',
                analysis_report: 'analysisReport', debug: 'debug', ...(needsJudge ? {'judge.repeats':'judgeRepeats', 'judge.position_swap':'positionSwap', 'judge.aggregation':'aggregation'} : {}) })
                .map(([key,label]) => {
                  if (key === 'judge.position_swap' && !swap.length) return null
                  return summaryField(key, label, result.settings[key])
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
                  onChange={({ target }) => updateExtra(name, 'environment_type', target.value)}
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
      {graders.map(({ name, template, agent }) => {
        const id = 'eval-grader-' + name
        const hint = t('eval.graderHint') + (agent ? t('eval.agentTemplateHint', { value: String(agent) }) : '')
        return (
          <Field key={id} id={id} name="grader_template" labelKey="eval.graderTemplate"
            description={name + ' · ' + hint} required error={error(id)}>
            {aria => <input {...aria} className={inputClass(error(id))} value={template}
              disabled={draft.editor?.group === 'dataset_args'}
              onChange={e => updateExtra(name, 'grader_template', e.target.value)} />}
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
