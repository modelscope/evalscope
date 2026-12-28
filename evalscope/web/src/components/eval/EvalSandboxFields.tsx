import { useLayoutEffect, useRef } from 'react'
import { useLocale } from '@/contexts/LocaleContext'
import Field from '@/components/ui/Field'
import { inputClass } from '@/components/ui/formStyles'
import {
  environment,
  objectField,
  patchField,
  SANDBOX_ENGINES,
  updateGroup,
  type EvalDraft,
  type Fields,
} from '@/components/tasks/evalConfig'
import type { EvalSelection } from '@/components/tasks/useEvalSelection'
import EvalGroup from './EvalGroup'

interface Props {
  selection: EvalSelection
  onChange: (draft: EvalDraft) => void
  errorFor: (id: string) => string | undefined
}

export default function EvalSandboxFields({ selection, onChange, errorFor }: Props) {
  const { t } = useLocale()
  const { draft, options, lookupFailed, execution } = selection
  const { sandbox } = draft
  const selected = environment(sandbox)
  const { choices, required, unknown, officialOnly, allowsDefault, templatePattern } = execution
  const e2b = selected === 'e2b'
  const manager = objectField(sandbox.manager_config)
  const provider = draft.e2bProvider
  function connect(value: string, region = '') {
    const domain = value === 'official' ? 'e2b.app' : region ? region + '.sandbox.aliyuncs.com' : ''
    const fields = patchField(patchField(manager, 'domain', domain), 'api_url', domain ? 'https://api.' + domain : '')
    onChange({
      ...updateGroup(draft, 'sandbox', patchField(sandbox, 'manager_config', fields)),
      e2bProvider: value,
      sandboxE2BKey: '',
    })
  }
  const container = useRef<HTMLDetailsElement>(null)
  const advanced = useRef<HTMLDetailsElement>(null)
  const missing = required.length > 0 && !choices.includes(selected)
  const warning = !choices.length
    ? 'eval.splitTasks'
    : choices.length === 1 && choices[0] === 'host'
      ? 'eval.hostOnly'
      : officialOnly ? 'eval.officialOnly' : 'eval.executionRequired'
  const error = errorFor('eval-sandboxEngine')
  const advancedInvalid = ['sandboxPool', 'sandboxE2BTimeout', 'sandboxE2BMax'].some((key) => errorFor('eval-' + key))
  const invalid =
    error ||
    advancedInvalid ||
    ['e2bConnection', 'region', 'sandboxUrl', 'sandboxE2BUrl', 'sandboxE2BDomain', 'sandboxE2BKey', 'sandboxE2BTemplate'].some((key) => errorFor('eval-' + key))
  useLayoutEffect(() => {
    if ((invalid || missing || draft.editor?.group === 'sandbox') && container.current) container.current.open = true
    if (advancedInvalid && advanced.current) advanced.current.open = true
  })
  const update = (value: Fields) => onChange(updateGroup(draft, 'sandbox', value))
  const label = (key: string) =>
    key === 'host' ? t('eval.host') : SANDBOX_ENGINES[key as keyof typeof SANDBOX_ENGINES]
  function input(field: string, section: string, key: string, numeric = false, hintKey?: string) {
    const id = 'eval-' + field
    const fields = section ? objectField(sandbox[section]) : sandbox
    const error = errorFor(id)
    return (
      <Field id={id} name={field} labelKey={`eval.${field}`} error={error} hintKey={hintKey}>
        {(aria) => (
          <input
            {...aria}
            type={numeric ? 'number' : 'text'}
            min={numeric ? 1 : undefined}
            value={String(fields[key] ?? '')}
            className={inputClass(error)}
            onChange={({ target }) => {
              const next = patchField(fields, key, numeric && target.value ? Number(target.value) : target.value)
              update(section ? patchField(sandbox, section, next) : next)
            }}
          />
        )}
      </Field>
    )
  }
  return (
    <div className="min-w-0 space-y-2 md:col-span-2">
      <details ref={container} className="rounded-[var(--radius-sm)] border border-[var(--border)] bg-[var(--bg-card2)] px-3 py-2.5">
        <summary className="cursor-pointer text-sm">
          {t('eval.sandbox')}{' '}
          <span className="text-[var(--text-muted)]">
            · {missing ? t('eval.chooseEnvironment') : selected ? label(selected) : t('eval.sandboxOff')}
          </span>
        </summary>
        {missing && selected && <p role="alert" className="my-2 text-sm text-[var(--danger)]">
          {label(selected)} · {t('eval.sandboxConflict')} {required.join(', ')}
        </p>}
        {required.length > 0 && (
          <p className="my-2 break-all text-xs">
            {required.join(', ')} · {t(warning)}
          </p>
        )}
        <EvalGroup group="sandbox" issue={errorFor('eval-sandbox')} {...{ draft, options, onChange }}>
          {!selection.sharedE2B && <Field
            id="eval-sandboxEngine"
            name="sandbox_engine"
            labelKey="eval.sandboxEngine"
            error={error}
            required={required.length > 0}
          >
            {(aria) => (
              <select
                {...aria}
                value={selected}
                className={inputClass(error)}
                onChange={({ target: { value } }) =>
                  update(!value ? {} : value === 'host' ? { enabled: false } : { enabled: true, engine: value })
                }
              >
                <option value="">{t(required.length ? 'eval.chooseEnvironment' : 'eval.sandboxOff')}</option>
                {missing && selected && <option value={selected} disabled>{label(selected)} · {t('eval.sandboxConflict')}</option>}
                {choices.map((key) => (
                  <option key={key} value={key}>
                    {label(key)}
                  </option>
                ))}
              </select>
            )}
          </Field>}
          {selected === 'docker' && (
            <>
              {input('sandboxUrl', 'manager_config', 'base_url')}
              {input('sandboxImage', 'default_config', 'image')}
            </>
          )}
          {e2b && (
            <>
              <Field id="eval-e2bConnection" name="e2bConnection" labelKey="eval.e2bConnection" error={errorFor('eval-e2bConnection')}>
                {(aria) => (
                  <>
                    <select {...aria} required className={inputClass(errorFor(aria.id))} value={provider}
                      onChange={({ target }) => connect(target.value)}>
                      <option value="" disabled>{t('eval.chooseProvider')}</option>
                      <option value="official">{t('eval.official')}</option>
                      {(!officialOnly || provider === 'aliyun') && <option disabled={officialOnly} value="aliyun">Agent Sandbox</option>}
                      {(!officialOnly || provider === 'custom') && <option disabled={officialOnly} value="custom">{t('eval.customConnection')}</option>}
                    </select>
                    <div className="mt-1 flex flex-wrap gap-x-4 text-xs text-[var(--accent)]">
                      <a href="https://e2b.dev/" target="_blank" rel="noopener noreferrer">{t('eval.official')} ↗</a>
                      {!officialOnly && <a href="https://help.aliyun.com/zh/functioncompute/product-overview-of-fc-agent-sandbox"
                        target="_blank" rel="noopener noreferrer">Agent Sandbox ↗</a>}
                    </div>
                  </>
                )}
              </Field>
              {provider === 'official' && <p className="text-xs text-[var(--text-muted)]">https://api.e2b.app · e2b.app</p>}
              {!officialOnly && provider === 'aliyun' && (
                <Field id="eval-region" name="region" labelKey="eval.region" required error={errorFor('eval-region')}>
                  {(aria) => (
                    <>
                      <input {...aria} list="sandbox-regions" className={inputClass(errorFor(aria.id))}
                        value={String(manager.domain ?? '').replace(/\.sandbox\.aliyuncs\.com$/, '')}
                        placeholder="cn-hangzhou" onChange={e => connect('aliyun', e.target.value.trim().toLowerCase())} />
                      <datalist id="sandbox-regions"><option value="cn-hangzhou" /></datalist>
                      <p className="mt-1 break-all text-xs text-[var(--text-muted)]">{String(manager.api_url ?? t('eval.regionHint'))}</p>
                    </>
                  )}
                </Field>
              )}
              {!officialOnly && provider === 'custom' && (
                <>
                  {input('sandboxE2BUrl', 'manager_config', 'api_url', false, 'eval.sandboxE2BUrlHint')}
                  {input('sandboxE2BDomain', 'manager_config', 'domain', false, 'eval.domainHint')}
                </>
              )}
              {provider && (!officialOnly || provider === 'official') && <Field
                id="eval-sandboxE2BKey"
                name="sandboxE2BKey"
                labelKey="eval.sandboxE2BKey"
                hintKey="eval.sandboxE2BKeyHint"
                error={errorFor('eval-sandboxE2BKey')}
              >
                {(aria) => (
                  <input
                    {...aria}
                    type="password"
                    autoComplete="new-password"
                    value={draft.sandboxE2BKey}
                    className={inputClass()}
                    onChange={({ target }) =>
                      onChange({
                        ...draft,
                        sandboxE2BKey: target.value,
                        omitted: draft.omitted.filter((key) => key !== 'sandboxE2BKey'),
                      })
                    }
                  />
                )}
              </Field>}
              {provider && allowsDefault('template') && input('sandboxE2BTemplate', 'default_config', 'template', false, templatePattern ? 'eval.desktopTemplateHint' : 'eval.sandboxE2BTemplateHint')}
            </>
          )}
          {sandbox.enabled === true && (
            <details ref={advanced} className="md:col-span-2">
              <summary className="cursor-pointer text-sm text-[var(--accent)]">{t('eval.sandboxAdvanced')}</summary>
              <div className="mt-2 grid gap-3 md:grid-cols-2">
                {!officialOnly && input('sandboxPool', '', 'pool_size', true, 'eval.sandboxPoolHint')}
                {e2b && (
                  <>
                    {allowsDefault('image') && input('sandboxE2BImage', 'default_config', 'image', false, 'eval.imageHint')}
                    {input('sandboxE2BTimeout', 'default_config', 'sandbox_timeout', true)}
                    {!officialOnly && input('sandboxE2BMax', 'manager_config', 'max_sandboxes', true)}
                  </>
                )}
              </div>
            </details>
          )}
        </EvalGroup>
      </details>
      {!missing && selected === 'host' && (
        <p role="status" className="text-sm text-[var(--danger)]">
          {t('eval.hostWarning')}
        </p>
      )}
      {(options || lookupFailed) && unknown.length > 0 && (
        <p className="break-words text-xs text-[var(--text-muted)]">
          {t('eval.unknownExecution', { names: unknown.join(', ') })}
        </p>
      )}
    </div>
  )
}
