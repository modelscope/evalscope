import { useLayoutEffect, useRef } from 'react'
import { useLocale } from '@/contexts/LocaleContext'
import Field from '@/components/ui/Field'
import { inputClass } from '@/components/ui/formStyles'
import {
  datasetNames,
  environment,
  objectField,
  patchField,
  requirements,
  SANDBOX_ENGINES,
  updateGroup,
  type EvalDraft,
  type Fields,
} from '@/components/tasks/evalConfig'
import type { EvalOptionsResponse } from '@/api/types'
import EvalGroup from './EvalGroup'

interface Props {
  draft: EvalDraft
  options?: EvalOptionsResponse
  lookupFailed: boolean
  onChange: (draft: EvalDraft) => void
  errorFor: (id: string) => string | undefined
}

export default function EvalSandboxFields({ draft, options, onChange, errorFor, lookupFailed }: Props) {
  const { t } = useLocale()
  const { sandbox } = draft
  const selected = environment(sandbox)
  const { choices, required, unknown } = requirements(datasetNames(draft.datasets), options)
  const e2b = selected === 'e2b'
  const container = useRef<HTMLDetailsElement>(null)
  const advanced = useRef<HTMLDetailsElement>(null)
  const missing = required.length > 0 && !choices.includes(selected)
  const warning = !choices.length
    ? 'eval.splitTasks'
    : choices.length === 1 && choices[0] === 'host'
      ? 'eval.hostOnly'
      : 'eval.executionRequired'
  const error = errorFor('eval-sandboxEngine')
  const advancedInvalid = ['sandboxPool', 'sandboxE2BTimeout', 'sandboxE2BMax'].some((key) => errorFor('eval-' + key))
  const invalid =
    error ||
    advancedInvalid ||
    ['sandboxUrl', 'sandboxE2BUrl', 'sandboxE2BDomain', 'sandboxE2BKey'].some((key) => errorFor('eval-' + key))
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
      <details ref={container} className="rounded border border-[var(--border)] p-3">
        <summary className="cursor-pointer text-sm">
          {t('eval.sandbox')}{' '}
          <span className="text-[var(--text-muted)]">
            · {missing ? t('eval.chooseEnvironment') : selected ? label(selected) : t('eval.sandboxOff')}
          </span>
        </summary>
        {required.length > 0 && (
          <p className="my-2 break-all text-xs">
            {required.join(', ')} · {t(warning)}
          </p>
        )}
        <EvalGroup group="sandbox" issue={errorFor('eval-sandbox')} {...{ draft, options, onChange }}>
          <Field
            id="eval-sandboxEngine"
            name="sandbox_engine"
            labelKey="eval.sandboxEngine"
            error={error}
            required={required.length > 0}
          >
            {(aria) => (
              <select
                {...aria}
                value={choices.includes(selected) ? selected : ''}
                className={inputClass(error)}
                onChange={({ target: { value } }) =>
                  update(!value ? {} : value === 'host' ? { enabled: false } : { enabled: true, engine: value })
                }
              >
                <option value="">{t(required.length ? 'eval.chooseEnvironment' : 'eval.sandboxOff')}</option>
                {choices.map((key) => (
                  <option key={key} value={key}>
                    {label(key)}
                  </option>
                ))}
              </select>
            )}
          </Field>
          {selected === 'docker' && (
            <>
              {input('sandboxUrl', 'manager_config', 'base_url')}
              {input('sandboxImage', 'default_config', 'image')}
            </>
          )}
          {e2b && (
            <>
              <Field id="eval-e2bConnection" name="e2bConnection" labelKey="eval.e2bConnection">
                {(aria) => (
                  <select
                    {...aria}
                    className={inputClass()}
                    value={draft.customE2B ? 'custom' : 'default'}
                    onChange={({ target }) => {
                      const customE2B = target.value === 'custom'
                      const manager = patchField(
                        patchField(objectField(sandbox.manager_config), 'api_url', ''),
                        'domain',
                        '',
                      )
                      onChange({
                        ...updateGroup(draft, 'sandbox', patchField(sandbox, 'manager_config', manager)),
                        customE2B,
                        sandboxE2BKey: '',
                      })
                    }}
                  >
                    <option value="default">{t('eval.serviceConnection')}</option>
                    <option value="custom">{t('eval.customConnection')}</option>
                  </select>
                )}
              </Field>
              {draft.customE2B && (
                <>
                  {input('sandboxE2BUrl', 'manager_config', 'api_url', false, 'eval.sandboxE2BUrlHint')}
                  {input('sandboxE2BDomain', 'manager_config', 'domain')}
                </>
              )}
              <Field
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
              </Field>
              {input('sandboxE2BTemplate', 'default_config', 'template', false, 'eval.sandboxE2BTemplateHint')}
            </>
          )}
          {sandbox.enabled === true && (
            <details ref={advanced} className="md:col-span-2">
              <summary className="cursor-pointer text-sm text-[var(--accent)]">{t('eval.sandboxAdvanced')}</summary>
              <div className="mt-2 grid gap-3 md:grid-cols-2">
                {input('sandboxPool', '', 'pool_size', true, 'eval.sandboxPoolHint')}
                {e2b && (
                  <>
                    {input('sandboxE2BImage', 'default_config', 'image')}
                    {input('sandboxE2BTimeout', 'default_config', 'sandbox_timeout', true)}
                    {input('sandboxE2BMax', 'manager_config', 'max_sandboxes', true)}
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
