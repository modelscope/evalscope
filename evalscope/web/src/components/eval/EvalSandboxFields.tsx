import { useLayoutEffect, useRef } from 'react'
import { useLocale } from '@/contexts/LocaleContext'
import Field from '@/components/ui/Field'
import Switch from '@/components/ui/Switch'
import { inputClass } from '@/components/ui/formStyles'
import { hasSandboxOverride, isSandboxEngine, SANDBOX_ENGINES, type EvalDraft } from '@/components/tasks/taskConfig'

const INPUTS = {
  sandboxUrl: 'eval.sandboxUrl',
  sandboxImage: 'eval.sandboxImage',
  sandboxPool: 'eval.sandboxPool',
  sandboxE2BUrl: 'eval.sandboxE2BUrl',
  sandboxE2BDomain: 'eval.sandboxE2BDomain',
  sandboxE2BKey: 'eval.sandboxE2BKey',
  sandboxE2BTemplate: 'eval.sandboxE2BTemplate',
  sandboxE2BImage: 'eval.sandboxE2BImage',
  sandboxE2BTimeout: 'eval.sandboxE2BTimeout',
  sandboxE2BMax: 'eval.sandboxE2BMax',
} as const

type SandboxInput = keyof typeof INPUTS
const ADVANCED_FIELDS = ['sandboxPool', 'sandboxE2BImage', 'sandboxE2BTimeout', 'sandboxE2BMax'] as const

interface Props {
  draft: EvalDraft
  change: <K extends keyof EvalDraft>(key: K, value: EvalDraft[K]) => void
  errorFor: (id: string) => string | undefined
}

export default function EvalSandboxFields({ draft, change, errorFor }: Props) {
  const { t } = useLocale()
  const overridden = hasSandboxOverride(draft.extraConfig)
  const e2b = draft.sandboxEngine === 'e2b'
  const environment = useRef<HTMLDetailsElement>(null)
  const advanced = useRef<HTMLDetailsElement>(null)
  const invalid = Object.keys(INPUTS).some((key) => Boolean(errorFor(`eval-${key}`)))
  const advancedInvalid = ADVANCED_FIELDS.some((key) => Boolean(errorFor(`eval-${key}`)))

  // Reveal invalid fields before the form moves focus. Leave the disclosures
  // open as errors clear so the user can finish configuring the environment.
  useLayoutEffect(() => {
    if (invalid && environment.current) environment.current.open = true
    if (advancedInvalid && advanced.current) advanced.current.open = true
  })

  function input(field: SandboxInput, type = 'text', hintKey?: string) {
    const id = `eval-${field}`
    const error = errorFor(id)
    return (
      <Field id={id} name={field} labelKey={INPUTS[field]} error={error} hintKey={hintKey}>
        {(aria) => (
          <input
            {...aria}
            type={type}
            min={type === 'number' ? 1 : undefined}
            autoComplete={type === 'password' ? 'new-password' : undefined}
            value={draft[field]}
            onChange={(event) => change(field, event.target.value)}
            className={inputClass(error)}
          />
        )}
      </Field>
    )
  }

  return (
    <details ref={environment} className="rounded border border-[var(--border)] p-3 md:col-span-2">
      <summary className="cursor-pointer text-sm">
        {t('eval.sandbox')} <span className="text-[var(--text-muted)]">· {overridden
          ? t('eval.sandboxOverride')
          : draft.sandboxEnabled ? SANDBOX_ENGINES[draft.sandboxEngine] : t('eval.sandboxOff')}</span>
      </summary>
      {!overridden && (
        <div className="mt-3 grid gap-3 md:grid-cols-2">
          <Field id="eval-sandboxEnable" name="sandbox_enabled" labelKey="eval.sandboxEnable">
            {(aria) => <Switch {...aria} checked={draft.sandboxEnabled} onCheckedChange={(value) => change('sandboxEnabled', value)} />}
          </Field>
          {draft.sandboxEnabled && (
            <>
              <Field id="eval-sandboxEngine" name="sandbox_engine" labelKey="eval.sandboxEngine">
                {(aria) => (
                  <select
                    {...aria}
                    value={draft.sandboxEngine}
                    className={inputClass()}
                    onChange={(event) => {
                      if (isSandboxEngine(event.target.value)) change('sandboxEngine', event.target.value)
                    }}
                  >
                    {Object.entries(SANDBOX_ENGINES).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                  </select>
                )}
              </Field>
              {draft.sandboxEngine === 'docker' && (
                <>{input('sandboxUrl')}{input('sandboxImage')}</>
              )}
              {e2b && (
                <>
                  {input('sandboxE2BUrl', 'text', 'eval.sandboxE2BUrlHint')}
                  {input('sandboxE2BDomain')}
                  {input('sandboxE2BKey', 'password', 'eval.sandboxE2BKeyHint')}
                  {input('sandboxE2BTemplate', 'text', 'eval.sandboxE2BTemplateHint')}
                </>
              )}
              <details ref={advanced} className="md:col-span-2">
                <summary className="cursor-pointer text-sm text-[var(--accent)]">{t('eval.sandboxAdvanced')}</summary>
                <div className="mt-2 grid gap-3 md:grid-cols-2">
                  {input('sandboxPool', 'number', 'eval.sandboxPoolHint')}
                  {e2b && (
                    <>
                      {input('sandboxE2BImage')}
                      {input('sandboxE2BTimeout', 'number')}
                      {input('sandboxE2BMax', 'number')}
                    </>
                  )}
                </div>
              </details>
            </>
          )}
        </div>
      )}
    </details>
  )
}
