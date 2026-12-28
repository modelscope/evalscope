import { useState, type ReactNode } from 'react'
import { Braces } from 'lucide-react'
import { useLocale } from '@/contexts/LocaleContext'
import Button from '@/components/ui/Button'
import { inputClass } from '@/components/ui/formStyles'
import {
  groupError,
  isObject,
  updateGroup,
  validateEvalDraft,
  type EvalDraft,
  type Group,
} from '@/components/tasks/evalConfig'
import type { EvalOptionsResponse } from '@/api/types'

interface Props {
  draft: EvalDraft
  onChange: (draft: EvalDraft) => void
  options?: EvalOptionsResponse
  group: Group
  issue?: string
  children?: ReactNode
}

export default function EvalGroup({ draft, onChange, options, group, issue, children }: Props) {
  const { t } = useLocale()
  const [error, setError] = useState('')
  const edit = draft.editor?.group === group ? draft.editor : null
  const id = 'eval-' + group
  const examples = {
    settings: { repeats: 2 }, generation_config: { temperature: 0 },
    dataset_args: { [draft.datasets.split(/[,，\n]/)[0].trim() || 'gsm8k']: { subset_list: ['main'], local_path: '/data/examples' } },
    model_args: { trust_remote_code: false }, judge: { models: [{ model_id: 'judge-a' }, { model_id: 'judge-b' }] },
    sandbox: { enabled: true, engine: 'docker' }, agent_config: { mode: 'native', max_steps: 10 },
  }
  function close(value: EvalDraft) {
    onChange({ ...value, editor: null })
    setError('')
    requestAnimationFrame(() => document.getElementById(id)?.focus())
  }
  function apply() {
    if (!edit) return
    let parsed: unknown
    try {
      parsed = JSON.parse(edit.text)
    } catch {
      return setError('eval.invalidJson')
    }
    if (typeof parsed === 'string' && group === 'agent_config') parsed = { framework: parsed }
    if (typeof parsed === 'string' && group === 'sandbox') parsed = { engine: parsed }
    if (!isObject(parsed)) return setError('eval.invalidGroup')
    const invalid = groupError(group, parsed, options)
    if (invalid) return setError(invalid)
    const next = updateGroup(draft, group, parsed)
    const previous = validateEvalDraft(draft, options)
    const errors = validateEvalDraft(next, options)
    if (Object.keys(errors).some((key) => errors[key] !== previous[key])) return setError('eval.invalidGroup')
    close(next)
  }
  const keys = Object.keys(draft[group])
  const label = t('eval.editOptions') + ' ' + t(`eval.${group}`) + ' JSON'
  return (
    <section className="min-w-0 space-y-3 md:col-span-2" aria-labelledby={id + '-label'}>
      <div className="flex flex-wrap items-center gap-2">
        <h3 id={id + '-label'} className={group === 'sandbox' ? 'sr-only' : 'text-sm font-semibold'}>
          {t(`eval.${group}`)}
        </h3>
        {!edit && (
          <Button
            type="button"
            size="sm"
            variant="ghost"
            className="coarse-target ml-auto min-h-8 min-w-8 gap-1 px-2 text-[var(--text-muted)] hover:text-[var(--accent)]"
            id={id}
            disabled={Boolean(draft.editor)}
            aria-label={label}
            title={label}
            onClick={() => {
              setError('')
              onChange({ ...draft, editor: { group, text: JSON.stringify(draft[group], null, 2) } })
              requestAnimationFrame(() => document.getElementById('eval-editor')?.focus())
            }}
          >
            <Braces size={15} aria-hidden="true" />
            {!children && t('eval.editOptions')}
          </Button>
        )}
      </div>
      {issue && (
        <p role="alert" className="text-sm text-[var(--danger)]">
          {issue}
        </p>
      )}
      {edit ? (
        <div className="space-y-2">
          <p className="text-xs text-[var(--text-muted)]">
            {t('eval.jsonHint')} · {group}
            <code className="mt-1 block break-all">{t('eval.example')} {JSON.stringify(examples[group])}</code>
          </p>
          <textarea
            id="eval-editor"
            className={inputClass(error, 'min-h-40 resize-y font-mono')}
            aria-label={group + ' JSON'}
            spellCheck={false}
            value={edit.text}
            onChange={(event) => {
              setError('')
              onChange({ ...draft, editor: { group, text: event.target.value } })
            }}
          />
          {error && (
            <p role="alert" className="text-sm text-[var(--danger)]">
              {t(error)}
            </p>
          )}
          <div className="flex gap-2">
            <Button type="button" size="sm" onClick={apply}>
              {t('eval.apply')}
            </Button>
            <Button type="button" size="sm" variant="ghost" onClick={() => close(draft)}>
              {t('eval.cancel')}
            </Button>
          </div>
        </div>
      ) : children ? (
        <div className="grid gap-3 md:grid-cols-2">{children}</div>
      ) : (
        keys.length > 0 && <p className="break-all text-xs text-[var(--text-muted)]">{keys.join(', ')}</p>
      )}
    </section>
  )
}
