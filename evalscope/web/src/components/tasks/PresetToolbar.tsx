import { useId, useState } from 'react'
import { Ellipsis, Save } from 'lucide-react'
import { useLocale } from '@/contexts/LocaleContext'
import Button from '@/components/ui/Button'
import ConfirmDialog from '@/components/ui/ConfirmDialog'
import DismissibleDetails from '@/components/ui/DismissibleDetails'
import { FORM_INPUT_CLASS } from '@/components/ui/formStyles'

interface SaveDialog {
  id: string
  name: string
  asNew: boolean
  rememberKey: boolean
  open: boolean
}

interface Props {
  label: string
  saveLabel: string
  entries: { id: string; name: string }[]
  selectedId: string
  dirty: boolean
  onLoad: (id: string) => void
  onSave: (name: string, asNew: boolean, rememberKey: boolean) => boolean
  onReset: () => void
  rememberKey?: boolean
}

export default function PresetToolbar({ label, saveLabel, entries, selectedId, dirty, onLoad, onSave, onReset, rememberKey }: Props) {
  const { t } = useLocale()
  const id = useId()
  const selected = entries.find((entry) => entry.id === selectedId)
  const [openAbove, setOpenAbove] = useState(false)
  const [pending, setPending] = useState<(() => void) | null>(null)
  const [saving, setSaving] = useState<SaveDialog | null>(null)

  function openSave(asNew: boolean) {
    const retry = saving?.id === selectedId && saving.asNew === asNew
    const name = retry ? saving.name : asNew ? '' : selected?.name ?? ''
    setSaving({ id: selectedId, name, asNew, rememberKey: !asNew && Boolean(rememberKey), open: true })
  }

  function save() {
    if (!saving?.name.trim()) return
    const saved = onSave(saving.name.trim(), saving.asNew, saving.rememberKey)
    // Close to allow corrections outside the dialog, keeping the name for the retry.
    setSaving(saved ? null : { ...saving, open: false })
  }

  function replace(action: () => void) {
    if (dirty) setPending(() => action)
    else action()
  }

  return (
    <div role="group" aria-label={label} className="ml-auto flex min-w-0 max-w-full items-center justify-end gap-2">
      {entries.length > 0 && <>
      <label htmlFor={id} className="sr-only">{label}</label>
      <select
        id={id}
        value={selectedId}
        className={`${FORM_INPUT_CLASS} !w-auto min-w-0 max-w-full truncate text-sm sm:max-w-56`}
        onChange={(event) => {
          const next = event.target.value
          replace(() => onLoad(next))
        }}
      >
        <option value="" disabled>{label}</option>
        {entries.map((entry) => <option key={entry.id} value={entry.id}>{entry.name}</option>)}
      </select>
      </>}
      <Button
        type="button"
        variant="ghost"
        aria-label={saveLabel}
        className="coarse-target min-h-8 shrink-0 gap-1.5 px-1 text-[var(--text-muted)] hover:text-[var(--accent)]"
        size="sm"
        onClick={() => openSave(!selected)}
      >
        <Save size={14} aria-hidden="true" />
        <span className="sm:hidden">{t('tasks.library.save')}</span>
        <span className="hidden sm:inline">{saveLabel}</span>
      </Button>
      {(dirty || selected) && <DismissibleDetails
        className="relative shrink-0"
        onToggle={({ currentTarget }) => {
          if (currentTarget.open) setOpenAbove(currentTarget.getBoundingClientRect().top > window.innerHeight / 2)
        }}
      >
        <summary
          aria-label={`${label} · ${t('tasks.library.actions')}`}
          title={t('tasks.library.actions')}
          className="coarse-target flex size-8 scroll-my-20 cursor-pointer items-center justify-center rounded text-[var(--text-muted)] hover:text-[var(--accent)]"
        >
          <Ellipsis size={18} aria-hidden="true" />
        </summary>
        <div className={`absolute right-0 z-30 flex w-52 flex-col rounded border border-[var(--border)] bg-[var(--bg-card)] p-2 shadow-[var(--shadow)] ${openAbove ? 'bottom-full' : 'top-full'}`}>
          {selected && (
            <>
              <Button type="button" variant="ghost" size="sm" onClick={() => openSave(true)}>{t('tasks.library.saveAs')}</Button>
              <Button type="button" variant="ghost" size="sm" disabled={!dirty} onClick={() => replace(() => onLoad(selectedId))}>{t('tasks.library.restoreSaved')}</Button>
            </>
          )}
          <Button type="button" variant="ghost" size="sm" onClick={() => replace(onReset)}>{t('tasks.library.reset')}</Button>
        </div>
      </DismissibleDetails>}
      <ConfirmDialog
        open={Boolean(pending)}
        title={t('tasks.library.replace')}
        message={t('tasks.library.replaceHint')}
        confirmLabel={t('tasks.library.confirm')}
        cancelLabel={t('tasks.library.cancel')}
        onCancel={() => setPending(null)}
        onConfirm={() => {
          pending?.()
          setPending(null)
        }}
      />
      <ConfirmDialog
        open={Boolean(saving?.open)}
        title={saveLabel}
        confirmLabel={t('tasks.library.save')}
        cancelLabel={t('tasks.library.cancel')}
        confirmDisabled={!saving?.name.trim()}
        onCancel={() => setSaving(null)}
        onConfirm={save}
      >
        <label htmlFor={`${id}-name`} className="mb-1 block text-sm">{t('tasks.library.name', { kind: label })}</label>
        <input
          id={`${id}-name`}
          value={saving?.name ?? ''}
          maxLength={120}
          className={FORM_INPUT_CLASS}
          onChange={(event) => setSaving((previous) => previous && { ...previous, name: event.target.value })}
        />
        {rememberKey !== undefined && (
          <div className="mt-3 space-y-1">
            <label className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                aria-describedby={saving?.rememberKey ? `${id}-key-warning` : undefined}
                checked={Boolean(saving?.rememberKey)}
                onChange={(event) => setSaving((previous) => previous && { ...previous, rememberKey: event.target.checked })}
              />
              {t('tasks.library.rememberKey')}
            </label>
            {saving?.rememberKey && (
              <p id={`${id}-key-warning`} className="text-xs text-[var(--text-muted)]">{t('tasks.library.plaintextWarning')}</p>
            )}
          </div>
        )}
      </ConfirmDialog>
    </div>
  )
}
