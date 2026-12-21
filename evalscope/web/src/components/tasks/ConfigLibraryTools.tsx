import { useRef, useState } from 'react'
import { Download, Upload } from 'lucide-react'
import { useLocale } from '@/contexts/LocaleContext'
import Button from '@/components/ui/Button'
import ConfirmDialog from '@/components/ui/ConfirmDialog'
import DismissibleDetails from '@/components/ui/DismissibleDetails'
import { exportLibrary, MAX_IMPORT_BYTES, parseImport, type ConfigLibrary } from './configStorage'
import { FORM_INPUT_CLASS } from '@/components/ui/formStyles'
import Switch from '@/components/ui/Switch'

interface Props {
  menuGroup: string
  library: ConfigLibrary
  onImport: (library: ConfigLibrary) => boolean
  onClear: () => void
  onUpdatePreset: (collection: Collection, id: string, name: string | null) => boolean
}

const COLLECTIONS = ['connections', 'evalTemplates', 'perfTemplates'] as const
type Collection = typeof COLLECTIONS[number]
const LABELS: Record<Collection, string> = {
  connections: 'tasks.library.connection',
  evalTemplates: 'tasks.library.evalTemplate',
  perfTemplates: 'tasks.library.perfTemplate',
}

export default function ConfigLibraryTools({ menuGroup, library, onImport, onClear, onUpdatePreset }: Props) {
  const { t } = useLocale()
  const fileRef = useRef<HTMLInputElement>(null)
  const [incoming, setIncoming] = useState<ConfigLibrary | null>(null)
  const [error, setError] = useState('')
  const [includeKeys, setIncludeKeys] = useState(false)
  const [exportOpen, setExportOpen] = useState(false)
  const [clearOpen, setClearOpen] = useState(false)
  const [selected, setSelected] = useState('')
  const [editing, setEditing] = useState<{ name: string; remove: boolean } | null>(null)
  const entries = COLLECTIONS.flatMap((collection) => library[collection].map((entry) => ({
    collection, id: entry.id, name: entry.name, key: `${collection}:${entry.id}`,
  })))
  const preset = entries.find((entry) => entry.key === selected)

  async function importFile(file?: File) {
    if (!file) return
    setError('')
    try {
      if (file.size > MAX_IMPORT_BYTES) throw new Error('File too large')
      setIncoming(parseImport(await file.text()))
    } catch (error) {
      setError(t(error instanceof Error && error.message === 'Unsupported version' ? 'eval.unsupportedVersion' : 'tasks.library.importError'))
    }
    if (fileRef.current) fileRef.current.value = ''
  }

  function download() {
    const url = URL.createObjectURL(new Blob([exportLibrary(library, includeKeys)], { type: 'application/json' }))
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = 'evalscope-config-library.json'
    anchor.click()
    URL.revokeObjectURL(url)
    setExportOpen(false)
  }

  const importItems = incoming
    ? [
        t('tasks.library.importConnections', { count: incoming.connections.length }),
        t('tasks.library.importEval', { count: incoming.evalTemplates.length }),
        t('tasks.library.importPerf', { count: incoming.perfTemplates.length }),
      ]
    : []
  const hasKeys = incoming?.connections.some((entry) => Boolean(entry.value.apiKey))

  return (
    <DismissibleDetails name={menuGroup}>
      <summary className="coarse-target cursor-pointer rounded-[var(--radius-sm)] border border-[var(--border-md)] bg-[var(--field)] px-3 py-2 text-sm hover:border-[var(--accent)]">
        {t('tasks.library.manage')}
      </summary>
      <div className="absolute right-0 top-full z-30 mt-2 max-h-[65dvh] w-full max-w-[23rem] space-y-3 overflow-auto rounded-lg border border-[var(--border)] bg-[var(--bg-card)] p-3 shadow-[var(--shadow)]">
        {entries.length > 0 && <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label={t('tasks.library.savedPreset')}
            className={FORM_INPUT_CLASS}
            value={preset?.key ?? ''}
            onChange={(event) => setSelected(event.target.value)}
          >
            <option value="" disabled>{t('tasks.library.savedPreset')}</option>
            {COLLECTIONS.map((collection) => (
              <optgroup key={collection} label={t(LABELS[collection])}>
                {entries.filter((entry) => entry.collection === collection).map((entry) => (
                  <option key={entry.key} value={entry.key}>{entry.name}</option>
                ))}
              </optgroup>
            ))}
          </select>
          <Button type="button" variant="ghost" size="sm" disabled={!preset} onClick={() => preset && setEditing({ name: preset.name, remove: false })}>
            {t('tasks.library.rename')}
          </Button>
          <Button type="button" variant="ghost" size="sm" disabled={!preset} onClick={() => preset && setEditing({ name: preset.name, remove: true })}>
            {t('tasks.library.delete')}
          </Button>
        </div>}
        <div className="flex flex-wrap items-center gap-2">
          <input
            ref={fileRef}
            type="file"
            accept="application/json,.json"
            className="hidden"
            aria-label={t('tasks.library.import')}
            onChange={(event) => {
              void importFile(event.target.files?.[0])
            }}
          />
          <Button type="button" variant="outline" size="sm" onClick={() => fileRef.current?.click()}>
            <Upload size={14} />
            {t('tasks.library.import')}
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => {
              setIncludeKeys(false)
              setExportOpen(true)
            }}
          >
            <Download size={14} />
            {t('tasks.library.export')}
          </Button>
          <Button type="button" variant="ghost" size="sm" onClick={() => setClearOpen(true)}>{t('tasks.library.clear')}</Button>
        </div>
        {error && (
          <p role="alert" className="text-xs text-[var(--danger)]">
            {error}
          </p>
        )}
      </div>
      <ConfirmDialog
        open={Boolean(editing && preset)}
        title={t(editing?.remove ? 'tasks.library.delete' : 'tasks.library.rename')}
        message={editing?.remove ? t('tasks.library.deleteHint') : undefined}
        danger={editing?.remove}
        confirmDisabled={!editing?.name.trim()}
        confirmLabel={t('tasks.library.confirm')}
        cancelLabel={t('tasks.library.cancel')}
        onCancel={() => setEditing(null)}
        onConfirm={() => {
          if (editing && preset && onUpdatePreset(preset.collection, preset.id, editing.remove ? null : editing.name.trim())) {
            setEditing(null)
          }
        }}
      >
        {!editing?.remove && (
          <input aria-label={t('tasks.library.savedPreset')} className={FORM_INPUT_CLASS} maxLength={120}
            value={editing?.name ?? ''} onChange={(event) => setEditing({ name: event.target.value, remove: false })} />
        )}
      </ConfirmDialog>
      <ConfirmDialog
        open={Boolean(incoming)}
        title={t('tasks.library.import')}
        items={importItems}
        message={t(hasKeys ? 'tasks.library.plaintextWarning' : 'tasks.library.importHint')}
        confirmLabel={t('tasks.library.confirm')}
        cancelLabel={t('tasks.library.cancel')}
        onCancel={() => setIncoming(null)}
        onConfirm={() => {
          if (incoming && onImport(incoming)) setIncoming(null)
        }}
      />
      <ConfirmDialog
        open={exportOpen}
        title={t('tasks.library.export')}
        message={t(includeKeys ? 'tasks.library.exportKeysWarning' : 'tasks.library.exportHint')}
        confirmLabel={t('tasks.library.export')}
        cancelLabel={t('tasks.library.cancel')}
        onCancel={() => setExportOpen(false)}
        onConfirm={download}
      >
        <div className="flex items-center gap-2 text-xs">
          <Switch
            id="library-includeKeys"
            aria-labelledby="library-includeKeys-label"
            checked={includeKeys}
            onCheckedChange={setIncludeKeys}
          />
          <label id="library-includeKeys-label" htmlFor="library-includeKeys">
            {t('tasks.library.includeKeys')}
          </label>
        </div>
      </ConfirmDialog>
      <ConfirmDialog
        open={clearOpen}
        title={t('tasks.library.clear')}
        message={t('tasks.library.clearHint')}
        danger
        confirmLabel={t('tasks.library.confirm')}
        cancelLabel={t('tasks.library.cancel')}
        onCancel={() => setClearOpen(false)}
        onConfirm={() => {
          onClear()
          setClearOpen(false)
        }}
      />
    </DismissibleDetails>
  )
}
