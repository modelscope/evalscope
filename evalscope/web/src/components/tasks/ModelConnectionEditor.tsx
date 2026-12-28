import { useState } from 'react'
import { ChevronDown, Eye, EyeOff } from 'lucide-react'
import { useLocale } from '@/contexts/LocaleContext'
import Card from '@/components/ui/Card'
import Field from '@/components/ui/Field'
import Button from '@/components/ui/Button'
import ConfirmDialog from '@/components/ui/ConfirmDialog'
import { inputClass } from '@/components/ui/formStyles'
import { AliasField, ApiUrlField, ModelField } from './TaskFormFields'
import PresetToolbar from './PresetToolbar'
import { CONNECTION_APIS, DEFAULT_CONNECTION, displayEndpoint, sameConnectionTarget, isConnectionApi, isRemoteApi, perfApi, validateConnection, type ModelConnection, type FieldErrors } from './taskConfig'
import type { ConnectionPreset } from './configStorage'

interface Props {
  allowAuto?: boolean
  trace?: boolean
  connection: ModelConnection
  entries: ConnectionPreset[]
  selectedId: string
  errors: FieldErrors
  onChange: (patch: Partial<ModelConnection>) => void
  onLoad: (id: string) => void
  onSave: (name: string, asNew: boolean, rememberKey: boolean) => boolean
  onReset: () => void
  onForgetKey: () => void
}

export default function ModelConnectionEditor({
  allowAuto = false,
  connection,
  trace,
  entries,
  selectedId,
  errors,
  onChange,
  onLoad,
  onSave,
  onReset,
  onForgetKey,
}: Props) {
  const { t } = useLocale()
  const selected = entries.find((entry) => entry.id === selectedId)
  const [expanded, setExpanded] = useState(() => Object.keys(validateConnection(connection)).length > 0)
  const hasErrors = Object.keys(errors).length > 0
  const showFields = expanded || hasErrors
  const [showKey, setShowKey] = useState(false)
  const [forgetOpen, setForgetOpen] = useState(false)
  const savedKey = selected?.value.apiKey
  const canRememberKey = isRemoteApi(connection.api) && Boolean(connection.apiKey)
  const remembersCurrentKey = Boolean(
    selected && sameConnectionTarget(selected.value, connection) && savedKey === connection.apiKey,
  )
  const dirty = JSON.stringify({ ...connection, apiKey: savedKey ? connection.apiKey : '' }) !==
    JSON.stringify(selected?.value ?? DEFAULT_CONNECTION)

  function load(id: string) {
    onLoad(id)
    setShowKey(false)
  }
  function reset() {
    onReset()
    setShowKey(false)
  }

  return (
    <Card className="[&>div]:p-4 sm:[&>div]:px-5">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <h2 className="type-title-md">
          <button
            type="button"
            disabled={hasErrors}
            aria-label={`${t('tasks.library.connection')} · ${t(showFields ? 'tasks.library.hideConnection' : 'tasks.library.editConnection')}`}
            aria-expanded={showFields}
            aria-controls="model-connection-fields"
            onClick={() => setExpanded(!showFields)}
            className="coarse-target flex cursor-pointer items-center gap-1.5 rounded hover:text-[var(--accent)]"
          >
            {t('tasks.library.connection')}
            <ChevronDown size={16} className={showFields ? 'rotate-180' : ''} />
          </button>
        </h2>
        <PresetToolbar
          label={t('tasks.library.connection')}
          saveLabel={t('tasks.library.saveConnection')}
          entries={entries}
          selectedId={selectedId}
          dirty={dirty}
          onLoad={load}
          onSave={onSave}
          rememberKey={canRememberKey ? remembersCurrentKey : undefined}
          onReset={reset}
        />
      </div>
      <p className="mt-1 break-words text-xs text-[var(--text-muted)]">
        {showFields ? t('tasks.library.sharedHint') : [selected?.name, connection.model, connection.api === 'local' ? 'Local Transformers' : displayEndpoint(connection.url)].filter(Boolean).join(' · ')}
      </p>
      <div id="model-connection-fields" hidden={!showFields} onChangeCapture={() => setExpanded(true)}>
        <div className="mt-3 grid grid-cols-1 gap-2 sm:gap-x-5 sm:gap-y-3 md:grid-cols-2 lg:grid-cols-3">
          <Field id="connection-api" name="api" labelKey="perf.task.apiType" hintKey={allowAuto ? 'eval.automaticApiHint' : 'perf.task.apiHint'}>
            {(aria) => (
              <select
                {...aria}
                className={inputClass()}
                value={allowAuto ? connection.api : perfApi(connection.api)}
                onChange={(event) => {
                  const api = event.target.value
                  if (isConnectionApi(api)) onChange({ api })
                }}
              >
                {Object.entries(CONNECTION_APIS).map(([api, label]) => (api !== 'auto' || allowAuto) && (
                  <option key={api} value={api}>{api === 'auto' ? t('eval.choice_auto') : label}</option>
                ))}
              </select>
            )}
          </Field>
          {trace ? <p className="text-sm">{t('perf.traceHint')}</p> : <ModelField
            id="connection-model"
            value={connection.model}
            error={errors.model ? t(errors.model) : undefined}
            onChange={(model) => onChange({ model })}
          />}
          {isRemoteApi(connection.api) && (
            <>
              <ApiUrlField
                id="connection-url"
                name="api_url"
                value={connection.url}
                required
                error={errors.url ? t(errors.url) : undefined}
                onChange={(url) => onChange({ url })}
              />
              <Field id="connection-apiKey" name="api_key" labelKey="eval.apiKey" autoComplete="off">
                {(aria) => (
                  <div className="flex items-center gap-2">
                    <input
                      {...aria}
                      type={showKey ? 'text' : 'password'}
                      className={inputClass()}
                      value={connection.apiKey}
                      onChange={(event) => onChange({ apiKey: event.target.value })}
                      placeholder="sk-..."
                    />
                    <Button
                      type="button"
                      size="sm"
                      variant="ghost"
                      aria-label={t(showKey ? 'tasks.library.hideKey' : 'tasks.library.showKey')}
                      aria-pressed={showKey}
                      onClick={() => setShowKey(!showKey)}
                    >
                      {showKey ? <EyeOff size={16} /> : <Eye size={16} />}
                    </Button>
                  </div>
                )}
              </Field>
            </>
          )}
          <AliasField id="connection-alias" value={connection.alias} onChange={(alias) => onChange({ alias })} />
        </div>
        {connection.api === 'local' && (
          <p className="mt-3 text-sm text-[var(--text-muted)]">{t('tasks.library.localOnly')}</p>
        )}
        {savedKey && (
          <Button type="button" variant="ghost" size="sm" className="mt-3" onClick={() => setForgetOpen(true)}>
            {t('tasks.library.forgetKey')}
          </Button>
        )}
      </div>
      <ConfirmDialog
        open={forgetOpen}
        title={t('tasks.library.forgetKey')}
        message={t('tasks.library.forgetHint')}
        danger
        confirmLabel={t('tasks.library.confirm')}
        cancelLabel={t('tasks.library.cancel')}
        onCancel={() => setForgetOpen(false)}
        onConfirm={() => {
          onForgetKey()
          setShowKey(false)
          setForgetOpen(false)
        }}
      />
    </Card>
  )
}
