import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import { Navigate, useLocation, useNavigate } from 'react-router-dom'
import { useLocale } from '@/contexts/LocaleContext'
import { useQueryParams } from '@/hooks/useQueryParams'
import Tabs from '@/components/ui/Tabs'
import Button from '@/components/ui/Button'
import ActiveTasksPanel from '@/components/tasks/ActiveTasksPanel'
import EvalConfigForm from '@/components/eval/EvalConfigForm'
import PerfConfigForm from '@/components/perf/PerfConfigForm'
import { usePerfSelection } from '@/components/tasks/usePerfSelection'
import { useEvalSelection } from '@/components/tasks/useEvalSelection'
import ModelConnectionEditor from '@/components/tasks/ModelConnectionEditor'
import PresetToolbar from '@/components/tasks/PresetToolbar'
import ConfigLibraryTools from '@/components/tasks/ConfigLibraryTools'
import TaskRunMonitor from '@/components/tasks/TaskRunMonitor'
import { getEvalLog, stopEvalTask, submitEvalTask } from '@/api/eval'
import { getPerfLog, stopPerfTask, submitPerfTask } from '@/api/perf'
import { isDomainError } from '@/api/errors'
import { useTaskWorkspace } from '@/components/tasks/useTaskWorkspace'
import { mergeLibrary, persistableEvalDraft, readWorkspace, savePreset } from '@/components/tasks/configStorage'
import {
  DEFAULT_CONNECTION,
  DEFAULT_EVAL,
  DEFAULT_PERF,
  editConnection,
  validateConnection,
  validateEvalDraft,
  validatePerfDraft,
  type FieldErrors,
  type ModelConnection,
} from '@/components/tasks/taskConfig'

type Submission = 'pending' | 'unconfirmed' | { rejection: string; field?: string }

/**
 * Keeps drafts and outstanding submissions alive across the creation and
 * task detail views. Only the task ID and type are stored in the detail URL.
 */
export default function TasksPage() {
  const { t } = useLocale()
  const { get, set } = useQueryParams()
  const location = useLocation()
  const navigate = useNavigate()
  const rejection = location.state?.rejection
  const tab = get('tab') === 'perf' ? 'perf' : 'eval'
  const taskId = get('task')
  const headerMenuGroup = useId()
  const taskFormId = useId()
  const heading = useRef<HTMLHeadingElement>(null)
  const previousTaskId = useRef(taskId)
  const [submissions, setSubmissions] = useState<Record<string, Submission>>({})
  const submission = taskId ? submissions[taskId] : undefined
  const { workspace, setWorkspace, message, setMessage, commit, clear } = useTaskWorkspace(
    get('model'), get('dataset'), location.state?.budget,
  )
  // After any draft edit (including chip removal), reload from the saved draft.
  const [initialDraft] = useState(workspace.eval)
  useEffect(() => {
    if (location.state?.budget && workspace.eval !== initialDraft) {
      navigate(location.search, { replace: true })
    }
  }, [initialDraft, workspace.eval, location.state, location.search, navigate])

  const selection = useEvalSelection(workspace.eval, !taskId && tab === 'eval')
  const evalDisabled = selection.pending || workspace.connection.api === 'local'
  const perfSelection = usePerfSelection(workspace.connection.api, workspace.perf, !taskId && tab === 'perf')
  const submitDisabled = tab === 'eval' ? evalDisabled : !perfSelection.option
  const [connectionErrors, setConnectionErrors] = useState<FieldErrors>({})
  useLayoutEffect(() => {
    if (previousTaskId.current && !taskId) {
      heading.current?.focus()
    }
    previousTaskId.current = taskId
  }, [taskId])

  function resetConnection() {
    setWorkspace({ ...workspace, selectedConnection: '', connection: { ...DEFAULT_CONNECTION } })
    setConnectionErrors({})
  }

  function clearWorkspace() {
    if (clear()) setConnectionErrors({})
  }

  function checkConnection(skipModel = false) {
    const errors = validateConnection(workspace.connection)
    if (skipModel) delete errors.model
    setConnectionErrors(errors)
    return Object.fromEntries(Object.entries(errors).map(([field, error]) => [`connection-${field}`, error]))
  }

  function changeConnection(patch: Partial<ModelConnection>) {
    const next = editConnection(workspace.connection, patch)
    if (workspace.connection.apiKey && !next.apiKey) setMessage('keyCleared')
    else if (message === 'saved' || message === 'cleared') setMessage('')
    setWorkspace({ ...workspace, connection: next })
    setConnectionErrors({})
  }

  function loadConnection(id: string) {
    const fresh = readWorkspace()
    if (!fresh.ok) {
      setMessage(fresh.error)
      return
    }
    const entries = fresh.value.connections
    const entry = entries.find((item) => item.id === id)
    setWorkspace({
      ...workspace,
      connections: entries,
      selectedConnection: id,
      connection: { ...(entry?.value ?? DEFAULT_CONNECTION) },
    })
    setConnectionErrors({})
  }

  function saveConnection(name: string, asNew: boolean, rememberKey: boolean): boolean {
    const errors = checkConnection()
    if (Object.keys(errors).length) {
      document.getElementById(Object.keys(errors)[0])?.focus()
      return false
    }
    const value = { ...workspace.connection, apiKey: rememberKey ? workspace.connection.apiKey : '' }
    const preset = { id: workspace.selectedConnection, name, value, rememberKey }
    const saved = savePreset(workspace.connections, preset, asNew)
    return commit({ ...workspace, selectedConnection: saved.selectedId, connections: saved.entries })
  }

  function saveEval(name: string, asNew: boolean): boolean {
    if (workspace.eval.editor) {
      setMessage('finishEdit')
      document.getElementById('eval-editor')?.focus()
      return false
    }
    const { effective, options } = selection
    const template = persistableEvalDraft(effective)
    if (
      Object.keys(validateEvalDraft(effective, options)).length ||
      Object.keys(validateEvalDraft(template, options)).length
    ) {
      setMessage('invalidTemplate')
      return false
    }
    const saved = savePreset(workspace.evalTemplates, { id: workspace.selectedEval, name, value: template }, asNew)
    const ok = commit({ ...workspace, evalTemplates: saved.entries, selectedEval: saved.selectedId })
    if (ok && template.omitted.length) setMessage('partialSave')
    return ok
  }

  function savePerf(name: string, asNew: boolean): boolean {
    if (!perfSelection.option || Object.keys(validatePerfDraft(workspace.perf, perfSelection.option)).length) {
      setMessage('invalidTemplate')
      return false
    }
    const saved = savePreset(workspace.perfTemplates, { id: workspace.selectedPerf, name, value: workspace.perf }, asNew)
    return commit({ ...workspace, perfTemplates: saved.entries, selectedPerf: saved.selectedId })
  }

  function loadTemplate(kind: 'eval' | 'perf', id: string) {
    const fresh = readWorkspace()
    if (!fresh.ok) {
      setMessage(fresh.error)
      return
    }
    if (kind === 'eval') {
      setMessage('')
      const entry = fresh.value.evalTemplates.find((item) => item.id === id)
      setWorkspace({
        ...workspace,
        evalTemplates: fresh.value.evalTemplates,
        selectedEval: id,
        eval: { ...(entry?.value ?? DEFAULT_EVAL) },
      })
    } else {
      const entry = fresh.value.perfTemplates.find((item) => item.id === id)
      setWorkspace({
        ...workspace,
        perfTemplates: fresh.value.perfTemplates,
        selectedPerf: id,
        perf: { ...(entry?.value ?? DEFAULT_PERF) },
      })
    }
  }

  function updatePreset(collection: 'connections' | 'evalTemplates' | 'perfTemplates', id: string, name: string | null) {
    function update<T extends { id: string; name: string }>(entries: T[]): T[] {
      return name === null
        ? entries.filter((entry) => entry.id !== id)
        : entries.map((entry) => entry.id === id ? { ...entry, name } : entry)
    }
    if (collection === 'connections') {
      const removedActive = name === null && workspace.selectedConnection === id
      return commit({
        ...workspace,
        selectedConnection: removedActive ? '' : workspace.selectedConnection,
        connections: update(workspace.connections),
      })
    }
    if (collection === 'evalTemplates') {
      return commit({
        ...workspace,
        selectedEval: name === null && workspace.selectedEval === id ? '' : workspace.selectedEval,
        evalTemplates: update(workspace.evalTemplates),
      })
    }
    return commit({
      ...workspace,
      selectedPerf: name === null && workspace.selectedPerf === id ? '' : workspace.selectedPerf,
      perfTemplates: update(workspace.perfTemplates),
    })
  }

  const selectedEval = workspace.evalTemplates.find((entry) => entry.id === workspace.selectedEval)
  const selectedPerf = workspace.perfTemplates.find((entry) => entry.id === workspace.selectedPerf)
  const evalToolbar = (
    <PresetToolbar
      label={t('tasks.library.evalTemplate')}
      saveLabel={t('tasks.library.saveTemplate')}
      entries={workspace.evalTemplates}
      selectedId={workspace.selectedEval}
      dirty={JSON.stringify(workspace.eval) !== JSON.stringify(selectedEval?.value ?? DEFAULT_EVAL)}
      onLoad={(id) => loadTemplate('eval', id)}
      onSave={saveEval}
      onReset={() => {
        setMessage('')
        setWorkspace({ ...workspace, selectedEval: '', eval: { ...DEFAULT_EVAL } })
      }}
    />
  )
  const perfToolbar = (
    <PresetToolbar
      label={t('tasks.library.perfTemplate')}
      saveLabel={t('tasks.library.saveTemplate')}
      entries={workspace.perfTemplates}
      selectedId={workspace.selectedPerf}
      dirty={JSON.stringify(workspace.perf) !== JSON.stringify(selectedPerf?.value ?? DEFAULT_PERF)}
      onLoad={(id) => loadTemplate('perf', id)}
      onSave={savePerf}
      onReset={() => setWorkspace({ ...workspace, selectedPerf: '', perf: { ...DEFAULT_PERF } })}
    />
  )

  function openTask(kind: 'eval' | 'perf', id: string) {
    set({ tab: kind, task: id, model: undefined, dataset: undefined })
  }

  async function submit(payload: Record<string, unknown>) {
    if (submitDisabled) return
    const suffix = crypto.getRandomValues(new Uint32Array(2)).join('_')
    const id = `${tab}_${Date.now()}_${suffix}`
    const invoke = tab === 'perf' ? submitPerfTask : submitEvalTask
    setSubmissions((previous) => ({ ...previous, [id]: 'pending' }))
    openTask(tab, id)
    try {
      await invoke(payload, id)
      setSubmissions((previous) => {
        const next = { ...previous }
        delete next[id]
        return next
      })
    } catch (error) {
      const rejected = isDomainError(error) && (error.status === 400 || error.status === 422)
      setSubmissions((previous) => ({
        ...previous,
        [id]: rejected ? { rejection: error.message, field: error.field } : 'unconfirmed',
      }))
    }
  }

  // Only redirect the rejected run if it is still selected. Another launch may already be in view.
  if (typeof submission === 'object') {
    return <Navigate replace to={`?tab=${tab}`} state={submission} />
  }

  const headingElement = (
    <h1 ref={heading} tabIndex={-1} className="type-display-xl max-sm:text-xl">
      {t(taskId ? 'tasks.detailsTitle' : 'tasks.newTask')}
    </h1>
  )
  const actions = (
    <div className="flex flex-wrap items-start gap-2">
      {!taskId && (
        <ConfigLibraryTools
          menuGroup={headerMenuGroup}
          library={workspace}
          onImport={(incoming) => commit(mergeLibrary(workspace, incoming))}
          onClear={clearWorkspace}
          onUpdatePreset={updatePreset}
        />
      )}
      <ActiveTasksPanel menuGroup={headerMenuGroup} onAdopt={openTask} selectedTaskId={taskId} />
    </div>
  )

  const tabs = [
    { key: 'eval', label: t('tasks.evalTab'), panelId: 'tasks-eval-panel' },
    { key: 'perf', label: t('tasks.perfTab'), panelId: 'tasks-perf-panel' },
  ]

  return (
    <div
      className="page-enter flex min-w-0 flex-col gap-3 sm:gap-4"
      onChangeCapture={rejection ? () => navigate(location.search, { replace: true }) : undefined}
    >
      {taskId ? (
        <>
          <div className="relative flex flex-wrap items-center justify-between gap-3">{headingElement}{actions}</div>
          <button type="button" className="self-start text-sm text-[var(--accent)] hover:underline" onClick={() => set('task', undefined)}>
            {t('tasks.backToCreate')}
          </button>
          <TaskRunMonitor
            key={taskId}
            taskId={taskId}
            submission={submission}
            stopTask={tab === 'perf' ? stopPerfTask : stopEvalTask}
            getLog={tab === 'perf' ? getPerfLog : getEvalLog}
          />
        </>
      ) : (
        <>
          {rejection && <p role="alert" className="break-words text-sm text-[var(--danger)]">{rejection}</p>}
          {message && (
            <p
              role={message === 'storageFailed' || message === 'invalidStorage' ? 'alert' : 'status'}
              className="text-sm text-[var(--text-muted)]"
            >
              {message === 'partialSave'
                ? t('eval.savedWithout', { names: persistableEvalDraft(selection.effective).omitted.join(', ') })
                : message === 'finishEdit' ? t('eval.finishEdit') : t(`tasks.library.${message}`)}
            </p>
          )}
          <Tabs
            heading={headingElement}
            actions={actions}
            beforePanels={
              <ModelConnectionEditor
                allowAuto={tab === 'eval'}
                trace={tab === 'perf' && perfSelection.option?.trace}
                connection={workspace.connection}
                entries={workspace.connections}
                selectedId={workspace.selectedConnection}
                errors={connectionErrors}
                onChange={changeConnection}
                onLoad={loadConnection}
                onSave={saveConnection}
                onReset={resetConnection}
                onForgetKey={() =>
                  commit({
                    ...workspace,
                    connection: { ...workspace.connection, apiKey: '' },
                    connections: workspace.connections.map((entry) =>
                      entry.id === workspace.selectedConnection
                        ? { ...entry, rememberKey: false, value: { ...entry.value, apiKey: '' } }
                        : entry,
                    ),
                  })
                }
              />
            }
            tabs={tabs}
            activeKey={tab}
            onChange={(k) => set('tab', k)}
            panels={{
              'tasks-eval-panel': (
                <EvalConfigForm
                  formId={taskFormId}
                  selection={selection}
                  connection={workspace.connection}
                  rejection={location.state ?? undefined}
                  toolbar={evalToolbar}
                  onValidateConnection={checkConnection}
                  onChange={(evalDraft) => {
                    if ((message === 'finishEdit' && !evalDraft.editor) || message === 'partialSave') setMessage('')
                    setWorkspace({ ...workspace, eval: evalDraft })
                  }}
                  onSubmit={submit}
                />
              ),
              'tasks-perf-panel': (
                <PerfConfigForm
                  selection={perfSelection}
                  formId={taskFormId}
                  draft={workspace.perf}
                  connection={workspace.connection}
                  toolbar={perfToolbar}
                  onValidateConnection={checkConnection}
                  onChange={(perfDraft) => setWorkspace({ ...workspace, perf: perfDraft })}
                  onSubmit={submit}
                />
              ),
            }}
          />
          <div className="sticky bottom-2 z-20 flex flex-row-reverse justify-start gap-2 rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)] px-4 py-2 shadow-[var(--shadow-sm)]">
            <Button
              type="submit"
              form={taskFormId}
              variant="primary"
              disabled={submitDisabled}
              className="flex-1 sm:flex-none"
            >
              {t(tab === 'eval' ? 'eval.startEval' : 'perf.task.startPerf')}
            </Button>
            {tab === 'eval' && <Button type="submit" value="preview" form={taskFormId} variant="outline"
              disabled={evalDisabled}>{t('eval.preview')}</Button>}
          </div>
        </>
      )}
    </div>
  )
}
