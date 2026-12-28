import { useId, useState } from 'react'
import EvalConfigForm from '@/components/eval/EvalConfigForm'
import { usePerfSelection } from '@/components/tasks/usePerfSelection'
import PerfConfigForm from '@/components/perf/PerfConfigForm'
import { useLocale } from '@/contexts/LocaleContext'
import { useEvalSelection } from '@/components/tasks/useEvalSelection'
import ModelConnectionEditor from '@/components/tasks/ModelConnectionEditor'
import {
  DEFAULT_CONNECTION,
  DEFAULT_EVAL,
  DEFAULT_PERF,
  editConnection,
  validateConnection,
  type FieldErrors,
} from '@/components/tasks/taskConfig'

interface Props {
  onSubmit: (payload: Record<string, unknown>) => void | Promise<void>
}

/** Exercises real connection and form components without invoking a task service. */
function TaskFormHarness({ kind, onSubmit }: Props & { kind: 'eval' | 'perf' }) {
  const { t } = useLocale()
  const formId = useId()
  const [connection, setConnection] = useState({ ...DEFAULT_CONNECTION })
  const [evalDraft, setEvalDraft] = useState({ ...DEFAULT_EVAL })
  const [perfDraft, setPerfDraft] = useState({ ...DEFAULT_PERF })
  const perfSelection = usePerfSelection(connection.api, perfDraft, kind === 'perf')
  const selection = useEvalSelection(evalDraft, kind === 'eval')
  const [errors, setErrors] = useState<FieldErrors>({})
  function checkConnection() {
    const next = validateConnection(connection)
    setErrors(next)
    return Object.fromEntries(Object.entries(next).map(([key, value]) => [`connection-${key}`, value]))
  }
  return (
    <>
      <ModelConnectionEditor
        allowAuto={kind === 'eval'}
        connection={connection}
        entries={[]}
        selectedId=""
        errors={errors}
        onChange={(patch) => {
          setConnection(editConnection(connection, patch))
          setErrors({})
        }}
        onLoad={() => {}}
        onSave={() => false}
        onReset={() => {}}
        onForgetKey={() => {}}
      />
      {kind === 'eval' ? (
        <EvalConfigForm
          connection={connection}
          onSubmit={onSubmit}
          formId={formId}
          selection={selection}
          onChange={setEvalDraft}
          onValidateConnection={checkConnection}
        />
      ) : (
        <PerfConfigForm
          selection={perfSelection}
          formId={formId}
          connection={connection}
          onSubmit={onSubmit}
          draft={perfDraft}
          onChange={setPerfDraft}
          onValidateConnection={checkConnection}
        />
      )}
      <button type="submit" form={formId} disabled={kind === 'eval' && connection.api === 'local'}>
        {t(kind === 'eval' ? 'eval.startEval' : 'perf.task.startPerf')}
      </button>
    </>
  )
}

export function EvalFormHarness(props: Props) {
  return <TaskFormHarness {...props} kind="eval" />
}
export function PerfFormHarness(props: Props) {
  return <TaskFormHarness {...props} kind="perf" />
}
