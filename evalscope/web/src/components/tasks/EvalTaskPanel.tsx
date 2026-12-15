import { useLocale } from '@/contexts/LocaleContext'
import type { ReactNode } from 'react'
import type { EvalSelection } from './useEvalSelection'
import type { EvalDraft, FieldErrors, ModelConnection } from './taskConfig'
import EvalConfigForm from '@/components/eval/EvalConfigForm'
import TaskRunnerShell from '@/components/tasks/TaskRunnerShell'

interface Props {
  formId: string
  connection: ModelConnection
  rejection?: { rejection: string; field?: string }
  draft: EvalDraft
  selection: EvalSelection
  onChange: (draft: EvalDraft) => void
  toolbar: ReactNode
  onValidateConnection: () => FieldErrors
  onSubmit: (payload: Record<string, unknown>) => Promise<void>
}

export default function EvalTaskPanel({
  formId,
  connection,
  rejection,
  draft,
  selection,
  onChange,
  toolbar,
  onValidateConnection,
  onSubmit,
}: Props) {
  const { t } = useLocale()

  return (
    <TaskRunnerShell
      toolbar={toolbar}
      configTitle={t('eval.config')}
      onSubmit={onSubmit}
      renderForm={(submit) => (
        <EvalConfigForm
          onSubmit={submit}
          formId={formId}
          draft={draft}
          selection={selection}
          connection={connection}
          rejection={rejection}
          onChange={onChange}
          onValidateConnection={onValidateConnection}
        />
      )}
    />
  )
}
