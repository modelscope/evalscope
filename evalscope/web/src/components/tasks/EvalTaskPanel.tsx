import { useLocale } from '@/contexts/LocaleContext'
import type { ReactNode } from 'react'
import type { EvalDraft, FieldErrors } from './taskConfig'
import EvalConfigForm from '@/components/eval/EvalConfigForm'
import TaskRunnerShell from '@/components/tasks/TaskRunnerShell'

interface Props {
  formId: string
  draft: EvalDraft
  onChange: (draft: EvalDraft) => void
  toolbar: ReactNode
  onValidateConnection: () => FieldErrors
  onSubmit: (payload: Record<string, unknown>) => Promise<void>
}

export default function EvalTaskPanel({
  formId,
  draft,
  onChange,
  toolbar,
  onValidateConnection,
  onSubmit,
}: Props) {
  const { t } = useLocale()

  return (
    <TaskRunnerShell
      configTitle={t('eval.config')}
      onSubmit={onSubmit}
      renderForm={(submit) => (
        <EvalConfigForm
          onSubmit={submit}
          formId={formId}
          draft={draft}
          onChange={onChange}
          toolbar={toolbar}
          onValidateConnection={onValidateConnection}
        />
      )}
    />
  )
}
