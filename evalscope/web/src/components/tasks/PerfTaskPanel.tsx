import type { ReactNode } from 'react'
import { useLocale } from '@/contexts/LocaleContext'
import type { PerfDraft, FieldErrors } from './taskConfig'
import PerfConfigForm from '@/components/perf/PerfConfigForm'
import TaskRunnerShell from '@/components/tasks/TaskRunnerShell'

interface Props {
  formId: string
  draft: PerfDraft
  onChange: (draft: PerfDraft) => void
  toolbar: ReactNode
  onValidateConnection: () => FieldErrors
  onSubmit: (payload: Record<string, unknown>) => Promise<void>
}

export default function PerfTaskPanel({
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
      configTitle={t('perf.task.config')}
      onSubmit={onSubmit}
      renderForm={(submit) => (
        <PerfConfigForm
          formId={formId}
          onSubmit={submit}
          draft={draft}
          onChange={onChange}
          toolbar={toolbar}
          onValidateConnection={onValidateConnection}
        />
      )}
    />
  )
}
