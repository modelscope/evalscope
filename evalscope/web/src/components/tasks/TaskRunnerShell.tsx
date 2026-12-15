import { useRef, type ReactNode } from 'react'
import Card from '@/components/ui/Card'

type Submit = (payload: Record<string, unknown>) => Promise<void>

interface Props {
  configTitle: string
  toolbar?: ReactNode
  onSubmit: Submit
  renderForm: (submit: Submit) => ReactNode
}

function TaskForm({ renderForm, onSubmit }: Pick<Props, 'renderForm' | 'onSubmit'>) {
  return renderForm(onSubmit)
}

export default function TaskRunnerShell({ configTitle, toolbar, onSubmit, renderForm }: Props) {
  const submitted = useRef(false)

  async function submit(payload: Record<string, unknown>): Promise<void> {
    if (submitted.current) return
    submitted.current = true
    try {
      await onSubmit(payload)
    } finally {
      submitted.current = false
    }
  }

  return (
    <Card className="max-sm:[&>div]:p-4">
      <div className="mb-3 flex flex-wrap items-center gap-x-2 gap-y-1">
        <h2 className="text-base font-semibold">{configTitle}</h2>
        {toolbar}
      </div>
      <TaskForm renderForm={renderForm} onSubmit={submit} />
    </Card>
  )
}
