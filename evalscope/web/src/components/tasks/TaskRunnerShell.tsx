import { useRef, type ReactNode } from 'react'
import Card from '@/components/ui/Card'

type Submit = (payload: Record<string, unknown>) => Promise<void>

interface Props {
  configTitle: string
  onSubmit: Submit
  renderForm: (submit: Submit) => ReactNode
}

function TaskForm({ renderForm, onSubmit }: Pick<Props, 'renderForm' | 'onSubmit'>) {
  return renderForm(onSubmit)
}

export default function TaskRunnerShell({ configTitle, onSubmit, renderForm }: Props) {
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

  return <Card title={configTitle}><TaskForm renderForm={renderForm} onSubmit={submit} /></Card>
}
