import type { ReactNode, SyntheticEvent } from 'react'
import { ChevronDown, ChevronUp } from 'lucide-react'
import Card from '@/components/ui/Card'

interface Props {
  formId: string
  title: string
  toolbar?: ReactNode
  onSubmit: (event: SyntheticEvent<HTMLFormElement>) => void
  children: ReactNode
  summary?: ReactNode
  moreParams: ReactNode
  moreParamsLabel: string
  showMore: boolean
  onToggleMore: () => void
}

export default function TaskFormShell({
  formId,
  title,
  toolbar,
  onSubmit,
  children,
  summary,
  moreParams,
  moreParamsLabel,
  showMore,
  onToggleMore,
}: Props) {
  return (
    <Card className="[&>div]:p-4 sm:[&>div]:px-5">
      <div className="mb-3 flex flex-wrap items-center gap-x-2 gap-y-1">
        <h2 className="type-title-md">{title}</h2>
        {toolbar}
      </div>
      <form id={formId} onSubmit={onSubmit} className="space-y-4" noValidate>
        <div className="grid grid-cols-1 gap-x-5 gap-y-3 md:grid-cols-2">{children}</div>
        <button
          type="button"
          aria-expanded={showMore}
          onClick={onToggleMore}
          className="coarse-target flex cursor-pointer items-center gap-1 text-sm text-[var(--accent)] hover:underline"
        >
          {moreParamsLabel}
          {showMore ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
        </button>
        {showMore && (
          <div className="border-t border-[var(--border)] pt-4">
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">{moreParams}</div>
          </div>
        )}
        {summary}
      </form>
    </Card>
  )
}
