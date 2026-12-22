import { useState } from 'react'
import { Activity } from 'lucide-react'
import { listActiveTasks, listRecentTasks } from '@/api/tasks'
import type { ActiveTaskInfo } from '@/api/types'
import { useLocale } from '@/contexts/LocaleContext'
import { usePolling } from '@/hooks/usePolling'
import { formatTaskId, formatTimestamp } from '@/utils/formatUtils'
import DismissibleDetails from '@/components/ui/DismissibleDetails'

interface ActiveTasksPanelProps {
  menuGroup?: string
  /** Attach a running task to its runner panel for live monitoring. */
  onAdopt: (kind: 'eval' | 'perf', taskId: string) => void
  selectedTaskId?: string | null
}

interface ActiveTaskRowProps {
  task: ActiveTaskInfo
  onAdopt: ActiveTasksPanelProps['onAdopt']
  selected: boolean
}

function ActiveTaskRow({ task, onAdopt, selected }: ActiveTaskRowProps) {
  const { t } = useLocale()
  const kindLabel = task.kind === 'perf' ? t('tasks.activeKindPerf') : t('tasks.activeKindEval')
  const name = task.alias || task.model || task.task_id
  const shortId = formatTaskId(task.task_id)
  const action = t(selected ? 'tasks.selected' : 'tasks.activeAdopt')
  let percent: number | null = null
  if (typeof task.percent === 'number' && Number.isFinite(task.percent)) {
    percent = Math.max(0, Math.min(100, task.percent))
  }
  const running = task.status === 'running' || task.status === 'finalizing'

  return (
    <div className={`grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2 gap-y-1 px-3 py-2 sm:flex sm:flex-wrap ${selected ? 'bg-[var(--accent-dim)]' : ''}`}>
      <span className="hidden shrink-0 items-center rounded-full bg-[var(--accent-dim)] px-2 py-0.5 text-xs font-medium text-[var(--accent)] sm:inline-flex">
        {kindLabel}
      </span>
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span className="type-body-sm truncate font-semibold text-[var(--text)]" title={name}>
          {name}
        </span>
        <span className="type-caption-mono flex gap-2 text-[var(--text-muted)]">
          <span className="shrink-0" title={task.task_id}>{shortId}</span>
          <span className="truncate" title={task.endpoint ?? undefined}>{task.endpoint}</span>
        </span>
      </div>
      <div className="shrink-0 text-xs text-[var(--text-muted)]">
        <span className="sm:hidden">{kindLabel} · </span>
        {t(`tasks.state.${task.status}`)}{running && percent !== null && ` ${Math.round(percent)}%`}
        <time dateTime={task.started_at} className="type-caption-mono hidden sm:block">
          {formatTimestamp(task.started_at, 'seconds')}
        </time>
      </div>
      <button
        type="button"
        aria-pressed={selected}
        aria-label={`${action}: ${name} ${shortId}`}
        onClick={() => onAdopt(task.kind === 'perf' ? 'perf' : 'eval', task.task_id)}
        className="col-start-2 row-span-2 row-start-1 shrink-0 cursor-pointer rounded-[var(--radius-sm)] border border-[var(--border-md)] px-3 py-1.5 text-sm text-[var(--text-muted)] transition-colors hover:bg-[var(--bg-card2)] hover:text-[var(--text)]"
      >
        {action}
      </button>
    </div>
  )
}

/**
 * Live list of the service's running tasks. Answers "is it still running?"
 * after a reload, from another tab, or from another machine: any registered
 * subprocess appears here and can be attached to its runner panel.
 */
export default function ActiveTasksPanel({ menuGroup, onAdopt, selectedTaskId }: ActiveTasksPanelProps) {
  const { t } = useLocale()
  const [open, setOpen] = useState(false)
  const active = usePolling({ fn: listActiveTasks, enabled: true })
  const recent = usePolling({ fn: listRecentTasks, enabled: open })
  const activeIds = new Set(active.data?.tasks.map((task) => task.task_id))
  const sections = [
    { title: t('tasks.activeTitle'), empty: t('tasks.empty'), ...active, tasks: active.data?.tasks },
    {
      title: t('tasks.recentTitle'),
      empty: t(recent.data?.tasks.length ? 'tasks.recentNoOthers' : 'tasks.recentEmpty'),
      ...recent,
      tasks: recent.data?.tasks.filter((task) => !activeIds.has(task.task_id)),
    },
  ]

  return (
    <DismissibleDetails name={menuGroup} open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary className="coarse-target flex cursor-pointer items-center gap-2 rounded-[var(--radius-sm)] border border-[var(--border-md)] bg-[var(--field)] px-3 py-2 text-sm hover:border-[var(--accent)]">
        <Activity size={15} aria-hidden="true" />
        {t('tasks.runningCount', { count: active.error ? '—' : active.data?.total ?? '—' })}
      </summary>
      <div className="absolute right-0 top-full z-30 mt-2 max-h-[65dvh] w-full max-w-[37rem] space-y-3 overflow-auto rounded-lg border border-[var(--border)] bg-[var(--bg-card)] p-3 shadow-[var(--shadow)]">
        {sections.map(({ title, empty, tasks, error, refresh }) => (
          <section key={title} aria-label={title}>
            <h2 className="mb-1 px-3 text-sm font-semibold">{title}</h2>
            {error && (
              <p role="alert" className="px-3 py-2 text-sm text-[var(--danger)]">
                {t(tasks ? 'tasks.staleData' : 'tasks.connectionError')}
                <button type="button" className="ml-2 underline" onClick={() => void refresh()}>{t('common.retry')}</button>
              </p>
            )}
            {!tasks && !error && <p role="status" className="px-3 py-2 text-sm">{t('common.loading')}</p>}
            {!error && tasks?.length === 0 && <p className="px-3 py-2 text-sm text-[var(--text-muted)]">{empty}</p>}
            <div className="divide-y divide-[var(--border)]">
              {tasks?.map((task) => (
                <ActiveTaskRow
                  key={task.task_id}
                  task={task}
                  onAdopt={(kind, id) => {
                    setOpen(false)
                    onAdopt(kind, id)
                  }}
                  selected={task.task_id === selectedTaskId}
                />
              ))}
            </div>
          </section>
        ))}
      </div>
    </DismissibleDetails>
  )
}
