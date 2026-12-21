import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import type { ActiveTaskInfo, EvalInvokeResponse, LogResponse } from '@/api/types'
import type { TaskConfigSummary } from '@/api/generated/contracts'
import { getTask } from '@/api/tasks'
import { isDomainError } from '@/api/errors'
import { usePolling } from '@/hooks/usePolling'
import { useCopy } from '@/hooks/useCopy'
import { useLocale } from '@/contexts/LocaleContext'
import { formatTaskId, formatTimestamp } from '@/utils/formatUtils'
import TaskMonitor from '@/components/eval/TaskMonitor'
import LogViewer from '@/components/ui/LogViewer'
import { CONNECTION_APIS, isConnectionApi } from './taskConfig'

interface Props {
  taskId: string
  submission?: 'pending' | 'unconfirmed'
  stopTask: (taskId: string) => Promise<unknown>
  getLog: (taskId: string, tailLine: number) => Promise<LogResponse>
}

type StopRequestState = 'idle' | 'pending' | 'confirmed' | 'failed'

const CONFIG_LABELS: Record<Exclude<keyof TaskConfigSummary, 'limit_mode'>, string> = {
  datasets: 'eval.datasets',
  limit: 'eval.limit',
  eval_batch_size: 'eval.batchSize',
  repeats: 'eval.repeats',
  temperature: 'eval.temperature',
  top_p: 'eval.topP',
  top_k: 'eval.topK',
  api: 'perf.task.apiType',
  dataset: 'perf.task.dataset',
  parallel: 'perf.task.concurrency',
  number: 'perf.task.totalRequests',
  rate: 'perf.task.rate',
  max_tokens: 'perf.task.maxTokens',
  min_tokens: 'perf.task.minTokens',
  max_prompt_length: 'perf.task.maxPromptLen',
  min_prompt_length: 'perf.task.minPromptLen',
}

export default function TaskRunMonitor({ taskId, stopTask, getLog, submission }: Props) {
  const { t } = useLocale()
  const pending = submission === 'pending'
  const endpointCopy = useCopy()
  const taskIdCopy = useCopy()
  const title = useRef<HTMLHeadingElement>(null)
  const [logText, setLogText] = useState('')
  const [logLine, setLogLine] = useState(0)
  const [logsComplete, setLogsComplete] = useState(false)
  const [stopRequest, setStopRequest] = useState<StopRequestState>('idle')
  const [snapshot, setSnapshot] = useState<ActiveTaskInfo | null>(null)
  const live = useRef(true)
  useEffect(() => {
    live.current = true
    return () => {
      live.current = false
    }
  }, [])
  useEffect(() => {
    title.current?.focus()
  }, [])

  let status: ActiveTaskInfo['status'] = snapshot?.status ?? 'preparing'
  if (stopRequest === 'confirmed') status = 'stopped'
  const terminal = ['completed', 'stopped', 'error'].includes(status)
  const task = usePolling({
    fn: () => getTask(taskId),
    enabled: !terminal,
    interval: 5000,
    onData: (info) => {
      if (pending && info.status === 'unknown') return
      setSnapshot(info)
    },
  })
  usePolling({
    fn: () => getLog(taskId, logLine),
    enabled: !terminal || !logsComplete,
    onData: (data) => {
      if (data.text) setLogText((previous) => previous + data.text)
      setLogLine(data.tail_line)
      if (terminal && data.tail_line >= data.total_lines) setLogsComplete(true)
    },
  })
  const handleStop = async () => {
    setStopRequest('pending')
    try {
      await stopTask(taskId)
      if (live.current) setStopRequest('confirmed')
    } catch {
      if (live.current) setStopRequest('failed')
    }
  }

  let verdict: EvalInvokeResponse | null = null
  if (status === 'completed' || status === 'stopped' || status === 'error') {
    verdict = { status, task_id: taskId }
    if (status === 'error') verdict.error = t('tasks.failedWithLogHint')
  }

  let progress: number | null = null
  if (status === 'completed') {
    progress = 100
  } else if (typeof snapshot?.percent === 'number' && Number.isFinite(snapshot.percent)) {
    progress = snapshot.percent
  }

  const displayName = snapshot?.alias || snapshot?.model || taskId
  const endpoint = snapshot?.endpoint
  const config = snapshot?.config
  const taskNotFound = isDomainError(task.failure) && task.failure.status === 404
  return (
    <div className="min-w-0 space-y-4">
      <div className="space-y-3 rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)] p-5">
        <div className="flex flex-wrap items-baseline gap-x-2">
          <h2 ref={title} tabIndex={-1} className="min-w-0 break-words text-lg font-semibold">{displayName}</h2>
          {displayName !== taskId && <span className="type-caption-mono text-[var(--text-muted)]">{formatTaskId(taskId)}</span>}
        </div>
        <div className="text-sm text-[var(--text-muted)]">
          <p className="flex flex-wrap items-center gap-2 break-all">
            {t('perf.archive.endpoint')}: {endpoint || '—'}
            {endpoint && (
              <button type="button" className="rounded px-2 py-1 text-xs text-[var(--accent)]" aria-label={`${t('tasks.copy')}: ${endpoint}`} onClick={() => endpointCopy.copy(endpoint)}>{t(endpointCopy.copied ? 'tasks.copied' : 'tasks.copy')}</button>
            )}
          </p>
        </div>
        {status === 'unknown' && (
          <p role="status">{t(`tasks.state.${status}`)}</p>
        )}
        {submission === 'unconfirmed' && !terminal && (
          <p role="alert">{t('tasks.submitUnconfirmed')}</p>
        )}
        {task.error && !(pending && taskNotFound) && (
          <div role="alert" className="text-[var(--danger)]">
            {t(taskNotFound ? 'tasks.notFound' : 'tasks.connectionError')}
            <button type="button" onClick={() => task.refresh()}>{t('common.retry')}</button>
          </div>
        )}
        {stopRequest === 'failed' && !terminal && (
          <p role="alert" className="text-[var(--danger)]">{t('tasks.stopUnconfirmed')}</p>
        )}
        <TaskMonitor
          running={!terminal && status !== 'unknown' && (!taskNotFound || pending)}
          progress={progress}
          result={verdict}
          statusLabel={t(`tasks.state.${status}`)}
          onStop={status === 'running' || status === 'finalizing' ? handleStop : undefined}
          stopping={stopRequest === 'pending'}
        />
        {status === 'completed' && !snapshot?.report_url && !snapshot?.html_report_url && (
          <p>{t('tasks.reportUnavailable')}</p>
        )}
        {snapshot?.report_url && (
          <Link
            className="inline-block rounded-[var(--radius-sm)] bg-[var(--accent-fill)] px-4 py-2 text-[var(--text-on-filled)]"
            to={snapshot.report_url}
          >
            {t('tasks.viewReport')}
          </Link>
        )}
        {!snapshot?.report_url && snapshot?.html_report_url && (
          <a className="inline-block rounded-[var(--radius-sm)] bg-[var(--accent-fill)] px-4 py-2 text-[var(--text-on-filled)]" href={snapshot.html_report_url} target="_blank" rel="noreferrer">
            {t('tasks.viewReport')}
          </a>
        )}
      </div>
      <details className="rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)] px-5 py-3">
        <summary className="cursor-pointer text-sm font-semibold">{t('tasks.logs')}</summary>
        {logText ? <LogViewer content={logText} /> : <p className="mt-2 text-sm text-[var(--text-muted)]">{t('tasks.noLogs')}</p>}
      </details>
      <details className="rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)] px-5 py-3">
        <summary className="cursor-pointer text-sm font-semibold">{t('tasks.actualConfig')}</summary>
        <div className="mt-2 space-y-2 text-sm text-[var(--text-muted)]">
          {snapshot?.model && <p className="break-all">{t('eval.modelName')}: {snapshot.model}</p>}
          <p className="flex flex-wrap items-center gap-2 break-all">
            ID: {taskId}
            <button type="button" className="rounded px-2 py-1 text-xs text-[var(--accent)]" aria-label={`${t('tasks.copy')}: ${taskId}`} onClick={() => taskIdCopy.copy(taskId)}>{t(taskIdCopy.copied ? 'tasks.copied' : 'tasks.copy')}</button>
          </p>
          {snapshot?.started_at && (
            <p>{t('tasks.startedAt')}: <time dateTime={snapshot.started_at}>{formatTimestamp(snapshot.started_at, 'seconds')}</time></p>
          )}
          {config ? (
            <dl className="grid max-w-3xl gap-2 sm:grid-cols-2">
              {(Object.keys(CONFIG_LABELS) as (keyof typeof CONFIG_LABELS)[]).map((key) => {
                let value = config[key]
                if (key === 'limit') {
                  if (config.limit_mode === 'all') value = t('eval.all')
                  if (config.limit_mode === 'percent' && typeof value === 'number')
                    value = value.toLocaleString(undefined, { style: 'percent', maximumSignificantDigits: 12 })
                }
                if (value === null || value === undefined) return null
                const label = key === 'api' && typeof value === 'string' && isConnectionApi(value)
                  ? CONNECTION_APIS[value] : String(value)
                return (
                  <div key={key} className="min-w-0 rounded bg-[var(--bg-card2)] px-3 py-2">
                    <dt className="text-xs">{t(CONFIG_LABELS[key])}</dt>
                    <dd className="break-words text-[var(--text)]">{Array.isArray(value) ? value.join(', ') : label}</dd>
                  </div>
                )
              })}
            </dl>
          ) : <p>{t('tasks.configUnavailable')}</p>}
          {snapshot?.report_url && snapshot.html_report_url && (
            <a className="text-[var(--accent)]" href={snapshot.html_report_url} target="_blank" rel="noreferrer">{t('tasks.htmlReport')}</a>
          )}
        </div>
      </details>
    </div>
  )
}
