import type { EvalInvokeResponse } from '@/api/types'
import Badge from '@/components/ui/Badge'
import Button from '@/components/ui/Button'
import { useLocale } from '@/contexts/LocaleContext'
import { CheckCircle2, XCircle, Loader2, Square, OctagonX } from 'lucide-react'

interface Props {
  running: boolean
  progress: number | null
  result: EvalInvokeResponse | null
  onStop?: () => void
  stopping?: boolean
  statusLabel?: string
}

export default function TaskMonitor({
  running, progress, result, onStop, stopping, statusLabel,
}: Props) {
  const { t } = useLocale()
  const percent = progress === null ? null : Math.max(0, Math.min(progress, 100))

  return (
    <div className="space-y-4">
      {/* Status */}
      <div role="status" className="flex items-center gap-2 text-sm">
        {running && (
          <>
            <Loader2 size={16} className="animate-spin text-[var(--accent)]" />
            <Badge variant="warning">
              {statusLabel ?? t(progress === null ? 'tasks.state.preparing' : 'tasks.state.running')}
              {percent !== null && ` ${Math.round(percent)}%`}
            </Badge>
          </>
        )}
        {!running && result?.status === 'stopped' && (
          <>
            <OctagonX size={16} className="text-[var(--yellow)]" />
            <Badge variant="warning">{t('tasks.state.stopped')}</Badge>
          </>
        )}
        {!running && result?.status === 'error' && (
          <>
            <XCircle size={16} className="text-[var(--danger)]" />
            <Badge variant="danger">{result.error}</Badge>
          </>
        )}
        {!running && result && result.status !== 'error' && result.status !== 'stopped' && (
          <>
            <CheckCircle2 size={16} className="text-[var(--green)]" />
            <Badge variant="success">{t('tasks.state.completed')}</Badge>
          </>
        )}
      </div>

      {/* Progress bar */}
      {percent !== null && (running || result?.status === 'completed') && (
        <div className="h-1.5 rounded-full overflow-hidden" style={{ background: 'var(--bg-deep)' }}>
          <div
            role="progressbar"
            aria-label={statusLabel ?? t('tasks.state.running')}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={percent}
            style={{
              width: `${percent}%`,
              background: 'var(--accent)',
            }}
            className="h-full rounded-full transition-all duration-500"
          />
        </div>
      )}

      {/* Stop button */}
      {running && onStop && (
        <Button
          variant="outline"
          size="sm"
          onClick={onStop}
          disabled={stopping}
          className="text-[var(--danger)] border-[var(--danger)] hover:bg-[var(--danger-bg)]"
        >
          <Square size={14} />
          {t(stopping ? 'tasks.stopping' : 'common.stop')}
        </Button>
      )}

    </div>
  )
}
