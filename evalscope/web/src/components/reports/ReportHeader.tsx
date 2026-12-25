import { useNavigate } from 'react-router-dom'
import { Download, ExternalLink, ArrowLeft } from 'lucide-react'
import { useLocale } from '@/contexts/LocaleContext'
import Button from '@/components/ui/Button'

interface Props {
  modelName: string
  datasetCount: number
  totalSamples: number
  htmlReportUrl: string
  reportsUrl: string
  onExportHtml?: () => void
  exportDisabled?: boolean
}

export default function ReportHeader({
  modelName,
  datasetCount,
  totalSamples,
  htmlReportUrl,
  reportsUrl,
  onExportHtml,
  exportDisabled = false,
}: Props) {
  const { t } = useLocale()
  const navigate = useNavigate()
  return (
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div className="flex min-w-0 flex-wrap items-baseline gap-x-4 gap-y-1">
        <h1 className="type-display-xl min-w-0 break-words max-sm:text-xl">{modelName}</h1>
        <p className="text-sm text-[var(--text-muted)]">
          {t('reportDetail.datasetCount', { count: datasetCount })} ·{' '}
          {t('diagnosis.sampleCount', { count: totalSamples })}
        </p>
      </div>
      <div className="flex flex-wrap items-center gap-1 sm:gap-2">
        {onExportHtml && (
          <Button
            variant="outline"
            size="sm"
            onClick={onExportHtml}
            disabled={exportDisabled}
          >
            <Download size={14} />
            {t('reportDetail.exportHtml')}
          </Button>
        )}
        <Button
          variant="outline"
          size="sm"
          onClick={() => window.open(`/viewer?url=${encodeURIComponent(htmlReportUrl)}`, '_blank')}
        >
          <ExternalLink size={14} />
          {t('reportDetail.viewHtml')}
        </Button>
        <Button variant="ghost" size="sm" onClick={() => navigate(reportsUrl)}>
          <ArrowLeft size={14} />
          {t('reportDetail.backToReports')}
        </Button>
      </div>
    </div>
  )
}
