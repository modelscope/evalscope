import { useEffect, useMemo, useRef, useState } from 'react'
import { Download } from 'lucide-react'
import { cn } from '@/lib/utils'
import { useLocale } from '@/contexts/LocaleContext'
import { useTheme } from '@/contexts/ThemeContext'
import type { MetricSemantics } from '@/domain/metric'
import { buildScoreMatrix, type ComparisonMode } from '@/domain/compare/scoreMatrix'
import { scoreMatrixFilename, scoreMatrixHtml } from './scoreMatrixExport'
import Button from '@/components/ui/Button'
import Badge from '@/components/ui/Badge'
import Select from '@/components/ui/Select'
import SegmentedControl from '@/components/ui/SegmentedControl'
import PlotlyChart from '@/components/charts/PlotlyChart'
import EmptyStateSystem from '@/components/common/EmptyStateSystem'
import { getCompareChartUrl } from '@/api/reports'
import { MODEL_PALETTE, type Translate } from '@/components/compare/compareSlots'

const deltaTextClass = {
  success: 'text-[var(--success)]',
  danger: 'text-[var(--danger)]',
  'text-muted': 'text-[var(--text-muted)]',
}

function downloadHtml(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  try {
    link.href = url
    link.download = filename
    document.body.appendChild(link)
    link.click()
  } finally {
    link.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
}

function RadarExportButton({ url, empty }: { url: string; empty: boolean }) {
  const { t } = useLocale()
  const [status, setStatus] = useState<'idle' | 'pending' | 'empty' | 'error'>('idle')
  const request = useRef<AbortController | null>(null)
  useEffect(() => () => request.current?.abort(), [])

  async function handleExport(): Promise<void> {
    const controller = new AbortController()
    request.current = controller
    const timeout = window.setTimeout(() => controller.abort(), 30000)
    setStatus('pending')
    try {
      const response = await fetch(url, { signal: controller.signal })
      if (response.status === 422) {
        setStatus('empty')
        return
      }
      // An older service may ignore the offline parameter and return the CDN-backed iframe.
      if (!response.ok || !response.headers.get('content-disposition')?.startsWith('attachment')) {
        setStatus('error')
        return
      }
      const blob = await response.blob()
      if (controller.signal.aborted) return
      if (!blob.size || !blob.type.startsWith('text/html')) {
        setStatus('error')
        return
      }
      downloadHtml(blob, 'evalscope-radar.html')
      setStatus('idle')
    } catch {
      setStatus('error')
    } finally {
      window.clearTimeout(timeout)
      request.current = null
    }
  }

  const pending = status === 'pending'
  const message = empty || status === 'empty' ? t('compare.noRadarData')
    : status === 'error' ? t('compare.radarExportFailed') : null
  return (
    <div className="flex flex-wrap items-center gap-2">
      {message && <span role="alert" className="type-body-sm text-[var(--text-muted)]">{message}</span>}
      <Button
        variant="outline"
        size="sm"
        className="pointer-coarse:min-h-11"
        disabled={empty || pending}
        aria-busy={pending}
        onClick={handleExport}
      >
        <Download size={14} aria-hidden="true" />
        {pending ? t('compare.exportingRadar') : t('compare.exportRadar')}
      </Button>
    </div>
  )
}

export default function ScoreMatrixTab({
  rootPath,
  reportNames,
  scoreTableColumns,
  scoreTableData,
  scoreSemantics,
  displayNames,
  displayLabels,
  t,
}: {
  rootPath: string
  reportNames: string[]
  scoreTableColumns: { key: string; label: string }[]
  scoreTableData: Record<string, unknown>[]
  /** Dataset/metric comparison key -> semantics of that primary metric. */
  scoreSemantics: Record<string, MetricSemantics | undefined>
  displayNames: Record<string, string>
  displayLabels: Record<string, string>
  t: Translate
}) {
  const reportKeys = useMemo(() => scoreTableColumns.slice(1).map((c) => c.key), [scoreTableColumns])
  const { locale } = useLocale()
  const { theme } = useTheme()
  const [comparisonMode, setComparisonMode] = useState<ComparisonMode>('baseline')
  const [selectedBaselineReport, setSelectedBaselineReport] = useState(reportKeys[0] ?? '')
  const baselineReport = reportKeys.includes(selectedBaselineReport)
    ? selectedBaselineReport
    : reportKeys[0] ?? ''

  const matrix = useMemo(() => buildScoreMatrix({
    data: scoreTableData, reportKeys, scoreSemantics, displayNames, displayLabels,
    mode: comparisonMode, baseline: baselineReport, baselineLabel: t('compare.baseline'),
  }), [scoreTableData, reportKeys, scoreSemantics, displayNames, displayLabels, comparisonMode, baselineReport, t])

  const isMatrixEmpty = matrix.columns.length === 0 || matrix.rows.length === 0
  const radarUrl = getCompareChartUrl(rootPath, reportNames, 'radar')
  const exportUrl = `${radarUrl}&offline=1&theme=${theme}&lang=${locale}`

  function handleExport(): void {
    if (isMatrixEmpty) return
    const date = new Date()
    const html = scoreMatrixHtml(matrix, locale, theme, date, t)
    downloadHtml(new Blob([html], { type: 'text/html;charset=utf-8' }), scoreMatrixFilename(date))
  }

  return (
    <div className="flex min-w-0 flex-col gap-4">
      <div className="overflow-hidden rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)] shadow-[var(--shadow-sm)]">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border)] px-4 py-3">
          <h3 className="type-title-md">{t('multi.modelScores')}</h3>
          <div className="flex min-w-0 flex-1 flex-wrap items-end justify-end gap-x-4 gap-y-3 max-lg:basis-full max-lg:justify-start">
            <div className="flex min-w-0 flex-wrap items-center gap-2">
              <span className="text-sm font-medium text-[var(--text-muted)]">
                {t('compare.baselineMode')}
              </span>
              <SegmentedControl
                options={[
                  { value: 'absolute', label: t('compare.absoluteScores') },
                  { value: 'baseline', label: t('compare.vsBaseline') },
                ]}
                value={comparisonMode}
                onChange={setComparisonMode}
                ariaLabel={t('compare.baselineMode')}
                className="min-w-0 max-w-full overflow-x-auto [&>button]:shrink-0"
              />
            </div>
            <div
              className={cn(
                'w-full min-w-0 max-w-[320px] transition-opacity duration-[var(--transition)] sm:flex-1 sm:basis-48 [&_label]:sr-only',
                comparisonMode === 'baseline' ? 'opacity-100' : 'opacity-40',
              )}
            >
              <Select
                disabled={comparisonMode !== 'baseline'}
                label={t('compare.baseline')}
                options={reportKeys.map((report) => ({
                  value: report,
                  label: displayNames[report] ?? displayLabels[report] ?? report,
                }))}
                value={baselineReport}
                onChange={setSelectedBaselineReport}
              />
            </div>
            <Button variant="outline" size="sm" className="shrink-0" disabled={isMatrixEmpty} onClick={handleExport}>
              <Download size={14} />
              {t('compare.exportHtml')}
            </Button>
          </div>
        </div>

        {scoreTableData.length === 0 ? (
          <EmptyStateSystem reason="no-data" context={{ view: 'compare' }} />
        ) : (
          <div className="relative overflow-x-auto">
            <table className="w-full border-collapse text-sm">
              <colgroup>
                <col style={{ width: 'clamp(144px, 30%, 288px)' }} />
                {matrix.columns.map(column => (
                  <col key={column.key} style={{ minWidth: 120 }} />
                ))}
              </colgroup>
              <thead className="bg-[var(--bg-card2)]">
                <tr className="border-b border-[var(--border)]">
                  <th className="sm:sticky sm:left-0 sm:z-10 min-w-44 max-w-48 sm:min-w-56 sm:max-w-72 border-r border-[var(--border)] bg-[var(--bg-card2)] px-4 py-2.5 text-left type-table-xs">
                    {t('compare.model')}
                  </th>
                  {matrix.columns.map(column => (
                    <th
                      key={column.key}
                      title={column.title}
                      className="min-w-[120px] border-l border-[var(--border)] px-3 py-2 text-center type-table-xs !normal-case whitespace-nowrap first:border-l-0"
                    >
                      <span className="flex flex-col items-center justify-center gap-0.5">
                        <span>{column.dataset}</span>
                        <span className="text-[var(--text-dim)]">
                          {column.metric}
                          {column.hintKey && <span className="sr-only" aria-label={t(column.hintKey)} />}
                        </span>
                      </span>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {matrix.rows.map((row, index) => (
                  <tr key={row.key} className="border-b border-[var(--border)] last:border-b-0 hover:bg-[var(--bg-card2)] transition-colors">
                    <td className="sm:sticky sm:left-0 sm:z-10 min-w-44 max-w-48 sm:min-w-56 sm:max-w-72 border-r border-[var(--border)] bg-[var(--bg-card)] px-4 py-1 text-xs font-medium">
                      <div className="flex min-h-14 items-center gap-2 max-sm:flex-wrap max-sm:gap-y-0.5">
                        {index < MODEL_PALETTE.length ? (
                          <span className="inline-block size-2.5 shrink-0 rounded-full" style={{ backgroundColor: MODEL_PALETTE[index].dot }} />
                        ) : (
                          <span className="min-w-5 shrink-0 rounded-[var(--radius-xs)] bg-[var(--bg-deep)] px-1 py-0.5 text-center text-xs tabular-nums text-[var(--text-muted)]">
                            {index + 1}
                          </span>
                        )}
                        <div className="min-w-0 flex-1 space-y-0.5 max-sm:basis-[80%]">
                          <span className="block text-[13px] font-semibold [overflow-wrap:anywhere]" title={row.title}>
                            {row.label}
                          </span>
                          {row.record && (
                            <span className="block text-xs font-normal tabular-nums text-[var(--text-muted)]" title={t('compare.recordHint')}>
                              {t('compare.record', row.record)}
                            </span>
                          )}
                        </div>
                        {row.isBaseline && (
                          <Badge variant="default" className="ml-auto shrink-0 max-sm:ml-4">{t('compare.baseline')}</Badge>
                        )}
                      </div>
                    </td>
                    {row.cells.map((cell, columnIndex) => (
                      <td
                        key={matrix.columns[columnIndex].key}
                        className="min-w-[120px] border-l border-[var(--border)] p-0 text-center transition-colors duration-[var(--transition)]"
                        style={cell.style}
                      >
                        <div className="flex min-h-12 flex-col items-center justify-center px-3 py-1 tabular-nums">
                          <span className={cell.isMissing ? 'text-[var(--text-muted)]' : 'text-sm font-semibold text-[var(--text)]'}>
                            {cell.best && (
                              <span
                                title={t('compare.best')}
                                aria-label={t('compare.best')}
                                role="img"
                                className="mr-1.5 inline-block size-2 rounded-full bg-[var(--accent)] align-middle"
                              />
                            )}
                            {cell.primary}
                          </span>
                          {cell.delta && (
                            <span className={cn('mt-0.5 text-xs font-medium', deltaTextClass[cell.delta.tone])}>
                              {cell.delta.text}
                            </span>
                          )}
                        </div>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
      <PlotlyChart
        src={radarUrl}
        action={<RadarExportButton key={exportUrl} url={exportUrl} empty={isMatrixEmpty} />}
        fallbackTable={{
          columns: ['dataset', 'metric', ...reportKeys],
          rows: scoreTableData,
          scoreColumns: reportKeys,
          semantics: undefined,
        }}
        height={320}
        title={t('multi.modelRadar')}
      />
    </div>
  )
}
