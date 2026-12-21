import { ExternalLink } from 'lucide-react'
import { getPredictions, getSampleDiagnoses, type DiagnosisFilters } from '@/api/reports'
import type { SampleKey } from '@/api/types'
import type { ReportMetric } from '@/domain/report/primaryMetrics'
import { useAsyncResource } from '@/hooks/useAsyncResource'
import { useLocale } from '@/contexts/LocaleContext'
import SampleNavigator from './SampleNavigator'
import ChatView from '@/components/chat/ChatView'
import ErrorAlert from '@/components/ui/ErrorAlert'
import Skeleton from '@/components/ui/Skeleton'

interface Props {
  rootPath: string
  reportName: string
  datasetName: string
  filters: DiagnosisFilters
  metrics?: ReportMetric[]
  focusStep?: number
  position: number
  expectedSample?: SampleKey
  onPositionChange: (position: number) => void
  onSamples: (filters: DiagnosisFilters, sample?: SampleKey, step?: number, position?: number) => void
}

/** Browse one issue's complete sample set, including identities from other subsets. */
export default function DiagnosisSamplePanel({
  rootPath,
  reportName,
  datasetName,
  filters,
  metrics,
  focusStep,
  position,
  expectedSample,
  onPositionChange,
  onSamples,
}: Props) {
  const { t } = useLocale()
  const page = Math.floor(position / 200) + 1
  const query = JSON.stringify(filters)
  const samples = useAsyncResource(
    async (signal) => ({
      page, query,
      response: await getSampleDiagnoses(rootPath, reportName, datasetName, filters, page, signal),
    }),
    [rootPath, reportName, datasetName, query, page],
  )
  const data = samples.data?.page === page && samples.data.query === query ? samples.data.response : undefined
  const located = data?.status === 'ready' ? data.items[position % 200] : undefined
  const moved = data?.status === 'ready' && expectedSample &&
    (located?.key.subset !== expectedSample.subset || located?.key.index !== expectedSample.index)
  const sample = moved ? undefined : located
  const key = (moved ? expectedSample : sample?.key) ?? (data?.status === 'ready' && filters.subset_name && filters.index !== undefined
    ? { subset: filters.subset_name, index: filters.index } : undefined)
  const identity = key ? JSON.stringify(key) : ''
  const prediction = useAsyncResource(
    async (signal) => ({
      identity,
      response: await getPredictions(rootPath, reportName, datasetName, key!.subset, signal, key!.index),
    }),
    [rootPath, reportName, datasetName, identity],
    { enabled: Boolean(key) },
  )
  const row =
    prediction.data?.identity === identity
      ? prediction.data.response.predictions.find((row) => row.Index === String(key?.index))
      : undefined
  const current = moved ? 1 : key ? position + 1 : 0
  const total = moved ? 1 : data?.total || Number(Boolean(key))
  return (
    <aside
      aria-label={t('diagnosis.samplePanel')}
      className="[--sample-reader-height:max(28rem,calc(100vh-330px))] min-w-0 overflow-hidden rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)]"
    >
      <header className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-[var(--border)] bg-[var(--bg-card2)] px-3 py-2 text-[13px]">
        <span className="min-w-0 flex-1 basis-32 break-all text-sm font-semibold">{key ? `${key.subset} · ${t('diagnosis.sampleLink', { index: key.index })}` : '—'}</span>
        <SampleNavigator page={current} total={total} disabled={!key || samples.loading || Boolean(moved)}
          onPageChange={page => onPositionChange(page - 1)} className="gap-2">
          <span className="tabular-nums">{data ? `${current} / ${total}` : '—'}</span>
        </SampleNavigator>
        {key && (
          <button
            type="button"
            onClick={() => onSamples(moved ? {} : filters, key, focusStep, !moved && filters.index === undefined ? position : undefined)}
            className="inline-flex items-center gap-1.5 py-1 font-medium text-[var(--accent)] hover:underline"
          >
            {t('diagnosis.openSample')}<ExternalLink size={14} />
          </button>
        )}
      </header>
      <div className="px-2 sm:px-3">
        {samples.error || prediction.error ? (
          <ErrorAlert>{samples.error || prediction.error}</ErrorAlert>
        ) : samples.loading ||
          prediction.loading ||
          (key && prediction.data?.identity !== identity && !prediction.error) ? (
          <Skeleton lines={6} />
        ) : data?.status !== 'ready' ? (
          <p className="p-3 text-sm">{t('diagnosis.stale')}</p>
        ) : !key || !row ? (
          <p className="p-3 text-sm">{t('diagnosis.noSamples')}</p>
        ) : (
          <ChatView key={identity} prediction={row} diagnosis={sample} metrics={metrics} focusEvidence focusStep={focusStep} navigation="toolbar" />
        )}
      </div>
    </aside>
  )
}
