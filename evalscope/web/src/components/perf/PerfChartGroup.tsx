import Skeleton from '@/components/ui/Skeleton'
import PlotlyChart from '@/components/charts/PlotlyChart'
import type { DataTableModel } from '@/components/common/DataTableFallback'
import { CHART_TITLES } from '@/domain/perf/charts'

interface PerfChartGroupProps {
  title: string
  charts: readonly string[]
  fallbackTable: DataTableModel | ((chart: string) => DataTableModel)
  getChartUrl: (chart: string) => string
  loading?: boolean
}

export default function PerfChartGroup({
  title,
  charts,
  fallbackTable,
  getChartUrl,
  loading = false,
}: PerfChartGroupProps) {
  return (
    <section className="min-w-0 space-y-3">
      <h2 className="type-title-md">{title}</h2>
      {loading ? (
        <Skeleton width="100%" height={300} />
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {charts.map((chart) => (
            <PlotlyChart
              key={chart}
              src={getChartUrl(chart)}
              fallbackTable={typeof fallbackTable === 'function' ? fallbackTable(chart) : fallbackTable}
              title={CHART_TITLES[chart]}
              height={340}
            />
          ))}
        </div>
      )}
    </section>
  )
}
