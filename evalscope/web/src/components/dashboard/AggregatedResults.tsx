import { Fragment, useState } from 'react'
import { ChevronDown, ChevronRight, ChevronUp, ExternalLink, FileText, Gauge } from 'lucide-react'
import { useLocale } from '@/contexts/LocaleContext'
import {
  formatDifference,
  formatMetric,
  formatMetricLabel,
  getBoundedQualityRatio,
  getComparisonVerdict,
} from '@/domain/metric'
import { scoreColor } from '@/utils/colorScale'
import MetricTrend from '@/components/charts/MetricTrend'
import Button from '@/components/ui/Button'
import SelectionCheckbox from '@/components/ui/SelectionCheckbox'
import { cellKey } from '@/domain/report/runAggregation'
import type { AggregatedRow, CellPoint } from '@/domain/report/runAggregation'

/**
 * Results grouped by what they measure, with each group's history behind a disclosure.
 *
 * One row is a model measured by one metric on one benchmark, not a run. Repeating a benchmark
 * produces many runs describing a single thing -- this project's own output directory holds a pair
 * measured 70 times -- and listing them flat renders 70 near-identical rows. Collapsed into a row
 * with its shape and its statistics, the same data answers a question the flat list could not:
 * whether the number can be trusted yet.
 *
 * Nothing here labels a result as good, bad or broken. The statistics are plain quantities, and the
 * default order is the one the reader can verify at a glance -- most recent first -- rather than a
 * ranking the page invented.
 */

/**
 * Column the table can be ordered by.
 *
 * `Latest` is deliberately not among them. Every row carries its own metric and its own scale, so
 * ordering the table by raw latest value would rank a 0.12 req/s throughput against a 0.95 accuracy
 * -- a comparison this module refuses to make anywhere else (see `runAggregation`: comparison stays
 * inside a cell). The four keys here are all scale-free.
 */
export type SortKey = 'model' | 'benchmark' | 'runs' | 'lastRun'

export interface SortState {
  key: SortKey
  descending: boolean
}

/** Whether a column reads better descending on its first click. */
const DESCENDING_FIRST: Record<SortKey, boolean> = {
  model: false,
  benchmark: false,
  runs: true,
  lastRun: true,
}

/**
 * Rows rendered up front, and added per click of "show more".
 *
 * A row here is one model x benchmark x metric combination, not a run, so a modest fleet of models
 * and benchmarks already produces more rows than a browser should mount as table DOM on first paint.
 * The cap keeps the initial render cheap without hiding data behind a second fetch -- everything is
 * already in `rows`, this only staggers how much of it becomes DOM at once.
 */
const INITIAL_ROW_LIMIT = 100
const ROW_LIMIT_STEP = 100

/** Field columns stay on one line and clip within the responsive widths defined by the colgroup. */
const FIELD_COLUMN = 'overflow-hidden whitespace-nowrap'

/**
 * Horizontal padding shared by every cell, which is what makes the gutters even.
 *
 * Every column carries the same padding, so the gutter between two columns is twice this -- 40px --
 * and the same everywhere. That is as even as a table gets: a column is as wide as its *widest*
 * cell, so a row whose text is shorter than that shows the column's leftover on top of the gutter --
 * with `omni_doc_bench` setting the Benchmark column's width, the `iquiz` row reads about 80px wider
 * there than the rest. Closing that would mean capping the column and wrapping the long name, which
 * costs a taller row. This is the one knob for how airy the row reads.
 */
const CELL_PADDING = 'px-2 xl:px-3'

/**
 * Type of a field value, applied to all seven of them.
 *
 * One size for the whole row: the identifying text and the figures are all things the reader came
 * for, so ranking them by size only made the row look unsettled. The numeric columns add
 * `tabular-nums` on top of this so digits stay column-aligned down the table -- the same
 * pairing the statistics panel below already uses.
 */
const FIELD_TYPE = 'type-body-sm'

interface AggregatedResultsProps {
  rows: AggregatedRow[]
  /** Opens the run behind a given point. */
  onOpenRun: (row: AggregatedRow, point: CellPoint) => void
  sort?: SortState
  onSortChange?: (sort: SortState) => void
  selectedReports?: string[]
  onToggleReport?: (ref: string) => void
}

function lastRunAt(row: AggregatedRow): string {
  return row.cell.history[row.cell.history.length - 1]?.timestamp ?? ''
}

function formatShortTime(timestamp: string, todayLabel?: string): string {
  if (!timestamp) return ''
  const value = new Date(timestamp)
  if (todayLabel && value.toDateString() === new Date().toDateString()) {
    return `${todayLabel}, ${timestamp.slice(11, 16)}`
  }
  return timestamp.replace('T', ' ').slice(5, 16)
}

/** Order two rows by one column, ascending; the caller flips it. */
function compareBy(key: SortKey, a: AggregatedRow, b: AggregatedRow): number {
  switch (key) {
    case 'model':
      return a.cell.model.localeCompare(b.cell.model) || a.cell.benchmark.localeCompare(b.cell.benchmark)
    case 'benchmark':
      return a.cell.benchmark.localeCompare(b.cell.benchmark) || a.cell.model.localeCompare(b.cell.model)
    case 'runs':
      return a.stats.runs - b.stats.runs || a.cell.model.localeCompare(b.cell.model)
    case 'lastRun':
      return lastRunAt(a).localeCompare(lastRunAt(b)) || a.cell.model.localeCompare(b.cell.model)
  }
}

function latestDelta(row: AggregatedRow): number | null {
  const history = row.cell.history
  if (history.length < 2) return null
  const latest = history[history.length - 1]
  const previous = history
    .slice(0, -1)
    .reverse()
    .find((point) => point.score !== latest.score)
  return previous ? latest.score - previous.score : null
}

function formatSignedDifference(value: number, row: AggregatedRow): string {
  const formatted = formatDifference(value, row.cell.semantics).primary
  return value > 0 ? `+${formatted}` : formatted
}

export default function AggregatedResults({
  rows,
  onOpenRun,
  sort: controlledSort,
  onSortChange,
  selectedReports,
  onToggleReport,
}: AggregatedResultsProps) {
  const { t } = useLocale()
  // Time order by default: it is the one ordering the reader can confirm from the column itself.
  const [internalSort, setInternalSort] = useState<SortState>({ key: 'lastRun', descending: true })
  const [expanded, setExpanded] = useState<string | null>(null)
  const sort = controlledSort ?? internalSort

  const sorted = [...rows].sort((a, b) => (sort.descending ? -1 : 1) * compareBy(sort.key, a, b))

  // A fresh row set (new filter, search or root) starts back at the cap rather than carrying over
  // however far a previous, unrelated result set had been expanded to. Reset during render rather
  // than in an effect, so the first paint of a new `rows` identity never mounts the stale overflow.
  const [rowLimit, setRowLimit] = useState(INITIAL_ROW_LIMIT)
  const [rowsForLimit, setRowsForLimit] = useState(rows)
  if (rows !== rowsForLimit) {
    setRowsForLimit(rows)
    setRowLimit(INITIAL_ROW_LIMIT)
  }
  const visible = sorted.slice(0, rowLimit)
  const hiddenCount = sorted.length - visible.length

  const toggleSort = (key: SortKey) => {
    const next =
      sort.key === key
        ? { key, descending: !sort.descending }
        : { key, descending: DESCENDING_FIRST[key] }
    if (onSortChange) {
      onSortChange(next)
      return
    }
    setInternalSort(next)
  }

  const header = (key: SortKey, label: string, className: string) => (
    <th
      scope="col"
      aria-sort={sort.key === key ? (sort.descending ? 'descending' : 'ascending') : 'none'}
      className={className}
    >
      <button
        type="button"
        onClick={() => toggleSort(key)}
        title={t('dashboard.sortBy', { column: label })}
        className="inline-flex items-center gap-1 font-semibold text-inherit transition-colors hover:text-[var(--text)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
      >
        {label}
        {sort.key === key
          ? (sort.descending ? <ChevronDown size={12} /> : <ChevronUp size={12} />)
          // A placeholder keeps the label from shifting sideways when the sort moves to it.
          : <span className="w-3" aria-hidden="true" />}
      </button>
    </th>
  )

  return (
    <div className="overflow-x-auto rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)]">
      <table className="w-full table-fixed">
        <colgroup>
          <col className="w-10 lg:w-12" />
          <col />
          <col />
          <col className="hidden sm:table-column sm:w-[17%] lg:w-[13%]" />
          <col className="w-24 lg:w-[10%]" />
          <col className="hidden md:table-column md:w-[11%] lg:w-[10%]" />
          <col className="hidden sm:table-column sm:w-[14%]" />
          <col className="hidden md:table-column md:w-[9%] lg:w-[7%]" />
          <col className="hidden lg:table-column lg:w-[12%]" />
        </colgroup>
        <thead className="bg-[var(--bg-card2)]">
          <tr className="border-b border-[var(--border)] text-left type-body-xs text-[var(--text-muted)]">
            <th scope="col" className={`w-8 ${CELL_PADDING} py-2.5`} />
            {header('model', t('dashboard.model'), `${CELL_PADDING} py-2.5 ${FIELD_COLUMN}`)}
            {header('benchmark', t('dashboard.benchmark'), `${CELL_PADDING} py-2.5 ${FIELD_COLUMN}`)}
            <th scope="col" className={`hidden sm:table-cell ${CELL_PADDING} py-2.5 font-semibold ${FIELD_COLUMN}`}>
              {t('reportDetail.metric')}
            </th>
            <th scope="col" className={`${CELL_PADDING} py-2.5 text-right font-semibold ${FIELD_COLUMN}`}>
              {t('dashboard.latest')}
            </th>
            <th scope="col" className={`hidden ${CELL_PADDING} py-2.5 text-right font-semibold md:table-cell ${FIELD_COLUMN}`}>
              {t('dashboard.change')}
            </th>
            <th scope="col" className={`hidden ${CELL_PADDING} py-2.5 font-semibold sm:table-cell ${FIELD_COLUMN}`}>
              {t('dashboard.trend')}
            </th>
            {header('runs', t('dashboard.runsCol'), `hidden ${CELL_PADDING} py-2.5 text-right md:table-cell ${FIELD_COLUMN}`)}
            {header('lastRun', t('dashboard.lastRun'), `hidden ${CELL_PADDING} py-2.5 text-right lg:table-cell ${FIELD_COLUMN}`)}
          </tr>
        </thead>
        <tbody className="divide-y divide-[var(--border)]">
          {visible.map((row) => {
            const key = cellKey(row.cell)
            const isOpen = expanded === key
            const { cell, stats } = row
            const quality = getBoundedQualityRatio(stats.latest, cell.semantics)
            const latest = formatMetric(stats.latest, cell.semantics)
            const label = formatMetricLabel(cell.metricName, cell.semantics)
            const delta = latestDelta(row)
            const verdict = delta == null ? 'incomparable' : getComparisonVerdict(delta, cell.semantics)
            const toggle = () => setExpanded(isOpen ? null : key)

            return (
              <Fragment key={key}>
                {/* The whole row is clickable, not just the chevron: the row is what the reader aims
                    at, and a 28px target at the far right of a wide table is the hardest part of it
                    to hit. The chevron stays a real button so the disclosure keeps a focusable,
                    labelled control -- `role="button"` on the `tr` would have bought the same click
                    area by destroying the row/cell semantics a table is read through. */}
                <tr
                  onClick={toggle}
                  className={[
                    'cursor-pointer transition-colors',
                    isOpen ? 'bg-[var(--accent-dim)]' : 'hover:bg-[var(--bg-card2)]',
                  ].join(' ')}
                >
                  <td className={`${CELL_PADDING} py-2`}>
                    <button
                      type="button"
                      onClick={(event) => {
                        // The row handler already toggles; without this the two cancel out.
                        event.stopPropagation()
                        toggle()
                      }}
                      aria-expanded={isOpen}
                      aria-label={t(isOpen ? 'dashboard.collapseRow' : 'dashboard.expandRow')}
                      className="flex h-7 w-7 items-center justify-center rounded-[var(--radius-sm)] text-[var(--text-muted)] transition-colors hover:text-[var(--text)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
                    >
                      {isOpen ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
                    </button>
                  </td>
                  <td className={`${CELL_PADDING} py-2 ${FIELD_COLUMN}`}>
                    <span className="flex min-w-0 items-center gap-1.5">
                      <span className="shrink-0 text-[var(--text-dim)]" title={t(`dashboard.filter_${cell.kind}`)}>
                        {cell.kind === 'eval' ? <FileText size={13} /> : <Gauge size={13} />}
                      </span>
                      <span className={`${FIELD_TYPE} min-w-0 sm:truncate max-sm:whitespace-normal max-sm:break-words text-[var(--text)]`} title={cell.model}>{cell.model}</span>
                    </span>
                  </td>
                  <td className={`${CELL_PADDING} py-2 ${FIELD_COLUMN}`}>
                    <span className={`block sm:truncate max-sm:whitespace-normal max-sm:break-words ${FIELD_TYPE} font-semibold text-[var(--text)]`} title={cell.benchmark}>
                      {cell.benchmarkLabel || cell.benchmark}
                    </span>
                    <span className="block truncate text-xs text-[var(--text-muted)] sm:hidden">{label}</span>
                  </td>
                  <td className={`hidden sm:table-cell ${CELL_PADDING} py-2 ${FIELD_TYPE} text-[var(--text-muted)] ${FIELD_COLUMN}`}>
                    <span className="block truncate" title={cell.metricName}>{label}</span>
                  </td>
                  <td
                    className={`${CELL_PADDING} py-2 text-right ${FIELD_TYPE} font-semibold tabular-nums ${FIELD_COLUMN}`}
                    style={{ color: quality == null ? 'var(--text)' : scoreColor(quality) }}
                  >
                    {latest.primary}
                  </td>
                  <td
                    className={`hidden ${CELL_PADDING} py-2 text-right ${FIELD_TYPE} tabular-nums md:table-cell ${FIELD_COLUMN}`}
                    style={{
                      color:
                        verdict === 'better'
                          ? 'var(--success)'
                          : verdict === 'worse'
                            ? 'var(--danger)'
                            : 'var(--text-muted)',
                    }}
                  >
                    {delta == null ? '—' : formatSignedDifference(delta, row)}
                  </td>
                  <td className={`hidden ${CELL_PADDING} py-2 sm:table-cell ${FIELD_COLUMN}`}>
                    <MetricTrend
                      history={cell.history}
                      semantics={cell.semantics}
                      label={t('dashboard.trendLabel', { metric: label, runs: stats.runs })}
                    />
                  </td>
                  <td className={`hidden ${CELL_PADDING} py-2 text-right ${FIELD_TYPE} tabular-nums text-[var(--text-muted)] md:table-cell ${FIELD_COLUMN}`}>
                    {stats.runs}
                  </td>
                  <td className={`hidden ${CELL_PADDING} py-2 text-right ${FIELD_TYPE} tabular-nums text-[var(--text-muted)] lg:table-cell ${FIELD_COLUMN}`}>
                    {formatShortTime(lastRunAt(row), t('dashboard.today'))}
                  </td>
                </tr>

                {isOpen && (
                  <tr className="bg-[var(--bg-card2)]">
                    <td colSpan={9} className="px-4 pb-4 pt-1">
                      <StatsPanel
                        row={row}
                        onOpenRun={onOpenRun}
                        selectedReports={selectedReports}
                        onToggleReport={onToggleReport}
                      />
                    </td>
                  </tr>
                )}
              </Fragment>
            )
          })}
        </tbody>
      </table>

      {hiddenCount > 0 && (
        <div className="border-t border-[var(--border)] px-4 py-2.5 text-center">
          <button
            type="button"
            onClick={() => setRowLimit((limit) => limit + ROW_LIMIT_STEP)}
            className="type-body-xs font-medium text-[var(--accent)] transition-colors hover:text-[var(--accent-dark)]"
          >
            {t('dashboard.showMoreRows', { n: Math.min(hiddenCount, ROW_LIMIT_STEP), total: sorted.length })}
          </button>
        </div>
      )}
    </div>
  )
}

/** Width the history panel holds, so the statistics beside it never reflow with the run count. */
const TREND_PANEL_WIDTH = 'lg:w-[48%]'

/**
 * Full statistics for one cell, shown when its row is expanded.
 *
 * The history keeps a fixed width and scrolls sideways when it outgrows it. Letting it stretch
 * instead would make the panel's whole layout a function of how many times a benchmark happened to
 * be re-run, so opening two rows would give two different-looking panels.
 */
function StatsPanel({
  row,
  onOpenRun,
  selectedReports,
  onToggleReport,
}: {
  row: AggregatedRow
  onOpenRun: (row: AggregatedRow, point: CellPoint) => void
  selectedReports?: string[]
  onToggleReport?: (ref: string) => void
}) {
  const { t } = useLocale()
  const { cell, stats } = row
  // Off-scale values are shown as recorded, with no conversion applied on top of them.
  const value = (score: number) =>
    stats.outOfRange ? formatMetric(score, null).primary : formatMetric(score, cell.semantics).primary
  // A spread is a difference, so a percent metric reports it in points rather than claiming a gap
  // between 50% and 100% is "50%" of anything. When the series holds values from outside the
  // declared range the scale demonstrably does not apply to it, and a point conversion would be as
  // unfounded as a percentage: it stays a plain quantity.
  const difference = (score: number) =>
    stats.outOfRange ? formatMetric(score, null).primary : formatDifference(score, cell.semantics).primary

  const figures: { label: string; text: string }[] = [
    { label: t('dashboard.statLatest'), text: value(stats.latest) },
    { label: t('dashboard.statMean'), text: value(stats.mean) },
    { label: t('dashboard.statRange'), text: `${value(stats.min)} – ${value(stats.max)}` },
    { label: t('dashboard.statSpread'), text: stats.runs > 1 ? difference(stats.spread) : '—' },
    { label: t('dashboard.statStddev'), text: stats.runs > 1 ? difference(stats.stddev) : '—' },
    { label: t('dashboard.statRuns'), text: String(stats.runs) },
  ]
  const latestPoint = cell.history[cell.history.length - 1]

  return (
    <div className="flex flex-col gap-4 rounded-[var(--radius-sm)] border border-[var(--border)] bg-[var(--bg-card)] p-4 lg:flex-row lg:items-center lg:gap-8">
      <div className={`w-full shrink-0 ${TREND_PANEL_WIDTH}`}>
        {stats.runs > 1 ? (
          <div className="overflow-x-auto">
            <MetricTrend
              history={cell.history}
              semantics={cell.semantics}
              variant="detail"
              onSelect={(point) => onOpenRun(row, point)}
              label={t('dashboard.trendDetailLabel')}
            />
          </div>
        ) : (
          <p className="py-3 type-body-xs text-[var(--text-muted)]">
            {t('dashboard.singleRunHint')}
          </p>
        )}
        {cell.kind === 'eval' && onToggleReport && (
          <div
            role="group"
            aria-label={t('dashboard.selectRuns')}
            className="mt-3 max-h-56 overflow-y-auto divide-y divide-[var(--border)]"
          >
            {[...cell.history].reverse().map((point) => (
              <div key={point.runId} className="flex items-center gap-2 type-body-xs">
                <SelectionCheckbox
                  checked={selectedReports?.includes(point.runId) ?? false}
                  label={t('dashboard.selectRun', { ref: point.runId })}
                  onClick={() => onToggleReport(point.runId)}
                />
                <button
                  type="button"
                  onClick={() => onOpenRun(row, point)}
                  title={point.runId}
                  className="flex min-w-0 flex-1 items-center justify-between gap-3 py-2 text-[var(--text-muted)] hover:text-[var(--accent)]"
                >
                  <span className="truncate">{point.timestamp || point.runId}</span>
                  <span className="tabular-nums">{value(point.score)}</span>
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="min-w-0 flex-1">
        {/* Each figure names itself. An earlier pass replaced these labels with bare glyphs -- a sigma
            for the mean, a wave for the standard deviation -- which only works for a reader who
            already knows which statistic is which, and that reader did not need the panel. */}
        <dl className="grid grid-cols-2 gap-x-8 gap-y-3 sm:grid-cols-3">
          {figures.map((figure) => (
            <div key={figure.label} className="flex flex-col gap-0.5">
              <dt className="type-body-xs text-[var(--text-muted)]">{figure.label}</dt>
              <dd className="type-body-sm tabular-nums text-[var(--text)]">{figure.text}</dd>
            </div>
          ))}
        </dl>

        {stats.outOfRange && (
          <p className="mt-3 max-w-prose type-body-xs text-[var(--text-muted)]">{t('dashboard.outOfRangeHint')}</p>
        )}

        {latestPoint && (
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="mt-4"
            onClick={() => onOpenRun(row, latestPoint)}
          >
            {t('dashboard.openLatestRun')}
            <ExternalLink size={13} />
          </Button>
        )}
      </div>
    </div>
  )
}
