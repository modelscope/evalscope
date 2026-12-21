import type { ReactNode } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { cn } from '@/lib/utils'

/** One counter in a KPI strip. */
export interface KpiItem {
  /** Metric caption. */
  label: string
  /** Pre-formatted value — formatting stays with the caller's metric layer. */
  value: string
  /** Accent colour for the value; defaults to the plain text colour. */
  color?: string
  /** Label icon. Rendered by the `hero` layout only. */
  icon?: ReactNode
  /** Full text for the native tooltip when the displayed value is shortened. */
  title?: string
  /** Makes the tile a button. Display-only tiles stay non-interactive. */
  onClick?: () => void
}

/**
 * Visual density of the strip:
 * - `hero`     — landing-page counters: 2-up grid, 4-up from `lg`, summary surface.
 * - `dense`    — metric overview inside a panel: responsive grid with larger values.
 * - `inline`   — identity/config strip: responsive grid of compact counters, no icons.
 */
export type KpiStripLayout = 'hero' | 'dense' | 'inline'

/**
 * Container chrome of the `hero` layout, exported so a loading skeleton can
 * occupy the exact same box as the resolved strip.
 */
export const KPI_HERO_CONTAINER =
  'grid grid-cols-2 gap-y-4 overflow-hidden rounded-[var(--radius)] bg-[var(--summary-bg)] py-4 text-[var(--summary-muted)] lg:grid-cols-4 lg:py-5'

/** Padding of a `hero` cell, exported for the same skeleton alignment reason. */
export const KPI_HERO_CELL = 'min-w-0 border-white/15 px-4 even:border-l sm:px-6 lg:border-l lg:first:border-l-0'

const CONTAINER: Record<KpiStripLayout, string> = {
  hero: cn(KPI_HERO_CONTAINER, 'shadow-[var(--shadow-sm)]'),
  dense: 'sm:grid-cols-3 xl:grid-cols-4',
  inline: 'sm:grid-cols-4',
}

interface KpiStripProps {
  items: KpiItem[]
  layout?: KpiStripLayout
  className?: string
}

function HeroCell({ item }: { item: KpiItem }) {
  const content = (
    <>
      <span className="flex items-center gap-2 text-[13px] [&>svg]:shrink-0">
        {item.icon}
        {item.label}
        {item.onClick && <ArrowUpRight size={15} className="transition-transform group-hover:translate-x-0.5" />}
      </span>
      <span className="mt-1 block text-lg sm:text-xl font-semibold tracking-tight text-white tabular-nums group-first:text-[var(--summary-input)] lg:text-[clamp(20px,1.9vw,28px)] lg:leading-9" title={item.title}>
        {item.value}
      </span>
    </>
  )

  const className = cn(KPI_HERO_CELL, 'group text-left [overflow-wrap:anywhere]')

  if (item.onClick) {
    return (
      <button type="button" onClick={item.onClick} className={cn(className, 'cursor-pointer hover:text-white focus-visible:-outline-offset-2')}>
        {content}
      </button>
    )
  }
  return <div className={className}>{content}</div>
}

function MetricCell({ item, compact }: { item: KpiItem; compact: boolean }) {
  return (
    <div className="min-w-0 bg-[var(--bg-card)] px-3 py-2.5">
      <div
        className={cn('break-words font-semibold leading-tight tabular-nums', compact ? 'text-base' : 'text-lg')}
        style={{ color: item.color ?? 'var(--text)' }}
        title={item.title}
      >
        {item.value}
      </div>
      <div className="mt-1 break-words text-xs text-[var(--text-muted)]">{item.label}</div>
    </div>
  )
}

/**
 * Row of counters — DESIGN.md `{components.kpi-strip}`.
 *
 * One joined surface with hairline-separated cells rather than free-floating
 * tiles: the counters are the same kind of quantity, so separating them into
 * individually lifting cards would assert a distinction that does not exist.
 * Values arrive pre-formatted; this component never rounds or scales a metric.
 */
export default function KpiStrip({ items, layout = 'hero', className }: KpiStripProps) {
  if (items.length === 0) return null

  return (
    <div className={cn(
      layout !== 'hero' && 'grid grid-cols-2 gap-px overflow-hidden rounded-[var(--radius-sm)] border border-[var(--border)] bg-[var(--bg-card)] [&>div]:ring-1 [&>div]:ring-[var(--border)]',
      CONTAINER[layout],
      className,
    )}>
      {items.map((item) =>
        layout === 'hero' ? (
          <HeroCell key={item.label} item={item} />
        ) : (
          <MetricCell key={item.label} item={item} compact={layout === 'inline'} />
        ),
      )}
    </div>
  )
}
