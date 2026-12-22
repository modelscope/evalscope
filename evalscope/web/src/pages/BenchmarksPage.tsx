import { lazy, Suspense, useEffect, useMemo, useRef, useState, useCallback } from 'react'
import { useQueryParams } from '@/hooks/useQueryParams'
import SegmentedControl from '@/components/ui/SegmentedControl'
import { createPortal } from 'react-dom'
import { useLocale } from '@/contexts/LocaleContext'
import { useAsyncResource } from '@/hooks/useAsyncResource'
import { listBenchmarks } from '@/api/eval'
import type { BenchmarkEntry } from '@/api/types'
import ErrorAlert from '@/components/ui/ErrorAlert'
import Skeleton from '@/components/ui/Skeleton'
import MarkdownRenderer from '@/components/ui/MarkdownRenderer'
import SearchInput from '@/components/ui/SearchInput'
import Button from '@/components/ui/Button'
import { inputClass } from '@/components/ui/formStyles'
import Badge from '@/components/ui/Badge'
import Pagination from '@/components/ui/Pagination'
import { Calculator, LayoutGrid, BookOpen, X, Database, Layers, FlaskConical, Tag, ExternalLink } from 'lucide-react'

const CostEstimator = lazy(() => import('@/components/benchmarks/CostEstimator'))

const categories = { text: 'llm', multimodal: 'vlm', agent: 'agent', aigc: 'aigc' } as const
const groups = Object.keys(categories) as (keyof typeof categories)[]
type TabKey = 'all' | keyof typeof categories

// Older services expose some catalog fields only in meta.
function normalize(entry: BenchmarkEntry, category: BenchmarkEntry['category']): BenchmarkEntry {
  const meta: Partial<BenchmarkEntry> = entry.meta ?? {}
  return {
    ...entry,
    pretty_name: entry.pretty_name || meta.pretty_name || entry.name,
    tags: Array.isArray(entry.tags) ? entry.tags : Array.isArray(meta.tags) ? meta.tags : [],
    category: entry.category ?? meta.category ?? category,
    subset_list: Array.isArray(entry.subset_list) ? entry.subset_list : Array.isArray(meta.subset_list) ? meta.subset_list : [],
    metrics: entry.metrics ?? [],
    total_samples: entry.total_samples ?? meta.total_samples ?? 0,
    few_shot_num: entry.few_shot_num ?? meta.few_shot_num ?? 0,
    dataset_id: entry.dataset_id ?? meta.dataset_id ?? '',
    paper_url: entry.paper_url ?? meta.paper_url ?? null,
  }
}

/** Stable placeholder so an unresolved catalog does not produce a new array each render. */
const EMPTY_BENCHMARKS: BenchmarkEntry[] = []

// Category -> small badge shown on cards.
const CATEGORY_BADGE: Partial<Record<BenchmarkEntry['category'], { label: string; variant: 'default' | 'warning' | 'danger' | 'success' }>> = {
  llm: { label: 'LLM', variant: 'default' },
  vlm: { label: 'VLM', variant: 'warning' },
  agent: { label: 'Agent', variant: 'danger' },
  aigc: { label: 'AIGC', variant: 'success' },
}

// Cards rendered per page (grid is 1/2/3 columns; 24 divides evenly).
const PAGE_SIZE = 24

/** Strip markdown formatting for a plain-text preview */
function stripMarkdown(md: string): string {
  return md
    .replace(/^#{1,6}\s+/gm, '')   // headings
    .replace(/\*\*(.+?)\*\*/g, '$1')  // bold
    .replace(/\*(.+?)\*/g, '$1')      // italic
    .replace(/`([^`]+)`/g, '$1')     // inline code
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1') // links
    .replace(/^[-*]\s+/gm, '')       // unordered list markers
    .replace(/^\d+\.\s+/gm, '')      // ordered list markers
    .trim()
}

export default function BenchmarksPage() {
  const { t, locale } = useLocale()
  const { get, set } = useQueryParams()
  const estimating = get('view') === 'budget'
  const [visitedBudget, setVisitedBudget] = useState(estimating)
  const [tab, setTab] = useState<TabKey>('all')
  const [search, setSearch] = useState('')
  const [debouncedSearch, setDebouncedSearch] = useState('')
  const [selectedTags, setSelectedTags] = useState<string[]>([])
  const [selectedEntry, setSelectedEntry] = useState<BenchmarkEntry | null>(null)
  const [showTags, setShowTags] = useState(false)
  const [tagSearch, setTagSearch] = useState('')
  const [page, setPage] = useState(1)
  const closeButton = useRef<HTMLButtonElement>(null)

  const catalog = useAsyncResource(
    async (signal) => {
      const res = await listBenchmarks(undefined, true, signal)
      return groups.flatMap(group => (res[group] ?? []).map(entry => normalize(entry, categories[group])))
    },
    [],
    { fallbackMessage: t('common.loadError') },
  )
  const allBenchmarks = catalog.data ?? EMPTY_BENCHMARKS
  const loading = catalog.loading

  // Debounce search
  useEffect(() => {
    const timer = setTimeout(() => setDebouncedSearch(search), 300)
    return () => clearTimeout(timer)
  }, [search])

  const allTags = useMemo(() => Array.from(new Set(allBenchmarks.flatMap(b => b.tags))).sort(), [allBenchmarks])
  const counts = useMemo(() => {
    const result = { llm: 0, vlm: 0, agent: 0, aigc: 0 }
    for (const entry of allBenchmarks) result[entry.category]++
    return result
  }, [allBenchmarks])

  const getDescription = useCallback(
    (entry: BenchmarkEntry) => {
      const desc = locale === 'zh' ? entry.description?.zh : entry.description?.en
      const preview = desc?.sections.overview ?? desc?.sections.Overview ?? desc?.full
      if (!preview) return t('benchmarks.noDescription')
      return stripMarkdown(preview)
    },
    [locale, t],
  )

  // Filter by search + tags
  const items = useMemo(() => {
    let result = tab === 'all' ? allBenchmarks : allBenchmarks.filter(entry => entry.category === categories[tab])
    if (selectedTags.length > 0) {
      result = result.filter((e) => selectedTags.some((tag) => (e.tags ?? []).includes(tag)))
    }
    if (debouncedSearch) {
      const q = debouncedSearch.toLowerCase()
      result = result.filter((e) => {
        const fullDescription = locale === 'zh' ? e.description?.zh?.full : e.description?.en?.full
        return (
          e.name.toLowerCase().includes(q) ||
          (e.pretty_name ?? '').toLowerCase().includes(q) ||
          (fullDescription ?? getDescription(e)).toLowerCase().includes(q) ||
          (e.tags ?? []).some((tag) => tag.toLowerCase().includes(q))
        )
      })
    }
    return result
  }, [allBenchmarks, tab, debouncedSearch, selectedTags, getDescription, locale])

  // Pagination (page is reset to 1 by every filter/tab/search mutator below).
  const totalPages = Math.max(1, Math.ceil(items.length / PAGE_SIZE))
  const safePage = Math.min(page, totalPages)
  const pagedItems = items.slice((safePage - 1) * PAGE_SIZE, safePage * PAGE_SIZE)

  const closeDetail = useCallback(() => {
    setSelectedEntry(null)
  }, [])

  useEffect(() => {
    if (selectedEntry == null) return
    const previous = document.activeElement
    const close = closeButton.current
    close?.focus()
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') closeDetail()
      if (event.key !== 'Tab') return
      const controls = close?.closest('[role="dialog"]')?.querySelectorAll<HTMLElement>('button, a[href]')
      if (!controls?.length) return
      const first = controls[0]
      const last = controls[controls.length - 1]
      if (document.activeElement === (event.shiftKey ? first : last)) {
        event.preventDefault()
        if (event.shiftKey) last.focus()
        else first.focus()
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => {
      window.removeEventListener('keydown', handleKeyDown)
      if (previous instanceof HTMLElement) previous.focus()
    }
  }, [selectedEntry, closeDetail])

  const toggleTag = (tag: string) => {
    setPage(1)
    setSelectedTags((prev) => (prev.includes(tag) ? prev.filter((t) => t !== tag) : [...prev, tag]))
  }

  const clearFilters = () => {
    setPage(1)
    setSelectedTags([])
    setTab('all')
    setTagSearch('')
    setSearch('')
    setDebouncedSearch('')
  }

  const hasActiveFilters = selectedTags.length > 0 || debouncedSearch.length > 0 || tab !== 'all'

  const tabItems = [
    { key: 'all', label: `${t('benchmarks.all')} (${allBenchmarks.length})` },
    ...groups.map(key => ({ key, label: `${t(`benchmarks.${key}`)} (${counts[categories[key]]})` })),
  ]

  if (loading) return <Skeleton lines={6} height={16} />

  const heading = (
    <div className="flex flex-wrap items-center gap-3 sm:gap-5">
      <h1 className="type-display-xl max-sm:text-xl">{t('benchmarks.title')}</h1>
      <SegmentedControl<'browse' | 'budget'> className="max-sm:[&_svg]:hidden max-sm:[&_button]:px-2" ariaLabel={t('benchmarks.view')}
        value={estimating ? 'budget' : 'browse'} onChange={v => {
          if (estimating === (v === 'budget')) return
          setVisitedBudget(true)
          set('view', v === 'budget' ? v : undefined)
        }}
        options={[
          { value: 'browse', label: t('benchmarks.browse'), icon: <LayoutGrid size={15} /> },
          { value: 'budget', label: t('benchmarks.budget'), icon: <Calculator size={15} /> },
        ]} />
    </div>
  )

  const filters = (
    <>
      <SearchInput
        value={search}
        onChange={value => { setSearch(value); setPage(1) }}
        placeholder={t('benchmarks.search')}
        className="order-1 w-full sm:order-none sm:ml-auto sm:w-52 lg:w-60"
      />
      <select aria-label={t('benchmarks.category')} className={inputClass(undefined, 'w-auto max-w-40 text-[13px]')}
        value={tab} onChange={event => { setTab(event.target.value as TabKey); setPage(1) }}>
        {tabItems.map(item => <option key={item.key} value={item.key}>{item.label}</option>)}
      </select>
      {allTags.length > 0 && (
        <Button variant="outline" aria-expanded={showTags} onClick={() => setShowTags(!showTags)}
          title={t('benchmarks.filterByTag')} aria-label={t('benchmarks.filterByTag')} className="px-2.5">
          <Tag size={15} />
          {!estimating && t('benchmarks.tags')}
          {selectedTags.length > 0 && <span>{selectedTags.length}</span>}
        </Button>
      )}
      {showTags && (
        <div className="order-2 flex w-full flex-wrap items-center gap-2 rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)] p-3">
          <SearchInput value={tagSearch} onChange={setTagSearch} placeholder={t('benchmarks.searchTags')} className="w-44" />
          {allTags.filter(tag => tag.toLowerCase().includes(tagSearch.trim().toLowerCase())).map(tag => (
            <button key={tag} type="button" aria-pressed={selectedTags.includes(tag)} onClick={() => toggleTag(tag)}
              className="rounded-md bg-[var(--bg-card2)] px-2.5 py-1 text-xs hover:text-[var(--accent)] aria-pressed:bg-[var(--accent-dim)] aria-pressed:text-[var(--accent)]">
              {tag}
            </button>
          ))}
        </div>
      )}
      {hasActiveFilters && (
        <div className="order-3 flex w-full flex-wrap items-center gap-2">
          {selectedTags.map(tag => (
            <button key={tag} type="button" onClick={() => toggleTag(tag)}
              className="inline-flex items-center gap-2 rounded-md bg-[var(--accent-dim)] px-2 py-1 text-xs text-[var(--accent)]">
              {tag}<X size={12} />
            </button>
          ))}
          <Button size="sm" variant="ghost" onClick={clearFilters}>{t('benchmarks.clearFilters')}</Button>
        </div>
      )}
    </>
  )

  return (
    <div className="page-enter space-y-4">
      {catalog.error && <ErrorAlert className="rounded-[var(--radius-sm)]">{catalog.error}</ErrorAlert>}
      {(estimating || visitedBudget) && (
        <div hidden={!estimating}>
          <Suspense fallback={<Skeleton lines={5} />}>
            <CostEstimator catalog={allBenchmarks} items={estimating ? items : []} openDetail={setSelectedEntry}
              heading={estimating && heading} clearFilters={clearFilters}>
              {estimating && filters}
            </CostEstimator>
          </Suspense>
        </div>
      )}
      {!estimating && (
        <>
          <div className="flex flex-wrap items-center gap-2">
            {heading}
            {filters}
          </div>
          <p className="text-[13px] text-[var(--text-muted)]">
            {t('benchmarks.showing', { n: items.length, total: allBenchmarks.length })}
          </p>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
            {pagedItems.map(entry => (
              <article key={entry.name}
                className="card-hover relative flex min-w-0 flex-col gap-3 rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-card)] p-5">
                <div className="flex items-center gap-2">
                  <h3 className="flex min-w-0 flex-1 flex-wrap items-baseline gap-x-2 text-base font-semibold">
                    <button type="button" className="max-w-full cursor-pointer text-left break-words after:absolute after:inset-0 hover:text-[var(--accent)]"
                      title={entry.pretty_name} onClick={() => setSelectedEntry(entry)}>
                      {entry.pretty_name}
                    </button>
                    {entry.pretty_name !== entry.name &&
                      <code className="text-xs font-normal break-all text-[var(--text-muted)]">{entry.name}</code>}
                  </h3>
                  <span className="rounded-md bg-[var(--bg-card2)] px-2 py-1 text-xs font-medium text-[var(--text-muted)]">
                    {CATEGORY_BADGE[entry.category]?.label ?? entry.category}
                  </span>
                </div>
                <p className="line-clamp-2 break-words text-[13px] leading-relaxed text-[var(--text-muted)]">
                  {getDescription(entry)}
                </p>
                <div className="mt-auto flex items-center gap-3 text-xs text-[var(--text-muted)] empty:hidden">
                  {entry.tags.length > 0 && <span className="truncate">{entry.tags.join(' · ')}</span>}
                  {entry.metrics.length > 0 && <span className="ml-auto truncate font-mono">{entry.metrics.join(' · ')}</span>}
                </div>
                <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-[var(--border)] pt-3 text-xs text-[var(--text-muted)]">
                  {entry.total_samples > 0 && (
                    <span className="inline-flex items-center gap-1.5 tabular-nums">
                      <Database size={13} />{t('benchmarks.sampleCount', { n: entry.total_samples.toLocaleString() })}
                    </span>
                  )}
                  {entry.subset_list.length > 0 && (
                    <span className="inline-flex items-center gap-1.5">
                      <Layers size={13} />{entry.subset_list.length} {t('benchmarks.subsets')}
                    </span>
                  )}
                  <span className="inline-flex items-center gap-1.5">
                    <FlaskConical size={13} />{t('benchmarks.shots', { n: entry.few_shot_num })}
                  </span>
                </div>
              </article>
            ))}
          </div>
          <Pagination page={safePage} totalPages={totalPages} onPageChange={setPage} />
        </>
      )}

      {/* Detail modal */}
      {selectedEntry != null && createPortal(
        <div
          className="fixed inset-0 z-[100] flex items-center justify-center p-4"
          style={{ background: 'rgba(0,0,0,0.6)', backdropFilter: 'blur(4px)' }}
          onClick={closeDetail}
        >
          <div
            className="relative w-full max-w-3xl max-h-[85vh] rounded-[var(--radius-lg)] bg-[var(--bg-card)] border border-[var(--border)] shadow-2xl flex flex-col overflow-hidden"
            onClick={(e) => e.stopPropagation()}
            role="dialog"
            aria-modal="true"
            aria-labelledby="benchmark-detail-title"
          >
            {/* Modal header */}
            <div className="max-h-[45vh] shrink-0 overflow-y-auto flex items-start gap-3 p-5 pb-3 border-b border-[var(--border)]">
              <div className="shrink-0 w-10 h-10 rounded-[var(--radius-sm)] bg-[var(--accent-dim)] flex items-center justify-center">
                <BookOpen size={20} className="text-[var(--accent)]" />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 id="benchmark-detail-title" className="min-w-0 break-words text-lg font-semibold text-[var(--text)]">{selectedEntry.pretty_name}</h2>
                  {CATEGORY_BADGE[selectedEntry.category] && (
                    <Badge variant={CATEGORY_BADGE[selectedEntry.category]!.variant} className="text-xs shrink-0">
                      {CATEGORY_BADGE[selectedEntry.category]!.label}
                    </Badge>
                  )}
                </div>
                <p className="text-xs text-[var(--text-muted)] font-mono mt-0.5 break-all">{selectedEntry.name}</p>
                {/* Meta row */}
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 mt-2 text-xs text-[var(--text-muted)]">
                  {selectedEntry.total_samples > 0 && (
                    <span className="inline-flex items-center gap-1">
                      <Database size={11} />
                      {t('benchmarks.sampleCount', { n: selectedEntry.total_samples.toLocaleString() })}
                    </span>
                  )}
                  {(selectedEntry.subset_list ?? []).length > 0 && (
                    <span className="inline-flex items-center gap-1">
                      <Layers size={11} />
                      {(selectedEntry.subset_list ?? []).length} {t('benchmarks.subsets')}
                    </span>
                  )}
                  <span className="inline-flex items-center gap-1">
                    <FlaskConical size={11} />
                    {t('benchmarks.shots', { n: selectedEntry.few_shot_num })}
                  </span>
                  {selectedEntry.paper_url && (
                    <a
                      href={selectedEntry.paper_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 text-[var(--accent)] hover:underline"
                    >
                      <ExternalLink size={11} />
                      Paper
                    </a>
                  )}
                </div>
                {/* Tags + Metrics */}
                <div className="flex flex-wrap gap-1 mt-2">
                  {(selectedEntry.tags ?? []).map((tag) => (
                    <Badge key={tag} variant="default" className="text-xs">{tag}</Badge>
                  ))}
                  {(selectedEntry.metrics ?? []).map((m) => (
                    <Badge key={m} variant="success" className="text-xs">{m}</Badge>
                  ))}
                </div>
              </div>
              <button
                type="button"
                ref={closeButton}
                onClick={closeDetail}
                aria-label={t('benchmarks.close')}
                className="shrink-0 p-1.5 rounded-[var(--radius-sm)] text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--bg-card2)] transition-colors cursor-pointer"
              >
                <X size={18} />
              </button>
            </div>

            {/* Modal body — full markdown */}
            <div className="flex-1 overflow-y-auto p-5">
              <MarkdownRenderer
                content={
                  (locale === 'zh'
                    ? selectedEntry.description?.zh?.full
                    : selectedEntry.description?.en?.full
                  ) ?? ''
                }
              />
            </div>
          </div>
        </div>,
        document.body,
      )}

      {/* Empty state */}
      {!estimating && items.length === 0 && !catalog.error && (
        <div className="text-center py-16">
          <div className="inline-flex items-center justify-center w-16 h-16 rounded-full bg-[var(--bg-deep)] mb-4">
            {/* text-dim allowed: empty-state icon (DESIGN.md §Text) */}
            <BookOpen size={24} className="text-[var(--text-dim)]" />
          </div>
          <p className="text-sm text-[var(--text-muted)]">{t('benchmarks.noResults')}</p>
        </div>
      )}
    </div>
  )
}
