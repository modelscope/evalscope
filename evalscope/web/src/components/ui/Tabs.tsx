import { useId, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'

import { useLocale } from '@/contexts/LocaleContext'
import { cn } from '@/lib/utils'

type RovingDirection = 'next' | 'prev'
type RovingOrientation = 'horizontal' | 'vertical'

function nextRovingIndex(current: number, count: number, direction: RovingDirection): number {
  if (count <= 0) return -1
  if (count === 1) return 0
  const normalized = ((Math.trunc(current) % count) + count) % count
  return (normalized + (direction === 'next' ? 1 : -1) + count) % count
}

function moveRovingIndex(
  current: number,
  count: number,
  key: string,
  orientation: RovingOrientation = 'horizontal',
): number | null {
  if (count <= 0) return -1
  const nextKey = orientation === 'vertical' ? 'ArrowDown' : 'ArrowRight'
  const prevKey = orientation === 'vertical' ? 'ArrowUp' : 'ArrowLeft'
  if (key === nextKey) return nextRovingIndex(current, count, 'next')
  if (key === prevKey) return nextRovingIndex(current, count, 'prev')
  if (key === 'Home') return 0
  if (key === 'End') return count - 1
  return null
}

/**
 * A single tab descriptor.
 *
 * The component supports two labelling strategies for a smooth migration:
 * - `labelKey`: a translation key resolved through the active locale (preferred,
 *   matches the design contract).
 * - `label`: a pre-localized string (legacy callers). Used only when `labelKey`
 *   is absent.
 */
export interface TabItem {
  /** Stable identity of the tab, also used as the `onChange` payload. */
  key: string
  /** Translation key resolved via the current locale. Preferred over `label`. */
  labelKey?: string
  /** Pre-localized label (legacy API). Prefer `labelKey`. */
  label?: string
  /**
   * The `id` of the corresponding tabpanel. A tab whose `panelId` has no matching
   * entry in the required `panels` map is treated as invalid: it is not
   * rendered and an error is surfaced.
   */
  panelId?: string
}

export interface TabsProps {
  /** The ordered list of tabs. */
  tabs: TabItem[]
  /** The currently active tab key. */
  activeKey: string
  /** Invoked with the tab key when a tab is activated. */
  onChange: (key: string) => void
  /**
   * Required panel content keyed by `panelId`. The component renders
   * `role="tabpanel"` elements, guarantees exactly one visible panel,
   * and enforces the one-to-one tab/panel relationship.
   */
  panels: Record<string, ReactNode>
  /** Tablist orientation, controls which arrow keys move focus. */
  orientation?: RovingOrientation
  /** Extra class names applied to the tablist container. */
  className?: string
  /** Page title sharing the tab row when space allows. */
  heading?: ReactNode
  /** Optional page-specific controls aligned with the tablist. */
  actions?: ReactNode
  /** Shared controls between the tablist and panels, mounted once. */
  beforePanels?: ReactNode
  keepMounted?: boolean | string[]
}

/**
 * Accessible tabs implementing the WAI-ARIA tablist pattern.
 *
 * - Exposes `tablist` / `tab` / `tabpanel` roles.
 * - Wires `aria-controls` (tab -> panel) and `aria-labelledby` (panel -> tab)
 *   with no orphan references.
 * - Keeps exactly one `aria-selected=true` tab.
 * - Applies roving `tabindex` (selected 0, others -1).
 * - Moves focus with arrow / Home / End keys and wraps around.
 * - Activates the focused tab on Enter / Space.
 * - Renders exactly one visible tabpanel when `panels` is supplied.
 * - Skips tabs whose panel reference is missing and reports an error.
 */
export default function Tabs({
  tabs,
  activeKey,
  onChange,
  panels,
  orientation = 'horizontal',
  className,
  heading,
  actions,
  beforePanels,
  keepMounted = false,
}: TabsProps) {
  const { t } = useLocale()
  // Stable id namespace so tab and panel ids can reference each other.
  const baseId = useId()

  const isValid = (tab: TabItem): boolean =>
    tab.panelId !== undefined && Object.prototype.hasOwnProperty.call(panels, tab.panelId)

  const validTabs = tabs.filter(isValid)
  const invalidTabs = tabs.filter((tab) => !isValid(tab))

  // Guarantee exactly one selected tab: fall back to the first valid tab when
  // `activeKey` does not match any renderable tab.
  const selectedKey = validTabs.some((tab) => tab.key === activeKey) ? activeKey : validTabs[0]?.key

  // Track which tab currently owns the roving `tabindex=0` / DOM focus. It is
  // decoupled from selection so arrow keys can move focus without activating.
  const [focusKey, setFocusKey] = useState<string | undefined>(selectedKey)
  const effectiveFocusKey = validTabs.some((tab) => tab.key === focusKey) ? focusKey : selectedKey

  const tabRefs = useRef<Record<string, HTMLButtonElement | null>>({})

  const tabDomId = (key: string): string => `${baseId}-tab-${key}`
  const panelDomId = (tab: TabItem): string | undefined => tab.panelId

  const resolveLabel = (tab: TabItem): string => (tab.labelKey ? t(tab.labelKey) : (tab.label ?? tab.key))

  const handleKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number, tabKey: string) => {
    if (event.key === 'Enter' || event.key === ' ' || event.key === 'Spacebar') {
      // Manual activation: activate the currently focused tab.
      event.preventDefault()
      onChange(tabKey)
      return
    }

    // Arrow / Home / End move focus with wrap-around.
    const nextIndex = moveRovingIndex(index, validTabs.length, event.key, orientation)
    if (nextIndex === null || nextIndex < 0) {
      return
    }
    event.preventDefault()
    const nextKey = validTabs[nextIndex].key
    setFocusKey(nextKey)
    tabRefs.current[nextKey]?.focus()
  }

  return (
    <>
      <div className="relative flex min-w-0 flex-wrap items-center gap-x-4 gap-y-2">
        {heading}
        <div
          role="tablist"
          aria-orientation={orientation}
          className={cn(
            'inline-flex min-w-0 max-w-full overflow-x-auto items-center gap-0.5 p-0.5 rounded-[var(--radius-sm)] bg-[var(--bg-deep)] border border-[var(--border)]',
            className,
          )}
        >
          {validTabs.map((tab, index) => {
            const isSelected = tab.key === selectedKey
            const panelId = panelDomId(tab)
            return (
              <button
                key={tab.key}
                ref={(el) => {
                  tabRefs.current[tab.key] = el
                }}
                id={tabDomId(tab.key)}
                role="tab"
                type="button"
                aria-selected={isSelected}
                aria-controls={panelId}
                tabIndex={tab.key === effectiveFocusKey ? 0 : -1}
                onClick={() => {
                  setFocusKey(tab.key)
                  onChange(tab.key)
                }}
                onFocus={() => setFocusKey(tab.key)}
                onKeyDown={(event) => handleKeyDown(event, index, tab.key)}
                className={cn(
                  'shrink-0 px-3.5 py-1.5 text-sm font-medium rounded-[var(--radius-sm)] transition-all duration-[var(--transition)] cursor-pointer',
                  isSelected
                    ? 'bg-[var(--bg-card)] text-[var(--accent)] shadow-[var(--shadow-sm)]'
                    : 'text-[var(--text-muted)] hover:text-[var(--text)]',
                )}
              >
                {resolveLabel(tab)}
              </button>
            )
          })}
        </div>
        {actions && <div className="ml-auto flex min-w-0 max-w-full max-sm:w-full sm:justify-end">{actions}</div>}
      </div>

      {beforePanels}
      {validTabs.map((tab) => {
          const isSelected = tab.key === selectedKey
          return (
            <div
              key={tab.key}
              id={tab.panelId}
              className="min-w-0"
              role="tabpanel"
              aria-labelledby={tabDomId(tab.key)}
              hidden={!isSelected}
            >
              {isSelected || keepMounted === true || (Array.isArray(keepMounted) && keepMounted.includes(tab.key)) ? panels[tab.panelId as string] : null}
            </div>
          )
        })}

      {invalidTabs.length > 0 && (
        <div role="alert" className="text-sm text-[var(--danger)]">
          {t('tabs.invalidPanel', { keys: invalidTabs.map((tab) => tab.key).join(', ') })}
        </div>
      )}
    </>
  )
}
