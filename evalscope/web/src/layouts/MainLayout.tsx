import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { Outlet, useLocation } from 'react-router-dom'
import TopNav from '@/components/nav/TopNav'
import PathBar from '@/components/ui/PathBar'
import ErrorBoundary from '@/components/common/ErrorBoundary'
import { useScan } from '@/contexts/ReportsContext'
import { useLocale } from '@/contexts/LocaleContext'

// Result routes share a single global "scan this directory" control.
const SCAN_ROUTES: Record<string, string> = {
  '/dashboard': 'nav.dashboard',
  '/reports': 'reports.title',
  '/performance': 'nav.performance',
}

export default function MainLayout() {
  const location = useLocation()
  const { t } = useLocale()
  const { rootPath, triggerScan } = useScan()
  const [visible, setVisible] = useState(true)
  // Bumped by the route-level boundary's retry, which remounts the page in place
  // instead of reloading the document and losing the scan state.
  const [reloadToken, setReloadToken] = useState(0)
  const prevPath = useRef(location.pathname)

  // Local mirror of rootPath so typing does not fan out a rescan on every keystroke.
  const [pathInput, setPathInput] = useState(rootPath)
  useEffect(() => {
    const sync = () => setPathInput(rootPath)
    sync()
  }, [rootPath])

  useLayoutEffect(() => {
    window.scrollTo({ top: 0, left: 0 })
  }, [location.pathname])

  useEffect(() => {
    if (prevPath.current !== location.pathname) {
      setVisible(false)
      const timer = setTimeout(() => {
        setVisible(true)
        prevPath.current = location.pathname
      }, 60)
      return () => clearTimeout(timer)
    }
  }, [location.pathname])

  const titleKey = SCAN_ROUTES[location.pathname]

  return (
    <div className="flex flex-col min-h-screen">
      <TopNav />
      <main className="console-width flex-1 py-4 flex flex-col gap-4">
        {titleKey && (
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h1 className="type-display-xl max-sm:text-xl">{t(titleKey)}</h1>
            <PathBar
              value={pathInput}
              onChange={setPathInput}
              onSubmit={() => triggerScan(pathInput.trim())}
              placeholder={t('reports.pathLabel')}
              submitLabel={t('reports.scan')}
              scanningLabel={t('reports.scanning')}
            />
          </div>
        )}
        <div
          key={location.pathname}
          className="page-enter"
          style={{ opacity: visible ? undefined : 0 }}
        >
          {/* Keyed by route so a page that throws is contained: the nav, theme and
              locale stay usable, and navigating elsewhere clears the error by
              remount rather than by discarding the session. */}
          <ErrorBoundary
            key={location.pathname}
            labels={{
              title: t('common.pageErrorTitle'),
              body: t('common.pageErrorBody'),
              action: t('common.retry'),
            }}
            onRecover={() => setReloadToken((token) => token + 1)}
          >
            <Outlet key={reloadToken} />
          </ErrorBoundary>
        </div>
      </main>
    </div>
  )
}
