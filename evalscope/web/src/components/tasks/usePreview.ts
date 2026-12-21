import { useCallback, useEffect, useRef, useState } from 'react'
import { isDomainError } from '@/api/errors'

interface Preview<T> {
  key: string
  manual?: boolean
  value?: T
  error?: string
  field?: string
  invalid?: boolean
}

// Explicit checks replace a pending debounce or an in-flight automatic check.
export function usePreview<T>(
  payload: Record<string, unknown> | null,
  fetcher: (body: Record<string, unknown>, signal: AbortSignal) => Promise<T>,
  automatic = true,
) {
  const key = payload ? JSON.stringify(payload) : ''
  const [snapshot, setSnapshot] = useState<Preview<T>>()
  const cancel = useRef<() => void>(() => {})
  const check = useCallback(async (manual = true) => {
    cancel.current()
    if (!key) return
    const controller = new AbortController()
    const timeout = window.setTimeout(() => controller.abort(), 10000)
    let disposed = false
    cancel.current = () => {
      disposed = true
      window.clearTimeout(timeout)
      controller.abort()
    }
    setSnapshot({ key, manual })
    try {
      const value = await fetcher(JSON.parse(key), controller.signal)
      if (!controller.signal.aborted) setSnapshot({ key, manual, value })
    } catch (err) {
      if (disposed) return
      const invalid = isDomainError(err) && err.kind === 'http-4xx'
      setSnapshot({ key, manual, invalid, field: invalid ? err.field : undefined, error: invalid ? err.message : 'unavailable' })
    } finally {
      window.clearTimeout(timeout)
    }
  }, [key, fetcher])

  useEffect(() => {
    if (key && automatic) {
      const timer = window.setTimeout(() => void check(false), 300)
      cancel.current = () => window.clearTimeout(timer)
    }
    return () => cancel.current()
  }, [key, automatic, check])

  const preview = snapshot?.key === key ? snapshot : key && automatic ? { key } : undefined
  return { preview, check }
}
