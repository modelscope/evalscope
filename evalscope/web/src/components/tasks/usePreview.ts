import { useEffect, useState } from 'react'
import { isDomainError } from '@/api/errors'

interface Preview<T> {
  key: string
  value?: T
  error?: string
  field?: string
  invalid?: boolean
}

/** Debounce edits and only expose a response for the exact current request. */
export function usePreview<T>(payload: Record<string, unknown> | null, fetcher: (body: Record<string, unknown>, signal: AbortSignal) => Promise<T>) {
  const key = payload ? JSON.stringify(payload) : ''
  const [snapshot, setSnapshot] = useState<Preview<T>>()
  useEffect(() => {
    if (!key) return
    let disposed = false
    const request = new AbortController()
    const timeout = window.setTimeout(() => request.abort(), 10000)
    const timer = window.setTimeout(async () => {
      try {
        const value = await fetcher(JSON.parse(key), request.signal)
        if (!request.signal.aborted) setSnapshot({ key, value })
      } catch (err) {
        if (disposed) return
        const invalid = isDomainError(err) && err.kind === 'http-4xx'
        setSnapshot({ key, invalid, field: invalid ? err.field : undefined, error: invalid ? err.message : 'unavailable' })
      } finally {
        window.clearTimeout(timeout)
      }
    }, 300)
    return () => {
      disposed = true
      window.clearTimeout(timer)
      window.clearTimeout(timeout)
      request.abort()
    }
  }, [key, fetcher])
  if (!key) return undefined
  return snapshot?.key === key ? snapshot : { key }
}
