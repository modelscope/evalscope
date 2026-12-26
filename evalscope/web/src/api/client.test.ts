import { describe, expect, it, vi } from 'vitest'
import { apiValidated } from './client'

/** Stub `fetch` to return `body` as a successful JSON response. */
function mockJsonResponse(body: unknown): void {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => ({ ok: true, json: async () => body }) as unknown as Response),
  )
}

describe('apiValidated transport', () => {
  it('passes successful response headers to the caller', async () => {
    const body = { outputs_root: './outputs' }
    const response = Response.json(body, { headers: { 'X-EvalScope-Allow-Result-Deletion': 'true' } })
    vi.stubGlobal('fetch', vi.fn(async () => response))
    const onHeaders = vi.fn()

    await expect(apiValidated('/api/v1/config', { onHeaders })).resolves.toEqual(body)
    expect(onHeaders).toHaveBeenCalledWith(response.headers)
  })

  it('preserves explicit nulls from the validated backend response', async () => {
    mockJsonResponse({
      top: null,
      nested: { inner: null, items: [{ token: null }, { token: 7 }] },
    })

    const result = await apiValidated<{
      top: number | null
      nested: { inner: string | null; items: Array<{ token: number | null }> }
    }>('/api/v1/test')

    expect(result).toEqual({
      top: null,
      nested: { inner: null, items: [{ token: null }, { token: 7 }] },
    })
  })

  it('maps malformed JSON to a network error', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ok: true,
        json: async () => {
          throw new SyntaxError('invalid JSON')
        },
      }) as unknown as Response),
    )

    await expect(apiValidated('/api/v1/test')).rejects.toMatchObject({ kind: 'network' })
  })
})
