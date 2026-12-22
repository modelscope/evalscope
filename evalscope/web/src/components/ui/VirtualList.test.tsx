import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import VirtualList from './VirtualList'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it('positions the next row after a newly scrolled-in row and follows its later growth', () => {
  const observers = new Map<Element, () => void>()
  vi.stubGlobal('ResizeObserver', class {
    readonly notify: () => void
    constructor(notify: () => void) { this.notify = notify }
    observe(el: Element) { observers.set(el, this.notify) }
    disconnect() {
      for (const [el, notify] of observers) {
        if (notify === this.notify) observers.delete(el)
      }
    }
  })

  const { container } = render(
    <VirtualList
      items={Array.from({ length: 40 }, (_, i) => i)}
      getKey={i => i}
      renderItem={i => <span>Message {i}</span>}
      estimateHeight={100}
      maxHeight={300}
      overscan={0}
      gap={8}
    />,
  )
  const row = (i: number) => container.querySelector<HTMLElement>(`[data-vindex="${i}"]`)
  expect(row(10)).toBeNull()
  const scrollTop = 10 * (100 + 8)
  fireEvent.scroll(container.firstElementChild!, { target: { scrollTop } })
  const message = row(10)!
  const resize = (height: number) => {
    Object.defineProperty(message, 'offsetHeight', { configurable: true, value: height })
    act(() => observers.get(message)?.())
  }
  resize(150)
  expect(row(11)).toHaveStyle({ top: `${scrollTop + 150 + 8}px` })
  resize(210)
  expect(row(11)).toHaveStyle({ top: `${scrollTop + 210 + 8}px` })
})
