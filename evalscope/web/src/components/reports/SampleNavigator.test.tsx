import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { LocaleProvider } from '@/contexts/LocaleContext'
import SampleNavigator from './SampleNavigator'

afterEach(cleanup)

it('pages only the visible reader and leaves arrows to form fields and tabs', () => {
  const background = vi.fn()
  const current = vi.fn()
  render(
    <LocaleProvider>
      <div hidden><SampleNavigator page={2} total={3} onPageChange={background} /></div>
      <SampleNavigator page={2} total={3} onPageChange={current} />
      <select aria-label="Subset"><option>default</option></select>
      <div role="tablist"><button role="tab">Samples</button></div>
    </LocaleProvider>,
  )
  fireEvent.keyDown(screen.getByRole('combobox'), { key: 'ArrowRight' })
  fireEvent.keyDown(screen.getByRole('tab'), { key: 'ArrowLeft' })
  fireEvent.keyDown(window, { key: 'ArrowLeft', altKey: true })
  expect(current).not.toHaveBeenCalled()
  fireEvent.keyDown(window, { key: 'ArrowRight' })
  expect(current).toHaveBeenCalledWith(3)
  expect(background).not.toHaveBeenCalled()
})

it('hides the page counter and controls when no samples match', () => {
  render(
    <LocaleProvider>
      <SampleNavigator page={1} total={0} onPageChange={vi.fn()}>Sample 1 / 0</SampleNavigator>
    </LocaleProvider>,
  )
  expect(screen.queryByText('Sample 1 / 0')).toBeNull()
  expect(screen.queryByRole('button')).toBeNull()
})
