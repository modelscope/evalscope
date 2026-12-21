import { afterEach, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { LocaleProvider } from '@/contexts/LocaleContext'
import PerfDatasetPicker from './PerfDatasetPicker'

afterEach(cleanup)

it('opens all registered names, filters, confirms with the keyboard, and allows clearing', () => {
  const changes = vi.fn()
  function Picker() {
    const [value, setValue] = useState('')
    return <PerfDatasetPicker names={['openqa', 'random', 'random_multi_turn']} placeholder="openqa" value={value}
      onChange={v => { changes(v); setValue(v) }} />
  }
  render(<LocaleProvider><Picker /></LocaleProvider>)
  const input = screen.getByRole('combobox')
  fireEvent.click(input)
  expect(screen.getAllByRole('option')).toHaveLength(3)
  fireEvent.change(input, { target: { value: 'multi' } })
  expect(screen.getAllByRole('option')).toHaveLength(1)
  fireEvent.keyDown(input, { key: 'ArrowDown' })
  fireEvent.keyDown(input, { key: 'Enter' })
  expect(changes).toHaveBeenLastCalledWith('random_multi_turn')
  expect(screen.queryByRole('listbox')).toBeNull()
  fireEvent.change(input, { target: { value: '' } })
  fireEvent.blur(input)
  expect(changes).toHaveBeenLastCalledWith('')
  fireEvent.click(input)
  expect(screen.getAllByRole('option')).toHaveLength(3)
  fireEvent.change(input, { target: { value: 'unknown-dataset' } })
  expect(screen.queryAllByRole('option')).toHaveLength(0)
  fireEvent.keyDown(input, { key: 'Escape' })
  expect(screen.queryByRole('listbox')).toBeNull()
})

it('keeps the selected dataset and its options until a new selection is confirmed', () => {
  const change = vi.fn()
  render(<LocaleProvider><PerfDatasetPicker names={['line_by_line', 'openqa']} placeholder="openqa"
    value="line_by_line" onChange={change} /></LocaleProvider>)
  const input = screen.getByRole('combobox')
  fireEvent.change(input, { target: { value: '' } })
  fireEvent.change(input, { target: { value: 'open' } })
  fireEvent.keyDown(input, { key: 'Escape' })
  expect(input).toHaveValue('line_by_line')
  fireEvent.change(input, { target: { value: 'line' } })
  fireEvent.blur(input)
  expect(input).toHaveValue('line_by_line')
  expect(change).not.toHaveBeenCalled()
  fireEvent.click(input)
  fireEvent.click(screen.getByRole('option', { name: /openqa/ }))
  expect(change).toHaveBeenCalledExactlyOnceWith('openqa')
})
