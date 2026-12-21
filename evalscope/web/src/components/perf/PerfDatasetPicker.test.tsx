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
  expect(changes).toHaveBeenLastCalledWith('')
  expect(screen.getAllByRole('option')).toHaveLength(3)
  fireEvent.change(input, { target: { value: 'unknown-dataset' } })
  expect(screen.queryAllByRole('option')).toHaveLength(0)
  fireEvent.keyDown(input, { key: 'Escape' })
  expect(screen.queryByRole('listbox')).toBeNull()
})
