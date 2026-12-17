import { useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { LocaleProvider } from '@/contexts/LocaleContext'
import DatasetPicker from './DatasetPicker'

afterEach(cleanup)

function setup() {
  const submit = vi.fn()
  function Form() {
    const [value, setValue] = useState('')
    return (
      <form onSubmit={submit}>
        <DatasetPicker value={value} names={['other_gsm8', 'gsm8k', 'gsm8k_v', 'gsm']} onChange={setValue} />
      </form>
    )
  }
  render(<LocaleProvider><Form /></LocaleProvider>)
  const input = screen.getByRole('combobox')
  const type = (value: string) => fireEvent.change(input, { target: { value } })
  const press = (key: string) => fireEvent.keyDown(input, { key })
  return { input, type, press, submit }
}

describe('Dataset search', () => {
  it('highlights a prefix match first and selects it on Enter without submitting the form', () => {
    const { input, type, press, submit } = setup()
    type('gsm8')
    const option = screen.getByRole('option', { selected: true })
    expect(option).toHaveTextContent('gsm8k')
    expect(input).toHaveAttribute('aria-activedescendant', option.id)
    press('Enter')
    expect(screen.getByRole('button', { name: 'Remove gsm8k' })).toBeVisible()
    expect(input).toHaveValue('')
    expect(submit).not.toHaveBeenCalled()
  })

  it('prioritizes exact names and lets the keyboard override the suggestion', () => {
    const { type, press } = setup()
    type('GSM')
    press('Enter')
    expect(screen.getByRole('button', { name: 'Remove gsm' })).toBeVisible()
    type('gsm8')
    press('ArrowDown')
    press('Enter')
    expect(screen.getByRole('button', { name: 'Remove gsm8k_v' })).toBeVisible()
  })

  it('retains custom names even when suggestions exist and respects IME composition', () => {
    const { input, type, press } = setup()
    type('gsm8')
    fireEvent.keyDown(input, { key: 'Enter', isComposing: true })
    expect(input).toHaveValue('gsm8')
    fireEvent.click(screen.getByRole('option', { name: /Use custom name/ }))
    expect(screen.getByRole('button', { name: 'Remove gsm8' })).toBeVisible()
    type('new_benchmark')
    press('Enter')
    expect(screen.getByRole('button', { name: 'Remove new_benchmark' })).toBeVisible()
  })
})
