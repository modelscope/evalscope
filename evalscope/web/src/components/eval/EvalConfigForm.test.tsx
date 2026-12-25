// Component tests for the sandbox section of EvalConfigForm.
//
// The sandbox payload-assembly logic went through several review rounds on
// PR #1545: the bug that actually shipped was that optional fields (manager
// URL, docker image, pool size) were sent as empty/NaN values instead of
// being omitted, which silently overrides backend defaults (see
// CodeExecutionSandboxMixin._resolve_sandbox_config_dict, which merges
// default_config on top of BenchmarkMeta.sandbox_config via dict.update).
// These tests lock in the corrected behaviour so it doesn't regress:
//   - sandbox disabled -> no `sandbox` key in the submitted config;
//   - enabled with all optional fields blank -> only `enabled` / `engine`;
//   - enabled with every field filled -> nested `manager_config` /
//     `default_config` / `pool_size` appear;
//   - an invalid pool size (0) blocks submit and marks the field invalid.

import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { evalOptions } from '@/api/eval'
import { LocaleProvider } from '@/contexts/LocaleContext'

vi.mock('@/api/eval', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/api/eval')>()
  return { ...actual, evalOptions: vi.fn(() => new Promise(() => {})) }
})

import { EvalFormHarness as EvalConfigForm } from '@/test/TaskFormHarness'

afterEach(cleanup)

function renderForm(onSubmit = vi.fn()) {
  render(
    <LocaleProvider>
      <EvalConfigForm onSubmit={onSubmit} />
    </LocaleProvider>,
  )
  return onSubmit
}

/** Fills the required fields and opens the execution environment. */
function fillRequiredAndExpand() {
  fireEvent.change(screen.getByLabelText(/Model Name/), { target: { value: 'qwen-plus' } })
  fireEvent.change(screen.getByLabelText(/^Datasets/), { target: { value: 'gsm8k' } })
  fireEvent.change(screen.getByRole('textbox', { name: /API URL/ }), { target: { value: 'http://localhost:8000/v1' } })
  fireEvent.click(screen.getByText('Execution environment', { selector: 'summary' }))
}

function submit() {
  fireEvent.click(screen.getByRole('button', { name: /Start Evaluation/i }))
}

describe('EvalConfigForm sandbox payload', () => {
  it('requires a known execution choice, retains host warnings and narrows mixed selections', async () => {
    vi.mocked(evalOptions).mockResolvedValue({
      datasets: ['humaneval', 'mbpp'],
      environments: { humaneval: ['host', 'docker', 'e2b'], mbpp: ['docker', 'e2b'] },
      group_fields: {},
      dataset_environments: {},
    })
    const onSubmit = renderForm()
    fillRequiredAndExpand()
    await act(async () => {
      await Promise.resolve()
    })
    const input = screen.getByLabelText(/^Datasets/)
    fireEvent.change(input, { target: { value: 'humaneval' } })
    submit()
    expect(onSubmit).not.toHaveBeenCalled()
    fireEvent.change(screen.getByLabelText(/^Engine/), { target: { value: 'host' } })
    fireEvent.click(screen.getByText('Execution environment', { selector: 'summary' }))
    expect(screen.getByText(/without sandbox isolation/)).toBeVisible()
    submit()
    expect(onSubmit.mock.calls[0][0].sandbox).toEqual({ enabled: false })
    fireEvent.change(input, { target: { value: 'humaneval,mbpp,custom' } })
    expect(screen.getByText(/Unknown execution requirements for custom/)).toBeVisible()
    expect(screen.queryByRole('option', { name: 'Service host' })).toBeNull()
    expect(screen.queryByText(/without sandbox isolation/)).not.toBeInTheDocument()
    submit()
    expect(onSubmit).toHaveBeenCalledOnce()
    fireEvent.change(screen.getByLabelText(/^Engine/), { target: { value: 'docker' } })
    submit()
    expect(onSubmit).toHaveBeenCalledTimes(2)
    vi.mocked(evalOptions).mockImplementation(() => new Promise(() => {}))
  })

  it('configures Harbor through dataset options without enabling the service sandbox', async () => {
    const name = 'terminal_bench_v4_1'
    vi.mocked(evalOptions).mockResolvedValueOnce({
      datasets: [name],
      environments: { [name]: [], humaneval: ['host', 'docker'], gsm8k: [] },
      group_fields: {},
      dataset_environments: { [name]: ['docker', 'e2b'] },
    })
    const onSubmit = renderForm()
    fillRequiredAndExpand()
    await act(async () => {
      await Promise.resolve()
    })
    fireEvent.change(screen.getByLabelText(/^Engine/), { target: { value: 'host' } })
    const datasets = screen.getByLabelText(/^Datasets/)
    fireEvent.change(datasets, { target: { value: name } })
    expect(screen.queryByText(/without sandbox isolation/)).not.toBeInTheDocument()
    expect(screen.queryByLabelText(/^Engine/)).not.toBeInTheDocument()
    submit()
    expect(onSubmit).not.toHaveBeenCalled()
    const field = screen.getByRole('combobox', { name: /Harbor/ })
    fireEvent.change(field, { target: { value: 'e2b' } })
    submit()
    expect(onSubmit.mock.calls[0][0].dataset_args[name].extra_params.environment_type).toBe('e2b')
    expect(onSubmit.mock.calls[0][0]).not.toHaveProperty('sandbox')
    fireEvent.change(datasets, { target: { value: name + ',humaneval' } })
    expect(screen.getByText(/without sandbox isolation/)).toBeVisible()
    submit()
    expect(onSubmit.mock.calls[1][0].sandbox).toEqual({ enabled: false })
    fireEvent.change(screen.getByLabelText(/^Engine/), { target: { value: 'docker' } })
    fireEvent.change(screen.getByLabelText('Manager URL'), { target: { value: 'invalid' } })
    fireEvent.click(screen.getByRole('button', { name: /Remove humaneval/ }))
    fireEvent.change(datasets, { target: { value: 'gsm8k' } })
    submit()
    expect(onSubmit.mock.calls[2][0]).not.toHaveProperty('sandbox')
  })

  it('omits the sandbox key entirely when sandbox is disabled', () => {
    const onSubmit = renderForm()
    fillRequiredAndExpand()

    submit()

    expect(onSubmit).toHaveBeenCalledTimes(1)
    const config = onSubmit.mock.calls[0][0]
    expect(config).not.toHaveProperty('sandbox')
  })

  it('sends only enabled/engine when optional fields are left blank', () => {
    const onSubmit = renderForm()
    fillRequiredAndExpand()
    fireEvent.change(screen.getByLabelText(/^Engine/), { target: { value: 'docker' } })

    submit()

    expect(onSubmit).toHaveBeenCalledTimes(1)
    const config = onSubmit.mock.calls[0][0]
    expect(config.sandbox).toEqual({ enabled: true, engine: 'docker' })
  })

  it('nests manager_config/default_config/pool_size when every field is filled', () => {
    const onSubmit = renderForm()
    fillRequiredAndExpand()
    fireEvent.change(screen.getByLabelText(/^Engine/), { target: { value: 'docker' } })
    fireEvent.change(screen.getByLabelText('Manager URL'), { target: { value: 'https://sandbox.example.com' } })
    fireEvent.change(screen.getByLabelText('Docker Image'), { target: { value: 'my-image:latest' } })
    fireEvent.click(screen.getByText('Advanced sandbox settings', { selector: 'summary' }))
    fireEvent.change(screen.getByLabelText('Code execution pool size'), { target: { value: '3' } })

    submit()

    expect(onSubmit).toHaveBeenCalledTimes(1)
    const config = onSubmit.mock.calls[0][0]
    expect(config.sandbox).toEqual({
      enabled: true,
      engine: 'docker',
      manager_config: { base_url: 'https://sandbox.example.com' },
      default_config: { image: 'my-image:latest' },
      pool_size: 3,
    })
  })

  it('blocks submit and marks the pool size field invalid when pool size is 0', () => {
    const onSubmit = renderForm()
    fillRequiredAndExpand()
    fireEvent.change(screen.getByLabelText(/^Engine/), { target: { value: 'docker' } })
    fireEvent.click(screen.getByText('Advanced sandbox settings', { selector: 'summary' }))
    fireEvent.change(screen.getByLabelText('Code execution pool size'), { target: { value: '0' } })

    submit()

    expect(onSubmit).not.toHaveBeenCalled()
    expect(screen.getByLabelText('Code execution pool size')).toHaveAttribute('aria-invalid', 'true')
  })

  it('requires an explicit E2B connection and pins the official endpoint', () => {
    const onSubmit = renderForm()
    fillRequiredAndExpand()
    fireEvent.change(screen.getByLabelText(/^Engine/), { target: { value: 'e2b' } })
    submit()
    expect(onSubmit).not.toHaveBeenCalled()
    fireEvent.change(screen.getByLabelText('E2B connection'), { target: { value: 'official' } })
    submit()
    expect(onSubmit.mock.calls[0][0].sandbox).toEqual({
      enabled: true, engine: 'e2b', manager_config: { api_url: 'https://api.e2b.app', domain: 'e2b.app' },
    })
  })

  it('reveals an invalid E2B address and keeps the environment open through correction', () => {
    const onSubmit = renderForm()
    fillRequiredAndExpand()
    fireEvent.change(screen.getByLabelText(/^Engine/), { target: { value: 'e2b' } })
    fireEvent.change(screen.getByLabelText('E2B connection'), { target: { value: 'custom' } })
    const address = screen.getByRole('textbox', { name: 'E2B service API URL' })
    const advanced = screen.getByText('Advanced sandbox settings', { selector: 'summary' }).closest('details')
    fireEvent.change(address, { target: { value: 'not-an-address' } })
    fireEvent.click(screen.getByText('Execution environment', { selector: 'summary' }))
    expect(address).not.toBeVisible()

    submit()
    act(() => {
      vi.advanceTimersToNextFrame()
    })
    expect(address).toHaveFocus()
    expect(address).toHaveAttribute('aria-invalid', 'true')
    expect(advanced).not.toHaveAttribute('open')
    expect(onSubmit).not.toHaveBeenCalled()

    fireEvent.change(address, { target: { value: 'https://sandbox.example' } })
    expect(address).not.toHaveAttribute('aria-invalid', 'true')
    expect(address).toBeVisible()
    expect(address).toHaveFocus()
    expect(screen.getByLabelText('Temporary E2B API Key')).toBeVisible()
  })
})
