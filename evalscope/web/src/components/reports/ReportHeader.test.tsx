import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { MemoryRouter } from 'react-router-dom'
import { LocaleProvider } from '@/contexts/LocaleContext'
import ReportHeader from './ReportHeader'

afterEach(cleanup)

it('keeps the model and task totals without duplicate benchmark links', () => {
  render(
    <MemoryRouter>
      <LocaleProvider>
        <ReportHeader
          modelName="m"
          datasetCount={3}
          totalSamples={160}
          htmlReportUrl="/report.html"
          reportsUrl="/reports"
        />
      </LocaleProvider>
    </MemoryRouter>,
  )
  expect(screen.getByRole('heading', { level: 1, name: 'm' })).toBeInTheDocument()
  expect(screen.getByText('3 datasets · 160 samples')).toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'View HTML Report' })).toBeInTheDocument()
  expect(screen.queryByRole('button', { pressed: true })).not.toBeInTheDocument()
  expect(screen.queryByText('Average Score')).not.toBeInTheDocument()
})

it('wires export HTML action and disabled state', () => {
  const onExport = vi.fn()
  const { rerender } = render(
    <MemoryRouter>
      <LocaleProvider>
        <ReportHeader
          modelName="m"
          datasetCount={1}
          totalSamples={10}
          htmlReportUrl="/report.html"
          reportsUrl="/reports"
          onExportHtml={onExport}
        />
      </LocaleProvider>
    </MemoryRouter>,
  )
  const button = screen.getByRole('button', { name: 'Export HTML' })
  fireEvent.click(button)
  expect(onExport).toHaveBeenCalledTimes(1)

  rerender(
    <MemoryRouter>
      <LocaleProvider>
        <ReportHeader
          modelName="m"
          datasetCount={0}
          totalSamples={0}
          htmlReportUrl="/report.html"
          reportsUrl="/reports"
          onExportHtml={onExport}
          exportDisabled
        />
      </LocaleProvider>
    </MemoryRouter>,
  )
  expect(screen.getByRole('button', { name: 'Export HTML' })).toBeDisabled()
})
