import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { ReportData } from '@/api/types'
import type { MetricSemantics } from '@/domain/metric'
import {
  buildSingleReportFilename,
  escapeHtml,
  renderSingleReportHtml,
  sanitizeExportFilename,
} from './reportExport'
import { SINGLE_REPORT_EXPORT_CSS } from './reportExportStyles'

const ACC_SEMANTICS: MetricSemantics = {
  semantic_id: 'quality.accuracy',
  metric_name: 'Accuracy',
  kind: 'quality',
  direction: 'higher_is_better',
  value_range: { min: 0, max: 1 },
  display_kind: 'percent',
  display_multiplier: 100,
  display_unit: '%',
  display_precision: 1,
}

const WER_SEMANTICS: MetricSemantics = {
  semantic_id: 'quality.wer',
  metric_name: 'WER',
  kind: 'quality',
  direction: 'lower_is_better',
  value_range: { min: 0, max: 1 },
  display_kind: 'percent',
  display_multiplier: 100,
  display_unit: '%',
  display_precision: 1,
}

function makeReport(overrides: Partial<ReportData> = {}): ReportData {
  return {
    schema_version: 2,
    name: 'qwen-plus@gsm8k',
    model_name: 'qwen-plus',
    dataset_name: 'gsm8k',
    dataset_pretty_name: 'GSM8K',
    analysis: '',
    num: 10,
    primary_metric_identity: { name: 'acc', aggregation: 'mean', dimensions: {} },
    metrics: [
      {
        identity: { name: 'acc', aggregation: 'mean', dimensions: {} },
        legacy_name: 'acc',
        score: 0.85,
        num: 10,
        num_correct: 8,
        semantics: ACC_SEMANTICS,
        categories: [
          {
            name: ['default'],
            score: 0.85,
            num: 10,
            num_correct: 8,
            subsets: [
              { name: 'main', score: 0.85, num: 8, num_correct: 7 },
              { name: 'hard', score: 0, num: 2, num_correct: 0 },
            ],
          },
        ],
      },
    ],
    ...overrides,
  }
}

const FIXED_DATE = new Date('2026-12-22T04:30:00Z')

function parseHtml(html: string): Document {
  return new DOMParser().parseFromString(html, 'text/html')
}

function metaEntries(doc: Document): Record<string, string> {
  const entries: Record<string, string> = {}
  for (const item of doc.querySelectorAll('.meta-item')) {
    const label = item.querySelector('.meta-label')?.textContent?.trim() ?? ''
    const value = item.querySelector('.meta-value')?.textContent?.trim() ?? ''
    entries[label] = value
  }
  return entries
}

function readTable(table: Element | null | undefined): { headers: string[]; rows: string[][] } {
  if (!table) throw new Error('expected table in export')
  return {
    headers: Array.from(table.querySelectorAll('thead th'), (th) => th.textContent?.trim() ?? ''),
    rows: Array.from(table.querySelectorAll('tbody tr'), (tr) =>
      Array.from(tr.querySelectorAll('td'), (td) => td.textContent?.trim() ?? ''),
    ),
  }
}

function summaryTable(doc: Document): Element {
  const table = doc.querySelector('section.card table')
  if (!table) throw new Error('expected dataset summary table')
  return table
}

function detailSection(doc: Document): Element {
  const section = doc.querySelectorAll('section.card')[1]
  if (!section) throw new Error('expected dataset detail section')
  return section
}

function renderExport(report: ReportData | ReportData[], locale: 'en' | 'zh' = 'en'): string {
  return renderSingleReportHtml({
    reportList: Array.isArray(report) ? report : [report],
    modelName: 'qwen-plus',
    reportRef: '20261222_120000/qwen-plus',
    rootPath: './outputs',
    locale,
    theme: 'dark',
    exportedAt: FIXED_DATE,
  })
}

function makeIncompleteReport(overrides: Partial<ReportData> = {}): ReportData {
  return makeReport({
    num: 1,
    metrics: [
      {
        identity: { name: 'acc', aggregation: 'mean', dimensions: {} },
        legacy_name: 'acc',
        score: 1,
        num: 1,
        num_correct: 1,
        semantics: ACC_SEMANTICS,
        categories: [
          {
            name: ['default'],
            score: 1,
            num: 1,
            num_correct: 1,
            subsets: [{ name: 'main', score: 1, num: 1, num_correct: 1 }],
          },
        ],
      },
    ],
    execution_summary: { requested: 10, succeeded: 1, errored: 9, incomplete: true },
    ...overrides,
  })
}

function makeWeightedWerReport(overrides: Partial<ReportData> = {}): ReportData {
  return makeReport({
    name: 'mock@librispeech',
    model_name: 'mock',
    dataset_name: 'librispeech',
    dataset_pretty_name: 'LibriSpeech',
    num: 20,
    primary_metric_identity: { name: 'wer', aggregation: 'weighted_mean', dimensions: {} },
    metrics: [
      {
        identity: { name: 'wer', aggregation: 'weighted_mean', dimensions: {} },
        legacy_name: null,
        score: 0.05,
        macro_score: 0.05,
        num: 20,
        num_correct: null,
        semantics: {
          semantic_id: 'quality.wer.ratio',
          metric_name: 'WER',
          kind: 'quality',
          direction: 'lower_is_better',
          value_range: { min: 0, max: 1 },
          display_kind: 'percent',
          display_multiplier: 100,
          display_unit: '%',
          display_precision: 1,
        },
        categories: [
          {
            name: ['default'],
            score: 0.05,
            macro_score: 0.05,
            num: 20,
            num_correct: null,
            subsets: [
              {
                name: 'test_clean',
                score: 0.05,
                num: 20,
                num_correct: null,
                metadata: { weighted: true, samples: 2, total_weight: 20 },
                is_aggregate: false,
              },
            ],
          },
        ],
      },
    ],
    execution_summary: { requested: 2, succeeded: 2, errored: 0, incomplete: false, subsets: {} },
    ...overrides,
  })
}

describe('single report offline HTML export', () => {
  it('keeps the incomplete run score at 100% while separating requested and scored counts', () => {
    const html = renderExport(makeIncompleteReport())
    const doc = parseHtml(html)

    const meta = metaEntries(doc)
    expect(meta['Requested samples']).toBe('10')
    expect(meta['Total Samples']).toBeUndefined()

    const summary = readTable(summaryTable(doc))
    expect(summary.headers).toEqual(['Dataset', 'Metric', 'Score', 'Scored samples', 'Requested samples'])
    expect(summary.rows).toHaveLength(1)
    expect(summary.rows[0][2]).toBe('100%')
    expect(summary.rows[0][3]).toBe('1')

    const notice = doc.querySelector('.notice-warning')
    expect(notice).not.toBeNull()
    expect(notice?.textContent).toContain('Incomplete evaluation')
    expect(summary.rows[0][4]).toBe('10')

    const detail = detailSection(doc)
    expect(detail.querySelector('.dataset-header .muted')?.textContent).toBe(
      'Requested samples: 10 · Scored samples: 1',
    )
    const subsetTable = readTable(detail.querySelector('table'))
    expect(subsetTable.headers).toEqual(['Subset', 'Metric', 'Score', 'Samples', 'Correct'])
    expect(subsetTable.rows).toHaveLength(1)
    expect(subsetTable.rows[0][0]).toBe('main')
    expect(subsetTable.rows[0][2]).toBe('100%')
    expect(subsetTable.rows[0][3]).toBe('1')
    expect(html).not.toMatch(/<script\b/i)
    expect(html).not.toMatch(/https?:\/\//i)
  })

  it('renders the incomplete labels in Chinese', () => {
    const doc = parseHtml(renderExport(makeIncompleteReport(), 'zh'))

    expect(metaEntries(doc)['请求样本数']).toBe('10')
    expect(readTable(summaryTable(doc)).headers).toEqual(['数据集', '指标', '得分', '已评分样本数', '请求样本数'])
    expect(doc.querySelector('.notice-warning')?.textContent).toContain('评测未完成')
    expect(detailSection(doc).querySelector('.dataset-header .muted')?.textContent).toBe(
      '请求样本数: 10 · 已评分样本数: 1',
    )
  })

  it('does not flag a completed run and keeps both counts equal', () => {
    const report = makeReport({
      execution_summary: { requested: 10, succeeded: 10, errored: 0, incomplete: false },
    })
    const doc = parseHtml(renderExport(report))

    expect(metaEntries(doc)['Requested samples']).toBe('10')
    const summary = readTable(summaryTable(doc))
    expect(summary.headers).toEqual(['Dataset', 'Metric', 'Score', 'Scored samples', 'Requested samples'])
    expect(summary.rows[0][2]).toBe('85%')
    expect(summary.rows[0][3]).toBe('10')
    expect(doc.querySelector('.notice-warning')).toBeNull()
    expect(detailSection(doc).querySelector('.dataset-header .muted')?.textContent).toBe(
      'Requested samples: 10 · Scored samples: 10',
    )
  })

  it('keeps legacy reports without execution metadata free of fabricated requested counts', () => {
    const doc = parseHtml(renderExport(makeReport()))
    expect(metaEntries(doc)['Total Samples']).toBe('10')
    expect(metaEntries(doc)['Requested samples']).toBeUndefined()
    const summary = readTable(summaryTable(doc))
    expect(summary.headers).toEqual(['Dataset', 'Metric', 'Score', 'Scored samples'])
    expect(summary.rows[0].slice(2)).toEqual(['85%', '10'])
    expect(doc.querySelector('.notice-warning')).toBeNull()
  })

  it('keeps counts and incomplete flags specific to each dataset in a mixed report', () => {
    const legacy = makeReport({ dataset_name: 'legacy', dataset_pretty_name: 'Legacy' })
    const doc = parseHtml(renderExport([makeIncompleteReport(), legacy]))
    expect(metaEntries(doc)['Requested samples']).toBeUndefined()
    const { rows } = readTable(summaryTable(doc))
    expect(rows[0][0]).toContain('Incomplete')
    expect(rows[1][0]).not.toContain('Incomplete')
    expect(rows.map((row) => row.slice(2))).toEqual([['100%', '1', '10'], ['85%', '10', '—']])
  })

  it.each([
    { requested: 0, scored: 0, score: 0, incomplete: false },
    { requested: 10, scored: 0, score: 0, incomplete: true },
    { requested: 10, scored: 8, score: 0.75, incomplete: false },
    { requested: undefined, scored: 3, score: 1, incomplete: true },
  ])('handles requested=$requested, scored=$scored and incomplete=$incomplete', ({
    requested, scored, score, incomplete,
  }) => {
    const report = makeReport({
      num: scored,
      execution_summary: { requested, incomplete },
    })
    report.metrics[0] = { ...report.metrics[0], score, num: scored, categories: [] }
    const doc = parseHtml(renderExport(report))
    const meta = metaEntries(doc)
    expect(meta['Requested samples']).toBe(requested?.toString())
    if (requested === undefined) expect(meta['Total Samples']).toBe('3')
    const { rows } = readTable(summaryTable(doc))
    expect(rows[0][2]).toBe(`${score * 100}%`)
    expect(rows[0][3]).toBe(String(scored))
    expect(Boolean(doc.querySelector('.notice-warning'))).toBe(incomplete)
  })

  it('never substitutes requested or report totals for an unavailable primary count', () => {
    const report = makeIncompleteReport()
    Reflect.deleteProperty(report.metrics[0], 'num')
    const html = renderExport(report)
    const { rows } = readTable(summaryTable(parseHtml(html)))
    expect(rows[0].slice(2)).toEqual(['100%', '—', '10'])
    expect(html).not.toMatch(/\b(undefined|null|NaN)\b/)
  })

  it('uses metadata.samples instead of weighted num for corpus WER across summary, detail header, and subset rows', () => {
    const doc = parseHtml(renderExport(makeWeightedWerReport()))

    expect(metaEntries(doc)['Requested samples']).toBe('2')

    const summary = readTable(summaryTable(doc))
    expect(summary.headers).toEqual(['Dataset', 'Metric', 'Score', 'Scored samples', 'Requested samples'])
    expect(summary.rows).toHaveLength(1)
    expect(summary.rows[0].slice(2)).toEqual(['5%', '2', '2'])

    const detail = detailSection(doc)
    expect(detail.querySelector('.dataset-header .muted')?.textContent).toBe(
      'Requested samples: 2 · Scored samples: 2',
    )
    const subsetTable = readTable(detail.querySelector('table'))
    expect(subsetTable.rows).toHaveLength(1)
    expect(subsetTable.rows[0]).toEqual(['test_clean', 'WER ↓', '5%', '2'])
    expect(doc.querySelector('.notice-warning')).toBeNull()
  })

  it('uses metadata.samples for weighted reports without execution_summary', () => {
    const doc = parseHtml(renderExport(makeWeightedWerReport({ execution_summary: undefined })))

    expect(metaEntries(doc)['Total Samples']).toBe('2')
    expect(metaEntries(doc)['Requested samples']).toBeUndefined()
    expect(readTable(summaryTable(doc)).rows[0].slice(2)).toEqual(['5%', '2'])
    expect(detailSection(doc).querySelector('.dataset-header .muted')?.textContent).toBe('Samples: 2')
    expect(readTable(detailSection(doc).querySelector('table')).rows[0]).toEqual(['test_clean', 'WER ↓', '5%', '2'])
  })

  it('marks weighted sample counts as unavailable when metadata.samples is missing', () => {
    const report = makeWeightedWerReport()
    report.metrics[0].categories[0].subsets[0].metadata = { weighted: true, total_weight: 20 }
    const doc = parseHtml(renderExport(report))

    expect(metaEntries(doc)['Requested samples']).toBe('2')
    expect(readTable(summaryTable(doc)).rows[0].slice(2)).toEqual(['5%', '—', '2'])
    expect(detailSection(doc).querySelector('.dataset-header .muted')?.textContent).toBe(
      'Requested samples: 2 · Scored samples: —',
    )
    expect(readTable(detailSection(doc).querySelector('table')).rows[0]).toEqual(['test_clean', 'WER ↓', '5%', '—'])

    const legacyDoc = parseHtml(renderExport({ ...report, execution_summary: undefined }))
    expect(metaEntries(legacyDoc)['Total Samples']).toBe('—')
    expect(readTable(summaryTable(legacyDoc)).rows[0].slice(2)).toEqual(['5%', '—'])
    expect(detailSection(legacyDoc).querySelector('.dataset-header .muted')?.textContent).toBe('Samples: —')
  })

  it('separates requested, scored, and weight values on incomplete weighted runs', () => {
    const report = makeWeightedWerReport({
      execution_summary: { requested: 10, succeeded: 2, errored: 8, incomplete: true, subsets: {} },
    })
    const doc = parseHtml(renderExport(report))

    expect(metaEntries(doc)['Requested samples']).toBe('10')
    expect(doc.querySelector('.notice-warning')?.textContent).toContain('Incomplete evaluation')
    expect(readTable(summaryTable(doc)).rows[0].slice(2)).toEqual(['5%', '2', '10'])
    expect(detailSection(doc).querySelector('.dataset-header .muted')?.textContent).toBe(
      'Requested samples: 10 · Scored samples: 2',
    )
    expect(readTable(detailSection(doc).querySelector('table')).rows[0]).toEqual(['test_clean', 'WER ↓', '5%', '2'])
  })

  it('handles weighted edge cases: zero samples, multiple subsets, aggregates, and partial missing metadata', () => {
    const multi = makeWeightedWerReport({
      num: 50,
      execution_summary: undefined,
      metrics: [
        {
          ...makeWeightedWerReport().metrics[0],
          num: 50,
          categories: [
            {
              name: ['default'],
              score: 0.05,
              num: 50,
              subsets: [
                {
                  name: 'test_clean',
                  score: 0.05,
                  num: 20,
                  metadata: { weighted: true, samples: 2, total_weight: 20 },
                  is_aggregate: false,
                },
                {
                  name: 'test_other',
                  score: 0.05,
                  num: 30,
                  metadata: { weighted: true, samples: 3, total_weight: 30 },
                  is_aggregate: false,
                },
                {
                  name: 'silent',
                  score: 0,
                  num: 0,
                  metadata: { weighted: true, samples: 0, total_weight: 0 },
                  is_aggregate: false,
                },
                {
                  name: 'OVERALL',
                  score: 0.05,
                  num: 50,
                  metadata: { weighted: true, samples: 5, total_weight: 50 },
                  is_aggregate: true,
                },
              ],
            },
          ],
        },
      ],
    })
    const multiDoc = parseHtml(renderExport(multi))
    expect(metaEntries(multiDoc)['Total Samples']).toBe('5')
    expect(readTable(summaryTable(multiDoc)).rows[0].slice(2)).toEqual(['5%', '5'])
    expect(detailSection(multiDoc).querySelector('.dataset-header .muted')?.textContent).toBe('Samples: 5')
    expect(readTable(detailSection(multiDoc).querySelector('table')).rows.map((r) => [r[0], r[3]])).toEqual([
      ['test_clean', '2'],
      ['test_other', '3'],
      ['silent', '0'],
    ])

    const partial = makeWeightedWerReport({
      execution_summary: undefined,
      metrics: [
        {
          ...makeWeightedWerReport().metrics[0],
          num: 50,
          categories: [
            {
              name: ['default'],
              score: 0.05,
              num: 50,
              subsets: [
                {
                  name: 'test_clean',
                  score: 0.05,
                  num: 20,
                  metadata: { weighted: true, samples: 2, total_weight: 20 },
                },
                {
                  name: 'test_other',
                  score: 0.05,
                  num: 30,
                  metadata: { weighted: true, total_weight: 30 },
                },
              ],
            },
          ],
        },
      ],
    })
    const partialDoc = parseHtml(renderExport(partial))
    expect(metaEntries(partialDoc)['Total Samples']).toBe('—')
    expect(readTable(summaryTable(partialDoc)).rows[0].slice(2)).toEqual(['5%', '—'])
    expect(detailSection(partialDoc).querySelector('.dataset-header .muted')?.textContent).toBe('Samples: —')
    expect(readTable(detailSection(partialDoc).querySelector('table')).rows.map((r) => [r[0], r[3]])).toEqual([
      ['test_clean', '2'],
      ['test_other', '—'],
    ])
  })

  it('keeps invalid metadata counts unavailable and avoids double-counting duplicate weighted subset names', () => {
    const invalid = makeWeightedWerReport({
      execution_summary: undefined,
      metrics: [
        {
          ...makeWeightedWerReport().metrics[0],
          categories: [
            {
              name: ['a'],
              score: 0.05,
              num: 20,
              subsets: [
                {
                  name: 'test_clean',
                  score: 0.05,
                  num: 20,
                  metadata: { weighted: true, samples: -1, total_weight: 20 },
                },
              ],
            },
          ],
        },
      ],
    })
    expect(readTable(summaryTable(parseHtml(renderExport(invalid)))).rows[0][3]).toBe('—')

    const duplicated = makeWeightedWerReport({
      execution_summary: undefined,
      metrics: [
        {
          ...makeWeightedWerReport().metrics[0],
          num: 40,
          categories: [
            {
              name: ['a'],
              score: 0.05,
              num: 20,
              subsets: [
                { name: 'test_clean', score: 0.05, num: 20, metadata: { weighted: true, samples: 2, total_weight: 20 } },
              ],
            },
            {
              name: ['b'],
              score: 0.05,
              num: 20,
              subsets: [
                { name: 'test_clean', score: 0.05, num: 20, metadata: { weighted: true, samples: 2, total_weight: 20 } },
              ],
            },
          ],
        },
      ],
    })
    expect(readTable(summaryTable(parseHtml(renderExport(duplicated)))).rows[0][3]).toBe('—')
  })

  it('preserves mixed exports with weighted and ordinary datasets', () => {
    const weighted = makeWeightedWerReport({ execution_summary: undefined })
    const ordinary = makeReport()
    const doc = parseHtml(renderExport([weighted, ordinary]))
    expect(metaEntries(doc)['Total Samples']).toBe('12')
    expect(readTable(summaryTable(doc)).rows.map((row) => [row[0], row[2], row[3]])).toEqual([
      ['LibriSpeechlibrispeech', '5%', '2'],
      ['GSM8Kgsm8k', '85%', '10'],
    ])

    const missingWeighted = makeWeightedWerReport({ execution_summary: undefined })
    missingWeighted.metrics[0].categories[0].subsets[0].metadata = { weighted: true, total_weight: 20 }
    const mixedMissingDoc = parseHtml(renderExport([missingWeighted, ordinary]))
    expect(metaEntries(mixedMissingDoc)['Total Samples']).toBe('—')
    expect(readTable(summaryTable(mixedMissingDoc)).rows.map((row) => row[3])).toEqual(['—', '10'])
  })

  it('renders English light-theme HTML with summary, subsets, metadata and zero external resources', () => {
    const html = renderSingleReportHtml({
      reportList: [makeReport()],
      modelName: 'qwen-plus',
      reportRef: '20261222_120000/qwen-plus',
      rootPath: './outputs',
      locale: 'en',
      theme: 'light',
      exportedAt: FIXED_DATE,
    })

    expect(html).toContain('<!doctype html>')
    expect(html).toContain('<html lang="en" data-theme="light">')
    expect(html).toContain('qwen-plus')
    expect(html).toContain('Evaluation Report')
    expect(html).toContain('GSM8K')
    expect(html).toContain('85%')
    expect(html).toContain('0%')
    expect(html).toContain('20261222_120000/qwen-plus')
    expect(html).toContain('./outputs')
    expect(html).toContain('Correct')
    expect(html).not.toMatch(/<script\b/i)
    expect(html).not.toMatch(/https?:\/\//i)
  })

  it('renders Chinese dark-theme HTML and lower-is-better metric direction', () => {
    const werReport = makeReport({
      dataset_name: 'librispeech',
      dataset_pretty_name: 'LibriSpeech',
      primary_metric_identity: { name: 'wer', aggregation: 'mean', dimensions: {} },
      metrics: [
        {
          identity: { name: 'wer', aggregation: 'mean', dimensions: {} },
          legacy_name: 'wer',
          score: 0.123,
          num: 50,
          semantics: WER_SEMANTICS,
          categories: [
            {
              name: ['default'],
              score: 0.123,
              num: 50,
              subsets: [{ name: 'test_clean', score: 0.123, num: 50 }],
            },
          ],
        },
      ],
    })

    const html = renderSingleReportHtml({
      reportList: [werReport],
      modelName: 'asr-model',
      reportRef: '20261222_120000/asr-model',
      rootPath: './outputs',
      locale: 'zh',
      theme: 'dark',
      exportedAt: FIXED_DATE,
    })

    expect(html).toContain('<html lang="zh-CN" data-theme="dark">')
    expect(html).toContain('离线 HTML 报告')
    expect(html).toContain('评测报告')
    expect(html).toContain('数据集汇总')
    expect(html).toContain('WER ↓')
    expect(html).toContain('12.3%')
    expect(html).not.toMatch(/<script\b/i)
    expect(html).not.toMatch(/https?:\/\//i)
  })

  it('HTML-escapes all dynamic text including adversarial script and img payloads', () => {
    const payload = '<script>alert(1)</script>'
    const imgPayload = '<img src=x onerror="alert(2)">'
    const tricky = 'A & B "quoted" \'single\''
    const report = makeReport({
      model_name: payload,
      dataset_name: tricky,
      dataset_pretty_name: imgPayload,
      metrics: [
        {
          identity: { name: 'acc', aggregation: 'mean', dimensions: {} },
          legacy_name: 'acc',
          score: 0.5,
          num: 2,
          semantics: ACC_SEMANTICS,
          categories: [
            {
              name: ['default'],
              score: 0.5,
              num: 2,
              subsets: [{ name: `</style>${payload}`, score: 0.5, num: 2 }],
            },
          ],
        },
      ],
    })

    const html = renderSingleReportHtml({
      reportList: [report],
      modelName: payload,
      reportRef: `run/${payload}`,
      rootPath: `/tmp/${imgPayload}`,
      locale: 'en',
      theme: 'dark',
      exportedAt: FIXED_DATE,
    })

    expect(html).not.toMatch(/<script\b/i)
    expect(html).not.toContain('<img src=x')
    expect(html).toContain(escapeHtml(payload))
    expect(html).toContain(escapeHtml(imgPayload))
    expect(html).toContain(escapeHtml(tricky))
  })

  it('handles empty reports, missing subsets, and non-finite scores gracefully', () => {
    const emptyHtml = renderSingleReportHtml({
      reportList: [],
      modelName: 'empty-model',
      reportRef: 'run/empty-model',
      rootPath: './outputs',
      locale: 'en',
      theme: 'light',
      exportedAt: FIXED_DATE,
    })
    expect(emptyHtml).toContain('No dataset results are available in this report.')

    const missingScoreReport = makeReport({
      primary_metric_identity: { name: 'acc', aggregation: 'mean', dimensions: {} },
      metrics: [
        {
          identity: { name: 'acc', aggregation: 'mean', dimensions: {} },
          score: Number.NaN,
          num: 0,
          semantics: ACC_SEMANTICS,
          categories: [],
        },
      ],
    })
    const missingHtml = renderSingleReportHtml({
      reportList: [missingScoreReport],
      modelName: 'nan-model',
      reportRef: 'run/nan-model',
      rootPath: './outputs',
      locale: 'en',
      theme: 'dark',
      exportedAt: FIXED_DATE,
    })
    expect(missingHtml).toContain('—')
    expect(missingHtml).toContain('No subset-level scores were recorded for this dataset.')
  })

  it('excludes derived aggregate subsets while keeping leaf subsets in synthetic categories', () => {
    const polyMathReport = makeReport({
      dataset_name: 'poly_math',
      dataset_pretty_name: 'PolyMath',
      metrics: [
        {
          identity: { name: 'accuracy', aggregation: 'weighted_mean', dimensions: { weighting: 'difficulty' } },
          score: 0.75,
          num: 30,
          semantics: ACC_SEMANTICS,
          categories: [
            {
              name: ['-'],
              score: 0.75,
              num: 30,
              subsets: [
                { name: 'en', score: 0.8, num: 15, num_correct: Number.NaN },
                { name: 'zh', score: 0.7, num: 15 },
                { name: 'OVERALL', score: 0.75, num: 30, is_aggregate: true },
              ],
            },
          ],
        },
      ],
    })

    const html = renderSingleReportHtml({
      reportList: [polyMathReport],
      modelName: 'qwen-plus',
      reportRef: '20261222_120000/qwen-plus',
      rootPath: './outputs',
      locale: 'en',
      theme: 'light',
      exportedAt: FIXED_DATE,
    })

    expect(html).toContain('<td>en</td>')
    expect(html).toContain('<td>zh</td>')
    expect(html).not.toContain('OVERALL')
    expect(html).not.toContain('>Correct<')
    expect(html).not.toContain('<div class="container">')
  })

  it('sanitizes exported filenames across invalid characters and edge cases', () => {
    expect(sanitizeExportFilename('org/model:v1*?"<>| test')).toBe('org-model-v1-test')
    expect(sanitizeExportFilename('  ...  ')).toBe('evalscope-report')
    expect(sanitizeExportFilename('a\u0000b\u001fc')).toBe('a-b-c')
    expect(buildSingleReportFilename('Qwen/Qwen2.5:7B', 'run/qwen')).toBe('Qwen-Qwen2.5-7B-report.html')
  })

  it('keeps standalone stylesheet tokens aligned with src/index.css', () => {
    const indexCss = readFileSync(resolve(process.cwd(), 'src/index.css'), 'utf-8')
    const sharedTokens = [
      '--bg',
      '--bg-card',
      '--bg-card2',
      '--text',
      '--text-muted',
      '--border',
      '--border-md',
      '--accent',
      '--warning-color',
      '--warning-bg',
      '--warning-border',
      '--warning-text',
    ]
    const darkStart = indexCss.indexOf('[data-theme="dark"] {')
    const lightStart = indexCss.indexOf('[data-theme="light"] {')
    const darkBlock = indexCss.slice(darkStart, lightStart)
    const lightBlock = indexCss.slice(lightStart)
    const exportDarkBlock = SINGLE_REPORT_EXPORT_CSS.slice(0, SINGLE_REPORT_EXPORT_CSS.indexOf(':root[data-theme="light"]'))
    const exportLightBlock = SINGLE_REPORT_EXPORT_CSS.slice(SINGLE_REPORT_EXPORT_CSS.indexOf(':root[data-theme="light"]'))

    for (const token of sharedTokens) {
      const darkMatch = darkBlock.match(new RegExp(`${token}:\\s*([^;]+);`))
      const lightMatch = lightBlock.match(new RegExp(`${token}:\\s*([^;]+);`))
      expect(darkMatch, `missing dark token ${token} in index.css`).not.toBeNull()
      expect(lightMatch, `missing light token ${token} in index.css`).not.toBeNull()
      expect(exportDarkBlock).toContain(`${token}: ${darkMatch![1].trim()};`)
      expect(exportLightBlock).toContain(`${token}: ${lightMatch![1].trim()};`)
    }
  })
})
