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

describe('single report offline HTML export', () => {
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
    const sharedTokens = ['--bg', '--bg-card', '--bg-card2', '--text', '--text-muted', '--border', '--border-md', '--accent']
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
