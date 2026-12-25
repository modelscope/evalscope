import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { Translate } from '@/contexts/LocaleContext'
import { buildScoreMatrix, signedDifference, type ComparisonMode } from '@/domain/compare/scoreMatrix'
import { formatMetric, type MetricSemantics } from '@/domain/metric'
import { RATIO_PERCENT_SEMANTICS } from '@/domain/report/primaryMetrics'
import { lookupTranslation } from '@/i18n/translations'
import { scoreBg, scoreColor } from '@/utils/colorScale'
import { scoreMatrixFilename, scoreMatrixHtml } from './scoreMatrixExport'
import { scoreMatrixStyles } from './scoreMatrixExportStyles'

const date = new Date('2026-12-09T01:02:03Z')
const special = `&<>"'<script>alert(1)</script>`
const encoded = '&amp;&lt;&gt;&quot;&#39;&lt;script&gt;alert(1)&lt;/script&gt;'
const shortSpecial = 'A&B<lite>'
const encodedShort = 'A&amp;B&lt;lite&gt;'
const higher = RATIO_PERCENT_SEMANTICS
const lower: MetricSemantics = {
  ...higher, direction: 'lower_is_better', display_kind: 'number', display_unit: 's', display_multiplier: 1,
}
const diagnostic: MetricSemantics = { ...lower, kind: 'diagnostic', direction: 'none', display_unit: '' }
const data = [
  { dataset_id: 'a', dataset: special, metric: `Accuracy ↑ · ${special}`, first: 0, next: 0.75, next_best: true },
  { dataset_id: 'b', dataset: 'Speed', metric: 'Time ↓', first: 0.8, next: 0.2, next_best: true },
  { dataset_id: 'c', dataset: 'Usage', metric: 'Count', first: 0, next: 2 },
  { dataset_id: 'd', dataset: 'Sparse', metric: 'Count', first: null, next: 0, third: NaN },
]

const t: Translate = (key, vars) => {
  const text = lookupTranslation('zh', key)
  if (!vars) return text
  return text.replace(/\$\{(\w+)\}/g, (match, name) => (name in vars ? String(vars[name]) : match))
}

function snapshot(mode: ComparisonMode = 'baseline', baseline = 'first', translate: Translate = t) {
  const matrix = buildScoreMatrix({
    data,
    reportKeys: ['first', 'next', 'third', 'fourth'],
    scoreSemantics: { a: higher, b: lower, c: diagnostic },
    displayNames: { first: shortSpecial, next: 'Other model' },
    displayLabels: { first: special, next: `Other model · ${special}` },
    mode,
    baseline,
    baselineLabel: translate('compare.baseline'),
  })
  const html = scoreMatrixHtml(matrix, 'zh', 'light', date, translate)
  const doc = new DOMParser().parseFromString(html, 'text/html')
  return { html, doc, rows: Array.from(doc.querySelectorAll('tbody tr'), row => row.querySelectorAll('td')) }
}

describe('offline score matrix', () => {
  it('uses the metric format, direction and unit for each primary value and signed delta', () => {
    const { rows, doc } = snapshot()
    const metrics = [higher, lower, diagnostic]
    for (const [i, semantics] of metrics.entries()) {
      const { first, next } = data[i]
      const cell = rows[1][i]
      expect(cell.firstChild?.textContent).toBe(formatMetric(next, semantics).primary)
      expect(cell.querySelector('.delta')?.textContent).toBe(signedDifference(next - first!, semantics))
      expect(rows[0][i].querySelector('.delta')?.textContent).toBe('基准')
    }
    for (const i of [0, 1]) {
      expect(rows[1][i].style.backgroundColor).toContain('var(--success)')
      expect(rows[1][i].querySelector<HTMLElement>('.delta')?.style.color).toBe('var(--success)')
    }
    expect(rows[1][2].style.backgroundColor).toBe('var(--bg-deep)')
    expect(rows[1][2].querySelector<HTMLElement>('.delta')?.style.color).toBe('var(--text-muted)')
    const rowHeaders = doc.querySelectorAll<HTMLTableCellElement>('tbody th')
    expect(rowHeaders[0].querySelector('.record')).toBeNull()
    expect(rowHeaders[1].querySelector('.record')?.textContent).toBe('2 优 · 0 平 · 0 劣')
    expect(rowHeaders[1].querySelector<HTMLElement>('.record')?.title).toBe(t('compare.recordHint'))
    expect(rowHeaders[2].querySelector('.record')).toBeNull()
    expect(rowHeaders[3].querySelector('.record')).toBeNull()
    expect(doc.documentElement.lang).toBe('zh')
    expect(doc.documentElement.dataset.theme).toBe('light')
    expect(doc.querySelector('header')?.textContent).toContain(`相对基准 · 基准: ${shortSpecial}`)
    expect(doc.querySelector('time')?.dateTime).toBe(date.toISOString())
  })

  it('distinguishes zero and zero percent from null, undefined and NaN, including a missing baseline', () => {
    const { rows } = snapshot()
    expect(rows[0][0].firstChild?.textContent).toBe('0%')
    expect(rows[0][2].firstChild?.textContent).toBe('0')
    for (const index of [0, 2, 3]) expect(rows[index][3].textContent).toBe('—')
    expect(rows[0][3].style.color).toBe('var(--text-muted)')
    expect(rows[1][3].firstChild?.textContent).toBe('0')
    expect(rows[1][3].querySelector('.delta')?.textContent).toBe('—')
    expect(rows[1][3].querySelector<HTMLElement>('.delta')?.style.color).toBe('var(--text-muted)')
    expect(rows[1][3].style.backgroundColor).toBe('var(--bg-deep)')
  })

  it('follows a new baseline and omits every baseline marker, record and delta in absolute mode', () => {
    const changed = snapshot('baseline', 'next')
    expect(changed.doc.querySelector('header')?.textContent).toContain('基准: Other model')
    expect(changed.rows[0][0].querySelector('.delta')?.textContent).toBe('-75 pp')
    expect(changed.rows[0][0].style.backgroundColor).toContain('var(--danger)')
    const changedHeaders = changed.doc.querySelectorAll<HTMLTableCellElement>('tbody th')
    expect(changedHeaders[0].querySelector('.record')?.textContent).toBe('0 优 · 0 平 · 2 劣')
    expect(changedHeaders[1].querySelector('.record')).toBeNull()
    expect(changed.doc.querySelector('.badge')?.parentElement?.title).toBe(`Other model · ${special}`)
    expect(changed.doc.querySelector('td .dot')).toBeNull()

    const { doc, rows } = snapshot('absolute', 'next')
    expect(doc.querySelector('.delta, .badge, .record')).toBeNull()
    expect(doc.body.textContent).not.toMatch(/基准| pp|优 ·/)
    expect(doc.body.textContent).toContain('绝对分数')
    expect(rows[0][0].textContent).toBe('0%')
    const bestDot = rows[1][0].querySelector<HTMLElement>('.score:not(.missing) .dot.best')
    expect(bestDot).not.toBeNull()
    expect(bestDot?.getAttribute('role')).toBe('img')
    expect(bestDot?.title).toBe('最优分数')
    expect(bestDot?.getAttribute('aria-label')).toBe('最优分数')
    expect(rows[0][3].querySelector('.score.missing')?.textContent).toBe('—')
    expect(rows[1][1].getAttribute('style')).toContain(scoreColor(0.8))
    expect(rows[1][1].getAttribute('style')).toContain(scoreBg(0.8, 0.18))
    expect(rows[1][2].style.backgroundColor).toBe('var(--bg-deep)')
    expect(doc.querySelectorAll('th .dot')).toHaveLength(3)
    expect(doc.querySelector('th .index')?.textContent).toBe('4')
  })

  it('escapes report-provided text and attributes and preserves their literal content', () => {
    const { html, doc } = snapshot()
    expect(html).toContain(encoded)
    expect(html).toContain(encodedShort)
    expect(html).not.toContain(special)
    expect(html).not.toContain(shortSpecial)
    expect(doc.querySelector('script')).toBeNull()
    const models = doc.querySelectorAll<HTMLTableCellElement>('tbody th')
    expect(models[0].title).toBe(special)
    expect(models[0].textContent).toBe(`${shortSpecial}基准`)
    expect(models[1].title).toBe(`Other model · ${special}`)
    expect(models[1].textContent).toBe('Other model2 优 · 0 平 · 0 劣')
    const header = doc.querySelectorAll<HTMLTableCellElement>('thead th')[1]
    expect(header.firstChild?.textContent).toBe(special)
    expect(header.title).toBe(`${special} · Accuracy ↑ · ${special}`)
    expect(header.querySelector('.metric')?.textContent).toBe(`Accuracy ↑ · ${special}`)

    const hostileTranslate: Translate = (key, vars) => `${t(key, vars)} ${special}`
    const hostileBaseline = snapshot('baseline', 'first', hostileTranslate)
    expect(hostileBaseline.html).not.toContain(special)
    expect(hostileBaseline.doc.querySelector('script')).toBeNull()
    const hostileRecord = hostileBaseline.doc.querySelector<HTMLElement>('tbody th .record')!
    expect(hostileRecord.title).toBe(`${t('compare.recordHint')} ${special}`)
    expect(hostileRecord.textContent).toBe(`2 优 · 0 平 · 0 劣 ${special}`)

    const hostileAbsolute = snapshot('absolute', 'first', hostileTranslate)
    expect(hostileAbsolute.html).not.toContain(special)
    expect(hostileAbsolute.doc.querySelector('script')).toBeNull()
    const hostileBest = hostileAbsolute.doc.querySelector<HTMLElement>('.dot.best')!
    expect(hostileBest.title).toBe(`最优分数 ${special}`)
    expect(hostileBest.getAttribute('aria-label')).toBe(`最优分数 ${special}`)
  })

  it('contains a complete document with inline styles and no resource references', () => {
    const { html, doc } = snapshot()
    expect(html).toMatch(/^<!DOCTYPE html>/)
    expect(doc.querySelector('meta[charset="utf-8"]')).not.toBeNull()
    expect(doc.querySelector('meta[name="viewport"]')?.getAttribute('content')).toContain('width=device-width')
    expect(doc.querySelector('style')?.textContent).toContain('[data-theme="dark"]')
    expect(doc.querySelector('style')?.textContent).toContain('[data-theme="light"]')
    expect(doc.querySelector('script, link, [src], [href]')).toBeNull()
    expect(html).not.toMatch(/https?:\/\/|\/api\/|@import|url\(/i)
  })

  it('uses only a fixed prefix and UTC digits in the download filename', () => {
    expect(scoreMatrixFilename(date)).toBe('evalscope-score-comparison-20261209-010203.html')
  })

  it('matches hand-computed values for a two-model percent comparison, independent of the formatters', () => {
    const wer: MetricSemantics = { ...higher, direction: 'lower_is_better' }
    const rows = [
      { dataset_id: 'gpqa', dataset: 'GPQA-Diamond', metric: 'Score ↑', plus: 0.8, max: 0.9, max_best: true },
      { dataset_id: 'asr', dataset: 'ASR', metric: 'WER ↓', plus: 0.2, max: 0.1, max_best: true },
    ]
    const en: Translate = (key, vars) => {
      const text = lookupTranslation('en', key)
      if (!vars) return text
      return text.replace(/\$\{(\w+)\}/g, (match, name) => (name in vars ? String(vars[name]) : match))
    }
    const render = (mode: ComparisonMode, baseline: string) => {
      const matrix = buildScoreMatrix({
        data: rows, reportKeys: ['plus', 'max'], scoreSemantics: { gpqa: higher, asr: wer },
        displayNames: { plus: 'qwen-plus', max: 'qwen3-max' }, displayLabels: {}, mode, baseline, baselineLabel: 'Baseline',
      })
      const doc = new DOMParser().parseFromString(scoreMatrixHtml(matrix, 'en', 'dark', date, en), 'text/html')
      return Array.from(doc.querySelectorAll('tbody tr'), row => Array.from(row.querySelectorAll('td'), cell => ({
        text: cell.textContent, tone: cell.querySelector<HTMLElement>('.delta')?.style.color ?? null,
      })))
    }
    expect(render('baseline', 'plus')).toEqual([
      [{ text: '80%Baseline', tone: 'var(--text-muted)' }, { text: '20%Baseline', tone: 'var(--text-muted)' }],
      [{ text: '90%+10 pp', tone: 'var(--success)' }, { text: '10%-10 pp', tone: 'var(--success)' }],
    ])
    expect(render('baseline', 'max')).toEqual([
      [{ text: '80%-10 pp', tone: 'var(--danger)' }, { text: '20%+10 pp', tone: 'var(--danger)' }],
      [{ text: '90%Baseline', tone: 'var(--text-muted)' }, { text: '10%Baseline', tone: 'var(--text-muted)' }],
    ])
    expect(render('absolute', 'plus')).toEqual([
      [{ text: '80%', tone: null }, { text: '20%', tone: null }],
      [{ text: '90%', tone: null }, { text: '10%', tone: null }],
    ])
  })

  it('explains the reading of each mode, the row scope and the report references in visible text', () => {
    const delta = snapshot().doc
    const legends = Array.from(delta.querySelectorAll('header .legend'), node => node.textContent)
    expect(legends[0]).toContain('差值 = 该模型分数 − 基准分数')
    expect(legends[0]).toContain('↓ 越低越好')
    expect(legends[1]).toContain('共有的数据集')
    const absolute = snapshot('absolute').doc
    expect(absolute.querySelector('header .legend')?.textContent).toContain('● 标记每列的最优分数')
    expect(absolute.body.textContent).not.toContain('差值')
    const refs = Array.from(delta.querySelectorAll('footer li code'), node => node.textContent)
    expect(refs).toEqual(['first', 'next', 'third', 'fourth'])
    expect(delta.querySelector('footer li')?.textContent).toBe(`${shortSpecial}: first`)
  })

  it('shows the export time with its time zone', () => {
    const shown = snapshot().doc.querySelector('time')?.textContent ?? ''
    expect(shown).toBe(date.toLocaleString('zh', { timeZoneName: 'short' }))
    expect(shown).toMatch(/UTC|GMT|[A-Z]{2,5}/)
  })

  it('keeps the standalone theme tokens identical to the dashboard stylesheet', () => {
    const dashboard = readFileSync(join(__dirname, '..', '..', 'index.css'), 'utf-8')
    /** Custom properties a theme resolves to: plain `:root` first (unless excluded), then that theme's blocks. */
    const tokens = (css: string, theme: 'dark' | 'light', withRoot = true): Map<string, string> => {
      const result = new Map<string, string>()
      for (const [, selector, body] of css.replaceAll(/\/\*[\s\S]*?\*\//g, '').matchAll(/([^{}]+)\{([^}]*)\}/g)) {
        const names = selector.split(',').map(name => name.trim())
        const isTheme = names.includes(`[data-theme="${theme}"]`)
        if (!isTheme && !(withRoot && names.length === 1 && names[0] === ':root')) continue
        for (const [, key, value] of body.matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)) {
          if (isTheme || !result.has(key)) result.set(key, value.trim())
        }
      }
      return result
    }
    for (const theme of ['dark', 'light'] as const) {
      const source = tokens(dashboard, theme)
      const exported = tokens(scoreMatrixStyles, theme, false)
      expect(exported.size).toBeGreaterThan(10)
      for (const [key, value] of exported) expect([theme, key, source.get(key)]).toEqual([theme, key, value])
    }

    const darkExported = tokens(scoreMatrixStyles, 'dark', false)
    const lightExported = tokens(scoreMatrixStyles, 'light', false)
    expect(new Set(darkExported.keys())).toEqual(new Set(lightExported.keys()))

    const darkDefined = tokens(scoreMatrixStyles, 'dark')
    const lightDefined = tokens(scoreMatrixStyles, 'light')
    const referenced = new Set<string>()
    for (const source of [
      scoreMatrixStyles,
      snapshot('baseline', 'first').html,
      snapshot('baseline', 'next').html,
      snapshot('absolute', 'first').html,
    ]) {
      for (const [, name] of source.matchAll(/var\(\s*(--[\w-]+)/g)) referenced.add(name)
    }
    for (const name of referenced) {
      expect([name, darkDefined.has(name) && lightDefined.has(name)]).toEqual([name, true])
    }
  })
})
