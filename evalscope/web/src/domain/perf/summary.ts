import type { Translate } from '@/contexts/LocaleContext'

export function summaryMetricLabel(key: string, fallback: string, t: Translate): string {
  if (key === 'avg_input_tokens') return t('perf.archive.avgInputTokensPerRequest')
  if (key === 'avg_output_tokens') return t('perf.archive.avgOutputTokensPerRequest')
  return fallback
}
