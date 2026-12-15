import type { Translate } from '@/contexts/LocaleContext'

export function summaryMetricLabel(key: string, fallback: string, t: Translate): string {
  if (key === 'avg_input_tokens') return t('perf.archive.avgInputTokensPerRequest')
  if (key === 'avg_output_tokens') return t('perf.archive.avgOutputTokensPerRequest')
  if (key === 'avg_itl') return t('perf.archive.avgItl')
  if (key === 'decode_throughput') return t('perf.archive.decodeThroughput')
  return fallback
}
