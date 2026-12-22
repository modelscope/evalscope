import type { Translate } from '@/contexts/LocaleContext'

const METRIC_LABELS: Record<string, string> = {
  'request_rate': 'perf.archive.request_rate',
  'time_taken': 'perf.archive.time_taken',
  'request_throughput': 'perf.archive.request_throughput',
  'avg_latency': 'perf.archive.avg_latency',
  'p99_latency': 'perf.archive.p99_latency',
  'avg_ttft': 'perf.archive.avg_ttft',
  'p99_ttft': 'perf.archive.p99_ttft',
  'avg_tpot': 'perf.archive.avg_tpot',
  'p99_tpot': 'perf.archive.p99_tpot',
  'avg_steady_itl': 'perf.archive.avg_steady_itl',
  'p99_steady_itl': 'perf.archive.p99_steady_itl',
  'avg_pd_handoff_latency': 'perf.archive.avg_pd_handoff_latency',
  'p99_pd_handoff_latency': 'perf.archive.p99_pd_handoff_latency',
  'avg_pd_handoff_overhead': 'perf.archive.avg_pd_handoff_overhead',
  'p99_pd_handoff_overhead': 'perf.archive.p99_pd_handoff_overhead',
  'input_token_throughput': 'perf.archive.input_token_throughput',
  'output_token_throughput': 'perf.archive.output_token_throughput',
  'success_rate': 'perf.archive.success_rate',
  'Succeed Requests': 'perf.archive.successfulRequests',
  'Total Test Time': 'perf.archive.totalTestTime',
  'Total Input Tokens': 'perf.archive.totalInputTokens',
  'Total Output Tokens': 'perf.archive.totalOutputTokens',
  'Percentiles': 'perf.archive.percentileColumn',
  'Latency (s)': 'perf.archive.latencySeconds',
  'Input tokens': 'perf.archive.inputTokens',
  'Output tokens': 'perf.archive.outputTokens',
  'Output (tok/s)': 'perf.archive.outputThroughput',
  'Total (tok/s)': 'perf.archive.totalThroughput',
  'Decode (tok/s)': 'perf.archive.decodeRate',
  'Success': 'perf.archive.requestStatus',
  'Reasoning': 'perf.archive.reasoningTokens',
  'Text': 'perf.archive.textTokens',
  'Finish': 'perf.archive.finishReason',
  'Prompt': 'perf.archive.inputTokens',
  'Completion': 'perf.archive.outputTokens',
  'Latency(s)': 'perf.archive.latencySeconds',
  'Total Requests': 'perf.task.totalRequests',
  'concurrency': 'perf.archive.concurrency',
}

export function summaryMetricLabel(key: string, fallback: string, t: Translate): string {
  if (key === 'avg_input_tokens') return t('perf.archive.avgInputTokensPerRequest')
  if (key === 'avg_output_tokens') return t('perf.archive.avgOutputTokensPerRequest')
  if (key === 'avg_itl') return t('perf.archive.avgItl')
  if (key === 'decode_throughput') return t('perf.archive.decodeThroughput')
  return Object.hasOwn(METRIC_LABELS, key) ? t(METRIC_LABELS[key]) : fallback
}
