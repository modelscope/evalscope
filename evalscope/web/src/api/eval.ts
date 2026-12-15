import { apiPostValidated, apiValidated } from './client'
import type { BenchmarksResponse, EvalOptionsResponse, EvalPreviewResponse } from './types'
import { createTaskApi } from './task'

const evalTaskApi = createTaskApi('eval')

export const submitEvalTask = evalTaskApi.submit
export const getEvalLog = evalTaskApi.log
export const stopEvalTask = evalTaskApi.stop

export async function listBenchmarks(
  type?: 'text' | 'multimodal',
  all?: boolean,
  signal?: AbortSignal,
): Promise<BenchmarksResponse> {
  const params: Record<string, string> = {}
  if (type) params.type = type
  if (all) params.all = 'true'
  return apiValidated<BenchmarksResponse>('/api/v1/eval/benchmarks', { params, signal })
}

export function evalOptions(datasets: string, signal: AbortSignal) {
  return apiValidated<EvalOptionsResponse>('/api/v1/eval/options', { params: { datasets }, signal })
}

export function previewEval(payload: Record<string, unknown>, signal: AbortSignal) {
  return apiPostValidated<EvalPreviewResponse>('/api/v1/eval/preview', payload, { signal })
}
