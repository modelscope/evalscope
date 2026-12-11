import { apiPostValidated, apiValidated } from './client'
import type { EvalInvokeResponse, LogResponse, TaskStatusResponse } from './types'

type TaskScope = 'eval' | 'perf'

export function createTaskApi(scope: TaskScope) {
  const basePath = `/api/v1/${scope}`

  return {
    submit(
      payload: Record<string, unknown>,
      taskId: string,
      signal?: AbortSignal,
    ): Promise<EvalInvokeResponse> {
      return apiPostValidated<EvalInvokeResponse>(`${basePath}/invoke`, payload, {
        headers: { 'EvalScope-Task-Id': taskId },
        signal,
      })
    },

    log(
      taskId: string,
      startLine?: number,
      page = 500,
      signal?: AbortSignal,
    ): Promise<LogResponse> {
      const params: Record<string, string> = { task_id: taskId, page: String(page) }
      if (startLine !== undefined) params.start_line = String(startLine)
      return apiValidated<LogResponse>(`${basePath}/log`, { params, signal })
    },

    stop(taskId: string, signal?: AbortSignal): Promise<TaskStatusResponse> {
      return apiPostValidated<TaskStatusResponse>(
        `${basePath}/stop`,
        {},
        { params: { task_id: taskId }, signal },
      )
    },
  }
}
