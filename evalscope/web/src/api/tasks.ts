import { apiValidated } from './client'
import type { ActiveTaskInfo, ListActiveTasksResponse, ListRecentTasksResponse } from './types'

/**
 * List tasks currently running on the service, regardless of which browser
 * session launched them. Backed by the service's in-process task registry.
 */
export async function listActiveTasks(signal?: AbortSignal): Promise<ListActiveTasksResponse> {
  return apiValidated<ListActiveTasksResponse>('/api/v1/tasks/active', { signal })
}

export async function getTask(taskId: string, signal?: AbortSignal): Promise<ActiveTaskInfo> {
  return apiValidated<ActiveTaskInfo>(`/api/v1/tasks/${encodeURIComponent(taskId)}`, { signal })
}

export async function listRecentTasks(): Promise<ListRecentTasksResponse> {
  return apiValidated<ListRecentTasksResponse>('/api/v1/tasks/recent')
}
