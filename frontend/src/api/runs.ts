import type { RunResponse, RunSummary } from '../types'
import api from './client'

export async function createRun(formData: FormData): Promise<RunResponse> {
  const { data } = await api.post<RunResponse>('/runs', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return data
}

export async function getRun(runId: string): Promise<RunResponse> {
  const { data } = await api.get<RunResponse>(`/runs/${runId}`)
  return data
}

export async function listRuns(): Promise<RunSummary[]> {
  const { data } = await api.get<RunSummary[]>('/runs')
  return data
}
