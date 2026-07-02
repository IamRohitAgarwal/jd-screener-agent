export type RunStatus = 'pending' | 'processing' | 'completed' | 'failed'

export interface CriterionBreakdown {
  name: string
  weight: number
  sub_score: number
  evidence: string[]
  flags: string[]
}

export interface ScoreBreakdown {
  candidate_id: string
  final_score: number
  verdict: string
  breakdown: CriterionBreakdown[]
  weights_summary: Record<string, number>
}

export interface CandidateResult {
  id: string
  filename: string
  name: string | null
  final_score: number | null
  verdict: string | null
  breakdown_json: ScoreBreakdown | null
  rank: number | null
  parse_error: string | null
  low_confidence: boolean
}

export interface RunResponse {
  id: string
  status: RunStatus
  created_at: string
  jd_uploaded: boolean
  weights_json: Record<string, number> | null
  error_message: string | null
  candidates: CandidateResult[]
}

export interface RunSummary {
  id: string
  status: RunStatus
  created_at: string
  candidate_count: number
}
