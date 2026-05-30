// API types — mirror the backend Pydantic schemas (app/schemas.py).
// Kept in lockstep manually for now; an openapi-typescript step is F6 scope.

export type AspectRatio = 'portrait' | 'landscape' | 'square' | 'unknown'
export type Gender = 'male' | 'female' | 'unknown'

export type JobStatus = 'queued' | 'processing' | 'done' | 'failed'

// Backend stage vocabulary — superset of the TZ §11.4 set (matches the F1
// LLM-Arena U1 acknowledgement).
export type JobStage =
  | 'queued'
  | 'tts'
  | 'padding'
  | 'lip_sync'
  | 'upscale'
  | 'done'
  | 'failed'

export interface Avatar {
  id: string
  builtin: boolean
  name?: string | null
  aspect_ratio?: AspectRatio | null
  preview_url?: string | null
}

export interface AvatarsResponse {
  default: string
  avatars: Avatar[]
}

export interface Voice {
  id: string
  language: string
  name?: string | null
  gender?: Gender | null
  preview_audio_url?: string | null
}

export interface VoicesResponse {
  engine: string
  supports_cloning: boolean
  default_ru: string
  default_en: string
  voices: Voice[]
}

export interface JobCreatedResponse {
  job_id: string
  status: JobStatus
  cached: boolean
  status_url: string
}

export interface JobStatusResponse {
  job_id: string
  status: JobStatus
  created_at?: string | null
  updated_at?: string | null
  text?: string | null
  title?: string | null
  language?: string | null
  voice?: string | null
  avatar_id?: string | null
  duration_sec?: number | null
  progress?: number | null
  stage?: JobStage | null
  result_url?: string | null
  poster_url?: string | null
  error?: string | null
}

export interface JobsListResponse {
  jobs: JobStatusResponse[]
  next_cursor?: string | null
}

export interface AvatarUploadResponse {
  avatar_id: string
  message?: string
}

export interface GenerateRequest {
  text: string
  language?: string
  voice?: string | null
  avatar_id?: string | null
  voice_sample?: string | null
  title?: string | null
  /** F6 — null/undefined means "use deploy default" (server-side
   *  settings.sadtalker_expression_scale). Backend bounds: 0.5..=2.5. */
  expression_scale?: number | null
  /** F6 — seconds of silence padded at clip start/end before SadTalker.
   *  null = deploy default. Backend bounds: 0..=3. */
  idle_padding_sec?: number | null
  /** F6 — true reduces head motion (SadTalker --still); useful when the
   *  static hair / upper-head region tears against animated face crop. */
  still_mode?: boolean | null
}

export interface HealthResponse {
  status: 'ok'
  engines: Record<string, unknown>
}

// Active vs final status helpers — TZ §5.7 + §6.
export const ACTIVE_STATUSES = ['queued', 'processing'] as const
export const FINAL_STATUSES = ['done', 'failed'] as const

export function isFinalStatus(s: JobStatus): boolean {
  return (FINAL_STATUSES as readonly string[]).includes(s)
}
