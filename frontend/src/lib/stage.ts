// Friendly stage labels — user-facing strings for the backend's stage enum.
// Backend uses engineer-jargon (`tts`, `lip_sync`, `padding`, `upscale`); the
// UI maps those to human strings + keeps the raw stage available as a tooltip
// for power users. Combined frontend LLM-Arena U2.

import type { JobStage } from '../types'

const FRIENDLY: Record<JobStage, string> = {
  queued: 'Queued',
  tts: 'Generating speech',
  padding: 'Adding silence',
  lip_sync: 'Lip-syncing',
  upscale: 'Enhancing',
  done: 'Ready',
  failed: 'Failed',
}

export function stageLabel(stage: JobStage | null | undefined): string {
  if (!stage) return 'Processing'
  return FRIENDLY[stage] ?? 'Processing'
}
