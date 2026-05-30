// localStorage shadow of the queue — survives a page refresh. Stores only
// the bits needed to re-hydrate from the backend: the job_id and the form
// snapshot the row was created from (drives retry/regenerate even after a
// reload). Status / progress / poster_url come back fresh via api.job().
//
// S7: hard bounds on what comes back from localStorage. A page reload should
// re-hydrate, not become a self-inflicted DoS or smuggle malformed bytes into
// the React tree:
//   - drop rows whose `text` exceeds the backend's max (1000 chars, matches
//     `app/schemas.GenerateRequest.text`)
//   - drop rows whose `job_id` doesn't match the backend's UUID4-ish shape
//   - cap total persisted rows at MAX_PERSISTED so a runaway test queue can't
//     blow past the ~5 MB origin quota
//   - language coerced to enum, voice/avatar coerced to length-bound strings

import type { JobStatusResponse } from '../types'

export interface QueueRowForm {
  text: string
  language: 'ru' | 'en'
  voice: string
  avatar_id: string
}

interface PersistedRow {
  job_id: string
  _form: QueueRowForm
}

const STORAGE_KEY = 'talking-avatar.queue.v1'
const MAX_PERSISTED = 100
const MAX_TEXT_LEN = 1000
const MAX_ID_LEN = 200
// UUID4 (8-4-4-4-12 hex) with case-insensitive match. Matches what
// `app/jobs.create_job` returns via uuid4.
const JOB_ID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

// F-FU-SEC-7: bound raw size BEFORE JSON.parse so a pathological localStorage
// blob can't blow up the heap. 256 KB is ~2× the max-out write (100 rows ×
// 1000-char text + overhead ≈ 130 KB).
const MAX_RAW_SIZE = 256 * 1024

function isValidRow(r: unknown): r is PersistedRow {
  if (!r || typeof r !== 'object' || Array.isArray(r)) return false
  // F-FU-SEC-9: explicit non-array guard above; `typeof [] === 'object'`
  // would otherwise pass the outer test.
  const row = r as Record<string, unknown>
  const form = row._form as Record<string, unknown> | undefined
  return Boolean(
    typeof row.job_id === 'string' &&
      JOB_ID_RE.test(row.job_id) &&
      form &&
      typeof form === 'object' &&
      !Array.isArray(form) &&
      typeof form.text === 'string' &&
      (form.text as string).length <= MAX_TEXT_LEN &&
      (form.language === 'ru' || form.language === 'en') &&
      typeof form.voice === 'string' &&
      (form.voice as string).length <= MAX_ID_LEN &&
      typeof form.avatar_id === 'string' &&
      (form.avatar_id as string).length <= MAX_ID_LEN,
  )
}

export function loadQueue(): PersistedRow[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return []
    if (raw.length > MAX_RAW_SIZE) return []
    const parsed = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    const valid = parsed.filter(isValidRow)
    // S7: cap rows — newest first by position. Older entries get dropped.
    return valid.slice(0, MAX_PERSISTED)
  } catch {
    return []
  }
}

export function saveQueue(
  rows: Array<JobStatusResponse & { _form: QueueRowForm }>,
): void {
  try {
    // F-FU-COR-8: validate on save with the same predicate as load — caller
    // code paths writing oversized text get dropped here rather than persisted
    // then dropped on next hydrate (silent data loss).
    const slim: PersistedRow[] = rows
      .slice(0, MAX_PERSISTED)
      .map((r) => ({ job_id: r.job_id, _form: r._form }))
      .filter(isValidRow)
    localStorage.setItem(STORAGE_KEY, JSON.stringify(slim))
  } catch {
    // localStorage may be unavailable (private mode / quota); silently no-op.
  }
}
