// F2 (vertical slice) + F3 (queue filters, Ready modal, retry, visibility-
// aware polling with backoff) + F4 (framer-motion enter/exit, localStorage
// queue persistence, mobile responsive, a11y polish) + the combined frontend
// LLM-Arena fix pass (form a11y, friendly stage labels, status announcer,
// upload-new-avatar card, hydration race, reduced-motion, CSP).
//
// F-FU follow-up batch:
//   P1 — `motion` → `m` + LazyMotion(domAnimation, strict). Drops the lazy-
//        loaded animation feature pack from the initial bundle (~25-30 KB gz
//        in framer-motion v12). `strict` mode catches any stray `motion.X`
//        import that would silently pull the full bundle.
//   P2 — React.memo on JobRow / StatusPill so a poll-tick that touches one
//        row doesn't re-render the whole list. The functional setState in
//        the polling effect already returns the same row identity when
//        nothing materially changed (C7), so memo is effective.
//   C5 — toast removal timers are now tracked in a Map keyed by toast id and
//        cleared on unmount, so a tab close mid-toast doesn't leak the
//        setTimeout handle (or worse, fire setState on an unmounted root in
//        a hot-reload edge case).
//   U27 — fallback row title uses `_form.text` before `Job {prefix}` so
//         hydrated rows (where the backend may have scrubbed `text` from the
//         /jobs list per F1 S1) still show a meaningful label.
//   S3 — JobRow gates `job.title` on `_form` presence (cross-tenant
//        title-squat mitigation; a future /jobs list pull populating queue
//        without `_form` won't render attacker-supplied titles).

import type { ReactNode } from 'react'
import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AnimatePresence, LazyMotion, MotionConfig, domAnimation, m } from 'framer-motion'
import { api, type ApiError } from './lib/api'
import { JobModal } from './components/JobModal'
import { nextInterval } from './lib/polling'
import { stageLabel } from './lib/stage'
import { loadQueue, saveQueue } from './lib/storage'
import {
  isFinalStatus,
  type Avatar,
  type JobStatusResponse,
  type Voice,
} from './types'

type FilterKey = 'all' | 'processing' | 'completed'

interface QueueFormState {
  text: string
  language: 'ru' | 'en'
  voice: string
  avatar_id: string
  // F6 — when undefined the backend uses the deploy's settings default;
  // when defined here the value is passed through and persists on the job
  // hash (drives both dedup and the actual render).
  expression_scale?: number
  idle_padding_sec?: number
  still_mode?: boolean
}

// F6 — defaults match the backend's SADTALKER_* env defaults so the slider
// position reflects what the user actually gets when they hit Generate
// without touching the panel. If the deploy ever rebaselines these (e.g.
// expression_scale 1.3 -> 1.5), bump here too. Mismatch is cosmetic — the
// backend still resolves None to its own defaults.
const F6_DEFAULTS = {
  expression_scale: 1.3,
  idle_padding_sec: 0.4,
  still_mode: false,
}

// F6-UX-2: slider step is 0.1 but native range can emit float-accumulated
// 0.30000000000000004. Snap to step-precision before comparing to defaults
// so a "drag back to default" gesture doesn't silently send an override
// that round-trips identical bytes but persists noisy values.
function snapToStep(v: number, step = 0.1): number {
  const inv = 1 / step
  return Math.round(v * inv) / inv
}
function nearDefault(v: number, defaultV: number): boolean {
  return Math.abs(snapToStep(v) - defaultV) < 1e-9
}

interface ToastMsg {
  id: number
  message: string
  kind: 'info' | 'error'
}

type QueueRow = JobStatusResponse & { _form: QueueFormState }

// F-FU-PERF-12: module-scope literals so referential equality holds across
// renders — framer's per-render prop comparison short-circuits.
const ROW_INITIAL = { opacity: 0, y: -6 }
const ROW_ANIMATE = { opacity: 1, y: 0 }
const ROW_EXIT = { opacity: 0, scale: 0.96, transition: { duration: 0.12 } }
const ROW_TRANSITION = { duration: 0.18, ease: [0.2, 0.8, 0.2, 1] as const }

export default function App() {
  const [health, setHealth] = useState<'unknown' | 'ok' | 'down'>('unknown')
  const [avatars, setAvatars] = useState<Avatar[]>([])
  const [, setDefaultAvatar] = useState<string>('')
  const [selectedAvatar, setSelectedAvatar] = useState<string>('')
  const [voices, setVoices] = useState<Voice[]>([])
  const [defaultRuVoice, setDefaultRuVoice] = useState<string>('')
  const [defaultEnVoice, setDefaultEnVoice] = useState<string>('')
  const [language, setLanguage] = useState<'ru' | 'en'>('ru')
  const [voice, setVoice] = useState<string>('')
  const [text, setText] = useState<string>('')
  const [submitting, setSubmitting] = useState(false)
  const [submitError, setSubmitError] = useState<string | null>(null)
  const [avatarUploading, setAvatarUploading] = useState(false)

  // F6 — Advanced settings panel state. Three sliders + a toggle override the
  // backend's settings-default for SadTalker expression / silence / still mode.
  // `advancedOpen` controls the disclosure; closed = panel collapsed.
  const [advancedOpen, setAdvancedOpen] = useState(false)
  const [expressionScale, setExpressionScale] = useState<number>(
    F6_DEFAULTS.expression_scale,
  )
  const [idlePaddingSec, setIdlePaddingSec] = useState<number>(
    F6_DEFAULTS.idle_padding_sec,
  )
  const [stillMode, setStillMode] = useState<boolean>(F6_DEFAULTS.still_mode)

  const [queue, setQueue] = useState<QueueRow[]>([])

  const [filter, setFilter] = useState<FilterKey>('all')
  const [modalJobId, setModalJobId] = useState<string | null>(null)
  const [toasts, setToasts] = useState<ToastMsg[]>([])

  // C1: defer saveQueue until the initial localStorage hydrate completes so
  // the synchronous "empty queue" first-render save doesn't wipe persisted
  // rows before we've had a chance to load them.
  const hydratedRef = useRef(false)

  // Per-row "last announced status" so we only push live-region messages on
  // state TRANSITIONS, not on every poll tick (A11).
  const lastAnnouncedRef = useRef<Map<string, string>>(new Map())
  const [announcement, setAnnouncement] = useState('')

  // Monotonic toast id (C11 — avoid Date.now() collisions under bursty
  // pushToast).
  const toastIdRef = useRef(0)
  // C5: per-toast setTimeout handles, cleared on unmount so a tab-close
  // mid-toast doesn't leak handles or fire setState on an unmounted root.
  const toastTimersRef = useRef<Map<number, number>>(new Map())

  // Visibility-aware polling: slow when tab hidden, backoff on errors.
  const [visible, setVisible] = useState(
    typeof document === 'undefined' ? true : document.visibilityState !== 'hidden',
  )
  const failuresRef = useRef(0)

  // Initial parallel fetch + queue hydration (P4, C1, C2).
  useEffect(() => {
    let cancelled = false
    ;(async () => {
      const [healthRes, avatarsRes, voicesRes] = await Promise.allSettled([
        api.health(),
        api.avatars(),
        api.voices(),
      ])
      if (cancelled) return
      setHealth(healthRes.status === 'fulfilled' ? 'ok' : 'down')
      if (avatarsRes.status === 'fulfilled') {
        setAvatars(avatarsRes.value.avatars)
        setDefaultAvatar(avatarsRes.value.default)
        setSelectedAvatar(avatarsRes.value.default)
      }
      if (voicesRes.status === 'fulfilled') {
        setVoices(voicesRes.value.voices)
        setDefaultRuVoice(voicesRes.value.default_ru)
        setDefaultEnVoice(voicesRes.value.default_en)
        setVoice(voicesRes.value.default_ru)
      }

      // Hydrate queue from TWO sources:
      //   1. localStorage (preserves _form: text/language/voice/avatar_id used
      //      for Retry/regenerate even after refresh).
      //   2. GET /jobs from backend (recovers done jobs when localStorage is
      //      empty — incognito, cleared cookies, different browser).
      // Backend is the source of truth for which jobs still exist; localStorage
      // is the source of truth for original form values. Per-id fetch only on
      // 404 drops the row; transient failures keep a queued shell so the next
      // poll can refresh.
      const persisted = loadQueue()
      const persistedMap = new Map(persisted.map((p) => [p.job_id, p._form]))

      let serverIds: string[] = []
      try {
        const list = await api.listJobs({ limit: 100 })
        if (cancelled) return
        serverIds = list.jobs.map((j) => j.job_id)
      } catch {
        // Transient list failure: fall back to localStorage-only hydrate.
      }

      const allIds = Array.from(
        new Set<string>([...persistedMap.keys(), ...serverIds]),
      )
      if (allIds.length > 0) {
        const results = await Promise.allSettled(allIds.map((id) => api.job(id)))
        if (cancelled) return
        const hydrated: QueueRow[] = allIds
          .map((id, i): QueueRow | null => {
            const r = results[i]
            const formFromStorage = persistedMap.get(id)
            if (r.status === 'fulfilled') {
              const job = r.value
              // Prefer localStorage _form (original user input). Fall back to
              // server-persisted fields when localStorage was wiped — text /
              // voice / language / avatar_id are persisted on the job hash and
              // returned by api.job (the per-id endpoint does NOT scrub them,
              // unlike the list endpoint).
              const _form: QueueFormState = formFromStorage ?? {
                text: job.text ?? '',
                language: (job.language === 'en' ? 'en' : 'ru') as 'ru' | 'en',
                voice: job.voice ?? '',
                avatar_id: job.avatar_id ?? '',
              }
              return { ...job, _form }
            }
            const reason = r.reason as ApiError | undefined
            if (reason?.status === 404) return null
            // Transient (network / 5xx): preserve only if we have a form to
            // show; otherwise drop the synthetic shell.
            if (!formFromStorage) return null
            return {
              job_id: id,
              status: 'queued',
              text: formFromStorage.text,
              language: formFromStorage.language,
              voice: formFromStorage.voice,
              avatar_id: formFromStorage.avatar_id,
              _form: formFromStorage,
            } as QueueRow
          })
          .filter((r): r is QueueRow => !!r)
        if (hydrated.length > 0) setQueue(hydrated)
      }
      hydratedRef.current = true
    })()
    return () => {
      cancelled = true
    }
  }, [])

  // Persist on queue change AFTER hydrate (C1).
  useEffect(() => {
    if (!hydratedRef.current) return
    saveQueue(queue)
  }, [queue])

  useEffect(() => {
    function onVis() {
      setVisible(document.visibilityState !== 'hidden')
    }
    document.addEventListener('visibilitychange', onVis)
    return () => document.removeEventListener('visibilitychange', onVis)
  }, [])

  // Polling loop — restarted whenever the active-row set / visibility / state
  // changes. Tracks last-announced status per id so we emit screen-reader
  // updates only on transition (A11).
  useEffect(() => {
    const activeIds = queue
      .filter((j) => !isFinalStatus(j.status))
      .map((j) => j.job_id)
    if (activeIds.length === 0) {
      failuresRef.current = 0
      return
    }
    const interval = nextInterval(failuresRef.current, visible)
    let cancelled = false
    const t = setTimeout(async () => {
      try {
        const results = await Promise.all(activeIds.map((id) => api.job(id)))
        if (cancelled) return
        failuresRef.current = 0
        setQueue((prev) =>
          prev.map((row) => {
            const fresh = results.find((r) => r.job_id === row.job_id)
            if (!fresh) return row
            // C7: skip object churn if nothing materially changed.
            const same =
              row.status === fresh.status &&
              row.progress === fresh.progress &&
              row.stage === fresh.stage &&
              row.duration_sec === fresh.duration_sec &&
              row.result_url === fresh.result_url &&
              row.poster_url === fresh.poster_url
            return same ? row : { ...row, ...fresh }
          }),
        )
      } catch {
        if (cancelled) return
        failuresRef.current += 1
        setQueue((prev) => [...prev]) // force re-arm with backed-off interval
      }
    }, interval)
    return () => {
      cancelled = true
      clearTimeout(t)
    }
  }, [queue, visible])

  // A11: announce status transitions to screen readers via aria-live region.
  // setState inside an effect is intentional here — the message is derived
  // from a TRANSITION between prev/next render, not from the current state
  // alone, so we can't compute it inline during render. Lint rule is
  // disabled for the specific lines that fire on transition.
  useEffect(() => {
    const map = lastAnnouncedRef.current
    let nextMsg: string | null = null
    for (const j of queue) {
      const prev = map.get(j.job_id)
      if (prev === j.status) continue
      map.set(j.job_id, j.status)
      if (prev === undefined) continue // first sight on hydrate — skip
      if (j.status === 'done') {
        nextMsg = `Job ${shortId(j.job_id)} ready.`
      } else if (j.status === 'failed') {
        nextMsg = `Job ${shortId(j.job_id)} failed${j.error ? ': ' + j.error : ''}.`
      }
    }
    // Garbage-collect entries for deleted rows.
    const live = new Set(queue.map((j) => j.job_id))
    for (const id of map.keys()) {
      if (!live.has(id)) map.delete(id)
    }
    if (nextMsg !== null) {
      // eslint-disable-next-line react-hooks/set-state-in-effect
      setAnnouncement(nextMsg)
    }
  }, [queue])

  // C5: cancel any pending toast timers on unmount so a hot-reload or tab
  // close mid-toast doesn't leak handles or fire setState on a dead root.
  useEffect(() => {
    const timers = toastTimersRef.current
    return () => {
      for (const handle of timers.values()) {
        window.clearTimeout(handle)
      }
      timers.clear()
    }
  }, [])

  const voicesForLang = useMemo(
    () => voices.filter((v) => v.language === language),
    [voices, language],
  )

  const voiceById = useMemo(() => {
    const m = new Map<string, Voice>()
    voices.forEach((v) => m.set(v.id, v))
    return m
  }, [voices])

  const avatarById = useMemo(() => {
    const m = new Map<string, Avatar>()
    avatars.forEach((a) => m.set(a.id, a))
    return m
  }, [avatars])

  const canSubmit =
    !submitting &&
    text.trim().length > 0 &&
    !!voice &&
    !!selectedAvatar &&
    health === 'ok'

  function switchLanguage(next: 'ru' | 'en') {
    setLanguage(next)
    const fallback = next === 'ru' ? defaultRuVoice : defaultEnVoice
    if (fallback) setVoice(fallback)
  }

  const pushToast = useCallback(
    (message: string, kind: 'info' | 'error' = 'info') => {
      const id = ++toastIdRef.current
      setToasts((prev) => [...prev, { id, message, kind }])
      const handle = window.setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id))
        toastTimersRef.current.delete(id)
      }, kind === 'error' ? 6000 : 3500)
      toastTimersRef.current.set(id, handle)
    },
    [],
  )

  async function submitJob(form: QueueFormState) {
    setSubmitError(null)
    setSubmitting(true)
    try {
      const created = await api.createJob({
        text: form.text,
        language: form.language,
        voice: form.voice,
        avatar_id: form.avatar_id,
        // F6 overrides — undefined keys are stripped by the JSON encoder.
        expression_scale: form.expression_scale,
        idle_padding_sec: form.idle_padding_sec,
        still_mode: form.still_mode,
      })
      const job = await api.job(created.job_id)
      setQueue((prev) => {
        if (prev.some((j) => j.job_id === job.job_id)) {
          return prev.map((row) =>
            row.job_id === job.job_id ? { ...row, ...job } : row,
          )
        }
        return [{ ...job, _form: form }, ...prev]
      })
      if (created.cached) {
        pushToast(
          job.status === 'done'
            ? 'Cached result — already rendered'
            : 'Cached — joined existing job',
        )
      }
    } catch (e) {
      const err = e as ApiError
      const msg = err.message || 'Request failed'
      setSubmitError(msg)
      pushToast(msg, 'error')
    } finally {
      setSubmitting(false)
    }
  }

  function onGenerate() {
    // F6: only send overrides when the user has touched the panel away from
    // defaults. A round-tripped {expression_scale: 1.3} would persist 1.3 on
    // the job hash even if the deploy default later moved to 1.4 — keeping
    // the override implicit when untouched preserves "follows the deploy
    // default" semantics.
    // F6-UX-1: do NOT gate on `advancedOpen` — closing the panel after
    // editing must still ship the modified values; the badge would otherwise
    // lie ("modified" but submitted defaults).
    // F6-UX-2: snap-to-step + epsilon compare so float-accumulated slider
    // values (0.300000000000004 from a drag) don't leak as "overrides" when
    // the user is actually at default.
    const overrides: Partial<QueueFormState> = {}
    if (!nearDefault(expressionScale, F6_DEFAULTS.expression_scale))
      overrides.expression_scale = snapToStep(expressionScale)
    if (!nearDefault(idlePaddingSec, F6_DEFAULTS.idle_padding_sec))
      overrides.idle_padding_sec = snapToStep(idlePaddingSec)
    if (stillMode !== F6_DEFAULTS.still_mode) overrides.still_mode = stillMode
    void submitJob({
      text: text.trim(),
      language,
      voice,
      avatar_id: selectedAvatar,
      ...overrides,
    })
  }

  // F-FU-PERF-1: stabilise the per-row handlers via `useCallback` and pass
  // `jobId` as the argument (not a bound closure per render). Combined with
  // `React.memo(JobRow)` this makes the memo actually effective — a poll tick
  // that updates one row no longer re-renders the others.
  //
  // We need latest queue inside the callback (to look up `_form` by jobId)
  // without re-creating the callback every queue change. The ref-in-effect
  // pattern keeps the callback identity stable; reads of `.current` happen
  // at click-event time, never during render.
  const queueRef = useRef<QueueRow[]>(queue)
  useEffect(() => {
    queueRef.current = queue
  }, [queue])

  const handleRowOpen = useCallback((jobId: string) => {
    setModalJobId(jobId)
  }, [])

  // submitJob is recreated per render but only touches render-stable setters /
  // api refs; depending on it would force a fresh handleRowRetry identity
  // every keystroke in the script textarea, defeating the JobRow memo win
  // above. Stale capture is safe here.
  const handleRowRetry = useCallback(
    (jobId: string) => {
      const row = queueRef.current.find((j) => j.job_id === jobId)
      if (!row) return
      void submitJob(row._form)
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  )

  const handleRowDelete = useCallback(
    (jobId: string) => {
      void api
        .deleteJob(jobId)
        .then(() => {
          setQueue((prev) => prev.filter((j) => j.job_id !== jobId))
          // setModalJobId functional setter avoids stashing modalJobId in a
          // ref just to read it here.
          setModalJobId((prev) => (prev === jobId ? null : prev))
          pushToast('Job removed')
        })
        .catch((e: ApiError) =>
          pushToast(e.message || 'delete failed', 'error'),
        )
    },
    [pushToast],
  )

  function onRegenerate(job: JobStatusResponse) {
    const row = queue.find((j) => j.job_id === job.job_id)
    if (!row) return
    void submitJob(row._form)
  }

  async function onUploadAvatar(file: File) {
    setAvatarUploading(true)
    try {
      const res = await api.uploadAvatar(file)
      // Refetch the catalog so the new avatar appears in the grid; auto-select.
      const fresh = await api.avatars()
      setAvatars(fresh.avatars)
      setSelectedAvatar(res.avatar_id)
      pushToast('Avatar uploaded')
    } catch (e) {
      const err = e as ApiError
      pushToast(err.message || 'upload failed', 'error')
    } finally {
      setAvatarUploading(false)
    }
  }

  const onDeleteAvatar = useCallback(
    async (avatarId: string, displayName: string) => {
      // Soft-delete on the backend (file moves to upload .trash) — surfaces
      // immediately as removed from the grid. We confirm before issuing since
      // the UI flow is irreversible from the user's perspective even though the
      // backend keeps the file recoverable on disk.
      const ok = window.confirm(
        `Delete avatar "${displayName}"? This removes it from the catalog.`,
      )
      if (!ok) return
      try {
        await api.deleteAvatar(avatarId)
        const fresh = await api.avatars()
        setAvatars(fresh.avatars)
        setSelectedAvatar((prev) => {
          if (prev !== avatarId) return prev
          // The deleted avatar was selected — fall back to the catalog default.
          return fresh.default
        })
        pushToast('Avatar deleted')
      } catch (e) {
        const err = e as ApiError
        pushToast(err.message || 'delete failed', 'error')
      }
    },
    [pushToast],
  )

  const filteredQueue = useMemo(() => {
    return queue.filter((j) => {
      if (filter === 'all') return true
      if (filter === 'processing')
        return j.status === 'queued' || j.status === 'processing'
      if (filter === 'completed') return j.status === 'done'
      return true
    })
  }, [queue, filter])

  const modalJob = modalJobId
    ? queue.find((j) => j.job_id === modalJobId) || null
    : null

  return (
    <LazyMotion features={domAnimation} strict>
      <MotionConfig reducedMotion="user">
      <div className="min-h-screen bg-(--color-bg) text-(--color-fg)">
        <header className="border-b border-(--color-border) px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div
              className="size-8 rounded-full bg-(--color-accent)/15 grid place-items-center"
              aria-hidden="true"
            >
              <span className="text-(--color-accent) text-lg">●</span>
            </div>
            <h1 className="text-lg font-medium">Video Avatar Generator</h1>
          </div>
          <HealthBadge state={health} />
        </header>

        {health === 'down' && (
          <div
            role="alert"
            className="bg-(--color-danger)/15 text-(--color-danger) px-6 py-2 text-sm border-b border-(--color-danger)/30"
          >
            Backend is unavailable. Generation is paused — verify the API at
            <code className="mx-1 px-1.5 py-0.5 rounded bg-(--color-surface) text-(--color-fg)">
              /testtask/health
            </code>
            and reload.
          </div>
        )}

        <main className="grid gap-6 p-6 lg:grid-cols-[1fr_1fr] max-w-[1400px] mx-auto">
          <section className="space-y-6">
            <Card title="1. Select avatar" titleId="card-avatar">
              <div
                role="radiogroup"
                aria-labelledby="card-avatar"
                className="grid grid-cols-3 gap-3"
              >
                {avatars.map((a) => (
                  <AvatarCard
                    key={a.id}
                    avatar={a}
                    selected={a.id === selectedAvatar}
                    onSelect={() => setSelectedAvatar(a.id)}
                    onDelete={a.builtin ? undefined : onDeleteAvatar}
                  />
                ))}
                <UploadAvatarCard
                  uploading={avatarUploading}
                  onPick={onUploadAvatar}
                />
              </div>
            </Card>

            <Card title="2. Enter what the avatar will say" titleId="card-text">
              <textarea
                id="script-input"
                aria-labelledby="card-text"
                aria-describedby="script-counter"
                className="w-full min-h-[120px] resize-y rounded-lg bg-(--color-surface-2) border border-(--color-border) px-3 py-2 text-(--color-fg) placeholder:text-(--color-fg-faint) focus:outline-none focus:border-(--color-accent)"
                maxLength={1000}
                placeholder="Welcome to our platform! ..."
                value={text}
                onChange={(e) => setText(e.target.value)}
              />
              <div className="mt-2 flex items-center justify-between text-sm text-(--color-fg-faint)">
                <button
                  type="button"
                  aria-label="Clear script text"
                  className="text-(--color-accent) hover:underline"
                  onClick={() => setText('')}
                >
                  Clear
                </button>
                <span id="script-counter">{text.length} / 1000</span>
              </div>
            </Card>

            <Card title="3. Select voice" titleId="card-voice">
              <div role="radiogroup" aria-label="Language" className="flex gap-2 mb-3">
                <LangChip
                  active={language === 'ru'}
                  onClick={() => switchLanguage('ru')}
                  label="Русский"
                />
                <LangChip
                  active={language === 'en'}
                  onClick={() => switchLanguage('en')}
                  label="English"
                />
              </div>
              {voicesForLang.length === 0 ? (
                <p className="text-sm text-(--color-fg-faint)">
                  No voices available for {language.toUpperCase()}.
                </p>
              ) : (
                <div
                  role="radiogroup"
                  aria-labelledby="card-voice"
                  className="flex flex-wrap gap-2"
                >
                  {voicesForLang.map((v) => (
                    <VoiceChip
                      key={v.id}
                      voice={v}
                      selected={v.id === voice}
                      onClick={() => setVoice(v.id)}
                    />
                  ))}
                </div>
              )}
            </Card>

            <AdvancedSettingsCard
              open={advancedOpen}
              onToggle={() => setAdvancedOpen((v) => !v)}
              expressionScale={expressionScale}
              setExpressionScale={setExpressionScale}
              idlePaddingSec={idlePaddingSec}
              setIdlePaddingSec={setIdlePaddingSec}
              stillMode={stillMode}
              setStillMode={setStillMode}
              onReset={() => {
                setExpressionScale(F6_DEFAULTS.expression_scale)
                setIdlePaddingSec(F6_DEFAULTS.idle_padding_sec)
                setStillMode(F6_DEFAULTS.still_mode)
              }}
            />

            {submitError && (
              <div
                role="alert"
                className="rounded-lg border border-(--color-danger)/40 bg-(--color-danger)/10 px-4 py-2 text-sm text-(--color-danger)"
              >
                {submitError}
              </div>
            )}

            <button
              type="button"
              disabled={!canSubmit}
              onClick={onGenerate}
              className="w-full rounded-lg bg-(--color-accent) text-(--color-accent-fg) font-medium px-4 py-3 text-base hover:bg-(--color-accent-hover) disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
            >
              {submitting ? 'Submitting…' : 'Generate video'}
            </button>
          </section>

          <section>
            <Card
              title={`Queue / Processing (${queue.length})`}
              titleId="card-queue"
              headerExtra={
                <QueueFilters
                  value={filter}
                  onChange={setFilter}
                  queue={queue}
                />
              }
            >
              {filteredQueue.length === 0 ? (
                <p className="text-sm text-(--color-fg-faint) py-4 text-center">
                  {queue.length === 0
                    ? 'No jobs yet — generate one to see it here.'
                    : 'No jobs match this filter.'}
                </p>
              ) : (
                <ul aria-label="Generated videos" className="space-y-3">
                  <AnimatePresence initial={false}>
                    {filteredQueue.map((j) => (
                      <m.li
                        key={j.job_id}
                        initial={ROW_INITIAL}
                        animate={ROW_ANIMATE}
                        exit={ROW_EXIT}
                        transition={ROW_TRANSITION}
                      >
                        <JobRow
                          job={j}
                          avatar={
                            j.avatar_id ? avatarById.get(j.avatar_id) : undefined
                          }
                          voice={j.voice ? voiceById.get(j.voice) : undefined}
                          onOpen={handleRowOpen}
                          onRetry={handleRowRetry}
                          onDelete={handleRowDelete}
                        />
                      </m.li>
                    ))}
                  </AnimatePresence>
                </ul>
              )}
            </Card>
          </section>
        </main>

        {/* Live region — announces job status TRANSITIONS to screen readers (A11). */}
        <div
          role="status"
          aria-live="polite"
          aria-atomic="true"
          className="sr-only"
        >
          {announcement}
        </div>

        <JobModal
          open={!!modalJob && modalJob.status === 'done'}
          job={modalJob}
          avatar={
            modalJob?.avatar_id ? avatarById.get(modalJob.avatar_id) : undefined
          }
          voice={modalJob?.voice ? voiceById.get(modalJob.voice) : undefined}
          onClose={() => setModalJobId(null)}
          onRegenerate={onRegenerate}
          onToast={pushToast}
        />

        <ToastStack toasts={toasts} />
      </div>
      </MotionConfig>
    </LazyMotion>
  )
}

function shortId(jobId: string): string {
  return jobId.slice(0, 8)
}

function Card({
  title,
  titleId,
  headerExtra,
  children,
}: {
  title: string
  titleId: string
  headerExtra?: ReactNode
  children: ReactNode
}) {
  return (
    <div className="rounded-2xl bg-(--color-surface) border border-(--color-border) p-4">
      <div className="flex items-center justify-between gap-3 mb-3">
        <h2 id={titleId} className="text-sm font-medium text-(--color-fg)">
          {title}
        </h2>
        {headerExtra}
      </div>
      {children}
    </div>
  )
}

function QueueFilters({
  value,
  onChange,
  queue,
}: {
  value: FilterKey
  onChange: (next: FilterKey) => void
  queue: JobStatusResponse[]
}) {
  const counts = useMemo(() => {
    const c = { all: queue.length, processing: 0, completed: 0 }
    for (const j of queue) {
      if (j.status === 'done') c.completed += 1
      else if (j.status === 'queued' || j.status === 'processing')
        c.processing += 1
    }
    return c
  }, [queue])

  const items: Array<{ key: FilterKey; label: string }> = [
    { key: 'all', label: `All (${counts.all})` },
    { key: 'processing', label: `Processing (${counts.processing})` },
    { key: 'completed', label: `Completed (${counts.completed})` },
  ]

  // A3: radiogroup, not tablist — there is no per-tab tabpanel; the queue is
  // a single filtered list.
  return (
    <div
      role="radiogroup"
      aria-label="Filter jobs"
      className="flex gap-1 rounded-lg bg-(--color-surface-2) p-1"
    >
      {items.map((it) => (
        <button
          key={it.key}
          type="button"
          role="radio"
          aria-checked={value === it.key}
          onClick={() => onChange(it.key)}
          className={`text-xs rounded-md px-3 py-1 transition-colors ${
            value === it.key
              ? 'bg-(--color-accent) text-(--color-accent-fg)'
              : 'text-(--color-fg-muted) hover:text-(--color-fg)'
          }`}
        >
          {it.label}
        </button>
      ))}
    </div>
  )
}

function HealthBadge({ state }: { state: 'unknown' | 'ok' | 'down' }) {
  if (state === 'down') {
    return (
      <span className="text-xs rounded-full bg-(--color-danger)/15 text-(--color-danger) px-3 py-1">
        Backend unavailable
      </span>
    )
  }
  if (state === 'ok') {
    return (
      <span className="text-xs rounded-full bg-(--color-accent)/15 text-(--color-accent) px-3 py-1">
        <span aria-hidden="true">✓</span> API
        <span className="sr-only"> healthy</span>
      </span>
    )
  }
  return null
}

function AvatarCard({
  avatar,
  selected,
  onSelect,
  onDelete,
}: {
  avatar: Avatar
  selected: boolean
  onSelect: () => void
  // F7: defined ONLY for uploaded (non-builtin) avatars; built-ins render
  // without a delete affordance so the seeded catalog is visibly immutable.
  onDelete?: (avatarId: string, displayName: string) => void | Promise<void>
}) {
  // U10: always try the network image; fall back to text-only on error.
  const [imgFailed, setImgFailed] = useState(false)
  const previewUrl = api.avatarPreviewUrl(avatar.id, avatar.preview_url)
  const displayName = avatar.name || avatar.id
  return (
    <div
      className={`relative rounded-xl overflow-hidden border transition-colors ${
        selected
          ? 'border-(--color-accent) ring-2 ring-(--color-accent)/30'
          : 'border-(--color-border) hover:border-(--color-fg-faint)'
      }`}
    >
      <button
        type="button"
        role="radio"
        aria-checked={selected}
        onClick={onSelect}
        className="block w-full text-left"
      >
        <div className="aspect-square bg-(--color-surface-2) grid place-items-center">
          {imgFailed ? (
            <span className="text-(--color-fg-faint) text-xs px-2 text-center">
              {displayName}
            </span>
          ) : (
            // A4: alt='' — the visible caption below already names the avatar
            // and the button's accessible name picks it up; double-naming the
            // image with a UUID id would be screen-reader noise.
            <img
              src={previewUrl}
              alt=""
              onError={() => setImgFailed(true)}
              className="w-full h-full object-cover"
              loading="lazy"
            />
          )}
        </div>
        <div className="text-xs text-(--color-fg-muted) py-1.5 px-1 truncate">
          {displayName}
        </div>
      </button>
      {selected && (
        <span
          aria-hidden="true"
          className="absolute top-1.5 right-1.5 size-5 rounded-full bg-(--color-accent) text-(--color-accent-fg) grid place-items-center text-xs"
        >
          ✓
        </span>
      )}
      {onDelete && (
        // F7: live in the top-LEFT so the selected-check (top-right) is never
        // covered. Outside the radio <button> so a click can't accidentally
        // also fire onSelect.
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation()
            void onDelete(avatar.id, displayName)
          }}
          aria-label={`Delete avatar ${displayName}`}
          title="Delete this avatar"
          className="absolute top-1.5 left-1.5 size-5 rounded-full bg-(--color-bg)/80 hover:bg-(--color-danger) hover:text-white text-(--color-fg-muted) grid place-items-center text-xs leading-none transition-colors"
        >
          ×
        </button>
      )}
    </div>
  )
}

function UploadAvatarCard({
  uploading,
  onPick,
}: {
  uploading: boolean
  onPick: (file: File) => void
}) {
  const inputRef = useRef<HTMLInputElement>(null)
  return (
    <>
      <button
        type="button"
        disabled={uploading}
        onClick={() => inputRef.current?.click()}
        className="relative rounded-xl overflow-hidden border-2 border-dashed border-(--color-border) hover:border-(--color-accent) bg-(--color-surface-2) transition-colors disabled:opacity-50"
      >
        <div className="aspect-square grid place-items-center text-(--color-fg-faint)">
          <div className="flex flex-col items-center gap-1">
            <span aria-hidden="true" className="text-2xl">
              +
            </span>
            <span className="text-xs">
              {uploading ? 'Uploading…' : 'Upload'}
            </span>
          </div>
        </div>
        <div className="text-xs text-(--color-fg-muted) py-1.5 px-1 truncate">
          New avatar
        </div>
      </button>
      <input
        ref={inputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp,video/mp4,video/webm,video/quicktime"
        className="sr-only"
        onChange={(e) => {
          const f = e.target.files?.[0]
          if (f) onPick(f)
          e.target.value = ''
        }}
      />
    </>
  )
}

function LangChip({
  active,
  onClick,
  label,
}: {
  active: boolean
  onClick: () => void
  label: string
}) {
  return (
    <button
      type="button"
      role="radio"
      aria-checked={active}
      onClick={onClick}
      className={`text-xs rounded-full px-3 py-1 border transition-colors ${
        active
          ? 'bg-(--color-accent)/15 text-(--color-accent) border-(--color-accent)/40'
          : 'bg-(--color-surface-2) text-(--color-fg-muted) border-(--color-border) hover:border-(--color-fg-faint)'
      }`}
    >
      {label}
    </button>
  )
}

function VoiceChip({
  voice,
  selected,
  onClick,
}: {
  voice: Voice
  selected: boolean
  onClick: () => void
}) {
  const label = voice.name || voice.id
  const genderTag =
    voice.gender && voice.gender !== 'unknown' ? ` · ${voice.gender}` : ''
  return (
    <button
      type="button"
      role="radio"
      aria-checked={selected}
      onClick={onClick}
      className={`text-xs rounded-lg px-3 py-1.5 border transition-colors ${
        selected
          ? 'bg-(--color-accent)/15 text-(--color-accent) border-(--color-accent)/40'
          : 'bg-(--color-surface-2) text-(--color-fg-muted) border-(--color-border) hover:border-(--color-fg-faint)'
      }`}
    >
      {label}
      <span className="text-(--color-fg-faint)">{genderTag}</span>
    </button>
  )
}

interface JobRowProps {
  job: QueueRow
  avatar?: Avatar
  voice?: Voice
  onOpen: (jobId: string) => void
  onRetry: (jobId: string) => void
  onDelete: (jobId: string) => void
}

// F-FU-PERF-1: handlers come in as STABLE id-keyed callbacks from App
// (useCallback), the row binds its own job_id inside. Memo now actually hits.
// The polling effect returns row-identity unchanged when nothing material
// moved (C7), so memo with default shallow compare is sufficient.
const JobRow = memo(function JobRow({
  job,
  avatar,
  voice,
  onOpen,
  onRetry,
  onDelete,
}: JobRowProps) {
  const previewUrl = avatar
    ? api.avatarPreviewUrl(avatar.id, avatar.preview_url)
    : undefined
  // U27 + S3: locally-created row → prefer the local form (text was never
  // round-tripped; the /jobs list scrubs `text`/`title` per F1 S1). Title
  // is only honoured when this row was created by THIS browser session —
  // a server-listed row without `_form` is treated as untrusted text.
  const ownTitle = job._form ? job.title : undefined
  const localText = job._form?.text
  const titleOrText =
    ownTitle ||
    localText?.slice(0, 50) ||
    job.text?.slice(0, 50) ||
    `Job ${shortId(job.job_id)}`
  const isReady = job.status === 'done'
  const isFailed = job.status === 'failed'
  const isActive = job.status === 'queued' || job.status === 'processing'

  const meta = [
    voice?.name || job.voice,
    job.language?.toUpperCase(),
    job.duration_sec ? `${job.duration_sec.toFixed(1)}s` : null,
  ]
    .filter(Boolean)
    .join(' · ')

  return (
    <div className="group flex items-center justify-between gap-3 rounded-xl bg-(--color-surface-2) border border-(--color-border) p-3 transition-colors hover:border-(--color-fg-faint)">
      <div className="flex items-center gap-3 min-w-0 flex-1">
        {previewUrl && (
          <img
            src={previewUrl}
            alt=""
            className="size-9 rounded-lg object-cover bg-(--color-surface) border border-(--color-border) shrink-0"
            loading="lazy"
          />
        )}
        <div className="min-w-0">
          <div className="text-sm font-medium truncate">{titleOrText}</div>
          {meta && (
            <div className="text-xs text-(--color-fg-faint) mt-0.5 truncate">
              {meta}
            </div>
          )}
          {isActive && (
            <div className="mt-2 h-1.5 w-full rounded-full bg-(--color-surface) overflow-hidden">
              {typeof job.progress === 'number' ? (
                <div
                  role="progressbar"
                  aria-valuenow={job.progress}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  className="h-full bg-(--color-accent) origin-left"
                  style={{ transform: `scaleX(${job.progress / 100})` }}
                />
              ) : (
                // U5: indeterminate bar when backend hasn't surfaced a
                // percentage yet (early `tts` / `queued` stages).
                <div
                  role="progressbar"
                  aria-label="Processing"
                  className="h-full w-1/3 bg-(--color-accent)/70 animate-pulse"
                />
              )}
            </div>
          )}
          {isFailed && job.error && (
            <div
              className="mt-2 text-xs text-(--color-danger) line-clamp-2"
              title={job.error}
            >
              {job.error}
            </div>
          )}
        </div>
      </div>
      <div className="flex items-center gap-2 shrink-0">
        <StatusPill
          status={job.status}
          progress={job.progress}
          stage={job.stage}
          error={job.error}
        />
        {isReady && (
          <button
            type="button"
            onClick={() => onOpen(job.job_id)}
            className="text-xs rounded-md border border-(--color-border) bg-(--color-surface) px-2 py-1 text-(--color-fg-muted) hover:text-(--color-fg) hover:border-(--color-accent) transition-colors"
          >
            Open
          </button>
        )}
        {isFailed && (
          <button
            type="button"
            onClick={() => onRetry(job.job_id)}
            className="text-xs rounded-md border border-(--color-border) bg-(--color-surface) px-2 py-1 text-(--color-fg-muted) hover:text-(--color-fg) hover:border-(--color-fg-faint) transition-colors"
          >
            Retry
          </button>
        )}
        <button
          type="button"
          aria-label={isFinalStatus(job.status) ? `Permanently delete ${shortId(job.job_id)}` : `Remove ${shortId(job.job_id)} from queue`}
          title={isFinalStatus(job.status) ? 'Удалить навсегда (видео и метаданные с сервера)' : 'Убрать из очереди'}
          onClick={() => onDelete(job.job_id)}
          className={
            isFinalStatus(job.status)
              ? 'text-(--color-fg-muted) hover:text-(--color-danger) transition-colors'
              : 'text-(--color-fg-faint) hover:text-(--color-danger) opacity-0 group-hover:opacity-100 focus-visible:opacity-100 group-focus-within:opacity-100 transition-opacity'
          }
        >
          <span aria-hidden="true">×</span>
        </button>
      </div>
    </div>
  )
})

interface StatusPillProps {
  status: JobStatusResponse['status']
  progress?: number | null
  stage?: JobStatusResponse['stage']
  error?: string | null
}

// F-FU-PERF-2: primitive props (not the whole `job`) so memo's shallow compare
// stays effective when poll-tick rebuilds `{...row, ...fresh}` for active rows
// — equal scalar values short-circuit the re-render.
const StatusPill = memo(function StatusPill({
  status,
  progress,
  stage,
  error,
}: StatusPillProps) {
  switch (status) {
    case 'queued':
      return (
        <span className="text-xs rounded-full bg-(--color-surface) text-(--color-fg-muted) px-3 py-1 border border-(--color-border)">
          Queued
        </span>
      )
    case 'processing': {
      const pct = typeof progress === 'number' ? ` · ${progress}%` : ''
      return (
        <span
          title={stage ?? undefined}
          className="text-xs rounded-full bg-(--color-accent)/10 text-(--color-accent) px-3 py-1 border border-(--color-accent)/30"
        >
          {stageLabel(stage)}
          {pct}
        </span>
      )
    }
    case 'done':
      return (
        <span className="text-xs rounded-full bg-(--color-accent) text-(--color-accent-fg) px-3 py-1">
          Ready
        </span>
      )
    case 'failed':
      return (
        <span
          title={error ?? undefined}
          className="text-xs rounded-full bg-(--color-danger)/15 text-(--color-danger) px-3 py-1 border border-(--color-danger)/40"
        >
          Failed
        </span>
      )
  }
})

// F6 — Advanced settings card. Three sliders + a toggle, collapsed by default.
// Uses a button with aria-expanded/aria-controls (not <details>) so framer-
// motion or future animation hooks can wrap the panel cleanly; the trade-off
// is we manage focus + Esc ourselves (currently no Esc-to-close — disclosed
// content is non-modal, so Esc shouldn't close it). State is preserved
// across open/close cycles by design — see F6-UX-9 in the roadmap.
function AdvancedSettingsCard({
  open,
  onToggle,
  expressionScale,
  setExpressionScale,
  idlePaddingSec,
  setIdlePaddingSec,
  stillMode,
  setStillMode,
  onReset,
}: {
  open: boolean
  onToggle: () => void
  expressionScale: number
  setExpressionScale: (v: number) => void
  idlePaddingSec: number
  setIdlePaddingSec: (v: number) => void
  stillMode: boolean
  setStillMode: (v: boolean) => void
  onReset: () => void
}) {
  // F6-UX-2: epsilon-aware compare so float-accumulated slider values
  // (0.30000004) don't paint the panel "modified" when the user is at default.
  const touched =
    !nearDefault(expressionScale, F6_DEFAULTS.expression_scale) ||
    !nearDefault(idlePaddingSec, F6_DEFAULTS.idle_padding_sec) ||
    stillMode !== F6_DEFAULTS.still_mode

  // F6-UX-4: when the panel is closed and there ARE non-default values,
  // make the "modified" badge clickable so the user can re-open to inspect /
  // reset without hunting for the disclosure. The badge becomes a button only
  // in this state; otherwise it's a passive label.
  const badgeOpensPanel = touched && !open

  return (
    <section
      aria-labelledby="adv-heading"
      className="rounded-2xl bg-(--color-surface) border border-(--color-border) p-4"
    >
      <div className="flex items-center justify-between gap-3">
        <button
          type="button"
          aria-expanded={open}
          aria-controls="advanced-panel"
          onClick={onToggle}
          className="flex-1 flex items-center justify-between gap-3 text-left rounded-md focus-visible:outline focus-visible:outline-2 focus-visible:outline-(--color-accent) focus-visible:outline-offset-2"
        >
          <span id="adv-heading" className="text-sm font-medium text-(--color-fg)">
            4. Advanced settings
          </span>
          <span
            aria-hidden="true"
            className={`text-(--color-fg-muted) transition-transform ${open ? 'rotate-180' : ''}`}
          >
            ▾
          </span>
        </button>
        {touched && (
          badgeOpensPanel ? (
            <button
              type="button"
              onClick={onToggle}
              aria-label="Open advanced settings to inspect or reset modified values"
              className="text-xs rounded-full bg-(--color-accent)/15 text-(--color-accent) px-2.5 py-0.5 hover:bg-(--color-accent)/25 transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-(--color-accent)"
            >
              modified · review
            </button>
          ) : (
            <span className="text-xs rounded-full bg-(--color-accent)/15 text-(--color-accent) px-2.5 py-0.5">
              modified
            </span>
          )
        )}
      </div>
      {open && (
        <div id="advanced-panel" className="mt-4 space-y-5">
          <p className="text-xs text-(--color-fg-faint)">
            These knobs fine-tune SadTalker's expression and head motion. Leave
            them at default to use the deploy's baseline; non-default values
            split the dedup cache, so the same script can render twice with
            different settings.
          </p>

          <RangeRow
            id="adv-expr"
            label="Expression intensity"
            value={expressionScale}
            min={0.5}
            max={2.5}
            step={0.1}
            // F6-UX-5: toFixed(1) matches the step granularity (no "1.30").
            displayValue={expressionScale.toFixed(1)}
            hint="1.0 neutral · 1.3 default · 2.0+ exaggerated"
            onChange={setExpressionScale}
          />

          <RangeRow
            id="adv-pad"
            label="Idle silence padding"
            value={idlePaddingSec}
            min={0}
            max={3}
            step={0.1}
            displayValue={`${idlePaddingSec.toFixed(1)}s`}
            hint="Silence prepended + appended; longer = slower clip start/end into idle frames"
            onChange={setIdlePaddingSec}
          />

          {/* F6-UX-7: hint is connected via aria-describedby (NOT nested in
              the label), so screen readers don't fold it into the
              accessible name on every focus. */}
          <div>
            <label className="flex items-center gap-3 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={stillMode}
                onChange={(e) => setStillMode(e.target.checked)}
                aria-describedby="adv-still-hint"
                className="size-5 accent-(--color-accent)"
              />
              <span className="text-sm text-(--color-fg)">
                Reduce head motion
              </span>
            </label>
            <p id="adv-still-hint" className="text-xs text-(--color-fg-faint) mt-1 ml-8">
              Damps SadTalker's head trajectory. Use when the static hair area
              tears against the animated face crop.
            </p>
          </div>

          {touched && (
            <div className="pt-1">
              <button
                type="button"
                onClick={onReset}
                className="text-sm text-(--color-accent) underline hover:no-underline focus-visible:outline focus-visible:outline-2 focus-visible:outline-(--color-accent) rounded-sm"
              >
                Reset to defaults
              </button>
            </div>
          )}
        </div>
      )}
    </section>
  )
}

function RangeRow({
  id,
  label,
  value,
  min,
  max,
  step,
  displayValue,
  hint,
  onChange,
}: {
  id: string
  label: string
  value: number
  min: number
  max: number
  step: number
  displayValue: string
  hint: string
  onChange: (v: number) => void
}) {
  return (
    <div>
      <div className="flex items-center justify-between mb-1.5">
        <label htmlFor={id} className="text-sm text-(--color-fg)">
          {label}
        </label>
        <span className="text-xs font-mono text-(--color-fg-muted)">
          {displayValue}
        </span>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full"
        aria-describedby={`${id}-hint`}
        /* F6-UX-10: announce the human-readable value (e.g. "1.5s") so
           screen readers don't read just the raw number. */
        aria-valuetext={displayValue}
      />
      <div id={`${id}-hint`} className="text-xs text-(--color-fg-faint) mt-1">
        {hint}
      </div>
    </div>
  )
}

function ToastStack({ toasts }: { toasts: ToastMsg[] }) {
  return (
    <div
      className="fixed bottom-4 right-4 z-[60] flex flex-col gap-2 max-w-sm pointer-events-none"
    >
      <AnimatePresence initial={false}>
        {toasts.map((t) => (
          <m.div
            key={t.id}
            role={t.kind === 'error' ? 'alert' : 'status'}
            aria-live={t.kind === 'error' ? 'assertive' : 'polite'}
            aria-atomic="true"
            initial={{ opacity: 0, x: 16 }}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: 16, transition: { duration: 0.12 } }}
            transition={{ duration: 0.18, ease: [0.2, 0.8, 0.2, 1] }}
            className={`rounded-lg border px-3 py-2 text-sm shadow-lg pointer-events-auto ${
              t.kind === 'error'
                ? 'bg-(--color-danger)/15 border-(--color-danger)/40 text-(--color-danger)'
                : 'bg-(--color-surface) border-(--color-border) text-(--color-fg)'
            }`}
          >
            {t.message}
          </m.div>
        ))}
      </AnimatePresence>
    </div>
  )
}
