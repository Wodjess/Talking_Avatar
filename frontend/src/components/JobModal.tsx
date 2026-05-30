// JobModal — surfaced when a queue row reaches `status === 'done'` and the
// user clicks it. Two-column layout: vertical <video> on the left, details +
// actions on the right. Matches the mockup in
// docs/specs/frontend_tz_video_avatar_modal.md §4.2.
//
// F-FU deferred-batch fixes:
//   C10  — drop the dead `regenerating` flag.
//   U6   — copy-script button hoisted into the section header so it stays
//          clickable when the prompt overflows.
//   U7   — video container capped to `max-h-[55vh]` on portrait so the
//          action row stays above the fold.
//
// F-FU LLM-Arena follow-ups (this commit):
//   PERF-7 / UX-15 — Reverted U21's blob download to a plain `<a download>`.
//                    Two lens reviewers flagged that cloning a 50 MB video
//                    into the JS heap (then revoking the object URL) is
//                    strictly worse than the browser's streamed native
//                    download — and the blob path required AbortController +
//                    unmount cleanup that don't exist on the native path.
//   COR-7 / UX-1 / UX-6 / A11Y-11 — Video Retry now actually retries: a
//                     `videoRef.current.load()` re-issues the request after
//                     `setVideoFailed(false)`. Without this the overlay just
//                     disappeared and the underlying broken state persisted.
//   A11Y-1 — Video error overlay is `role="status"` (passive) not `alert`.
//   A11Y-2 — Retry button autofocuses when the overlay appears so the next
//            keystroke can recover.
//   A11Y-4 — Copy button drops aria-label; the visible "Copy" text is the
//            accessible name (avoids WCAG 2.5.3 mismatch).
//   A11Y-8 — Arrow glyphs `→`, `↻`, `↓` wrapped in `aria-hidden`.
//   A11Y-9 — Close `×` glyph wrapped in `aria-hidden`.
//   UX-4   — Action row collapses to `grid-cols-2` below `sm`; Close moves
//            into the header dismiss only on mobile so the primary two
//            buttons (Regenerate / Download) keep their tap target.
//   UX-12  — Close button tap target enlarged to `p-2 -m-2` (44×44 ≈ thumb
//            comfort).

import { useEffect, useRef, useState } from 'react'
import { api } from '../lib/api'
import type { Avatar, JobStatusResponse, Voice } from '../types'
import { Modal } from './Modal'

interface JobModalProps {
  open: boolean
  job: JobStatusResponse | null
  avatar?: Avatar
  voice?: Voice
  onClose: () => void
  onRegenerate: (job: JobStatusResponse) => void
  onUse?: (job: JobStatusResponse) => void
  onToast: (message: string, kind?: 'info' | 'error') => void
}

export function JobModal({
  open,
  job,
  avatar,
  voice,
  onClose,
  onRegenerate,
  onUse,
  onToast,
}: JobModalProps) {
  const [videoFailed, setVideoFailed] = useState(false)
  const videoRef = useRef<HTMLVideoElement>(null)
  const retryBtnRef = useRef<HTMLButtonElement>(null)

  // A11Y-2: focus the Retry button when the overlay first appears so a
  // keyboard user has a 1-keystroke path back to the recovery action.
  useEffect(() => {
    if (videoFailed) {
      retryBtnRef.current?.focus()
    }
  }, [videoFailed])

  if (!job) return null

  const titleText =
    job.title || job.text?.slice(0, 60) || `Job ${job.job_id.slice(0, 8)}`
  const videoUrl = api.videoUrl(job.job_id, job.result_url)
  const posterUrl = api.posterUrl(job.job_id, job.poster_url)
  const previewUrl = avatar
    ? api.avatarPreviewUrl(avatar.id, avatar.preview_url)
    : undefined

  const activeJob = job

  function handleRegenerate() {
    onRegenerate(activeJob)
  }

  function handleUse() {
    if (onUse) onUse(activeJob)
    else onToast('Video selected')
  }

  // PERF-7: same-origin nginx serves the bytes streamed; `<a href download>`
  // is zero-JS-heap. We DROPPED the fetch+blob path (originally added as U21)
  // — both lens reviewers (PERF-7 + UX-15) flagged that cloning a 50 MB video
  // into the heap is strictly worse than the browser's native download.
  // Cross-origin deploys can re-add the blob path if `download` gets stripped.
  function handleDownload() {
    const a = document.createElement('a')
    a.href = videoUrl
    a.download = `avatar-video-${activeJob.job_id}.mp4`
    a.rel = 'noopener'
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
  }

  function handleCopyScript() {
    if (!activeJob.text) return
    void navigator.clipboard.writeText(activeJob.text)
    onToast('Script copied')
  }

  function handleRetryVideo() {
    setVideoFailed(false)
    // COR-7 / UX-1: setState alone won't re-fetch the media; tell the element
    // to reload its source explicitly.
    videoRef.current?.load()
  }

  return (
    <Modal open={open} onClose={onClose} title={titleText}>
      <div className="grid gap-0 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        {/* Left: vertical video player */}
        <div className="bg-(--color-surface-2) p-4 md:p-6 grid place-items-center min-h-[280px]">
          <div
            className="relative w-full max-w-[480px] aspect-[9/16] max-h-[55vh] md:max-h-none rounded-xl overflow-hidden border border-(--color-border) bg-black"
          >
            <video
              ref={videoRef}
              src={videoUrl}
              poster={posterUrl}
              controls
              playsInline
              preload="metadata"
              aria-label={`Generated avatar video for ${titleText}`}
              onError={() => setVideoFailed(true)}
              className="w-full h-full object-contain bg-black"
            />
            {videoFailed && (
              // A11Y-1: passive status, not alert — render fail is not
              // interruptive; users can read at their own pace.
              <div
                role="status"
                aria-live="polite"
                className="absolute inset-0 grid place-items-center bg-black/75 text-center p-4"
              >
                <div>
                  <p className="text-(--color-fg) text-sm">Video unavailable</p>
                  <p className="text-(--color-fg-muted) text-xs mt-1">
                    The render file may not have synced yet.
                  </p>
                  <button
                    ref={retryBtnRef}
                    type="button"
                    onClick={handleRetryVideo}
                    className="mt-3 text-xs rounded-md bg-(--color-surface-2) border border-(--color-border) px-3 py-1 text-(--color-fg) hover:border-(--color-accent) transition-colors"
                  >
                    Retry
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Right: details + actions */}
        <div className="flex flex-col gap-4 p-4 md:p-6">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <h2 className="text-base font-medium truncate">{titleText}</h2>
              <span className="mt-1 inline-flex text-xs rounded-full bg-(--color-accent) text-(--color-accent-fg) px-2.5 py-0.5">
                <span aria-hidden="true">✓</span>
                <span className="ml-1">Ready</span>
              </span>
            </div>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close"
              className="text-(--color-fg-muted) hover:text-(--color-fg) p-2 -m-2 rounded"
            >
              <span aria-hidden="true">×</span>
            </button>
          </div>

          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 text-sm">
            <DetailRow icon="🎭" label="Avatar">
              <span className="inline-flex items-center gap-2">
                {previewUrl && (
                  <img
                    src={previewUrl}
                    alt=""
                    className="size-6 rounded-full object-cover border border-(--color-border)"
                  />
                )}
                {avatar?.name || job.avatar_id || '—'}
              </span>
            </DetailRow>
            <DetailRow icon="🎤" label="Voice">
              {voice?.name || job.voice || '—'}
            </DetailRow>
            <DetailRow icon="🌐" label="Language">
              {job.language?.toUpperCase() || '—'}
            </DetailRow>
            <DetailRow icon="⏱" label="Duration">
              {job.duration_sec ? formatDuration(job.duration_sec) : '—'}
            </DetailRow>
            <DetailRow icon="🕒" label="Created">
              {job.created_at ? formatRelative(job.created_at) : '—'}
            </DetailRow>
          </dl>

          {job.text && (
            <section>
              {/* U6: copy button lives in the section header so it stays put
                  when the prompt body scrolls. A11Y-4: drop aria-label; the
                  visible "Copy" text is the accessible name. */}
              <div className="flex items-center justify-between mb-1.5">
                <h3 className="text-xs font-medium text-(--color-fg-muted) uppercase tracking-wide">
                  Prompt / Script
                </h3>
                <button
                  type="button"
                  className="text-xs rounded-md border border-(--color-border) bg-(--color-surface-2) px-2 py-0.5 text-(--color-fg-muted) hover:text-(--color-fg) hover:border-(--color-fg-faint) transition-colors"
                  onClick={handleCopyScript}
                >
                  <span aria-hidden="true">⧉</span>
                  <span className="ml-1">Copy</span>
                </button>
              </div>
              <div className="rounded-lg border border-(--color-border) bg-(--color-surface-2) p-3 text-sm max-h-32 overflow-auto whitespace-pre-wrap">
                {job.text}
              </div>
            </section>
          )}

          <div className="mt-auto flex flex-col gap-2 pt-2">
            <button
              type="button"
              onClick={handleUse}
              className="w-full rounded-lg bg-(--color-accent) text-(--color-accent-fg) font-medium px-4 py-2.5 text-sm hover:bg-(--color-accent-hover) transition-colors"
            >
              Use video<span aria-hidden="true"> →</span>
            </button>
            {/* UX-4: 2 columns on mobile (Regenerate / Download), 3 on tablet+
                (adds Close). Close is also in the header `×`, so collapsing it
                on mobile doesn't strand the dismiss action. */}
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
              <button
                type="button"
                onClick={handleRegenerate}
                className="rounded-lg bg-(--color-surface-2) border border-(--color-border) text-sm px-3 py-2 hover:border-(--color-fg-faint) transition-colors"
              >
                <span aria-hidden="true">↻</span>
                <span className="ml-1">Regenerate</span>
              </button>
              <button
                type="button"
                onClick={handleDownload}
                className="rounded-lg bg-(--color-surface-2) border border-(--color-border) text-sm px-3 py-2 hover:border-(--color-fg-faint) transition-colors"
              >
                <span aria-hidden="true">↓</span>
                <span className="ml-1">Download</span>
              </button>
              <button
                type="button"
                onClick={onClose}
                className="hidden sm:block rounded-lg bg-(--color-surface-2) border border-(--color-border) text-sm px-3 py-2 hover:border-(--color-fg-faint) transition-colors"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      </div>
    </Modal>
  )
}

function DetailRow({
  icon,
  label,
  children,
}: {
  icon: string
  label: string
  children: React.ReactNode
}) {
  return (
    <>
      <dt className="text-(--color-fg-muted)">
        {/* A13: emoji icons are decorative — keep them out of the
            announcement ('🎭 Avatar' would otherwise be read as
            'theatre mask Avatar'). */}
        <span aria-hidden="true" className="mr-1">
          {icon}
        </span>
        {label}
      </dt>
      <dd className="text-(--color-fg) truncate">{children}</dd>
    </>
  )
}

function formatDuration(seconds: number): string {
  if (!isFinite(seconds) || seconds < 0) return '—'
  const total = Math.round(seconds)
  const m = Math.floor(total / 60)
  const s = total % 60
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
}

function formatRelative(isoString: string): string {
  const t = new Date(isoString).getTime()
  if (isNaN(t)) return '—'
  const diffSec = Math.round((Date.now() - t) / 1000)
  if (diffSec < 5) return 'just now'
  if (diffSec < 60) return `${diffSec}s ago`
  const m = Math.floor(diffSec / 60)
  if (m < 60) return `${m} minute${m === 1 ? '' : 's'} ago`
  const h = Math.floor(m / 60)
  if (h < 24) return `${h} hour${h === 1 ? '' : 's'} ago`
  const d = Math.floor(h / 24)
  return `${d} day${d === 1 ? '' : 's'} ago`
}
