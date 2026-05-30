// API client — thin fetch wrappers around the talking-avatar backend.
// Base URL defaults to `/testtask` (matches the public path prefix used when
// the backend is deployed behind a reverse proxy with PUBLIC_PATH_PREFIX=
// /testtask). For local dev, Vite's proxy forwards `/testtask/*` to the API
// container; `VITE_API_BASE_URL` lets a local-only deploy point at a
// different host (e.g. http://localhost:8020).

import type {
  AvatarsResponse,
  AvatarUploadResponse,
  GenerateRequest,
  HealthResponse,
  JobCreatedResponse,
  JobsListResponse,
  JobStatus,
  JobStatusResponse,
  VoicesResponse,
} from '../types'

const API_BASE_URL: string =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(
    /\/$/,
    '',
  ) || '/testtask'

export interface ApiError extends Error {
  status?: number
  detail?: string
}

// S6: a fixed map for common HTTP codes — caller-supplied bytes (paths,
// cursors, query params) reflected into `res.statusText` can't leak into the
// toast first token. Any unmapped code falls back to the network response's
// statusText (no caller-controlled string reaches the message under normal
// HTTP/1.1 responses).
const STATUS_MAP: Record<number, string> = {
  400: 'Bad request',
  401: 'Not authorised',
  403: 'Forbidden',
  404: 'Not found',
  409: 'Conflict',
  413: 'Payload too large',
  422: 'Invalid request',
  429: 'Rate limited',
  500: 'Server error',
  502: 'Bad gateway',
  503: 'Service unavailable',
  504: 'Gateway timeout',
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      Accept: 'application/json',
      ...(init?.body && !(init.body instanceof FormData)
        ? { 'Content-Type': 'application/json' }
        : {}),
      ...(init?.headers || {}),
    },
  })
  if (!res.ok) {
    let detail: string | undefined
    try {
      const body = await res.json()
      detail =
        typeof body?.detail === 'string'
          ? body.detail
          : Array.isArray(body?.detail)
            ? body.detail.map((e: { msg?: string }) => e.msg).join('; ')
            : undefined
    } catch {
      detail = undefined
    }
    // S6: sanitise + bound the message that ends up in the UI toast.
    // Strip ASCII control chars (0x00-0x1f) + truncate detail to 200 chars +
    // hard-code the status-code prefix so caller bytes can't reflect into a
    // misleading first token. Full diagnostic is kept on `err.detail` for the
    // developer console.
    // F-FU-COR-18: slice by code points so we don't split a UTF-16 surrogate
    // pair at the boundary and render a lone surrogate replacement char.
    const safeDetail = detail
      ? // eslint-disable-next-line no-control-regex
        Array.from(detail.replace(/[\x00-\x1f\x7f]/g, ' '))
          .slice(0, 200)
          .join('')
      : undefined
    // F-FU-COR-10: use || not ?? — HTTP/2 `statusText` is empty string (`??`
    // would keep the empty and produce a trailing space like `"500 "`).
    const statusText = STATUS_MAP[res.status] || res.statusText || 'Request failed'
    const err: ApiError = Object.assign(
      new Error(`${res.status} ${statusText}${safeDetail ? ` — ${safeDetail}` : ''}`),
      { status: res.status, detail },
    )
    throw err
  }
  // 204 No Content for DELETE.
  if (res.status === 204) return undefined as T
  return res.json() as Promise<T>
}

export const api = {
  baseUrl: API_BASE_URL,

  health(): Promise<HealthResponse> {
    return request<HealthResponse>('/health')
  },

  voices(): Promise<VoicesResponse> {
    return request<VoicesResponse>('/voices')
  },

  avatars(): Promise<AvatarsResponse> {
    return request<AvatarsResponse>('/avatars')
  },

  uploadAvatar(file: File): Promise<AvatarUploadResponse> {
    const fd = new FormData()
    fd.append('file', file)
    return request<AvatarUploadResponse>('/avatars', {
      method: 'POST',
      body: fd,
    })
  },

  deleteAvatar(avatarId: string): Promise<void> {
    return request<void>(`/avatars/${encodeURIComponent(avatarId)}`, {
      method: 'DELETE',
    })
  },

  createJob(req: GenerateRequest): Promise<JobCreatedResponse> {
    return request<JobCreatedResponse>('/jobs', {
      method: 'POST',
      body: JSON.stringify(req),
    })
  },

  job(jobId: string): Promise<JobStatusResponse> {
    return request<JobStatusResponse>(`/jobs/${encodeURIComponent(jobId)}`)
  },

  listJobs(opts: {
    status?: JobStatus
    limit?: number
    cursor?: string
  } = {}): Promise<JobsListResponse> {
    const q = new URLSearchParams()
    if (opts.status) q.set('status', opts.status)
    if (opts.limit) q.set('limit', String(opts.limit))
    if (opts.cursor) q.set('cursor', opts.cursor)
    const qs = q.toString()
    return request<JobsListResponse>(`/jobs${qs ? '?' + qs : ''}`)
  },

  deleteJob(jobId: string): Promise<void> {
    return request<void>(`/jobs/${encodeURIComponent(jobId)}`, {
      method: 'DELETE',
    })
  },

  // URL builders for <video> / <img> tags. F1c says the video endpoint serves
  // inline + Accept-Ranges; F1d the poster cache hit.
  //
  // F-FU-SEC-1/2: backend-supplied fallback URLs (job.result_url, job.poster_url,
  // avatar.preview_url) flow into `<video src>` / `<img src>` / `<a href>` /
  // `fetch()`. A compromised or malicious backend could emit
  // `javascript:alert(1)` / `data:text/html,...` / off-origin schemes. We gate
  // every fallback through `safeFallback()` which only accepts an http(s) URL
  // whose origin matches the current document origin OR the configured
  // API_BASE_URL origin. Anything else triggers the constructed canonical path
  // — same behaviour as if the backend hadn't echoed `result_url` at all.
  videoUrl(jobId: string, fallback?: string | null): string {
    return (
      safeFallback(fallback) ??
      `${API_BASE_URL}/jobs/${encodeURIComponent(jobId)}/video`
    )
  },

  posterUrl(jobId: string, fallback?: string | null): string {
    return (
      safeFallback(fallback) ??
      `${API_BASE_URL}/jobs/${encodeURIComponent(jobId)}/poster`
    )
  },

  avatarPreviewUrl(avatarId: string, fallback?: string | null): string {
    return (
      safeFallback(fallback) ??
      `${API_BASE_URL}/avatars/${encodeURIComponent(avatarId)}/preview`
    )
  },
}

// F-FU-SEC-1/2: only http(s) URLs on a trusted origin survive. We accept
// relative URLs (resolved against location) AND absolute http(s) URLs whose
// origin matches location.origin or the configured API host.
function safeFallback(url: string | null | undefined): string | null {
  if (!url) return null
  if (typeof url !== 'string') return null
  try {
    const base =
      typeof window !== 'undefined' ? window.location.href : 'http://localhost/'
    const parsed = new URL(url, base)
    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') return null
    const docOrigin =
      typeof window !== 'undefined' ? window.location.origin : ''
    let apiOrigin = ''
    if (API_BASE_URL.startsWith('http')) {
      try {
        apiOrigin = new URL(API_BASE_URL).origin
      } catch {
        apiOrigin = ''
      }
    }
    if (parsed.origin === docOrigin || (apiOrigin && parsed.origin === apiOrigin)) {
      return parsed.toString()
    }
    return null
  } catch {
    return null
  }
}
