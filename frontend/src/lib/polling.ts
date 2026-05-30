// Polling helpers — slow on hidden tab, backoff on network error. Used by
// the queue to keep `/jobs/{id}` polls cheap and bound under transient outage.

export const POLL_INTERVAL_ACTIVE_MS = 2000
export const POLL_INTERVAL_HIDDEN_MS = 7000
export const POLL_BACKOFF_MAX_MS = 30_000

export function nextInterval(
  consecutiveFailures: number,
  visible: boolean,
): number {
  const base = visible ? POLL_INTERVAL_ACTIVE_MS : POLL_INTERVAL_HIDDEN_MS
  if (consecutiveFailures <= 0) return base
  // Exponential backoff capped at 30s.
  const grown = base * Math.pow(2, Math.min(consecutiveFailures, 5))
  return Math.min(grown, POLL_BACKOFF_MAX_MS)
}
