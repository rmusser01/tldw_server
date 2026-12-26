/**
 * One periodic poller for Research Workspace source statuses (WP-42).
 *
 * The workspace used to run two independent 5 s intervals — the server status
 * projection and the per-source readiness checks — that kept issuing requests
 * while nothing was processing and while the page was hidden. The scheduler
 * below runs a single interval and a single `visibilitychange` listener:
 *
 *  - a tick only polls while the caller-supplied predicate says work is due
 *    (sources are processing);
 *  - ticks while the page is hidden are skipped, and one catch-up poll runs
 *    as soon as the page is shown again;
 *  - after a minute of delayed work without a status change the wait doubles up
 *    to 60 s; any change, new work or a page shown again restores the full pace;
 *  - `stop()` clears both the interval and the listener.
 *
 * Callers keep their own one-shot reads (mount, workspace switch, processing
 * start); this module only owns the periodic cadence.
 */
export type WorkspaceStatusPollOptions = {
  intervalMs: number
  /** Re-evaluated on every tick and before every catch-up poll. */
  shouldPoll: () => boolean
  /** Describes delayed work; polling slows down while it stays the same. Undefined keeps the pace. */
  statusKey?: () => string | undefined
  poll: () => void
}

export type WorkspaceStatusPoll = {
  stop: () => void
}

const BACKOFF_AFTER_MS = 60_000
const MAX_WAIT_MS = 60_000

const isPageVisible = (): boolean =>
  typeof document === "undefined" || document.visibilityState !== "hidden"

export const startWorkspaceStatusPoll = (
  options: WorkspaceStatusPollOptions
): WorkspaceStatusPoll => {
  let missedWhileHidden = false
  let statusKey: string | undefined
  let unchangedMs = 0
  let waitMs = options.intervalMs
  let nextPollMs = options.intervalMs
  const resetPace = () => {
    unchangedMs = 0
    waitMs = options.intervalMs
    nextPollMs = options.intervalMs
  }

  // The timer keeps its base pace so a change is noticed within one interval;
  // while nothing changes, ticks before `nextPollMs` send nothing.
  const timer = window.setInterval(() => {
    if (!options.shouldPoll()) {
      resetPace()
      return
    }
    if (!isPageVisible()) {
      missedWhileHidden = true
      return
    }
    const currentKey = options.statusKey?.()
    if (currentKey === undefined || currentKey !== statusKey) {
      statusKey = currentKey
      resetPace()
    }
    unchangedMs += options.intervalMs
    if (unchangedMs < nextPollMs) return
    options.poll()
    if (unchangedMs >= BACKOFF_AFTER_MS) waitMs = Math.min(waitMs * 2, MAX_WAIT_MS)
    nextPollMs = unchangedMs + waitMs
  }, options.intervalMs)

  const onVisibilityChange = () => {
    if (!isPageVisible()) return
    resetPace()
    if (!missedWhileHidden) return
    missedWhileHidden = false
    if (options.shouldPoll()) options.poll()
  }
  document.addEventListener("visibilitychange", onVisibilityChange)

  return {
    stop() {
      window.clearInterval(timer)
      document.removeEventListener("visibilitychange", onVisibilityChange)
    }
  }
}
