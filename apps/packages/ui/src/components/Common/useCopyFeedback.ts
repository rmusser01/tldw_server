import { useCallback, useEffect, useRef, useState } from "react"

/** How long a "Copied" confirmation stays visible after a successful copy. */
export const COPY_FEEDBACK_MS = 4000
/**
 * How long "Couldn't copy" and its hint stay visible, wherever the hook is
 * used: long enough to read, even where a success clears sooner.
 */
export const COPY_FAILURE_MS = 4000

export type CopyFeedbackStatus = "idle" | "copied" | "failed"

/**
 * Runs a clipboard write and keeps a short-lived status so the caller can
 * confirm the copy (check icon, "Copied") or say it failed. `copy` writes
 * plain text; `run` wraps any other write (for example formatted text).
 * Both resolve to whether the write succeeded. Use run's onCurrentResult
 * for toasts that must skip superseded writes. `attempt` changes on every
 * copy, so CopyStatus can announce a repeated result again. Pass a stable
 * source when the same button can be reused for different content.
 * Set persistFailure for a manual fallback that must stay mounted during selection.
 */
export const useCopyFeedback = (
  resetAfterMs: number = COPY_FEEDBACK_MS,
  source?: unknown,
  { persistFailure = false } = {}
) => {
  const [result, setResult] = useState<{ status: CopyFeedbackStatus; attempt: number; source: unknown }>({
    source: undefined,
    status: "idle",
    attempt: 0
  })
  // An idle toolbar can receive new text on every streaming update.
  if (result.status !== "idle" && !Object.is(result.source, source)) {
    setResult({ source: undefined, status: "idle", attempt: 0 })
  }
  const resetTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  const latest = useRef(0)
  const clearResult = useCallback(() => {
    setResult((current) => current.status === "idle" ? current : { ...current, source: undefined, status: "idle" })
  }, [])

  useEffect(() => {
    return () => {
      latest.current += 1
      if (resetTimerRef.current) clearTimeout(resetTimerRef.current)
    }
  }, [source])

  const run = useCallback(
    async (write: () => Promise<unknown>, onCurrentResult?: (copied: boolean) => void): Promise<boolean> => {
      const request = ++latest.current
      clearResult()
      let copied = true
      try {
        await write()
      } catch {
        copied = false
      }
      if (request !== latest.current) return copied
      onCurrentResult?.(copied)
      setResult((current) => ({
        source,
        status: copied ? "copied" : "failed",
        attempt: current.attempt + 1
      }))
      if (resetTimerRef.current) {
        clearTimeout(resetTimerRef.current)
        resetTimerRef.current = null
      }
      if (!copied && persistFailure) return false
      resetTimerRef.current = setTimeout(() => {
        clearResult()
        resetTimerRef.current = null
      }, copied ? resetAfterMs : COPY_FAILURE_MS)
      return copied
    },
    [clearResult, persistFailure, resetAfterMs, source]
  )

  const copy = useCallback(
    (text: string) => run(() => navigator.clipboard.writeText(text)),
    [run]
  )

  return {
    status: result.status,
    attempt: result.attempt,
    copied: result.status === "copied",
    failed: result.status === "failed",
    copy,
    run
  }
}
