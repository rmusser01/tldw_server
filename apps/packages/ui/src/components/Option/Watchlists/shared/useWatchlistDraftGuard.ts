import { useEffect } from "react"

/** Ask before reloading or leaving a dirty editor. Keep sensitive drafts in memory. */
export function useWatchlistDraftGuard(dirty: boolean) {
  useEffect(() => {
    if (!dirty) return
    const protectDraft = (event: BeforeUnloadEvent) => {
      event.preventDefault()
      event.returnValue = true
    }
    window.addEventListener("beforeunload", protectDraft)
    return () => window.removeEventListener("beforeunload", protectDraft)
  }, [dirty])
}
