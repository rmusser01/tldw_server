import { useEffect } from "react"
import { ConnectionPhase } from "@/types/connection"

export const focusComposer = () => {
  try {
    window.dispatchEvent(new CustomEvent("tldw:focus-composer"))
  } catch {
    // ignore
  }
}

export const useFocusComposerOnConnect = (
  phase: ConnectionPhase | null | undefined
) => {
  useEffect(() => {
    if (phase !== ConnectionPhase.CONNECTED) return
    const timer = window.setTimeout(() => {
      if (document.activeElement === document.body) focusComposer()
    }, 0)
    return () => window.clearTimeout(timer)
  }, [phase])
}
