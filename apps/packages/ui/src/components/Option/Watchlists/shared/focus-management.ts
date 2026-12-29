import { useLayoutEffect, useRef } from "react"

export const getFocusableActiveElement = (): HTMLElement | null => {
  if (typeof document === "undefined") return null
  const active = document.activeElement
  return active instanceof HTMLElement ? active : null
}

export const restoreFocusToElement = (target: HTMLElement | null): (() => void) => {
  if (!target || typeof target.focus !== "function") return () => {}

  let cancelled = false
  const applyFocus = () => {
    if (cancelled || !target.isConnected) return
    target.focus()
  }

  const rafId =
    typeof window !== "undefined" && typeof window.requestAnimationFrame === "function"
      ? window.requestAnimationFrame(applyFocus)
      : null

  const timeoutId = setTimeout(applyFocus, 0)

  return () => {
    cancelled = true
    if (rafId !== null && typeof window !== "undefined" && typeof window.cancelAnimationFrame === "function") {
      window.cancelAnimationFrame(rafId)
    }
    clearTimeout(timeoutId)
  }
}

export const useRestoreFocusOnClose = (open: boolean): void => {
  const restoreTargetRef = useRef<HTMLElement | null>(null)
  const wasOpenRef = useRef(false)
  const cancelRestoreRef = useRef<(() => void) | null>(null)

  useLayoutEffect(() => {
    if (open) {
      cancelRestoreRef.current?.()
      cancelRestoreRef.current = null
      if (!wasOpenRef.current) {
        restoreTargetRef.current = getFocusableActiveElement()
      }
      wasOpenRef.current = true
      return
    }
    if (wasOpenRef.current) {
      wasOpenRef.current = false
      cancelRestoreRef.current?.()
      cancelRestoreRef.current = restoreFocusToElement(restoreTargetRef.current)
    }
  }, [open])

  useLayoutEffect(
    () => () => {
      cancelRestoreRef.current?.()
      cancelRestoreRef.current = null
    },
    []
  )
}
