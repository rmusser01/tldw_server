import { useState, useCallback, useEffect, useRef } from "react"

interface UseResizablePanelOptions {
  key: string
  defaultWidth: number
  min: number
  max: number
  /** Which edge the drag handle sits on. "right" (default) means handle is on the right edge of the panel, "left" means handle is on the left edge (drag direction is inverted). */
  edge?: "left" | "right"
}

interface UseResizablePanelReturn {
  width: number
  min: number
  max: number
  handleMouseDown: (e: React.MouseEvent) => void
  handlePointerDown: (e: React.PointerEvent) => void
  handleKeyDown: (e: React.KeyboardEvent) => void
  resetWidth: () => void
}

const KEYBOARD_STEP = 16
const KEYBOARD_STEP_LARGE = 48

export function useResizablePanel({
  key,
  defaultWidth,
  min,
  max,
  edge = "right"
}: UseResizablePanelOptions): UseResizablePanelReturn {
  const storageKey = `document-workspace-panel-${key}`

  const [width, setWidth] = useState(() => {
    if (typeof window === "undefined") return defaultWidth
    try {
      const saved = localStorage.getItem(storageKey)
      if (saved) {
        const parsed = parseInt(saved, 10)
        if (!isNaN(parsed)) return Math.max(min, Math.min(max, parsed))
      }
    } catch (error) {
      console.warn(`Failed to read panel width from localStorage for ${storageKey}:`, error)
    }
    return defaultWidth
  })

  const draggingRef = useRef(false)
  const startXRef = useRef(0)
  const startWidthRef = useRef(0)

  const beginDrag = useCallback((clientX: number) => {
    draggingRef.current = true
    startXRef.current = clientX
    startWidthRef.current = width
  }, [width])

  const handleMouseDown = useCallback((e: React.MouseEvent) => {
    e.preventDefault()
    beginDrag(e.clientX)
  }, [beginDrag])

  const handlePointerDown = useCallback((e: React.PointerEvent) => {
    if (e.button !== 0 && e.pointerType === "mouse") return
    e.preventDefault()
    beginDrag(e.clientX)
  }, [beginDrag])

  const resetWidth = useCallback(() => {
    setWidth(Math.max(min, Math.min(max, defaultWidth)))
  }, [defaultWidth, min, max])

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      const step = e.shiftKey ? KEYBOARD_STEP_LARGE : KEYBOARD_STEP
      const dir = edge === "left" ? -1 : 1
      if (e.key === "ArrowRight") {
        e.preventDefault()
        setWidth((w) => Math.max(min, Math.min(max, w + step * dir)))
      } else if (e.key === "ArrowLeft") {
        e.preventDefault()
        setWidth((w) => Math.max(min, Math.min(max, w - step * dir)))
      } else if (e.key === "Home") {
        e.preventDefault()
        setWidth(min)
      } else if (e.key === "End") {
        e.preventDefault()
        setWidth(max)
      } else if (e.key === "Enter" || e.key === "0") {
        e.preventDefault()
        resetWidth()
      }
    },
    [edge, min, max, resetWidth]
  )

  useEffect(() => {
    const applyMove = (clientX: number) => {
      if (!draggingRef.current) return
      const rawDelta = clientX - startXRef.current
      const delta = edge === "left" ? -rawDelta : rawDelta
      const newWidth = Math.max(min, Math.min(max, startWidthRef.current + delta))
      setWidth(newWidth)
    }
    const handleMouseMove = (e: MouseEvent) => applyMove(e.clientX)
    const handlePointerMove = (e: PointerEvent) => applyMove(e.clientX)
    const handleEnd = () => {
      draggingRef.current = false
    }
    document.addEventListener("mousemove", handleMouseMove)
    document.addEventListener("mouseup", handleEnd)
    document.addEventListener("pointermove", handlePointerMove)
    document.addEventListener("pointerup", handleEnd)
    document.addEventListener("pointercancel", handleEnd)
    return () => {
      document.removeEventListener("mousemove", handleMouseMove)
      document.removeEventListener("mouseup", handleEnd)
      document.removeEventListener("pointermove", handlePointerMove)
      document.removeEventListener("pointerup", handleEnd)
      document.removeEventListener("pointercancel", handleEnd)
    }
  }, [min, max, edge])

  useEffect(() => {
    try {
      localStorage.setItem(storageKey, String(width))
    } catch (error) {
      console.warn(`Failed to persist panel width to localStorage for ${storageKey}:`, error)
    }
  }, [storageKey, width])

  return { width, min, max, handleMouseDown, handlePointerDown, handleKeyDown, resetWidth }
}
