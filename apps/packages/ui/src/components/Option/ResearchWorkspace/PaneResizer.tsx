import React from "react"

const MIN_LEFT_WIDTH = 220
const MAX_LEFT_WIDTH = 440
const MIN_RIGHT_WIDTH = 260
const MAX_RIGHT_WIDTH = 480
const DEFAULT_LEFT_WIDTH = 288
const DEFAULT_RIGHT_WIDTH = 320
const KEYBOARD_STEP = 16
const KEYBOARD_LARGE_STEP = 48

interface PaneResizerProps {
  /** Which pane this resizer controls */
  pane: "left" | "right"
  /** Current width in px */
  width: number
  /** Optional dynamic upper bound to keep center Chat pane usable */
  maxWidth?: number
  /** Called with the new width during drag or keyboard adjustment */
  onResize: (width: number) => void
  /** Called on double-click or Home/Enter to reset to default */
  onReset?: () => void
}

export {
  DEFAULT_LEFT_WIDTH,
  DEFAULT_RIGHT_WIDTH,
  MAX_LEFT_WIDTH,
  MAX_RIGHT_WIDTH,
  MIN_LEFT_WIDTH,
  MIN_RIGHT_WIDTH
}

export const PaneResizer: React.FC<PaneResizerProps> = ({
  pane,
  width,
  maxWidth,
  onResize,
  onReset
}) => {
  const isDraggingRef = React.useRef(false)
  const startX = React.useRef(0)
  const startWidth = React.useRef(0)
  const [hovering, setHovering] = React.useState(false)
  const [dragging, setDragging] = React.useState(false)

  const minWidth = pane === "left" ? MIN_LEFT_WIDTH : MIN_RIGHT_WIDTH
  const resolvedMaxWidth = Math.max(
    minWidth,
    maxWidth ?? (pane === "left" ? MAX_LEFT_WIDTH : MAX_RIGHT_WIDTH)
  )

  const clampWidth = React.useCallback(
    (nextWidth: number) =>
      Math.max(minWidth, Math.min(resolvedMaxWidth, Math.round(nextWidth))),
    [minWidth, resolvedMaxWidth]
  )

  const handlePointerDown = React.useCallback(
    (e: React.PointerEvent) => {
      e.preventDefault()
      isDraggingRef.current = true
      setDragging(true)
      startX.current = e.clientX
      startWidth.current = width

      const target = e.currentTarget as HTMLElement
      try {
        target.setPointerCapture(e.pointerId)
      } catch {
        // Ignore capture errors in synthetic test environments.
      }

      const handlePointerMove = (moveEvent: PointerEvent) => {
        if (!isDraggingRef.current) return
        const delta =
          pane === "left"
            ? moveEvent.clientX - startX.current
            : startX.current - moveEvent.clientX
        onResize(clampWidth(startWidth.current + delta))
      }

      const cleanup = () => {
        isDraggingRef.current = false
        setDragging(false)
        try {
          if (target.hasPointerCapture?.(e.pointerId)) {
            target.releasePointerCapture(e.pointerId)
          }
        } catch {
          // Ignore release errors when pointer was already released.
        }
        target.removeEventListener("pointermove", handlePointerMove)
        target.removeEventListener("pointerup", cleanup)
        target.removeEventListener("pointercancel", cleanup)
      }

      target.addEventListener("pointermove", handlePointerMove)
      target.addEventListener("pointerup", cleanup)
      target.addEventListener("pointercancel", cleanup)
    },
    [clampWidth, onResize, pane, width]
  )

  const handleKeyDown = React.useCallback(
    (e: React.KeyboardEvent) => {
      const step = e.shiftKey ? KEYBOARD_LARGE_STEP : KEYBOARD_STEP
      if (e.key === "ArrowLeft") {
        e.preventDefault()
        const delta = pane === "left" ? -step : step
        onResize(clampWidth(width + delta))
        return
      }
      if (e.key === "ArrowRight") {
        e.preventDefault()
        const delta = pane === "left" ? step : -step
        onResize(clampWidth(width + delta))
        return
      }
      if (e.key === "Home") {
        e.preventDefault()
        onResize(minWidth)
        return
      }
      if (e.key === "End") {
        e.preventDefault()
        onResize(resolvedMaxWidth)
        return
      }
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault()
        onReset?.()
      }
    },
    [clampWidth, minWidth, onReset, onResize, pane, resolvedMaxWidth, width]
  )

  const handleDoubleClick = React.useCallback(() => {
    onReset?.()
  }, [onReset])

  const active = hovering || dragging
  const ariaLabel =
    pane === "left"
      ? "Resize sources pane (Arrow keys to adjust, Enter to reset)"
      : "Resize studio pane (Arrow keys to adjust, Enter to reset)"

  return (
    <div
      data-testid={`pane-resizer-${pane}`}
      role="separator"
      tabIndex={0}
      aria-label={ariaLabel}
      aria-orientation="vertical"
      aria-valuenow={width}
      aria-valuemin={minWidth}
      aria-valuemax={resolvedMaxWidth}
      title="Drag or use Arrow keys to resize; double-click or press Enter to reset"
      className="hidden w-2 shrink-0 cursor-col-resize touch-none select-none items-center justify-center outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus lg:flex"
      onPointerDown={handlePointerDown}
      onKeyDown={handleKeyDown}
      onDoubleClick={handleDoubleClick}
      onMouseEnter={() => setHovering(true)}
      onMouseLeave={() => setHovering(false)}
    >
      <div
        className={`h-8 rounded-full transition-colors motion-reduce:transition-none ${
          active ? "w-1 bg-primary/60" : "w-0.5 bg-border/50"
        }`}
      />
    </div>
  )
}
