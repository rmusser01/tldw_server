import React from "react"
import { createPortal } from "react-dom"
import migu from "@/assets/tutorial-migu.png"
import happy from "@/assets/tutorial-happy.png"
import thinking from "@/assets/tutorial-thinking.png"
import success from "@/assets/tutorial-success.png"
import explaining from "@/assets/tutorial-explaining.png"
import { prefersReducedMotion, REDUCED_MOTION_QUERY } from "@/utils/reduced-motion"
import { useGuideSlot, type GuideExpression } from "./PersonaBuddy/guide-slot"

const size = 72
const margin = 8
const reach = 28
const portraits = { greeting: migu, happy, thinking, success, explaining }

type Spot = { x: number; y: number; tipX: number; tipY: number }

/** Fit the entire guide and leader outside both the spotlight and bubble. */
export function placeGuide(
  target: DOMRect,
  bubble: DOMRect,
  width: number,
  height: number,
  blocked: (x: number, y: number) => boolean = () => false
): Spot | null {
  if (width < 520 || !target.width || !target.height) return null
  const cx = (Math.max(0, target.left) + Math.min(width, target.right)) / 2
  const cy = (Math.max(0, target.top) + Math.min(height, target.bottom)) / 2
  const half = size / 2
  const candidates = [
    { x: target.right + reach, y: cy - half, tipX: target.right, tipY: cy },
    { x: target.left - reach - size, y: cy - half, tipX: target.left, tipY: cy },
    { x: cx - half, y: target.bottom + reach, tipX: cx, tipY: target.bottom },
    { x: cx - half, y: target.top - reach - size, tipX: cx, tipY: target.top }
  ]
  return (
    candidates.find(({ x, y, tipX, tipY }) => {
      const left = Math.min(x, tipX)
      const top = Math.min(y, tipY)
      const right = Math.max(x + size, tipX)
      const bottom = Math.max(y + size, tipY)
      return (
        left >= margin &&
        top >= margin &&
        right <= width - margin &&
        bottom <= height - margin &&
        (left > bubble.right + margin ||
          right < bubble.left - margin ||
          top > bubble.bottom + margin ||
          bottom < bubble.top - margin) &&
        !blocked(x + half, y + half)
      )
    }) ?? null
  )
}

// Joyride overlays the page, so look through the spotlight to the controls.
const overControl = (x: number, y: number) =>
  document
    .elementsFromPoint?.(x, y)
    .some((element) =>
      element.closest(
        'a[href],button,input,select,textarea,[role="button"],[contenteditable="true"]'
      )
    ) ?? false

export type GuideOrigin = React.MutableRefObject<Spot | null>

/** A decorative companion to Joyride's own accessible speech bubble. */
export function TutorialGuide({
  target,
  expression,
  origin
}: {
  target: HTMLElement
  expression: GuideExpression
  origin: GuideOrigin
}) {
  const image = portraits[expression]
  const portrait = typeof image === "string" ? image : (image as { src: string }).src
  const anchor = React.useRef<HTMLSpanElement>(null)
  const avatar = React.useRef<HTMLSpanElement>(null)
  const [spot, setSpot] = React.useState<Spot | null>(null)
  React.useLayoutEffect(() => {
    const bubble = anchor.current?.closest(".react-joyride__tooltip")
    if (!bubble) return
    let frame = 0
    const motion = window.matchMedia?.(REDUCED_MOTION_QUERY)
    const measure = () => {
      frame = 0
      const next =
        !target.isConnected || prefersReducedMotion()
          ? null
          : placeGuide(
              target.getBoundingClientRect(),
              bubble.getBoundingClientRect(),
              window.innerWidth,
              window.innerHeight,
              overControl
            )
      setSpot((old) => (old?.x === next?.x && old?.y === next?.y ? old : next))
    }
    const schedule = () => {
      if (!frame) frame = requestAnimationFrame(measure)
    }
    const observer =
      typeof ResizeObserver === "undefined" ? null : new ResizeObserver(schedule)
    observer?.observe(target)
    observer?.observe(bubble)
    window.addEventListener("scroll", schedule, true)
    window.addEventListener("resize", schedule)
    motion?.addEventListener?.("change", schedule)
    schedule()
    return () => {
      cancelAnimationFrame(frame)
      observer?.disconnect()
      window.removeEventListener("scroll", schedule, true)
      window.removeEventListener("resize", schedule)
      motion?.removeEventListener?.("change", schedule)
    }
  }, [target])

  const floating = !!spot
  React.useLayoutEffect(() => {
    const slot = avatar.current
    if (!slot) return
    useGuideSlot.setState({ slot, expression })
    return () => {
      if (useGuideSlot.getState().slot === slot)
        useGuideSlot.setState({ slot: null, expression: "explaining" })
    }
  }, [floating, expression])

  const arrived = React.useRef(false)
  React.useLayoutEffect(() => {
    if (!spot) return
    const from = origin.current
    origin.current = spot
    if (arrived.current || !from || prefersReducedMotion()) {
      arrived.current = true
      return
    }
    arrived.current = true
    const dx = from.x - spot.x
    const dy = from.y - spot.y
    const flight = avatar.current?.animate?.(
      [
        { transform: `translate(${dx}px,${dy}px)` },
        { transform: `translate(${dx / 2}px,${dy / 2 - 20}px)` },
        { transform: "translate(0,0)" }
      ],
      { duration: 420, easing: "ease-in-out" }
    )
    return () => flight?.cancel()
  }, [spot, origin])

  const artwork = (
    <span
      ref={avatar}
      aria-hidden="true"
      data-testid="tutorial-guide"
      className="pointer-events-none inline-flex items-center justify-center align-middle [&:has([data-visual-state])>img:first-child]:hidden"
      style={
        spot
          ? {
              position: "fixed",
              zIndex: 10002,
              left: spot.x,
              top: spot.y,
              width: size,
              height: size
            }
          : { width: 40, height: 40, marginInlineEnd: 8 }
      }
    >
      <img
        src={portrait}
        alt=""
        draggable={false}
        className="size-full object-contain [image-rendering:pixelated]"
      />
    </span>
  )
  return (
    <span ref={anchor} aria-hidden="true">
      {spot
        ? createPortal(
            <>
              <svg
                aria-hidden="true"
                className="pointer-events-none fixed inset-0 z-[10001] size-full text-primary"
              >
                <line
                  x1={spot.x + size / 2}
                  y1={spot.y + size / 2}
                  x2={spot.tipX}
                  y2={spot.tipY}
                  stroke="currentColor"
                  strokeWidth={2}
                  strokeDasharray="4 4"
                />
                <circle cx={spot.tipX} cy={spot.tipY} r={5} fill="currentColor" />
              </svg>
              {artwork}
            </>,
            document.body
          )
        : artwork}
    </span>
  )
}
