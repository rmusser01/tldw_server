import React from "react"
import { Heart } from "lucide-react"

/** A short back-and-forth rub. Never capture the pointer or synthesize a click. */
export function AvatarPat({
  enabled,
  children
}: React.PropsWithChildren<{ enabled: boolean }>) {
  const [happy, setHappy] = React.useState(false)
  const stroke = React.useRef<{
    x: number
    time: number
    direction: number
    turns: number
  } | null>(null)
  React.useEffect(() => {
    if (!enabled) {
      stroke.current = null
      setHappy(false)
      return
    }
    if (!happy) return
    const timer = window.setTimeout(() => setHappy(false), 1200)
    return () => window.clearTimeout(timer)
  }, [enabled, happy])
  const rub = (event: React.MouseEvent) => {
    if (!enabled || happy || event.buttons) return
    const x = event.clientX
    const time = event.timeStamp
    const last = stroke.current
    if (!last || time - last.time > 500) {
      stroke.current = { x, time, direction: 0, turns: 0 }
      return
    }
    if (Math.abs(x - last.x) < 8) return
    const direction = Math.sign(x - last.x)
    const turns = last.turns + Number(last.direction === -direction)
    if (turns >= 2) {
      stroke.current = null
      setHappy(true)
    } else stroke.current = { x, time, direction, turns }
  }
  return (
    <span
      className="relative inline-flex items-center justify-center"
      onMouseMove={rub}
      onMouseLeave={() => {
        stroke.current = null
      }}
    >
      {children}
      {enabled && happy && (
        <span
          aria-hidden="true"
          data-testid="pat-hearts"
          className="pointer-events-none absolute -top-1 right-0 flex items-end gap-1 text-danger motion-safe:animate-bounce"
        >
          <Heart className="size-3 fill-current" />
          <Heart className="size-5 fill-current" />
        </span>
      )}
    </span>
  )
}
