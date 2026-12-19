import { borderRadius } from "@/styles/tokens/borders"
import React from "react"

/**
 * Primary send button used in the composer bottom bar. Defaults to "Send"
 * with a ⌘↩ kbd hint; when `stopping` is true, renders as a danger-tinted
 * "Stop" button to cancel an in-flight generation.
 *
 * Shapes:
 *   - `rect`  — default rectangular button, "Send ⌘↩" desktop, ↩ compact.
 *               Used by V1 Terminal Stack and V3 Split Brief.
 *   - `round` — 40×40 circle with glyph only and a persistent glow.
 *               Used by V5 Radial Command.
 *
 * Compact density (sidepanel) hides the text label and kbd hint, leaving
 * just the return-arrow glyph in a smaller button.
 */

export type SendButtonShape = "rect" | "round"

export interface SendButtonProps {
  onClick?: () => void
  disabled?: boolean
  /** Show as stop/cancel button during streaming. */
  stopping?: boolean
  density?: "desktop" | "compact"
  /** Visual shape — rect (default) or round. */
  shape?: SendButtonShape
  /** Visible label — defaults to "Send". Ignored when shape="round". */
  label?: string
  /** Stop label — defaults to "Stop". Used as aria-label when shape="round". */
  stopLabel?: string
}

export const SendButton: React.FC<SendButtonProps> = ({
  onClick,
  disabled = false,
  stopping = false,
  density = "desktop",
  shape = "rect",
  label = "Send",
  stopLabel = "Stop",
}) => {
  const compact = density === "compact"
  const colors = stopping
    ? "bg-danger text-surface hover:brightness-110"
    : "bg-primary text-bg hover:[box-shadow:var(--glow-primary)]"

  const base = "inline-flex shrink-0 items-center justify-center font-semibold transition-shadow focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus [@media(pointer:coarse)]:min-w-11 [@media(pointer:coarse)]:min-h-11"
  if (shape === "round") {
    const roundSize = compact ? "size-8 text-caption" : "size-10 text-body"
    const roundGlow = stopping ? "" : " [box-shadow:var(--glow-primary)]"
    const cls = `${base} ${borderRadius.full} ${roundSize} ${colors}${roundGlow}${
      disabled ? " opacity-50 cursor-not-allowed" : ""
    }`
    return (
      <button
        type="button"
        className={cls}
        onClick={onClick}
        disabled={disabled}
        aria-label={stopping ? stopLabel : label}
      >
        <span aria-hidden="true">↩</span>
      </button>
    )
  }

  // Rectangular (default) — V1 and V3.
  const size = compact
    ? "min-w-7 min-h-7 px-2 py-1 text-caption"
    : "min-h-10 max-w-full px-3.5 py-1.5 text-body [overflow-wrap:anywhere]"
  const cls = `${base} gap-1.5 rounded-lg ${size} ${colors}${
    disabled ? " opacity-50 cursor-not-allowed" : ""
  }`

  return (
    <button
      type="button"
      className={cls}
      onClick={onClick}
      disabled={disabled}
      aria-label={stopping ? stopLabel : label}
    >
      {compact ? (
        <span aria-hidden="true">↩</span>
      ) : (
        <>
          <span>{stopping ? stopLabel : label}</span>
          <span
            className="font-mono text-caption opacity-75"
            aria-hidden="true"
          >
            ⌘↩
          </span>
        </>
      )}
    </button>
  )
}
