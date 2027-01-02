import { fontSize, fontWeight } from "@/styles/tokens/typography"

const targetHeight = "min-h-11 sm:min-h-8 [@media(pointer:coarse)]:min-h-11"
const radius = "rounded-lg"
const label = `${fontSize.control} ${fontWeight.medium}`

/**
 * Shared toolbar sizes for Chat and Notes (CC-07, #3132).
 *
 * Owner decision [3] (2026-11-19): controls are 32px on desktop and 44px on
 * touch. Below the `sm` breakpoint and on a coarse pointer (a touch screen at
 * any width) a control keeps its 44px target; otherwise it is 32px.
 *
 * Keep class names literal here and in the typography tokens so Tailwind's
 * content scan finds them. Tailwind emits `[@media(pointer:coarse)]` after
 * `sm:` so touch wins over the desktop size.
 */
export const toolbar = {
  targetHeight,
  field: `${targetHeight} ${radius} ${fontSize.control} py-1 leading-5`,
  toggle: `flex ${targetHeight} items-center gap-2 ${fontSize.control} text-text [overflow-wrap:anywhere]`,
  segment: `inline-flex ${targetHeight} min-w-11 items-center justify-center gap-2 border border-border px-2 first:rounded-l-lg last:rounded-r-lg last:border-l-0 ${label} focus-visible:relative focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus`,
  /** 32px square for an icon-only toolbar action on wider screens. */
  iconControl:
    "sm:h-8 sm:w-8 sm:min-h-0 sm:min-w-0 [@media(pointer:coarse)]:h-11 [@media(pointer:coarse)]:w-11",
  /** A complete icon-only toolbar button: 44px, 32px on desktop. */
  iconButton:
    `inline-flex h-11 w-11 shrink-0 items-center justify-center ${radius} sm:h-8 sm:w-8 [@media(pointer:coarse)]:h-11 [@media(pointer:coarse)]:w-11`,
  /** A labelled toolbar control: 44px tall, 32px on desktop, 13px label. */
  textControl:
    `inline-flex ${targetHeight} items-center gap-1.5 ${radius} px-2.5 ${label}`,
  /** 13px sentence-case label for a toolbar control. */
  label,
  /** The one corner radius toolbar controls share. */
  radius
} as const
