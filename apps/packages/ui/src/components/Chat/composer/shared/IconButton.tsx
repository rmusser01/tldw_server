import React from "react"

/** Composer actions keep a 44px hit target on touch screens in both densities. */

export interface IconButtonProps {
  /** Required — short label for screen readers + title tooltip. */
  label: string
  onClick?: () => void
  children: React.ReactNode
  active?: boolean
  /** Explicit toggle semantics. Omit for buttons that are not true toggles. */
  pressed?: boolean
  disabled?: boolean
  density?: "desktop" | "compact"
}

export const IconButton: React.FC<IconButtonProps> = ({
  label,
  onClick,
  children,
  active = false,
  pressed,
  disabled = false,
  density = "desktop",
}) => {
  const size = density === "compact" ? "size-7 text-caption" : "size-8 text-control"
  const baseCls =
    `inline-flex shrink-0 items-center justify-center ${size} [@media(pointer:coarse)]:size-11 rounded-lg font-mono transition-colors ` +
    "border border-transparent focus-visible:outline focus-visible:outline-2 focus-visible:outline-focus"
  const stateCls = active
    ? "text-primary border-primary/40 bg-primary/10"
    : "text-text-muted hover:text-text hover:border-border"
  const cls = `${baseCls} ${stateCls}${
    disabled ? " opacity-40 cursor-not-allowed" : ""
  }`

  return (
    <button
      type="button"
      className={cls}
      onClick={onClick}
      disabled={disabled}
      aria-label={label}
      aria-pressed={typeof pressed === "boolean" ? pressed : undefined}
      title={label}
    >
      <span aria-hidden="true">{children}</span>
    </button>
  )
}
