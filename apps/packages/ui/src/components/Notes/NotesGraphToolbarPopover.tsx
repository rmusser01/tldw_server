import IconButton from "@/components/Common/IconButton"
import { toolbar } from "@/styles/tokens/toolbar"
import React from "react"

type NotesGraphToolbarPopoverProps = {
  title: string
  /** The button's name when it says more than the title, e.g. how many filters are on. */
  ariaLabel?: string
  icon: React.ReactNode
  iconOnly?: boolean
  className?: string
  badge?: React.ReactNode
  panelId: string
  panelClassName: string
  children: React.ReactNode
}

/**
 * A graph toolbar button that opens a panel under it. The panel closes on
 * Escape (focus returns to the button), an outside click, or focus leaving it.
 */
const NotesGraphToolbarPopover: React.FC<NotesGraphToolbarPopoverProps> = ({
  title,
  ariaLabel,
  icon,
  iconOnly,
  className,
  badge,
  panelId,
  panelClassName,
  children
}) => {
  const [open, setOpen] = React.useState(false)
  const rootRef = React.useRef<HTMLDivElement | null>(null)
  const buttonRef = React.useRef<HTMLButtonElement | null>(null)
  const panelRef = React.useRef<HTMLDivElement | null>(null)

  React.useLayoutEffect(() => {
    const root = rootRef.current
    const panel = panelRef.current
    // The positioned flex row resizes when the Notes sidebar changes width.
    const row = root?.offsetParent
    if (!open || !root || !panel || !row) return
    const fitPanel = () => {
      const bounds = row.getBoundingClientRect()
      const anchor = root.getBoundingClientRect()
      panel.style.maxWidth = `${bounds.width}px`
      const width = panel.getBoundingClientRect().width
      const preferred = iconOnly ? anchor.right - width : anchor.left
      const left = Math.max(bounds.left, Math.min(preferred, bounds.right - width))
      panel.style.left = `${left - anchor.left}px`
    }
    fitPanel()
    const observer = new ResizeObserver(fitPanel)
    observer.observe(row)
    observer.observe(root)
    observer.observe(panel)
    return () => observer.disconnect()
  }, [open, iconOnly])

  React.useEffect(() => {
    if (!open) return
    const closeOnOutsidePointer = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false)
    }
    document.addEventListener("pointerdown", closeOnOutsidePointer)
    return () => document.removeEventListener("pointerdown", closeOnOutsidePointer)
  }, [open])

  const closeOnEscape = (event: React.KeyboardEvent) => {
    if (event.key !== "Escape" || !open) return
    event.stopPropagation()
    setOpen(false)
    buttonRef.current?.focus()
  }

  const closeOnFocusOut = (event: React.FocusEvent) => {
    // No next target (a click on the panel itself) is not leaving it.
    const next = event.relatedTarget as Node | null
    if (!open || !next || rootRef.current?.contains(next)) return
    setOpen(false)
  }

  const triggerProps = {
    ref: buttonRef,
    "aria-expanded": open,
    "aria-controls": panelId,
    onClick: () => setOpen((current) => !current)
  }

  return (
    <div ref={rootRef} className={`relative ${className ?? ""}`} onKeyDown={closeOnEscape} onBlur={closeOnFocusOut}>
      {iconOnly ? (
        <IconButton
          {...triggerProps}
          size="toolbar"
          ariaLabel={ariaLabel ?? title}
          className="border border-border bg-surface text-text hover:bg-surface2">
          {icon}
        </IconButton>
      ) : (
        <button
          {...triggerProps}
          type="button"
          className={`${toolbar.textControl} border border-border bg-surface text-text hover:bg-surface2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus`}
          aria-label={ariaLabel}>
          {icon}
          {title}
          {badge}
        </button>
      )}
      {open ? (
        <div ref={panelRef} id={panelId} role="group" aria-label={title} className={panelClassName}>
          {children}
        </div>
      ) : null}
    </div>
  )
}

export default NotesGraphToolbarPopover
