import React from "react"

/** Keyboard behavior for nonmodal popovers containing form controls. */
export function usePopoverDialog(
  open: boolean,
  onOpenChange: (open: boolean) => void,
  initialFocus: "dialog" | "first-control" = "dialog"
) {
  const id = React.useId()
  const triggerRef = React.useRef<HTMLButtonElement>(null)
  const dialogRef = React.useRef<HTMLDivElement>(null)

  React.useEffect(() => {
    if (!open) return
    // A nested picker can take focus while the portal is mounting.
    const previous = document.activeElement
    const frame = requestAnimationFrame(() => {
      const dialog = dialogRef.current
      if (!dialog || document.activeElement !== previous || dialog.contains(previous)) return
      const first = initialFocus === "first-control"
        ? dialog.querySelector<HTMLElement>(
            ':is(button, input, select, textarea, [tabindex]):not(:disabled, [type="hidden"], [tabindex="-1"])'
          )
        : null
      const target = first ?? dialog
      target.focus({ preventScroll: true })
    })
    return () => cancelAnimationFrame(frame)
  }, [open, initialFocus])

  const onKeyDown = (event: React.KeyboardEvent<HTMLElement>) => {
    if (!open || event.key !== "Escape" || event.defaultPrevented || event.nativeEvent.isComposing) return
    // A portaled picker bubbles through React even outside the dialog DOM.
    const target = event.target
    if (target instanceof Element && (
      !event.currentTarget.contains(target) ||
      target.closest('[role="combobox"][aria-expanded="true"]')
    )) return
    event.preventDefault()
    event.stopPropagation()
    onOpenChange(false)
    triggerRef.current?.focus({ preventScroll: true })
  }

  return {
    triggerRef,
    triggerProps: {
      "aria-haspopup": "dialog" as const,
      "aria-controls": open ? id : undefined,
      onKeyDown
    },
    dialogProps: { id, ref: dialogRef, role: "dialog", tabIndex: -1, onKeyDown }
  }
}
