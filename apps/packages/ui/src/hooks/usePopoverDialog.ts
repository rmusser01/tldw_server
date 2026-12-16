import React from "react"

/** Keyboard behavior for nonmodal popovers containing form controls. */
export function usePopoverDialog(open: boolean, onOpenChange: (open: boolean) => void) {
  const id = React.useId()
  const triggerRef = React.useRef<HTMLButtonElement>(null)
  const dialogRef = React.useRef<HTMLDivElement>(null)

  React.useEffect(() => {
    if (!open) return
    // Wait for the portal to mount. Do not override focus in a child control.
    const frame = requestAnimationFrame(() => {
      const dialog = dialogRef.current
      if (dialog && !dialog.contains(document.activeElement)) {
        dialog.focus({ preventScroll: true })
      }
    })
    return () => cancelAnimationFrame(frame)
  }, [open])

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
