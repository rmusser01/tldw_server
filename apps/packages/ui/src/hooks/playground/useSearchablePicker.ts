import React from "react"
import { focusPickerSearchOnOpen, handlePickerNavigation, handlePickerTab } from "@/utils/menu-keyboard"

/** Keep focus within the dropdown portal until dismissal or a deliberate exit. */
export function useSearchablePicker(
  open: boolean,
  setOpen: (open: boolean) => void,
  resetSearch: (query: string) => void,
  resultSelector?: string
) {
  const triggerRef = React.useRef<HTMLButtonElement>(null)
  const popupRef = React.useRef<HTMLDivElement>(null)
  React.useEffect(() => {
    if (open) return focusPickerSearchOnOpen(popupRef)
    resetSearch("")
  }, [open, resetSearch])

  const close = React.useCallback((restore = Boolean(popupRef.current?.contains(document.activeElement))) => {
    setOpen(false)
    if (restore) triggerRef.current?.focus({ preventScroll: true })
  }, [setOpen])

  return {
    triggerRef,
    close,
    onOpenChange: (next: boolean) => next ? setOpen(true) : close(),
    onSearchKeyDown: (event: React.KeyboardEvent) => {
      if (event.key === "Tab" && event.shiftKey) {
        event.preventDefault()
        close(true)
      }
      if (event.key !== "Escape") event.stopPropagation()
    },
    onSortKeyDown: (event: React.KeyboardEvent) => {
      if (event.key !== "Escape") event.stopPropagation()
    },
    popupProps: {
      ref: popupRef,
      onKeyDownCapture: (event: React.KeyboardEvent<HTMLDivElement>) => {
        if (!event.shiftKey) handlePickerTab(event, triggerRef.current, () => close(false))
        handlePickerNavigation(event, resultSelector)
      },
      onKeyDown: (event: React.KeyboardEvent<HTMLDivElement>) => {
        // Enter selects on keydown. Avoid a native click on the refocused trigger.
        if (event.key === "Enter" && event.target instanceof HTMLElement &&
            event.target.matches('[role="menuitem"]')) event.preventDefault()
        if (event.key === "Tab") event.stopPropagation()
        if (event.key === "Escape") {
          event.stopPropagation()
          close(true)
        }
      },
      onBlur: (event: React.FocusEvent<HTMLDivElement>) => {
        // A pointer click on the trigger will toggle the dropdown itself.
        if (event.relatedTarget && event.relatedTarget !== triggerRef.current &&
            !event.currentTarget.contains(event.relatedTarget)) close(false)
      }
    }
  }
}
