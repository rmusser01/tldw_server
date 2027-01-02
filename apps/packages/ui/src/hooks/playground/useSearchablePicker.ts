import React from "react"
import { useMenuArrowOpen } from "@/hooks/useMenuArrowOpen"
import { focusPickerOnOpen, handlePickerKeyDownCapture, preventPickerReopen } from "@/utils/menu-keyboard"

/** A click opens on search. Arrow keys open at either end of the result list. */
export function usePickerOpeningFocus(
  open: boolean,
  popupRef: React.RefObject<HTMLDivElement | null>,
  resultSelector?: string
) {
  const { edgeRef, onTriggerKeyDown } = useMenuArrowOpen(open)
  React.useEffect(() => {
    if (!open) return
    const cancel = focusPickerOnOpen(popupRef, edgeRef.current, resultSelector)
    edgeRef.current = null
    return cancel
  }, [open, popupRef, edgeRef, resultSelector])
  return onTriggerKeyDown
}

/** Keep focus within the dropdown portal until dismissal or a deliberate exit. */
export function useSearchablePicker(
  open: boolean,
  setOpen: (open: boolean) => void,
  resetSearch: (query: string) => void,
  resultSelector?: string
) {
  const triggerRef = React.useRef<HTMLButtonElement>(null)
  const popupRef = React.useRef<HTMLDivElement>(null)
  const onTriggerKeyDown = usePickerOpeningFocus(open, popupRef, resultSelector)
  React.useEffect(() => {
    if (!open) resetSearch("")
  }, [open, resetSearch])

  const close = React.useCallback((restore = Boolean(popupRef.current?.contains(document.activeElement))) => {
    setOpen(false)
    if (restore) triggerRef.current?.focus({ preventScroll: true })
  }, [setOpen])

  return {
    triggerRef,
    onTriggerKeyDown,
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
        handlePickerKeyDownCapture(
          event,
          event.shiftKey ? null : triggerRef.current,
          () => close(false),
          resultSelector
        )
      },
      onKeyDown: (event: React.KeyboardEvent<HTMLDivElement>) => {
        preventPickerReopen(event)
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
