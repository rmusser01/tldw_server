import { isComposerComposing } from "@/hooks/useComposerCombobox"
import React from "react"

export function useMenuArrowOpen(open: boolean) {
  const edgeRef = React.useRef<"first" | "last" | null>(null)
  const onTriggerKeyDown = (event: React.KeyboardEvent<HTMLElement>) => {
    if (
      open || event.defaultPrevented || isComposerComposing(event) ||
      event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
      (event.key !== "ArrowDown" && event.key !== "ArrowUp") ||
      event.currentTarget.matches(':disabled, [aria-disabled="true"]')
    ) return
    event.preventDefault()
    event.stopPropagation()
    edgeRef.current = event.key === "ArrowUp" ? "last" : "first"
    // Keep trigger-specific click handlers and controlled menus in sync.
    event.currentTarget.click()
  }
  return { edgeRef, onTriggerKeyDown }
}
