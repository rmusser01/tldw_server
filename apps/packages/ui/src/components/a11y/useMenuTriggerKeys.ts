import React from "react"
import { isHiddenBySelfOrAncestor } from "@/utils/focus-return"

export function useMenuTriggerKeys(open: boolean, menuId: string, selector: string) {
  const fromEnd = React.useRef(false)

  React.useEffect(() => {
    if (!open) return
    const last = fromEnd.current
    const frame = requestAnimationFrame(() => {
      fromEnd.current = false
      const menu = document.getElementById(menuId)
      if (!menu) return
      const items = Array.from(menu.querySelectorAll<HTMLElement>(selector))
      if (last) items.reverse()
      const target = items.find(item => !isHiddenBySelfOrAncestor(item)) ?? items[0] ?? menu
      target.focus({ preventScroll: true })
    })
    return () => {
      cancelAnimationFrame(frame)
      fromEnd.current = false
    }
  }, [open, menuId, selector])

  return (event: React.KeyboardEvent<HTMLElement>) => {
    if (
      open || event.defaultPrevented || event.nativeEvent.isComposing ||
      event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
      (event.key !== "ArrowDown" && event.key !== "ArrowUp") ||
      event.currentTarget.matches(':disabled, [aria-disabled="true"]')
    ) return
    event.preventDefault()
    event.stopPropagation()
    fromEnd.current = event.key === "ArrowUp"
    // Keep trigger-specific click handlers and controlled menus in sync.
    event.currentTarget.click()
  }
}
