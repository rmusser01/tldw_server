import React from "react"
import { useMenuArrowOpen } from "@/hooks/useMenuArrowOpen"
import { isHiddenBySelfOrAncestor } from "@/utils/focus-return"

export function useMenuTriggerKeys(open: boolean, menuId: string, selector: string) {
  const { edgeRef, onTriggerKeyDown } = useMenuArrowOpen(open)

  React.useEffect(() => {
    if (!open) return
    const openingFocus = document.activeElement
    const last = edgeRef.current === "last"
    const frame = requestAnimationFrame(() => {
      edgeRef.current = null
      const menu = document.getElementById(menuId)
      if (!menu || document.activeElement !== openingFocus) return
      const items = Array.from(menu.querySelectorAll<HTMLElement>(selector))
      if (last) items.reverse()
      const target = items.find(item => !isHiddenBySelfOrAncestor(item)) ?? items[0] ?? menu
      target.focus({ preventScroll: true })
      // Reveal the requested edge inside the popup without scrolling the transcript.
      const bounds = menu.getBoundingClientRect()
      const row = target.getBoundingClientRect()
      if (row.top < bounds.top) menu.scrollTop += row.top - bounds.top
      else if (row.bottom > bounds.bottom) menu.scrollTop += row.bottom - bounds.bottom
    })
    return () => {
      cancelAnimationFrame(frame)
      edgeRef.current = null
    }
  }, [open, menuId, selector, edgeRef])

  return onTriggerKeyDown
}
