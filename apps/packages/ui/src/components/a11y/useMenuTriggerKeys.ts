import React from "react"
import { useMenuArrowOpen } from "@/hooks/useMenuArrowOpen"
import { isHiddenBySelfOrAncestor } from "@/utils/focus-return"

export function useMenuTriggerKeys(open: boolean, menuId: string, selector: string) {
  const { edgeRef, onTriggerKeyDown } = useMenuArrowOpen(open)

  React.useEffect(() => {
    if (!open) return
    const last = edgeRef.current === "last"
    const frame = requestAnimationFrame(() => {
      edgeRef.current = null
      const menu = document.getElementById(menuId)
      if (!menu) return
      const items = Array.from(menu.querySelectorAll<HTMLElement>(selector))
      if (last) items.reverse()
      const target = items.find(item => !isHiddenBySelfOrAncestor(item)) ?? items[0] ?? menu
      target.focus({ preventScroll: true })
    })
    return () => {
      cancelAnimationFrame(frame)
      edgeRef.current = null
    }
  }, [open, menuId, selector, edgeRef])

  return onTriggerKeyDown
}
