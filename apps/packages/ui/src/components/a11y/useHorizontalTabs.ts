import { isComposerComposing } from "@/hooks/useComposerCombobox"
import React from "react"

const enabledTab = 'button[role="tab"]:enabled:not([aria-disabled="true"])'

/** Automatic activation in rendered order, including optional tabs. */
function handleTabKeyDown(event: React.KeyboardEvent<HTMLDivElement>) {
  if (
    event.defaultPrevented || isComposerComposing(event) ||
    event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
    !(event.target instanceof HTMLButtonElement) || !event.target.matches(enabledTab)
  ) return

  const tabs = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>(enabledTab))
  const index = tabs.indexOf(event.target)
  let next: number
  switch (event.key) {
    case "ArrowLeft":
    case "ArrowRight": {
      const rtl = getComputedStyle(event.currentTarget).direction === "rtl"
      const step = (event.key === "ArrowRight") !== rtl ? 1 : -1
      next = (index + step + tabs.length) % tabs.length
      break
    }
    case "Home":
      next = 0
      break
    case "End":
      next = tabs.length - 1
      break
    default:
      return
  }
  event.preventDefault()
  event.stopPropagation()
  const target = tabs[next]
  target.focus()
  if (target.getAttribute("aria-selected") !== "true") target.click()
}

export function useHorizontalTabs(fallback?: React.RefObject<HTMLElement | null>) {
  const list = React.useRef<HTMLDivElement>(null)
  const focused = React.useRef<HTMLElement | null>(null)

  React.useLayoutEffect(() => {
    // When a section disappears, the browser drops focus on the document.
    if (!focused.current || focused.current.isConnected) return
    focused.current = null
    if (document.activeElement !== document.body) return
    const selected = list.current?.querySelector<HTMLButtonElement>('[role="tab"][aria-selected="true"]')
    const target = selected ?? list.current?.querySelector<HTMLButtonElement>(enabledTab) ?? fallback?.current
    target?.focus()
  })

  return {
    ref: list,
    role: "tablist",
    onKeyDown: handleTabKeyDown,
    onFocus: (event: React.FocusEvent<HTMLDivElement>) => { focused.current = event.target },
    onBlur: (event: React.FocusEvent<HTMLDivElement>) => {
      if (event.relatedTarget) focused.current = null
    }
  }
}
