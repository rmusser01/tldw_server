import { useCallback, useEffect } from "react"
import { isEditableTarget } from "@/utils/editable-target"

interface KeyboardShortcutActions {
  onOpenCommandPalette: () => void
  onSwitchTab: (index: number) => void
  onNewEntity: () => void
  onRefresh: () => void
  onFocusSearch: () => void
  onShowHelp: () => void
}

const ALL_TAB_KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9"]

/** antd keeps closed overlays in the page, hidden via inline display:none or *-hidden class. */
export const isDialogOpen = (): boolean => {
  const isVisible = (el: HTMLElement): boolean =>
    !el.closest('[style*="display: none"]') &&
    !el.classList.contains("ant-popover-hidden") &&
    !el.classList.contains("ant-select-dropdown-hidden") &&
    !el.classList.contains("ant-dropdown-hidden")

  return Array.from(
    document.querySelectorAll<HTMLElement>(
      '[role="dialog"], .ant-popover, .ant-select-dropdown, .ant-dropdown'
    )
  ).some(isVisible)
}

/**
 * Page-level single-key shortcuts. Cmd/Ctrl+K belongs to the app-wide palette,
 * and a key the open view already handled (defaultPrevented) is left alone.
 */
export const useWatchlistsKeyboardShortcuts = (
  actions: KeyboardShortcutActions,
  enabled: boolean = true,
  maxTabCount: number = 5
): void => {
  const handleKeyDown = useCallback(
    (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return
      if (isEditableTarget(document.activeElement) || isDialogOpen()) return

      const run = (action: () => void) => {
        event.preventDefault()
        action()
      }

      const lowerKey = event.key.toLowerCase()
      const activeTabKeys = ALL_TAB_KEYS.slice(0, Math.max(0, Math.min(ALL_TAB_KEYS.length, maxTabCount)))
      if (activeTabKeys.includes(event.key)) run(() => actions.onSwitchTab(Number(event.key) - 1))
      else if (event.key === ".") run(actions.onOpenCommandPalette)
      else if (lowerKey === "n") run(actions.onNewEntity)
      else if (lowerKey === "r") run(actions.onRefresh)
      else if (event.key === "?" || (event.shiftKey && event.key === "/")) run(actions.onShowHelp)
      else if (event.key === "/") run(actions.onFocusSearch)
    },
    [actions, maxTabCount]
  )

  useEffect(() => {
    if (!enabled) return
    document.addEventListener("keydown", handleKeyDown)
    return () => {
      document.removeEventListener("keydown", handleKeyDown)
    }
  }, [handleKeyDown, enabled])
}
