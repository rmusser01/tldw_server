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

/** antd keeps closed dialogs in the page, hidden on an ancestor. */
export const isDialogOpen = (): boolean =>
  Array.from(document.querySelectorAll<HTMLElement>('[role="dialog"]')).some(
    (dialog) => !dialog.closest('[style*="display: none"]')
  )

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

      const activeTabKeys = ALL_TAB_KEYS.slice(0, Math.max(0, Math.min(ALL_TAB_KEYS.length, maxTabCount)))
      if (activeTabKeys.includes(event.key)) run(() => actions.onSwitchTab(Number(event.key) - 1))
      else if (event.key === ".") run(actions.onOpenCommandPalette)
      else if (event.key === "n") run(actions.onNewEntity)
      else if (event.key === "r") run(actions.onRefresh)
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
