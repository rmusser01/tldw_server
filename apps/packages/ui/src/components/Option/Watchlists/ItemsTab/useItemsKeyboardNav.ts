import { useCallback, useEffect } from "react"
import type { InputRef } from "antd"
import type { ScrapedItem } from "@/types/watchlists"
import { isDialogOpen } from "../shared/useWatchlistsKeyboardShortcuts"

export interface UseItemsKeyboardNavOptions {
  isBlockedTarget: (target: EventTarget | null) => boolean
  shortcutsOpen: boolean
  closeShortcuts: () => void
  selectedItem: ScrapedItem | null
  selectedItemIdSet: ReadonlySet<number>
  updatingItemId: number | null
  batchReviewScope: "selected" | "page" | "allFiltered" | null
  searchInputRef: React.RefObject<InputRef | null>
  onMoveSelectionBy: (delta: number, syncFocus: boolean) => void
  onMarkPageReviewed: () => void
  onToggleReviewed: (item: ScrapedItem) => void
  onToggleBriefingQueue: (item: ScrapedItem) => void
  onDeleteItem?: (item: ScrapedItem) => void
  onChatAboutItem: (item: ScrapedItem) => void
  onToggleItemSelected: (itemId: number, checked: boolean) => void
  onOpenOriginal: () => void
  onRefresh: () => void
  onQuickCreate: () => void
}

export const useItemsKeyboardNav = ({
  isBlockedTarget,
  shortcutsOpen,
  closeShortcuts,
  selectedItem,
  selectedItemIdSet,
  updatingItemId,
  batchReviewScope,
  searchInputRef,
  onMoveSelectionBy,
  onMarkPageReviewed,
  onToggleReviewed,
  onToggleBriefingQueue,
  onDeleteItem,
  onChatAboutItem,
  onToggleItemSelected,
  onOpenOriginal,
  onRefresh,
  onQuickCreate
}: UseItemsKeyboardNavOptions): void => {
  const handleShortcutKeyDown = useCallback(
    (event: KeyboardEvent) => {
      if (event.defaultPrevented) return
      if (event.metaKey || event.ctrlKey || event.altKey) return
      if (isBlockedTarget(event.target)) return
      if (shortcutsOpen && event.key !== "Escape") return
      if (!shortcutsOpen && isDialogOpen()) return

      if (shortcutsOpen && event.key === "Escape") {
        event.preventDefault()
        closeShortcuts()
        return
      }

      // Do NOT intercept Space (natural reader scrolling) or ? (Watchlists Help modal).
      if (event.key === " " || event.key === "?") return

      if (event.shiftKey) {
        if (event.key.toLowerCase() === "a") {
          event.preventDefault()
          onMarkPageReviewed()
        }
        return
      }

      if (event.key === "Delete") {
        if (
          !onDeleteItem ||
          !selectedItem ||
          updatingItemId !== null ||
          batchReviewScope !== null
        ) {
          return
        }
        event.preventDefault()
        onDeleteItem(selectedItem)
        return
      }

      const normalizedKey = event.key.toLowerCase()

      if (normalizedKey === "j") {
        event.preventDefault()
        onMoveSelectionBy(1, true)
        return
      }

      if (normalizedKey === "k") {
        event.preventDefault()
        onMoveSelectionBy(-1, true)
        return
      }

      if (normalizedKey === "m") {
        if (!selectedItem || updatingItemId !== null || batchReviewScope !== null) return
        event.preventDefault()
        onToggleReviewed(selectedItem)
        return
      }

      if (normalizedKey === "s") {
        if (!selectedItem || updatingItemId !== null || batchReviewScope !== null) return
        event.preventDefault()
        onToggleBriefingQueue(selectedItem)
        return
      }

      if (normalizedKey === "c") {
        if (
          !selectedItem ||
          (!selectedItem.content && !selectedItem.summary && !selectedItem.title)
        ) {
          return
        }
        event.preventDefault()
        onChatAboutItem(selectedItem)
        return
      }

      if (event.key === "/") {
        event.preventDefault()
        searchInputRef.current?.focus?.()
        return
      }

      if (normalizedKey === "x") {
        if (!selectedItem) return
        event.preventDefault()
        onToggleItemSelected(selectedItem.id, !selectedItemIdSet.has(selectedItem.id))
        return
      }

      if (normalizedKey === "o") {
        if (!selectedItem?.url) return
        event.preventDefault()
        onOpenOriginal()
        return
      }

      if (normalizedKey === "r") {
        event.preventDefault()
        onRefresh()
        return
      }

      if (normalizedKey === "n") {
        event.preventDefault()
        onQuickCreate()
      }
    },
    [
      batchReviewScope,
      closeShortcuts,
      isBlockedTarget,
      onChatAboutItem,
      onDeleteItem,
      onMarkPageReviewed,
      onMoveSelectionBy,
      onOpenOriginal,
      onQuickCreate,
      onRefresh,
      onToggleBriefingQueue,
      onToggleItemSelected,
      onToggleReviewed,
      searchInputRef,
      selectedItem,
      selectedItemIdSet,
      shortcutsOpen,
      updatingItemId
    ]
  )

  useEffect(() => {
    // Capture, so the reader claims its own keys before page-level shortcuts,
    // while leaving Space and ? untouched for scrolling and Watchlists Help.
    document.addEventListener("keydown", handleShortcutKeyDown, true)
    return () => document.removeEventListener("keydown", handleShortcutKeyDown, true)
  }, [handleShortcutKeyDown])
}
