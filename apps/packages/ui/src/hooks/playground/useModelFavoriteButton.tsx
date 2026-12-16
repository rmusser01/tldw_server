import React from "react"
import { Star } from "lucide-react"
import { toolbar } from "@/styles/tokens/toolbar"

type FavoriteAction = {
  modelKey: string
  title: string
  isFavorite: boolean
  onToggle: () => void
}

export function useModelFavoriteButton(open: boolean) {
  // Favoriting can move a row into another group and replace its DOM node.
  const pending = React.useRef<{
    key: string
    button: HTMLButtonElement
    menu: HTMLElement
  } | null>(null)
  React.useEffect(() => () => { pending.current = null }, [open])

  return React.useCallback(({ modelKey, title, isFavorite, onToggle }: FavoriteAction) => (
    <button
      type="button"
      aria-label={title}
      title={title}
      className={`${toolbar.iconButton} text-text-subtle hover:bg-surface2 focus-visible:ring-2 focus-visible:ring-focus`}
      ref={(button) => {
        const prior = pending.current
        if (!button || !prior || prior.key !== modelKey || button === prior.button) return
        pending.current = null
        if (open && prior.menu.isConnected && prior.menu.contains(button) &&
          (document.activeElement === document.body || document.activeElement === prior.button)) {
          button.focus()
        }
      }}
      onKeyDown={(event) => {
        if (event.key !== "Escape") event.stopPropagation()
      }}
      onMouseDown={(event) => {
        event.preventDefault()
        event.stopPropagation()
      }}
      onClick={(event) => {
        event.preventDefault()
        event.stopPropagation()
        const button = event.currentTarget
        const menu = button.closest<HTMLElement>('[role="menu"]')
        pending.current = document.activeElement === button && menu
          ? { key: modelKey, button, menu } : null
        onToggle()
      }}
    >
      <Star className={`h-3.5 w-3.5 ${isFavorite ? "fill-warn text-warn" : "text-text-subtle"}`} />
    </button>
  ), [open])
}
