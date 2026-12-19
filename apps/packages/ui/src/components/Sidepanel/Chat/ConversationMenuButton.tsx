import { isComposerComposing } from "@/hooks/useComposerCombobox"
import React from "react"
import type { MenuProps } from "antd"
import { MoreHorizontal } from "lucide-react"
import { MenuButton } from "@/components/a11y/MenuButton"

/**
 * The tab menu a ConversationContextMenu offers, for a visible button inside
 * its tab (CS-09). Right-click alone was the only way to reach Export, Rename
 * or Delete, which keyboard and touch users can't do.
 */
export const ConversationMenuContext = React.createContext<{
  items: MenuProps["items"]
  label: string
  open: boolean
  onOpenChange: (open: boolean) => void
} | null>(null)

/** Route row shortcuts through the same trigger as pointer and touch actions. */
export function ConversationMenuRow({
  children,
  className
}: React.PropsWithChildren<{ className: string }>) {
  const menu = React.useContext(ConversationMenuContext)
  const openMenu = (event: React.SyntheticEvent<HTMLDivElement>) => {
    // Portal events from the menu also bubble through the row in React.
    if (!menu || event.defaultPrevented || !event.currentTarget.contains(event.target as Node)) return
    event.preventDefault()
    event.stopPropagation()
    menu.onOpenChange(true)
  }
  return (
    <div
      className={className}
      onContextMenu={openMenu}
      onKeyDown={event => {
        if (isComposerComposing(event) || event.altKey || event.ctrlKey || event.metaKey) return
        if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) openMenu(event)
      }}
    >
      {children}
    </div>
  )
}

/**
 * A "⋯" button that opens the same menu as right-clicking the tab. Renders
 * nothing outside a ConversationContextMenu.
 */
export const ConversationMenuButton = () => {
  const menu = React.useContext(ConversationMenuContext)
  if (!menu) return null
  return (
    <MenuButton menu={{ items: menu.items }} open={menu.open} onOpenChange={menu.onOpenChange}>
      {(triggerProps) => (
        <button
          {...triggerProps}
          type="button"
          onClick={(event) => event.stopPropagation()}
          className="rounded-lg p-1 text-text-subtle hover:bg-surface2 hover:text-text"
          aria-label={menu.label}
          title={menu.label}
        >
          <MoreHorizontal className="size-3" aria-hidden="true" />
        </button>
      )}
    </MenuButton>
  )
}
