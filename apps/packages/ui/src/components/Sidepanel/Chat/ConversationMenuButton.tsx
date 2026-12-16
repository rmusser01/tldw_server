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
} | null>(null)

/**
 * A "⋯" button that opens the same menu as right-clicking the tab. Renders
 * nothing outside a ConversationContextMenu.
 */
export const ConversationMenuButton = () => {
  const menu = React.useContext(ConversationMenuContext)
  if (!menu) return null
  return (
    <MenuButton menu={{ items: menu.items }}>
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
