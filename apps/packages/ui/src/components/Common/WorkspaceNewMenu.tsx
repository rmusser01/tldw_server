import React from "react"
import { ChevronDown, MessageSquare, Plus, StickyNote } from "lucide-react"
import { useTranslation } from "react-i18next"
import { MenuButton } from "@/components/a11y/MenuButton"

type Props = {
  collapsed: boolean
  notesFirst: boolean
  onDismissDrawer?: () => void
  onNewNote: () => void
  onNewChat: () => void
}

export function WorkspaceNewMenu({ collapsed, notesFirst, onDismissDrawer, onNewNote, onNewChat }: Props) {
  const { t } = useTranslation("common")
  const label = t("common:chatSidebar.newMenu", "New…")
  const note = {
    key: "note",
    label: t("common:commandPalette.newNote", "New note"),
    icon: <StickyNote aria-hidden="true" className="size-4" />,
    onClick: onNewNote
  }
  const chat = {
    key: "chat",
    label: t("common:chatSidebar.newChat", "New Chat"),
    icon: <MessageSquare aria-hidden="true" className="size-4" />,
    onClick: onNewChat
  }

  return (
    <MenuButton
      placement="bottomLeft"
      menu={{ "aria-label": label, items: notesFirst ? [note, chat] : [chat, note] }}>
      {trigger => (
        <button
          {...trigger}
          onKeyDown={event => {
            trigger.onKeyDown(event)
            if (event.key !== "Escape" || trigger["aria-expanded"] || !onDismissDrawer ||
                event.defaultPrevented || event.nativeEvent.isComposing || event.keyCode === 229) return
            event.preventDefault()
            event.stopPropagation()
            onDismissDrawer()
          }}
          type="button"
          title={collapsed ? label : undefined}
          aria-label={label}
          className={`inline-flex min-h-8 items-center justify-center gap-2 rounded-lg text-control font-medium text-text hover:bg-elevated focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus [@media(pointer:coarse)]:min-h-11 ${
            collapsed ? "w-10" : "w-full bg-surface px-3 py-2"
          }`}>
          <Plus aria-hidden="true" className="size-4" />
          {!collapsed && (
            <>
              <span>{label}</span>
              <ChevronDown aria-hidden="true" className="size-4" />
            </>
          )}
        </button>
      )}
    </MenuButton>
  )
}
