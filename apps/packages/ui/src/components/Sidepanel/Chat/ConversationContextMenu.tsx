import React from "react"
import { Input, Modal } from "antd"
import type { InputRef, MenuProps } from "antd"
import {
  Pencil,
  Pin,
  PinOff,
  FolderPlus,
  Circle,
  CheckCircle2,
  Clock,
  XCircle,
  Download,
  FileJson,
  FileText,
  Trash2,
  X
} from "lucide-react"
import { useTranslation } from "react-i18next"
import type { SidepanelChatTab } from "@/store/sidepanel-chat-tabs"
import type { TranscriptFormat } from "@/utils/chat-transcript"
import { ConversationMenuContext } from "./ConversationMenuButton"

export type ConversationStatus =
  | "in_progress"
  | "resolved"
  | "backlog"
  | "non_viable"
  | null

/** Resolve `false` to keep a dialog open, e.g. after the action failed. */
type DialogAction = void | boolean | Promise<void | boolean>

export type ConversationContextMenuProps = {
  tab: SidepanelChatTab
  children: React.ReactNode
  onRename: (tabId: string, newLabel: string, editorIsMounted: () => boolean) => DialogAction
  /**
   * The conversation's full title for the Rename dialog to start from. The
   * tab label is truncated for display, so it is used only when this is
   * missing or resolves to null.
   */
  loadRenameTitle?: (tabId: string) => Promise<string | null>
  onTogglePin: (tabId: string) => void
  onSetStatus: (tabId: string, status: ConversationStatus) => void
  onAddToFolder: (tabId: string) => void
  onExport: (tabId: string, format: TranscriptFormat, menuIsMounted: () => boolean) => void
  /**
   * Move the tab's server chat to Trash; offered only for a tab bound to one.
   * It runs at once, with no dialog: the caller offers Undo (XP-17).
   */
  onDelete: (tabId: string) => DialogAction
  /** Close the tab. A tab with no server chat offers this instead of Delete. */
  onCloseTab: (tabId: string) => DialogAction
  currentStatus?: ConversationStatus
}

export const ConversationContextMenu: React.FC<
  ConversationContextMenuProps
> = ({
  tab,
  children,
  onRename,
  loadRenameTitle,
  onTogglePin,
  onSetStatus,
  onAddToFolder,
  onExport,
  onDelete,
  onCloseTab,
  currentStatus
}) => {
  const { t } = useTranslation(["common", "sidepanel"])
  const [menuOpen, setMenuOpen] = React.useState(false)
  const [renameModalOpen, setRenameModalOpen] = React.useState(false)
  const [renameValue, setRenameValue] = React.useState(tab.label)
  // The title the dialog started from; saving it unchanged renames nothing.
  const [renameBaseline, setRenameBaseline] = React.useState(tab.label)
  const [renameTitleLoading, setRenameTitleLoading] = React.useState(false)
  const renameRequestRef = React.useRef(0)
  const renameInputRef = React.useRef<InputRef>(null)
  const mountedRef = React.useRef(false)
  const [renaming, setRenaming] = React.useState(false)
  const deletingRef = React.useRef(false)
  const deletesServerChat = Boolean(tab.serverChatId)

  React.useLayoutEffect(() => {
    mountedRef.current = true
    return () => { mountedRef.current = false }
  }, [])

  const openRenameDialog = () => {
    const request = ++renameRequestRef.current
    setRenameValue(tab.label)
    setRenameBaseline(tab.label)
    setRenameModalOpen(true)
    if (!loadRenameTitle) return
    setRenameTitleLoading(true)
    loadRenameTitle(tab.id)
      .then((title) => {
        if (request !== renameRequestRef.current || !title?.trim()) return
        setRenameValue(title)
        setRenameBaseline(title)
      })
      .catch((error) => {
        console.warn("[sidepanel] Could not load the chat's title to rename", error)
      })
      .finally(() => {
        if (request === renameRequestRef.current) setRenameTitleLoading(false)
      })
  }

  const closeRenameDialog = () => {
    renameRequestRef.current++
    setRenameTitleLoading(false)
    setRenameModalOpen(false)
  }

  // The title may load before or after Ant moves focus into the open dialog.
  const focusTitle = React.useCallback(() => {
    if (renameModalOpen && !renameTitleLoading) renameInputRef.current?.focus()
  }, [renameModalOpen, renameTitleLoading])
  React.useEffect(focusTitle, [focusTitle])

  const handleRenameSubmit = async () => {
    if (renaming || renameTitleLoading) return
    const nextLabel = renameValue.trim()
    if (!nextLabel || nextLabel === renameBaseline.trim()) {
      setRenameModalOpen(false)
      return
    }
    const request = renameRequestRef.current
    setRenaming(true)
    try {
      const renamed = await onRename(tab.id, nextLabel, () => mountedRef.current)
      if (renamed !== false && mountedRef.current && request === renameRequestRef.current) closeRenameDialog()
    } finally {
      if (mountedRef.current) setRenaming(false)
    }
  }

  // Soft deletes do not ask first (XP-17; #3101 decision 8).
  const handleDelete = async () => {
    if (deletingRef.current) return
    deletingRef.current = true
    try {
      await onDelete(tab.id)
    } finally {
      deletingRef.current = false
    }
  }

  const statusItems: MenuProps["items"] = [
    {
      key: "status-in_progress",
      icon: <Circle className="size-3 text-primary" />,
      label: t("sidepanel:contextMenu.statusInProgress", "In Progress"),
      onClick: () => onSetStatus(tab.id, "in_progress")
    },
    {
      key: "status-resolved",
      icon: <CheckCircle2 className="size-3 text-success" />,
      label: t("sidepanel:contextMenu.statusResolved", "Resolved"),
      onClick: () => onSetStatus(tab.id, "resolved")
    },
    {
      key: "status-backlog",
      icon: <Clock className="size-3 text-text-muted" />,
      label: t("sidepanel:contextMenu.statusBacklog", "Backlog"),
      onClick: () => onSetStatus(tab.id, "backlog")
    },
    {
      key: "status-non_viable",
      icon: <XCircle className="size-3 text-danger" />,
      label: t("sidepanel:contextMenu.statusNonViable", "Non-viable"),
      onClick: () => onSetStatus(tab.id, "non_viable")
    },
    { type: "divider" },
    {
      key: "status-clear",
      label: t("sidepanel:contextMenu.statusClear", "Clear status"),
      onClick: () => onSetStatus(tab.id, null)
    }
  ]

  const exportItems: MenuProps["items"] = [
    {
      key: "export-json",
      icon: <FileJson className="size-3" />,
      label: t("sidepanel:contextMenu.exportJSON", "Export as JSON"),
      onClick: () => onExport(tab.id, "json", () => mountedRef.current)
    },
    {
      key: "export-md",
      icon: <FileText className="size-3" />,
      label: t("sidepanel:contextMenu.exportMarkdown", "Export as Markdown"),
      onClick: () => onExport(tab.id, "markdown", () => mountedRef.current)
    }
  ]

  const menuItems: MenuProps["items"] = [
    {
      key: "rename",
      icon: <Pencil className="size-3" />,
      label: t("sidepanel:contextMenu.rename", "Rename"),
      onClick: openRenameDialog
    },
    {
      key: "pin",
      icon: tab.pinned ? (
        <PinOff className="size-3" />
      ) : (
        <Pin className="size-3" />
      ),
      label: tab.pinned
        ? t("common:unpin", "Unpin")
        : t("common:pin", "Pin"),
      onClick: () => onTogglePin(tab.id)
    },
    {
      key: "folder",
      icon: <FolderPlus className="size-3" />,
      label: t("sidepanel:contextMenu.addToFolder", "Add to folder..."),
      onClick: () => onAddToFolder(tab.id)
    },
    { type: "divider" },
    {
      key: "status",
      label: t("sidepanel:contextMenu.status", "Status"),
      children: statusItems
    },
    { type: "divider" },
    {
      key: "export",
      icon: <Download className="size-3" />,
      label: t("sidepanel:contextMenu.export", "Export"),
      children: exportItems
    },
    { type: "divider" },
    deletesServerChat
      ? {
          key: "delete",
          icon: <Trash2 className="size-3" />,
          // Instant, with Undo, so it says where the chat goes (XP-17).
          label: t("sidepanel:contextMenu.moveToTrash", "Move to Trash"),
          danger: true,
          onClick: () => {
            void handleDelete()
          }
        }
      : {
          // Nothing is deleted: the chat has no server copy to remove.
          key: "close",
          icon: <X className="size-3" />,
          label: t("sidepanel:contextMenu.closeTab", "Close tab"),
          onClick: () => onCloseTab(tab.id)
        }
  ]

  const menuButton = {
    items: menuItems,
    open: menuOpen,
    onOpenChange: setMenuOpen,
    label: t("sidepanel:contextMenu.openMenu", {
      defaultValue: "Chat actions: {{title}}",
      title: tab.label
    })
  }

  return (
    <ConversationMenuContext.Provider value={menuButton}>
      {children}

      {/* Rename Modal */}
      <Modal
        open={renameModalOpen}
        afterOpenChange={open => { if (open) focusTitle() }}
        title={t("sidepanel:contextMenu.renameTitle", "Rename chat")}
        onOk={() => void handleRenameSubmit()}
        onCancel={closeRenameDialog}
        okText={t("common:save", "Save")}
        cancelText={t("common:cancel", "Cancel")}
        confirmLoading={renaming}
        okButtonProps={{ disabled: renameTitleLoading || renaming }}
        destroyOnHidden
      >
        <Input
          ref={renameInputRef}
          aria-label={t("sidepanel:contextMenu.chatTitle", "Chat title")}
          value={renameValue}
          onChange={(e) => setRenameValue(e.target.value)}
          onPressEnter={() => void handleRenameSubmit()}
          disabled={renameTitleLoading || renaming}
          placeholder={t(
            "sidepanel:contextMenu.renamePlaceholder",
            "Enter chat title"
          )}
        />
      </Modal>

    </ConversationMenuContext.Provider>
  )
}

export default ConversationContextMenu
