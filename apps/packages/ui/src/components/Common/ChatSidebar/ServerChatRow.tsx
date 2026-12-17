import React from "react"
import type { TFunction } from "i18next"
import { Tooltip } from "antd"
import {
  Archive,
  ArchiveRestore,
  CheckCircle2,
  Circle,
  Clock,
  Download,
  FileJson,
  FileText,
  FolderInput,
  GitBranch,
  Mail,
  MailOpen,
  MoreHorizontal,
  Pencil,
  Pin,
  PinOff,
  RotateCcw,
  Table2,
  Settings2,
  Tag,
  Trash2,
  XCircle
} from "lucide-react"

import { MenuButton } from "@/components/a11y/MenuButton"
import type { ServerChatHistoryItem } from "@/hooks/useServerChatHistory"
import type { ConversationState } from "@/services/tldw/TldwApiClient"
import { CONVERSATION_STATE_OPTIONS } from "@/utils/conversation-state"
import { formatRelativeTime } from "@/utils/dateFormatters"
import { toChatMatchPreview } from "@/utils/plain-text-preview"
import { cn } from "@/libs/utils"
import { ChatStateBadge } from "./ChatStateBadge"
import type { TranscriptFormat } from "@/utils/chat-transcript"

const STATE_ICON_BY_VALUE: Record<ConversationState, React.ReactElement> = {
  "in-progress": <Circle className="size-3 text-primary" />,
  resolved: <CheckCircle2 className="size-3 text-success" />,
  backlog: <Clock className="size-3 text-text-subtle" />,
  "non-viable": <XCircle className="size-3 text-danger" />
}

type ServerChatRowCommonProps = {
  compact?: boolean
  chat: ServerChatHistoryItem
  isTrashView: boolean
  isArchivedView?: boolean
  isPinned: boolean
  isManualUnread?: boolean
  isActive: boolean
  /** Temporary mode: the row opens the chat but hides pin and management actions. */
  showReference?: boolean
  disabled?: boolean
  readOnly?: boolean
  openMenuFor: string | null
  setOpenMenuFor: (value: string | null) => void
  onSelectChat: (chat: ServerChatHistoryItem) => void
  onTogglePinned: (chatId: string) => void
  onToggleManualUnread?: (chat: ServerChatHistoryItem) => void
  onArchiveChat?: (chat: ServerChatHistoryItem) => void
  onUnarchiveChat?: (chat: ServerChatHistoryItem) => void
  onOpenSettings: (chat: ServerChatHistoryItem) => void
  onRenameChat: (chat: ServerChatHistoryItem) => void
  onCreateTable: (chat: ServerChatHistoryItem) => void
  onEditTopic: (chat: ServerChatHistoryItem) => void
  /** Export the saved chat from the server (CS-09). */
  onExportChat?: (chat: ServerChatHistoryItem, format: TranscriptFormat) => void
  /** Choose the folders this chat belongs to: add it to some, remove it from others (CS-09). */
  onEditFolders?: (chat: ServerChatHistoryItem) => void
  onDeleteChat: (chat: ServerChatHistoryItem) => void | Promise<void>
  onRestoreChat: (chat: ServerChatHistoryItem) => void | Promise<void>
  onUpdateState?: (
    chat: ServerChatHistoryItem,
    state: ConversationState
  ) => void
  t: TFunction
}

type ServerChatRowProps = ServerChatRowCommonProps & {
  selectionMode: false
  isSelected?: undefined
  onToggleSelected?: undefined
}

type ServerChatRowSelectionProps = ServerChatRowCommonProps & {
  selectionMode: true
  isSelected: boolean
  onToggleSelected: (chatId: string) => void
}

type ServerChatRowAllProps = ServerChatRowProps | ServerChatRowSelectionProps

export const ServerChatRow = React.memo((props: ServerChatRowAllProps) => {
  const {
    chat,
    isTrashView,
    isArchivedView = false,
    readOnly = false,
    disabled = false,
    showReference = false,
    isPinned,
    isManualUnread = false,
    isActive,
    openMenuFor,
    setOpenMenuFor,
    onSelectChat,
    onTogglePinned,
    onToggleManualUnread,
    onArchiveChat,
    onUnarchiveChat,
    onOpenSettings,
    onRenameChat,
    onCreateTable,
    onEditTopic,
    onExportChat,
    onEditFolders,
    onDeleteChat,
    onRestoreChat,
    onUpdateState,
    t
  } = props
  const matchPreview = toChatMatchPreview(chat.match_snippet)
  const selectionMode = props.selectionMode
  const isSelected = props.selectionMode ? props.isSelected : false
  const onToggleSelected = props.selectionMode
    ? props.onToggleSelected
    : undefined
  const reference = t("common:chatSidebar.local.chatReference", {
    defaultValue: "Chat {{id}}",
    id: chat.id
  })
  const lastModifiedMs = chat.updatedAtMs ?? chat.createdAtMs
  const lastModifiedLabel = Number.isNaN(lastModifiedMs)
    ? null
    : formatRelativeTime(new Date(lastModifiedMs).toISOString(), t)
  const lastModifiedTitle = Number.isNaN(lastModifiedMs)
    ? undefined
    : new Date(lastModifiedMs).toLocaleString()
  const stateMenuItems = CONVERSATION_STATE_OPTIONS.map((option) => ({
    key: `state-${option.value}`,
    icon: STATE_ICON_BY_VALUE[option.value],
    label: t(option.labelToken, option.defaultLabel),
    onClick: () => {
      setOpenMenuFor(null)
      onUpdateState?.(chat, option.value)
    }
  }))
  const activeMenuItems = [
    {
      key: "pin",
      icon: isPinned ? <PinOff className="size-3" /> : <Pin className="size-3" />,
      label: isPinned
        ? t("common:unpin", { defaultValue: "Unpin" })
        : t("common:pin", { defaultValue: "Pin" }),
      onClick: () => {
        setOpenMenuFor(null)
        onTogglePinned(chat.id)
      }
    },
    ...(onToggleManualUnread
      ? [
          {
            key: "manual-unread",
            icon: isManualUnread ? (
              <MailOpen className="size-3" />
            ) : (
              <Mail className="size-3" />
            ),
            label: isManualUnread
              ? t("common:chatSidebar.markRead", {
                  defaultValue: "Mark as read"
                })
              : t("common:chatSidebar.markUnread", {
                  defaultValue: "Mark as unread"
                }),
            onClick: () => {
              setOpenMenuFor(null)
              onToggleManualUnread(chat)
            }
          }
        ]
      : []),
    ...(isArchivedView && onUnarchiveChat
      ? [
          {
            key: "unarchive",
            icon: <ArchiveRestore className="size-3" />,
            label: t("common:chatSidebar.unarchive", {
              defaultValue: "Unarchive"
            }),
            onClick: () => {
              setOpenMenuFor(null)
              onUnarchiveChat(chat)
            }
          }
        ]
      : !isArchivedView && onArchiveChat
        ? [
            {
              key: "archive",
              icon: <Archive className="size-3" />,
              label: t("common:chatSidebar.archive", {
                defaultValue: "Archive"
              }),
              onClick: () => {
                setOpenMenuFor(null)
                onArchiveChat(chat)
              }
            }
          ]
        : []),
    {
      key: "settings",
      icon: <Settings2 className="size-3" />,
      // It also opens the chat, so it isn't "current" chat settings (CS-09).
      label: t("common:chatSidebar.chatSettings", {
        defaultValue: "Chat settings"
      }),
      onClick: () => {
        setOpenMenuFor(null)
        onOpenSettings(chat)
      }
    },
    {
      key: "rename",
      icon: <Pencil className="size-3" />,
      label: t("common:rename", { defaultValue: "Rename" }),
      onClick: () => {
        setOpenMenuFor(null)
        onRenameChat(chat)
      }
    },
    {
      key: "create-table",
      icon: <Table2 className="size-3" />,
      label: t("dataTables:createFromChat", "Create Table from Chat"),
      onClick: () => {
        setOpenMenuFor(null)
        onCreateTable(chat)
      }
    },
    {
      key: "state",
      label: t("sidepanel:contextMenu.status", "Status"),
      children: stateMenuItems
    },
    ...(onEditFolders
      ? [
          {
            key: "add-to-folder",
            icon: <FolderInput className="size-3" />,
            label: t("common:chatSidebar.addToFolder", {
              defaultValue: "Add to folder…"
            }),
            onClick: () => {
              setOpenMenuFor(null)
              onEditFolders(chat)
            }
          }
        ]
      : []),
    ...(onExportChat
      ? [
          {
            key: "export",
            icon: <Download className="size-3" />,
            label: t("sidepanel:contextMenu.export", "Export"),
            children: [
              {
                key: "export-markdown",
                icon: <FileText className="size-3" />,
                label: t("common:chatSidebar.exportMarkdown", {
                  defaultValue: "Markdown"
                }),
                onClick: () => {
                  setOpenMenuFor(null)
                  onExportChat(chat, "markdown")
                }
              },
              {
                key: "export-json",
                icon: <FileJson className="size-3" />,
                label: t("common:chatSidebar.exportJson", {
                  defaultValue: "JSON"
                }),
                onClick: () => {
                  setOpenMenuFor(null)
                  onExportChat(chat, "json")
                }
              }
            ]
          }
        ]
      : []),
    {
      key: "topic",
      icon: <Tag className="size-3" />,
      label: t(
        "playground:composer.topicPlaceholder",
        "Topic label (optional)"
      ),
      onClick: () => {
        setOpenMenuFor(null)
        onEditTopic(chat)
      }
    },
    { type: "divider" as const },
    {
      key: "delete",
      icon: <Trash2 className="size-3" />,
      label: t("common:delete", { defaultValue: "Delete" }),
      danger: true,
      onClick: () => {
        setOpenMenuFor(null)
        void onDeleteChat(chat)
      }
    }
  ]
  const trashMenuItems = [
    {
      key: "restore",
      icon: <RotateCcw className="size-3" />,
      label: t("common:restore", { defaultValue: "Restore" }),
      onClick: () => {
        setOpenMenuFor(null)
        void onRestoreChat(chat)
      }
    },
    { type: "divider" as const },
    {
      key: "hard-delete",
      icon: <Trash2 className="size-3" />,
      label: t("common:deletePermanently", {
        defaultValue: "Delete permanently"
      }),
      danger: true,
      onClick: () => {
        setOpenMenuFor(null)
        void onDeleteChat(chat)
      }
    }
  ]
  const menuItems = isTrashView ? trashMenuItems : activeMenuItems
  const menuLabel = `${t("option:header.moreActions", {
    defaultValue: "More actions"
  })}: ${chat.title}`

  // A topic that repeats the title adds nothing to the row (CS-08).
  const topicLabel =
    chat.topic_label &&
    String(chat.topic_label).trim().toLowerCase() !==
      String(chat.title ?? "").trim().toLowerCase()
      ? String(chat.topic_label)
      : null

  const renderSourceInfo = () => {
    if (chat.parent_conversation_id) {
      return (
        <Tooltip
          title={t("common:serverChatForkedTooltip", {
            chatId: String(chat.parent_conversation_id).slice(0, 8),
            defaultValue: "Forked from chat {{chatId}}"
          })}>
          <span className="inline-flex max-w-full items-center gap-1">
            <GitBranch className="size-3" />
            <span>
              {t("common:serverChatForkedLabel", {
                defaultValue: "Forked chat"
              })}
            </span>
          </span>
        </Tooltip>
      )
    }
    return (
      <span>
        {t("common:serverChatSourceLabel", {
          defaultValue: "Server"
        })}
      </span>
    )
  }

  const handleRowClick = React.useCallback(() => {
    if (disabled || (selectionMode && readOnly)) return
    if (selectionMode && onToggleSelected) {
      onToggleSelected(chat.id)
      return
    }
    onSelectChat(chat)
  }, [disabled, readOnly, selectionMode, onToggleSelected, chat, onSelectChat])

  return (
    <div
      className={cn(
        "group relative flex min-w-0 items-center gap-2 rounded-md px-2",
        props.compact ? "py-1" : "py-2",
        isActive
          ? "bg-surface text-text"
          : "text-text hover:bg-surface",
        selectionMode && isSelected && "bg-surface ring-1 ring-inset ring-primary/40"
      )}>
      {selectionMode ? (
        <input
          type="checkbox"
          disabled={disabled || readOnly}
          checked={isSelected}
          onChange={() => onToggleSelected?.(chat.id)}
          onClick={(event) => event.stopPropagation()}
          className="size-3 rounded border-border text-primary accent-primary"
          aria-label={`${t("sidepanel:multiSelect.toggle", "Toggle selection")}: ${chat.title} · ${reference}`}
        />
      ) : null}
      <button
        className="flex flex-col overflow-hidden flex-1 text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-1 rounded-lg"
        onClick={handleRowClick}
        aria-current={isActive ? "true" : undefined}
        aria-label={showReference ? `${chat.title} · ${reference}` : undefined}
        disabled={disabled || (selectionMode && readOnly)}>
        <span className="flex w-full min-w-0 items-center gap-1.5">
          {isManualUnread && (
            <span
              data-testid="server-chat-unread-indicator"
              aria-label={t("common:chatSidebar.unread", {
                defaultValue: "Unread"
              })}
              className="size-2 shrink-0 rounded-full bg-primary"
            />
          )}
          <span
            className={cn(
              "truncate text-sm",
              isManualUnread ? "font-semibold" : "font-medium"
            )}
            title={chat.title}
          >
            {chat.title}
          </span>
          {isPinned && <Pin role="img" aria-label={t("common:pinned", { defaultValue: "Pinned" })} className="size-3 shrink-0 text-text-muted" />}
        </span>
        {matchPreview && (
          // A search matched what was said in this chat: show it, since the title alone does not explain the hit.
          <span
            className="truncate text-xs text-text-subtle"
            title={matchPreview}
            data-testid="server-chat-match-snippet"
          >
            {matchPreview}
          </span>
        )}
        <div
          data-testid="server-chat-row-meta"
          className="mt-1 flex w-full min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-xs text-text-muted">
          <ChatStateBadge state={chat.state} t={t} />
          {lastModifiedLabel && (
            <span
              className="shrink-0 text-xs text-text-muted"
              title={`${t("common:updated", { defaultValue: "Updated" })}: ${lastModifiedTitle}`}>
              {lastModifiedLabel}
            </span>
          )}
          {topicLabel && (
            <span
              className="max-w-full truncate"
              title={topicLabel}>
              {topicLabel}
            </span>
          )}
        </div>
        <span className="flex w-full min-w-0 text-xs text-text-muted">{renderSourceInfo()}</span>
        {showReference && (
          <span className="text-xs text-text-subtle">{reference}</span>
        )}
      </button>
      {!selectionMode && !readOnly && (
        <div className="shrink-0">
          <MenuButton
            menu={{ items: menuItems, "aria-label": menuLabel }}
            placement="bottomRight"
            open={openMenuFor === chat.id}
            onOpenChange={(open) => setOpenMenuFor(open ? chat.id : null)}>
            {(triggerProps) => (
              <button
                {...triggerProps}
                type="button"
                onClick={(event) => event.stopPropagation()}
                className="inline-flex size-10 items-center justify-center rounded-lg p-1 text-text-subtle hover:bg-surface2 hover:text-text focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus [@media(pointer:coarse)]:min-w-11 [@media(pointer:coarse)]:min-h-11"
                aria-label={menuLabel}>
                <MoreHorizontal className="size-3.5" aria-hidden="true" />
              </button>
            )}
          </MenuButton>
        </div>
      )}
    </div>
  )
})

ServerChatRow.displayName = "ServerChatRow"
