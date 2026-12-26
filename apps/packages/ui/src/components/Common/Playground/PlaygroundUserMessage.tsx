import type { ChatMessageView } from "@/services/settings/ui-settings"
import { ChatAttachmentImage } from "./ChatAttachmentImage"
import { useTTS } from "@/hooks/useTTS"
import { useStorage } from "@plasmohq/storage/hook"
import React from "react"
import { scheduleFocusFirstVisibleElement } from "@/utils/focus-return"
import { useTranslation } from "react-i18next"
import { EditMessageForm } from "./EditMessageForm"
import { Popover, Tooltip } from "antd"
import {
  CheckIcon,
  ChevronLeft,
  ChevronRight,
  CopyIcon,
  Pen,
  PlayIcon,
  RotateCcw,
  Square,
  CornerUpLeft,
  Trash2,
  MoreHorizontal
} from "lucide-react"
import { HumanMessage } from "./HumanMessge"
import { ChatDocuments } from "@/models/ChatTypes"
import { DocumentChip } from "./DocumentChip"
import { DocumentFile } from "./DocumentFile"
import { DocumentProcessingTurn } from "./DocumentProcessingTurn"
import { buildChatTextClass } from "@/utils/chat-style"
import { IconButton } from "../IconButton"
import { useUiModeStore } from "@/store/ui-mode"
import { useChatDeveloperTools } from "@/hooks/useChatDeveloperTools"
import { useStoreMessageOption } from "@/store/option"
import type { MessageMetadataExtra } from "@/store/option/types"
import { EDIT_MESSAGE_EVENT } from "@/utils/timeline-actions"
import { Badge, type BadgeVariant } from "@/components/ui/primitives"
import { CHAT_MESSAGE_OPACITY_ALPHA } from "@/services/settings/chat-opacity-css-vars"
import { USER_TURN_TINT_STYLE, userBubbleWidthClass } from "./turn-presentation"

const ACTION_BUTTON_CLASS =
  "flex items-center justify-center rounded-full border border-border bg-surface2 text-text-muted hover:bg-surface hover:text-text transition-colors duration-200 focus:outline-none focus:ring-2 focus:ring-focus min-w-[44px] min-h-[44px]"

const MESSAGE_TYPE_BADGE_VARIANT: Record<string, BadgeVariant> = {
  summary: "info",
  explain: "success",
  translate: "demo",
  custom: "primary",
  rephrase: "warning",
  greeting: "demo",
  "character:greeting": "demo"
}

const getMessageTypeBadgeVariant = (messageType?: string): BadgeVariant => {
  if (!messageType) return "secondary"
  if (messageType.startsWith("compare")) return "secondary"
  return MESSAGE_TYPE_BADGE_VARIANT[messageType] ?? "info"
}

const formatMessageTypeFallback = (messageType?: string): string => {
  if (!messageType) return "Unknown"
  const words = messageType
    .split(/[:_\-\s]+/)
    .filter(Boolean)
  if (words.length === 0) return "Unknown"
  return words
    .map((word) => word.toLowerCase())
    .map((word, index) =>
      index === 0 ? `${word.charAt(0).toUpperCase()}${word.slice(1)}` : word
    )
    .join(" ")
}

type Props = {
  savedOriginals?: React.ReactNode
  messageView?: ChatMessageView
  message: string
  message_type?: string
  hideCopy?: boolean
  botAvatar?: JSX.Element
  userAvatar?: JSX.Element
  isBot: boolean
  name: string
  role?: "user" | "assistant" | "system"
  ariaLabel: string
  images?: string[]
  currentMessageIndex: number
  totalMessages: number
  onRegenerate: () => void
  onEditFormSubmit: (
    value: string,
    isSend: boolean,
    isCurrent?: () => boolean,
    isOriginCurrent?: () => boolean
  ) => unknown
  isProcessing: boolean
  webSearch?: unknown
  isSearchingInternet?: boolean
  sources?: unknown[]
  hideEditAndRegenerate?: boolean
  onSourceClick?: (source: unknown) => void
  isTTSEnabled?: boolean
  generationInfo?: unknown
  isStreaming: boolean
  reasoningTimeTaken?: number
  openReasoning?: boolean
  modelImage?: string
  modelName?: string
  documents?: ChatDocuments
  messageId?: string
  serverMessageId?: string | null
  createdAt?: number | string
  transcriptHeading?: string
  metadataExtra?: MessageMetadataExtra
  onDelete?: () => void
  editMode?: boolean
  onEditModeChange?: (editing: boolean) => void
  saveDisabledReason?: string | null
  saveAndSubmitDisabledReason?: string | null
  variants?: Array<{ id?: string; message?: string; images?: string[] }>
  activeVariantIndex?: number
  onSwipePrev?: () => void
  onSwipeNext?: () => void
  onRewindToHere?: () => void
}

export const PlaygroundUserMessageBubble: React.FC<Props> = (props) => {
  const actionButtonClass = props.messageView
    ? "inline-flex min-h-11 min-w-11 items-center justify-center rounded-md text-text-muted hover:bg-surface2 hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus transition-colors duration-200"
    : ACTION_BUTTON_CLASS
  const isAlignedView = props.messageView === "transcript" || props.messageView === "research"
  const [checkWideMode] = useStorage("checkWideMode", false)
  const [userTextColor] = useStorage("chatUserTextColor", "default")
  const [userTextFont] = useStorage("chatUserTextFont", "default")
  const [userTextSize] = useStorage("chatUserTextSize", "md")
  const [userDisplayName] = useStorage("chatUserDisplayName", "")
  const [isBtnPressed, setIsBtnPressed] = React.useState(false)
  const timerRef = React.useRef<ReturnType<typeof setTimeout> | null>(null)
  const [localEditMode, setLocalEditMode] = React.useState(false)
  const editMode = props.editMode ?? localEditMode
  const setEditMode = props.onEditModeChange ?? setLocalEditMode
  const { t } = useTranslation(["common", "playground"])
  const { cancel, isSpeaking, speak } = useTTS()
  const uiMode = useUiModeStore((state) => state.mode)
  const [developerToolsEnabled] = useChatDeveloperTools()
  const isWebChat = props.messageView !== undefined
  const isProMode = isWebChat ? developerToolsEnabled : uiMode === "pro"
  const bubbleShapeClass = isAlignedView
    ? "rounded-xl border border-border px-4 py-3 w-full"
    : "shadow-sm rounded-3xl border max-w-[calc(100%-1.75rem)] px-4 py-3 rounded-br-lg"
  // A read-only Conversation bubble reads as the user's side of the chat
  // (userBubbleWidthClass); the edit form keeps the full width.
  const readBubbleShapeClass = isAlignedView
    ? bubbleShapeClass
    : `shadow-sm rounded-3xl border ${userBubbleWidthClass(isWebChat ? false : isProMode)} px-4 py-3 rounded-br-lg`
  const setReplyTarget = useStoreMessageOption((state) => state.setReplyTarget)
  const [actionsOpen, setActionsOpen] = React.useState(false)
  const actionTriggerRef = React.useRef<HTMLButtonElement>(null)
  const actionMenuRef = React.useRef<HTMLDivElement>(null)
  const actionMenuOpenRef = React.useRef(actionsOpen)
  actionMenuOpenRef.current = actionsOpen
  const actionMenuId = React.useId()
  const changeActionMenu = (open: boolean) => {
    const restoreFocus = !open && actionMenuRef.current?.contains(document.activeElement)
    setActionsOpen(open)
    if (restoreFocus) actionTriggerRef.current?.focus()
  }
  // Not an effect on actionsOpen: the popup mounts its content after that runs.
  const focusFirstAction = (open: boolean) => {
    const menu = actionMenuRef.current
    if (!open || !menu) return
    scheduleFocusFirstVisibleElement("button:not(:disabled)", menu, () =>
      actionMenuOpenRef.current && actionMenuRef.current === menu && menu.isConnected &&
      // Keep an action the reader already reached while the menu was opening.
      !menu.contains(document.activeElement))
  }
  const showInlineActions = !props.isProcessing && !editMode
  React.useEffect(() => {
    if (!showInlineActions) setActionsOpen(false)
  }, [showInlineActions])
  const replyId = props.messageId ?? props.serverMessageId ?? null
  const canReply =
    (isWebChat || isProMode) && Boolean(replyId) && !props.message_type?.startsWith("compare")
  const resolvedRole = props.role ?? (props.isBot ? "assistant" : "user")
  const isSystemMessage = resolvedRole === "system"
  const systemLabel = t("playground:systemPrompt", "System prompt")
  const buildReplyPreview = React.useCallback(
    (value: string) => {
      const collapsed = value.replace(/\s+/g, " ").trim()
      if (!collapsed) {
        return t("replyTargetFallback", "Message")
      }
      if (collapsed.length > 140) {
        return `${collapsed.slice(0, 137)}...`
      }
      return collapsed
    },
    [t]
  )

  React.useEffect(() => {
    return () => {
      if (timerRef.current) {
        clearTimeout(timerRef.current)
        timerRef.current = null
      }
    }
  }, [])

  const handleEditMessage = React.useCallback(
    (event: Event) => {
      const detail = (event as CustomEvent<{ messageId?: string }>).detail
      if (!detail?.messageId) return
      if (props.isBot) return
      const matches =
        detail.messageId === props.messageId ||
        detail.messageId === props.serverMessageId
      if (matches) {
        setEditMode(true)
      }
    },
    [props.isBot, props.messageId, props.serverMessageId, setEditMode]
  )

  React.useEffect(() => {
    if (typeof window === "undefined" || props.onEditModeChange) return

    window.addEventListener(EDIT_MESSAGE_EVENT, handleEditMessage)
    return () => {
      window.removeEventListener(EDIT_MESSAGE_EVENT, handleEditMessage)
    }
  }, [handleEditMessage, props.onEditModeChange])

  const messageTimestamp = React.useMemo(() => {
    const raw = props.createdAt
    if (!raw) return null
    const date =
      typeof raw === "number"
        ? new Date(raw)
        : new Date(Date.parse(String(raw)))
    if (Number.isNaN(date.getTime())) return null
    return date.toLocaleTimeString([], {
      hour: "numeric",
      minute: "2-digit"
    })
  }, [props.createdAt])

  const userTextClass = React.useMemo(
    () => buildChatTextClass(userTextColor, userTextFont, userTextSize),
    [userTextColor, userTextFont, userTextSize]
  )
  const bubbleToneClass = isSystemMessage
    ? "bg-warn/10 border-warn/30 border-dashed"
    : "border-border"
  const messageBubbleStyle = isSystemMessage
    ? undefined
    : ({
        backgroundColor: `rgb(var(--color-surface2) / ${CHAT_MESSAGE_OPACITY_ALPHA})`,
        ...USER_TURN_TINT_STYLE
      } as React.CSSProperties)

  const actionControls = (
    <div className="flex flex-wrap items-center gap-1">
      {props.isTTSEnabled && (
        <Tooltip title={t("tts")}>
          <IconButton
            ariaLabel={t("tts") as string}
            onClick={() => {
              if (isSpeaking) {
                cancel()
              } else {
                speak({
                  utterance: props.message,
                  saveClip: false
                })
              }
            }}
            className={`${actionButtonClass} h-11 w-11`}>
            {!isSpeaking ? (
              <PlayIcon className="w-3 h-3 text-text-subtle group-hover:text-text" />
            ) : (
              <Square className="w-3 h-3 text-danger group-hover:text-danger" />
            )}
          </IconButton>
        </Tooltip>
      )}
      {!props.hideCopy && (
        <Tooltip title={t("copyToClipboard")}>
          <IconButton
            ariaLabel={t("copyToClipboard") as string}
            onClick={() => {
              navigator.clipboard.writeText(props.message)
              setIsBtnPressed(true)
              if (timerRef.current) {
                clearTimeout(timerRef.current)
              }
              timerRef.current = setTimeout(() => {
                setIsBtnPressed(false)
              }, 2000)
            }}
            className={`${actionButtonClass} h-11 w-11`}>
            {!isBtnPressed ? (
              <CopyIcon className="w-3 h-3 text-text-subtle group-hover:text-text" />
            ) : (
              <CheckIcon className="w-3 h-3 text-success group-hover:text-success" />
            )}
          </IconButton>
        </Tooltip>
      )}
      {canReply && (
        <Tooltip title={t("reply", "Reply")}>
          <IconButton
            ariaLabel={t("reply", "Reply") as string}
            onClick={() => {
              if (!replyId) return
              setReplyTarget({
                id: replyId,
                preview: buildReplyPreview(props.message),
                name: props.name,
                isBot: props.isBot
              })
            }}
            className={`${actionButtonClass} h-11 w-11`}>
            <CornerUpLeft className="w-3 h-3 text-text-subtle group-hover:text-text" />
          </IconButton>
        </Tooltip>
      )}

      {!props.hideEditAndRegenerate && (
        <Tooltip title={t("edit")}>
          <IconButton
            onClick={() => setEditMode(true)}
            ariaLabel={t("edit") as string}
            className={`${actionButtonClass} h-11 w-11`}>
            <Pen className="w-3 h-3 text-text-subtle group-hover:text-text" />
          </IconButton>
        </Tooltip>
      )}
      {props.onRewindToHere && (
        <Tooltip
          title={t("playground:rewindToHere", "Rewind to here")}>
          <IconButton
            data-testid="user-message-rewind-button"
            onClick={props.onRewindToHere}
            ariaLabel={t("playground:rewindToHere", "Rewind to here") as string}
            className={`${actionButtonClass} h-11 w-11`}>
            <RotateCcw className="w-3 h-3 text-text-subtle group-hover:text-text" />
          </IconButton>
        </Tooltip>
      )}
      {props.onDelete && (
        <Tooltip title={t("delete", "Delete")}>
          <IconButton
            onClick={props.onDelete}
            ariaLabel={t("delete", "Delete") as string}
            className={`${actionButtonClass} h-11 w-11`}>
            <Trash2 className="w-3 h-3 text-danger group-hover:text-danger" />
          </IconButton>
        </Tooltip>
      )}
    </div>
  )

  return (
    <div
      role="article"
      aria-label={props.ariaLabel}
      tabIndex={-1}
      data-testid="chat-message"
      data-message-view={props.messageView}
      data-role={isSystemMessage ? "system" : "user"}
      data-index={props.currentMessageIndex}
      data-message-id={props.messageId}
      data-server-message-id={props.serverMessageId}
      className={`group gap-2 relative flex w-full max-w-5xl flex-col ${isAlignedView ? "items-start" : "items-end"} justify-center ${props.messageView ? "pb-4" : "pb-2"} md:px-4 text-text ${checkWideMode ? "max-w-none" : props.messageView === "transcript" ? "max-w-[72ch]" : ""}`}>
      {props.transcriptHeading && <h2 className="sr-only">{props.transcriptHeading}</h2>}
      <div className={`flex w-full flex-wrap items-center ${isAlignedView ? "justify-start" : "justify-end"} gap-2`}>
        <div className="flex flex-wrap items-center gap-2">
          {isSystemMessage ? (
            <Badge
              data-testid="playground-system-message-badge"
              variant="warning"
              size="sm"
              outline
            >
              {systemLabel}
            </Badge>
          ) : (
            <span className="text-caption font-semibold text-text">
              {userDisplayName.trim() || t("common:you", "You")}
            </span>
          )}
          {messageTimestamp && (
            <span className="text-xs text-text-muted">
              • {messageTimestamp}
            </span>
          )}
          {!editMode && props?.message_type && (
            <Badge
              data-testid="playground-message-type-badge"
              variant={getMessageTypeBadgeVariant(props.message_type)}
              size="sm"
              className="!m-0"
            >
              {t(
                `copilot.${props.message_type}`,
                formatMessageTypeFallback(props.message_type)
              )}
            </Badge>
          )}
        </div>
      </div>

      {props.savedOriginals}
      {props?.documents &&
        props?.documents.length > 0 &&
        props.documents.filter((d) => d.type === "file").length > 0 && (
          <div className="flex flex-wrap gap-2">
            {props.documents
              .filter((d) => d.type === "file")
              .map((doc, index) => (
                <DocumentFile
                  key={index}
                  document={{
                    filename: doc.filename!,
                    fileSize: doc.fileSize!
                  }}
                />
              ))}
          </div>
        )}

      {props?.documents &&
        props?.documents.length > 0 &&
        props.documents.filter((d) => d.type === "tab").length > 0 && (
          <div className="flex flex-wrap gap-2">
            {props.documents
              .filter((d) => d.type === "tab")
              .map((doc, index) => (
                <DocumentChip
                  key={index}
                  document={{
                    title: doc.title,
                    url: doc.url,
                    favIconUrl: doc.favIconUrl
                  }}
                />
              ))}
          </div>
        )}

      {!editMode && props?.message?.length > 0 && (
        <div
          dir="auto"
          data-is-not-editable={!editMode}
          data-message-body="true"
          data-message-id={props.messageId}
          data-message-role={isSystemMessage ? "system" : "user"}
          className={`message-bubble ${bubbleToneClass} ${readBubbleShapeClass} prose max-w-none dark:prose-invert break-words min-h-7 prose-p:opacity-95 prose-strong:opacity-100 ${userTextClass} ${
            props.message_type && !editMode ? "italic" : ""
          }`}
          style={messageBubbleStyle}>
          <HumanMessage message={props.message} nestHeadings={Boolean(props.transcriptHeading)} />
        </div>
      )}

      {!editMode && props.metadataExtra?.documentProcessing && (
        <DocumentProcessingTurn
          metadata={props.metadataExtra.documentProcessing}
        />
      )}

      {editMode && (
        <div
          dir="auto"
          className={`message-bubble w-full min-w-0 ${bubbleToneClass} ${bubbleShapeClass} prose max-w-none dark:prose-invert break-words min-h-7 prose-p:opacity-95 prose-strong:opacity-100 ${userTextClass} ${
            props.message_type && !editMode ? "italic" : ""
          }`}
          style={messageBubbleStyle}>
          <div className="w-full min-w-0">
            <EditMessageForm
              key={props.serverMessageId ?? props.messageId ?? `${props.role ?? props.isBot}:${props.currentMessageIndex}`}
              value={props.message}
              onSumbit={props.onEditFormSubmit}
              onClose={() => setEditMode(false)}
              isBot={props.isBot}
              saveDisabledReason={props.saveDisabledReason}
              saveAndSubmitDisabledReason={props.saveAndSubmitDisabledReason}
            />
          </div>
        </div>
      )}

      {props.images &&
        props.images.filter((img) => img.length > 0).length > 0 && (
          <div>
            {props.images
              .filter((image) => image.length > 0)
              .map((image, index) => (
                <ChatAttachmentImage
                  key={index}
                  src={image}
                  className="rounded-lg relative"
                />
              ))}
          </div>
        )}

      {(showInlineActions || (props.variants?.length ?? 0) > 1) && (
        <div className={`flex w-full flex-wrap items-center gap-2 ${isAlignedView ? "justify-start" : "justify-end"}`}>
          {(props.variants?.length ?? 0) > 1 && (
            <div
              data-testid="user-message-variant-pager"
              className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-1 py-0.5 text-xs text-text-muted tabular-nums"
            >
              <button
                type="button"
                data-testid="user-message-variant-prev"
                disabled={
                  !props.onSwipePrev ||
                  (props.activeVariantIndex ?? (props.variants!.length - 1)) <= 0
                }
                onClick={props.onSwipePrev}
                aria-label={t("playground:branch.previousVariant", "Previous branch") as string}
                className="inline-flex h-7 w-7 items-center justify-center rounded hover:bg-surface2 hover:text-text disabled:cursor-not-allowed disabled:opacity-40 focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                <ChevronLeft className="size-3.5" aria-hidden="true" />
              </button>
              <span className="px-1 text-[11px] font-medium">
                {(props.activeVariantIndex ?? props.variants!.length - 1) + 1} /{" "}
                {props.variants!.length}
              </span>
              <button
                type="button"
                data-testid="user-message-variant-next"
                disabled={
                  !props.onSwipeNext ||
                  (props.activeVariantIndex ?? (props.variants!.length - 1)) >=
                    props.variants!.length - 1
                }
                onClick={props.onSwipeNext}
                aria-label={t("playground:branch.nextVariant", "Next branch") as string}
                className="inline-flex h-7 w-7 items-center justify-center rounded hover:bg-surface2 hover:text-text disabled:cursor-not-allowed disabled:opacity-40 focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                <ChevronRight className="size-3.5" aria-hidden="true" />
              </button>
            </div>
          )}
          {showInlineActions && (isProMode || props.messageView === "research" ? actionControls : (
            <Popover
              open={actionsOpen}
              afterOpenChange={focusFirstAction}
              onOpenChange={changeActionMenu}
              trigger="click"
              placement="bottomRight"
              content={
                <div
                  id={actionMenuId}
                  ref={actionMenuRef}
                  onClick={() => changeActionMenu(false)}
                  onKeyDown={event => {
                    if (event.key !== "Escape") return
                    event.preventDefault()
                    event.stopPropagation()
                    changeActionMenu(false)
                  }}>
                  {actionControls}
                </div>
              }>
              <IconButton
                ref={actionTriggerRef}
                ariaLabel={t("moreActions", "More actions") as string}
                ariaExpanded={actionsOpen}
                ariaControls={actionsOpen ? actionMenuId : undefined}
                className={`${actionButtonClass} h-11 w-11`}>
                <MoreHorizontal className="h-3 w-3" />
              </IconButton>
            </Popover>
          ))}
        </div>
      )}

    </div>
  )
}
