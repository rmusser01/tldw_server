import type { ChatMessageView } from "@/services/settings/ui-settings"
import React from "react"
import { scheduleFocusFirstVisibleElement } from "@/utils/focus-return"
import { dismissMenuOnKeyDown, moveMenuFocus } from "@/utils/menu-keyboard"
import type { TFunction } from "i18next"
import { Popover, Tooltip } from "antd"
import {
  BookOpenText,
  CheckIcon,
  ChevronLeft,
  ChevronRight,
  CopyIcon,
  Eraser,
  GitBranchIcon,
  InfoIcon,
  Languages,
  Layers,
  Lightbulb,
  ListCollapse,
  MoreHorizontal,
  Pen,
  PlayCircle,
  Pin,
  PinOff,
  RotateCcw,
  Shrink,
  Square,
  StickyNote,
  FileText,
  UserPen,
  VenetianMask,
  Volume2Icon,
  CornerUpLeft,
  Trash2
} from "lucide-react"
import { IconButton } from "../IconButton"
import { CopyStatus, useCopyFailedHint } from "../CopyStatus"
import { GenerationInfo } from "./GenerationInfo"
import { FeedbackButtons } from "@/components/Sidepanel/Chat/FeedbackButtons"
import type { FeedbackThumb } from "@/store/feedback"
import type { GenerationInfo as GenerationInfoType } from "./types"
import type { MessageSteeringMode } from "@/types/message-steering"
import type { QuickMessageAction } from "./quick-message-actions"

/** Every focusable kind of menu item; the first one takes focus on open. */
const MENU_ITEMS = "[role='menuitem']:not(:disabled), [role='menuitemcheckbox']:not(:disabled)"

const ACTION_BUTTON_CLASS =
  "flex items-center justify-center rounded-full border border-border bg-surface2 text-text-muted hover:bg-surface hover:text-text transition-colors duration-200 focus:outline-none focus:ring-2 focus:ring-focus min-w-[44px] min-h-[44px]"

const ActionButtonWithLabel: React.FC<{
  icon: React.ReactNode
  label: string
  showLabel?: boolean
  className?: string
}> = ({ icon, label, showLabel = false, className = "" }) => (
  <span className={`inline-flex items-center gap-1 ${className}`}>
    {icon}
    {showLabel && (
      <span className="text-label text-text-subtle">{label}</span>
    )}
  </span>
)

/** Overflow menu item for secondary actions */
const OverflowMenuItem: React.FC<{
  icon: React.ReactNode
  label: string
  onClick?: () => void
  disabled?: boolean
  /** Shown under a disabled item so the user knows why it is unavailable. */
  disabledReason?: string | null
  danger?: boolean
  active?: boolean
  /** Makes the item a toggle (menuitemcheckbox) in this state. */
  checked?: boolean
}> = ({ icon, label, onClick, disabled, disabledReason, danger, active, checked }) => {
  const reasonId = React.useId()
  const reason = disabled && disabledReason ? disabledReason : null
  return (
    <>
      <button
        type="button"
        role={checked === undefined ? "menuitem" : "menuitemcheckbox"}
        aria-checked={checked}
        // Roving focus: the arrow keys move between items and Tab leaves.
        tabIndex={-1}
        onClick={(event) => {
          // A disabled item stays focusable, so its reason is read, but does
          // nothing and leaves the menu open.
          if (disabled) {
            event.stopPropagation()
            return
          }
          onClick?.()
        }}
        aria-disabled={disabled || undefined}
        aria-describedby={reason ? reasonId : undefined}
        title={reason ?? undefined}
        className={`flex min-h-[44px] min-w-[44px] w-full items-center gap-2 rounded-md px-3 py-2 text-xs transition hover:bg-surface2 aria-disabled:cursor-not-allowed aria-disabled:opacity-50 ${
          danger
            ? "text-danger hover:text-danger"
            : active
              ? "bg-primary/10 text-primaryStrong hover:bg-primary/10 hover:text-primaryStrong"
              : "text-text hover:text-text"
        }`}
      >
        <span className="flex h-4 w-4 items-center justify-center text-text-subtle">{icon}</span>
        <span>{label}</span>
      </button>
      {reason ? (
        <p
          id={reasonId}
          // Read as the item's description, not as a child of the menu.
          role="none"
          className="-mt-1 max-w-[240px] px-3 pb-2 pl-9 text-caption leading-snug text-text-muted"
        >
          {reason}
        </p>
      ) : null}
    </>
  )
}

/** Thin divider between groups of overflow actions. */
const OverflowMenuDivider: React.FC = () => (
  <div role="separator" className="my-1 h-px bg-border" />
)

/** Joins non-empty groups of overflow actions with dividers. */
const joinOverflowGroups = (groups: React.ReactNode[][]): React.ReactNode[] =>
  groups
    .filter((group) => group.length > 0)
    .flatMap((group, index) =>
      index === 0
        ? group
        : [<OverflowMenuDivider key={`divider-${index}`} />, ...group]
    )

type MessageActionsBarProps = {
  messageView?: ChatMessageView
  t: TFunction
  isProMode: boolean
  isBot: boolean
  showVariantPager: boolean
  resolvedVariantIndex: number
  variantCount: number
  canSwipePrev: boolean
  canSwipeNext: boolean
  onSwipePrev?: () => void
  onSwipeNext?: () => void
  actionRowVisibility: string
  isTtsEnabled?: boolean
  ttsDisabledReason?: string | null
  ttsActionDisabled?: boolean
  isSpeaking: boolean
  onToggleTts: () => void
  hideCopy?: boolean
  copyPressed: boolean
  /** The last copy failed; the bar says so and keeps the copy icon. */
  copyFailed?: boolean
  /** Changes on every copy, so a repeated result is announced again. */
  copyAttempt?: number
  onCopy: () => void | Promise<void>
  canReply: boolean
  onReply: () => void
  canSaveToWorkspaceNotes?: boolean
  onSaveToWorkspaceNotes?: () => void
  canSaveToNotes: boolean
  /** Why Save to Notes can't be offered here; shows the item disabled with it (XP-01). */
  saveToNotesUnavailableReason?: string | null
  canSaveToFlashcards: boolean
  canGenerateDocument: boolean
  onGenerateDocument: () => void
  onSaveKnowledge: (makeFlashcard: boolean) => void
  savingKnowledge: "note" | "flashcard" | null
  generationInfo?: GenerationInfoType
  isLastMessage: boolean
  hideEditAndRegenerate?: boolean
  onRegenerate: () => void
  regenerateDisabledReason?: string | null
  onNewBranch?: () => void
  onGuidedRewrite?: () => void
  temporaryChat?: boolean
  hideContinue?: boolean
  onContinue?: () => void
  onRunSteeredContinue?: (
    mode: Exclude<MessageSteeringMode, "none">
  ) => void
  messageSteeringMode?: MessageSteeringMode
  onMessageSteeringModeChange?: (mode: MessageSteeringMode) => void
  messageSteeringForceNarrate?: boolean
  onMessageSteeringForceNarrateChange?: (enabled: boolean) => void
  onClearMessageSteering?: () => void
  onEdit: () => void
  editMode: boolean
  showFeedbackControls: boolean
  feedbackSelected?: FeedbackThumb
  feedbackDisabled: boolean
  feedbackDisabledReason: string
  isFeedbackSubmitting: boolean
  showThanks: boolean
  onThumbUp: () => void
  onThumbDown: () => void
  onOpenDetails: () => void
  onDelete?: () => void
  canPin?: boolean
  isPinned?: boolean
  onTogglePinned?: () => void
  onQuickMessageAction?: (action: QuickMessageAction) => void
}

export function MessageActionsBar({
  messageView,
  t,
  isProMode,
  isBot,
  showVariantPager,
  resolvedVariantIndex,
  variantCount,
  canSwipePrev,
  canSwipeNext,
  onSwipePrev,
  onSwipeNext,
  actionRowVisibility,
  isTtsEnabled,
  ttsDisabledReason,
  ttsActionDisabled = false,
  isSpeaking,
  onToggleTts,
  hideCopy,
  copyPressed,
  copyFailed = false,
  copyAttempt,
  onCopy,
  canReply,
  onReply,
  canSaveToWorkspaceNotes = false,
  onSaveToWorkspaceNotes,
  canSaveToNotes,
  saveToNotesUnavailableReason = null,
  canSaveToFlashcards,
  canGenerateDocument,
  onGenerateDocument,
  onSaveKnowledge,
  savingKnowledge,
  generationInfo,
  isLastMessage,
  hideEditAndRegenerate,
  onRegenerate,
  regenerateDisabledReason,
  onNewBranch,
  onGuidedRewrite,
  temporaryChat,
  hideContinue,
  onContinue,
  onRunSteeredContinue,
  messageSteeringMode = "none",
  onMessageSteeringModeChange,
  messageSteeringForceNarrate = false,
  onMessageSteeringForceNarrateChange,
  onClearMessageSteering,
  onEdit,
  editMode,
  showFeedbackControls,
  feedbackSelected,
  feedbackDisabled,
  feedbackDisabledReason,
  isFeedbackSubmitting,
  showThanks,
  onThumbUp,
  onThumbDown,
  onOpenDetails,
  onDelete,
  canPin,
  isPinned,
  onTogglePinned,
  onQuickMessageAction
}: MessageActionsBarProps) {
  const actionButtonClass = `${messageView ? "inline-flex min-h-11 min-w-11 items-center justify-center rounded-md text-text-muted hover:bg-surface2 hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus transition-colors duration-200" : ACTION_BUTTON_CLASS} ${
    isProMode ? "h-11 px-3" : "h-11 w-11"
  }`

  const [overflowOpen, setOverflowOpen] = React.useState(false)
  const actionTriggerRef = React.useRef<HTMLButtonElement>(null)
  const actionMenuRef = React.useRef<HTMLDivElement>(null)
  const actionMenuOpenRef = React.useRef(overflowOpen)
  actionMenuOpenRef.current = overflowOpen
  const actionMenuId = React.useId()
  const changeActionMenu = (open: boolean) => {
    const restoreFocus = !open && actionMenuRef.current?.contains(document.activeElement)
    setOverflowOpen(open)
    if (restoreFocus) actionTriggerRef.current?.focus()
  }
  // Not an effect on overflowOpen: the popup mounts its content after that runs.
  const focusFirstAction = (open: boolean) => {
    const menu = actionMenuRef.current
    if (!open || !menu) return
    scheduleFocusFirstVisibleElement(MENU_ITEMS, menu, () =>
      actionMenuOpenRef.current && actionMenuRef.current === menu && menu.isConnected &&
      // Keep an action the reader already reached while the menu was opening.
      !menu.contains(document.activeElement))
  }
  const showLeftFeedback = !editMode && showFeedbackControls
  const copyFailedHint = useCopyFailedHint()

  // Build overflow menu items, grouped: reuse · role-play steering ·
  // transform · listen/feedback/pin · delete, with dividers between groups.
  const overflowItems = React.useMemo(() => {
    const reuse: React.ReactNode[] = []
    const steering: React.ReactNode[] = []
    const transform: React.ReactNode[] = []
    const other: React.ReactNode[] = []
    const danger: React.ReactNode[] = []
    if (canReply) {
      reuse.push(
        <OverflowMenuItem
          key="reply"
          icon={<CornerUpLeft className="w-3.5 h-3.5" />}
          label={t("common:reply", "Reply")}
          onClick={onReply}
        />
      )
    }
    if (isBot && onGuidedRewrite) {
      transform.push(
        <OverflowMenuItem
          key="guided-rewrite"
          icon={<Pen className="w-3.5 h-3.5" />}
          label={t("playground:actions.guidedRewrite", "Guided rewrite")}
          onClick={onGuidedRewrite}
        />
      )
    }
    if (isBot && onNewBranch) {
      reuse.push(
        <OverflowMenuItem
          key="branch"
          icon={<GitBranchIcon className="w-3.5 h-3.5" />}
          label={t("newBranch", "New Branch")}
          onClick={onNewBranch}
        />
      )
    }
    if (isBot && !hideContinue && isLastMessage && onContinue) {
      reuse.push(
        <OverflowMenuItem
          key="continue"
          icon={<PlayCircle className="w-3.5 h-3.5" />}
          label={t("continue", "Continue")}
          onClick={onContinue}
        />
      )
    }
    // Role-play steering is offered only when the chat passes its handlers,
    // which it does for character / role-play chats.
    const canControlMessageSteering =
      isBot &&
      isLastMessage &&
      onMessageSteeringModeChange &&
      onMessageSteeringForceNarrateChange
    if (canControlMessageSteering) {
      steering.push(
        <OverflowMenuItem
          key="steer-continue"
          icon={<UserPen className="w-3.5 h-3.5" />}
          label={
            t("playground:composer.steering.continue", "Continue as user") as string
          }
          onClick={() => {
            if (onRunSteeredContinue) {
              onRunSteeredContinue("continue_as_user")
              return
            }
            onMessageSteeringModeChange(
              messageSteeringMode === "continue_as_user"
                ? "none"
                : "continue_as_user"
            )
          }}
          active={messageSteeringMode === "continue_as_user"}
          checked={onRunSteeredContinue ? undefined : messageSteeringMode === "continue_as_user"}
        />
      )
      steering.push(
        <OverflowMenuItem
          key="steer-impersonate"
          icon={<VenetianMask className="w-3.5 h-3.5" />}
          label={
            t("playground:composer.steering.impersonate", "Impersonate user") as string
          }
          onClick={() => {
            if (onRunSteeredContinue) {
              onRunSteeredContinue("impersonate_user")
              return
            }
            onMessageSteeringModeChange(
              messageSteeringMode === "impersonate_user"
                ? "none"
                : "impersonate_user"
            )
          }}
          active={messageSteeringMode === "impersonate_user"}
          checked={onRunSteeredContinue ? undefined : messageSteeringMode === "impersonate_user"}
        />
      )
      steering.push(
        <OverflowMenuItem
          key="steer-narrate"
          icon={<BookOpenText className="w-3.5 h-3.5" />}
          label={t("playground:composer.steering.narrate", "Force narrate") as string}
          onClick={() =>
            onMessageSteeringForceNarrateChange(!messageSteeringForceNarrate)
          }
          active={messageSteeringForceNarrate}
          checked={Boolean(messageSteeringForceNarrate)}
        />
      )
      const steeringActive =
        messageSteeringMode !== "none" || messageSteeringForceNarrate
      if (steeringActive && onClearMessageSteering) {
        steering.push(
          <OverflowMenuItem
            key="steer-clear"
            icon={<Eraser className="w-3.5 h-3.5" />}
            label={t("common:clear", "Clear") as string}
            onClick={onClearMessageSteering}
          />
        )
      }
    }
    if (canSaveToWorkspaceNotes && onSaveToWorkspaceNotes) {
      reuse.push(
        <OverflowMenuItem
          key="save-workspace-note"
          icon={<StickyNote className="w-3.5 h-3.5" />}
          label={t("saveToNotes", "Save to Notes")}
          onClick={onSaveToWorkspaceNotes}
        />
      )
    } else if (isBot && canSaveToNotes) {
      reuse.push(
        <OverflowMenuItem
          key="save-note"
          icon={<StickyNote className="w-3.5 h-3.5" />}
          label={t("saveToNotes", "Save to Notes")}
          onClick={() => onSaveKnowledge(false)}
          disabled={savingKnowledge !== null}
        />
      )
    } else if (isBot && saveToNotesUnavailableReason) {
      reuse.push(
        <OverflowMenuItem
          key="save-note"
          icon={<StickyNote className="w-3.5 h-3.5" />}
          label={t("saveToNotes", "Save to Notes")}
          disabled
          disabledReason={saveToNotesUnavailableReason}
        />
      )
    }
    if (isBot && canSaveToFlashcards) {
      reuse.push(
        <OverflowMenuItem
          key="save-flashcard"
          icon={<Layers className="w-3.5 h-3.5" />}
          label={t("saveToFlashcards", "Save to Flashcards")}
          onClick={() => onSaveKnowledge(true)}
          disabled={savingKnowledge !== null}
        />
      )
    }
    if (isBot && canGenerateDocument) {
      reuse.push(
        <OverflowMenuItem
          key="generate-doc"
          icon={<FileText className="w-3.5 h-3.5" />}
          label={t("generateDocument", "Generate document")}
          onClick={onGenerateDocument}
        />
      )
    }
    if (isBot && onQuickMessageAction) {
      transform.push(
        <OverflowMenuItem
          key="quick-summarize"
          icon={<ListCollapse className="w-3.5 h-3.5" />}
          label={t("playground:actions.quickSummarize", "Summarize this")}
          onClick={() => onQuickMessageAction("summarize")}
        />
      )
      transform.push(
        <OverflowMenuItem
          key="quick-translate"
          icon={<Languages className="w-3.5 h-3.5" />}
          label={t("playground:actions.quickTranslate", "Translate this")}
          onClick={() => onQuickMessageAction("translate")}
        />
      )
      transform.push(
        <OverflowMenuItem
          key="quick-shorten"
          icon={<Shrink className="w-3.5 h-3.5" />}
          label={t("playground:actions.quickShorten", "Make this shorter")}
          onClick={() => onQuickMessageAction("shorten")}
        />
      )
      transform.push(
        <OverflowMenuItem
          key="quick-explain"
          icon={<Lightbulb className="w-3.5 h-3.5" />}
          label={t("playground:actions.quickExplain", "Explain this")}
          onClick={() => onQuickMessageAction("explain")}
        />
      )
    }
    if (isBot && isTtsEnabled) {
      other.push(
        <OverflowMenuItem
          key="tts"
          icon={
            !isSpeaking ? (
              <Volume2Icon className="w-3.5 h-3.5" />
            ) : (
              <Square className="w-3.5 h-3.5 text-danger" />
            )
          }
          label={isSpeaking ? t("ttsStop", "Stop TTS") : t("tts", "Read Aloud")}
          onClick={onToggleTts}
          disabled={ttsActionDisabled}
          disabledReason={ttsDisabledReason}
        />
      )
    }
    if (onDelete) {
      danger.push(
        <OverflowMenuItem
          key="delete"
          icon={<Trash2 className="w-3.5 h-3.5" />}
          label={t("common:delete", "Delete")}
          onClick={onDelete}
          danger
        />
      )
    }
    if (canPin && onTogglePinned) {
      other.push(
        <OverflowMenuItem
          key="pin-toggle"
          icon={
            isPinned ? (
              <PinOff className="w-3.5 h-3.5" />
            ) : (
              <Pin className="w-3.5 h-3.5" />
            )
          }
          label={
            isPinned
              ? t("common:unpin", "Unpin")
              : t("common:pin", "Pin")
          }
          onClick={onTogglePinned}
        />
      )
    }
    return joinOverflowGroups([reuse, steering, transform, other, danger])
  }, [
    canReply, onReply, isBot, onNewBranch, onGuidedRewrite, temporaryChat,
    hideContinue, isLastMessage, onContinue, onRunSteeredContinue,
    canSaveToWorkspaceNotes, onSaveToWorkspaceNotes, canSaveToNotes, saveToNotesUnavailableReason,
    messageSteeringMode, onMessageSteeringModeChange,
    messageSteeringForceNarrate, onMessageSteeringForceNarrateChange,
    onClearMessageSteering,
    canSaveToFlashcards, canGenerateDocument, onGenerateDocument,
    onSaveKnowledge, savingKnowledge, isTtsEnabled, ttsActionDisabled,
    ttsDisabledReason, isSpeaking, onToggleTts, onDelete, canPin, isPinned, onTogglePinned,
    onQuickMessageAction, t
  ])

  return (
    <div
      className={`${messageView ? "order-20" : ""} flex w-full flex-wrap items-start gap-2 ${
        showLeftFeedback ? "justify-between" : messageView ? "justify-start" : "justify-end"
      }`}>
      {showLeftFeedback && (
        <FeedbackButtons
          compact
          selected={feedbackSelected}
          disabled={feedbackDisabled}
          disabledReason={feedbackDisabledReason}
          isSubmitting={isFeedbackSubmitting}
          onThumbUp={onThumbUp}
          onThumbDown={onThumbDown}
          onOpenDetails={onOpenDetails}
          showThanks={showThanks}
          className="mr-auto"
        />
      )}

      <div className={`flex min-w-0 flex-wrap items-center gap-1 ${messageView && !showLeftFeedback ? "justify-start" : "ml-auto justify-end"}`}>
        {/* Variant pager */}
        {showVariantPager && (
          <div className="inline-flex items-center gap-1 rounded-full border border-border bg-surface2 px-1.5 py-0.5 text-xs text-text-muted">
            <button
              type="button"
              data-testid="variant-prev-button"
              aria-label={t("playground:actions.previousVariant", "Previous response") as string}
              title={t("playground:actions.previousVariant", "Previous response") as string}
              onClick={() => canSwipePrev && onSwipePrev?.()}
              disabled={!canSwipePrev}
              className={`flex min-h-[44px] min-w-[44px] items-center justify-center rounded-full transition-colors ${
                canSwipePrev ? "text-text-subtle hover:text-text" : "text-text-muted/50"
              }`}
            >
              <ChevronLeft className="h-3 w-3" />
            </button>
            <span
              data-testid="variant-count-label"
              className="tabular-nums text-caption"
            >
              {`${resolvedVariantIndex + 1} of ${variantCount}`}
            </span>
            <button
              type="button"
              data-testid="variant-next-button"
              aria-label={t("playground:actions.nextVariant", "Next response") as string}
              title={t("playground:actions.nextVariant", "Next response") as string}
              onClick={() => canSwipeNext && onSwipeNext?.()}
              disabled={!canSwipeNext}
              className={`flex min-h-[44px] min-w-[44px] items-center justify-center rounded-full transition-colors ${
                canSwipeNext ? "text-text-subtle hover:text-text" : "text-text-muted/50"
              }`}
            >
              <ChevronRight className="h-3 w-3" />
            </button>
          </div>
        )}

        {/* Primary actions (persistent on the last assistant, hover-revealed on older rows) */}
        <div className={`${actionRowVisibility} flex-wrap items-center gap-2`}>
          <div className="flex flex-wrap items-center gap-1">
            {/* Primary actions: Copy, Edit, Regenerate */}
            {!hideCopy && (
              <Tooltip title={copyFailed ? copyFailedHint : t("copyToClipboard")}>
                <IconButton
                  ariaLabel={t("copyToClipboard") as string}
                  onClick={() => { void onCopy() }}
                  className={actionButtonClass}
                >
                  <ActionButtonWithLabel
                    icon={
                      !copyPressed ? (
                        <CopyIcon className="w-3 h-3 text-text-subtle group-hover:text-text" />
                      ) : (
                        <CheckIcon className="w-3 h-3 text-success group-hover:text-success" />
                      )
                    }
                    label={t("copyShort", "Copy")}
                    showLabel={isProMode}
                  />
                </IconButton>
              </Tooltip>
            )}
            {!hideCopy && <CopyStatus status={copyFailed ? "failed" : copyPressed ? "copied" : "idle"} attempt={copyAttempt} />}
            {!hideEditAndRegenerate && (
              <Tooltip title={t("edit")}>
                <IconButton
                  onClick={onEdit}
                  ariaLabel={t("edit") as string}
                  className={actionButtonClass}
                >
                  <ActionButtonWithLabel
                    icon={<Pen className="w-3 h-3 text-text-subtle group-hover:text-text" />}
                    label={t("edit", "Edit")}
                    showLabel={isProMode}
                  />
                </IconButton>
              </Tooltip>
            )}
            {isBot && !hideEditAndRegenerate && isLastMessage && (
              <Tooltip title={regenerateDisabledReason || t("regenerate")}>
                <IconButton
                  ariaLabel={t("regenerate") as string}
                  disabled={Boolean(regenerateDisabledReason)}
                  title={regenerateDisabledReason || undefined}
                  onClick={onRegenerate}
                  className={actionButtonClass}
                >
                  <ActionButtonWithLabel
                    icon={<RotateCcw className="w-3 h-3 text-text-subtle group-hover:text-text" />}
                    label={t("regenShort", "Redo")}
                    showLabel={isProMode}
                  />
                </IconButton>
              </Tooltip>
            )}

            {/* Generation info (stays inline) */}
            {isBot && generationInfo && (
              <Popover
                content={<GenerationInfo generationInfo={generationInfo} />}
                title={t("generationInfo")}
                // Keyboard users open it too (AX-02). Not "click": a click
                // would close what the hover or the click's own focus opened.
                trigger={["hover", "focus"]}
              >
                <IconButton
                  ariaLabel={t("generationInfo") as string}
                  className={actionButtonClass}
                >
                  <ActionButtonWithLabel
                    icon={<InfoIcon className="w-3 h-3 text-text-subtle group-hover:text-text" />}
                    label={t("infoShort", "Info")}
                    showLabel={isProMode}
                  />
                </IconButton>
              </Popover>
            )}
          </div>
        </div>

        {/* Overflow menu for secondary actions */}
        {overflowItems.length > 0 && (
          <Popover
            open={overflowOpen}
            afterOpenChange={focusFirstAction}
            onOpenChange={changeActionMenu}
            trigger="click"
            placement="bottomRight"
            content={
              <div
                id={actionMenuId}
                ref={actionMenuRef}
                role="menu"
                aria-label={t("common:moreActions", "More actions") as string}
                className="flex min-w-[180px] flex-col py-1"
                onClick={() => changeActionMenu(false)}
                onBlur={event => {
                  // Focus left the menu: close it. Clicking the trigger
                  // toggles it itself; focus lost to nowhere returns to it.
                  const next = event.relatedTarget
                  if (next && (event.currentTarget.contains(next) || next === actionTriggerRef.current)) return
                  changeActionMenu(false)
                  if (!next) actionTriggerRef.current?.focus()
                }}
                onKeyDown={event => {
                  // Arrow, Home and End move between actions (AX-02).
                  if (moveMenuFocus(event.currentTarget, event.key)) {
                    event.preventDefault()
                    return
                  }
                  dismissMenuOnKeyDown(event, () => changeActionMenu(false))
                }}>
                {overflowItems}
              </div>
            }
          >
            <IconButton
              ref={actionTriggerRef}
              ariaLabel={t("common:moreActions", "More actions") as string}
              hasPopup="menu"
              ariaExpanded={overflowOpen}
              ariaControls={overflowOpen ? actionMenuId : undefined}
              className={actionButtonClass}
            >
              <MoreHorizontal className="w-3 h-3 text-text-subtle group-hover:text-text" />
            </IconButton>
          </Popover>
        )}
      </div>
    </div>
  )
}
