import React from "react"
import {
  Button,
  Checkbox,
  Dropdown,
  Popover,
  Space,
  Tooltip
} from "antd"
import {
  BookOpen,
  ChevronDown,
  ListChecks,
  PaperclipIcon,
  StopCircleIcon,
  Settings2
} from "lucide-react"
import { Button as TldwButton } from "@/components/Common/Button"
import { COMPOSER_TOOLBAR_TOKENS } from "@/components/Chat/composer/composer-toolbar-tokens"
import type { KnowledgeTab } from "@/components/Knowledge"

// ---------------------------------------------------------------------------
// Attachment button props
// ---------------------------------------------------------------------------

export interface PlaygroundAttachmentButtonProps {
  isProMode: boolean
  chatMode: string
  onImageUpload: () => void
  onDocumentUpload: () => void
  onOpenKnowledgePanel: (tab: KnowledgeTab) => void
  /** Opens the message-only saved-prompt picker. */
  onInsertSavedPrompt?: () => void
  /** Opens the recipe builder; Improve, its other home, is hidden on an empty draft. */
  onBuildFromRecipe?: () => void
  attachmentMenuOpen: boolean
  onAttachmentMenuChange: (open: boolean) => void
  t: (key: string, defaultValue?: string, options?: any) => any
}

export const PlaygroundAttachmentButton: React.FC<PlaygroundAttachmentButtonProps> =
  React.memo(function PlaygroundAttachmentButton(props) {
    const {
      isProMode,
      chatMode,
      onImageUpload,
      onDocumentUpload,
      onOpenKnowledgePanel,
      onInsertSavedPrompt,
      onBuildFromRecipe,
      attachmentMenuOpen,
      onAttachmentMenuChange,
      t
    } = props

    const imageAttachmentDisabled =
      chatMode === "rag"
        ? t(
            "playground:attachments.imageDisabledBody",
            "Images can't be attached while answers come from Search & Context. Type /search to turn that off."
          )
        : null

    const menuContent = (
      <div className="flex w-56 flex-col gap-1 p-1">
        <button
          type="button"
          onClick={onDocumentUpload}
          title={t("tooltip.uploadDocuments") as string}
          className="flex w-full items-center justify-between rounded-md px-2 py-1.5 text-sm text-text transition hover:bg-surface2"
        >
          <span className="flex flex-col items-start">
            <span>
              {t("playground:actions.attachDocument", "Attach document")}
            </span>
            <span className="text-[10px] text-text-muted">
              {t(
                "playground:actions.attachDocumentHint",
                "PDF/DOCX/TXT/CSV/MD"
              )}
            </span>
          </span>
          <PaperclipIcon className="h-4 w-4" />
        </button>
        {onInsertSavedPrompt ? (
          <button
            type="button"
            onClick={onInsertSavedPrompt}
            className="flex w-full items-center justify-between rounded-md px-2 py-1.5 text-sm text-text transition hover:bg-surface2"
          >
            <span className="flex flex-col items-start">
              <span>
                {t("playground:actions.insertSavedPrompt", "Insert saved prompt…")}
              </span>
              <span className="text-[10px] text-text-muted">
                {t("playground:actions.insertSavedPromptHint", "/prompt")}
              </span>
            </span>
            <BookOpen className="h-4 w-4" aria-hidden="true" />
          </button>
        ) : null}
        {onBuildFromRecipe ? (
          <button
            type="button"
            onClick={onBuildFromRecipe}
            className="flex w-full items-center justify-between rounded-md px-2 py-1.5 text-sm text-text transition hover:bg-surface2"
          >
            <span>{t("playground:actions.buildFromRecipe", "Build from recipe…")}</span>
            <ListChecks className="h-4 w-4" aria-hidden="true" />
          </button>
        ) : null}
        <div className="border-t border-border my-1" />
        <button
          type="button"
          onClick={() => onOpenKnowledgePanel("context")}
          className="flex w-full items-center justify-between rounded-md px-2 py-1.5 text-sm text-text transition hover:bg-surface2"
        >
          <span>
            {t(
              "playground:attachments.manageContext",
              "Manage in Search & Context"
            )}
          </span>
          <Settings2 className="h-4 w-4" />
        </button>
      </div>
    )

    // Toolbar size tokens: 32px desktop, 44px touch (decision [3]).
    const attachControlClass = `${
      isProMode
        ? COMPOSER_TOOLBAR_TOKENS.textControl
        : COMPOSER_TOOLBAR_TOKENS.iconButton
    } border border-border bg-transparent text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50`

    return (
      <div className="inline-flex items-center">
        <Tooltip title={imageAttachmentDisabled || undefined}>
          <span>
            <button
              type="button"
              aria-label={
                t(
                  "playground:actions.attachImage",
                  "Attach image"
                ) as string
              }
              title={
                t(
                  "playground:actions.attachImage",
                  "Attach image"
                ) as string
              }
              disabled={chatMode === "rag"}
              data-testid="attachment-button"
              onClick={onImageUpload}
              className={`${attachControlClass} rounded-r-none`}
            >
              <PaperclipIcon className="h-4 w-4" aria-hidden="true" />
              <span className="sr-only">
                {t("playground:actions.attachImage", "Attach image")}
              </span>
            </button>
          </span>
        </Tooltip>
        <Popover
          trigger="click"
          placement="topRight"
          content={menuContent}
          classNames={{ root: "playground-attachment-menu" }}
          open={attachmentMenuOpen}
          onOpenChange={onAttachmentMenuChange}
        >
          <button
            type="button"
            aria-haspopup="menu"
            aria-expanded={attachmentMenuOpen}
            aria-label={
              t(
                "playground:actions.attachMore",
                "More attachments"
              ) as string
            }
            title={
              t(
                "playground:actions.attachMore",
                "More attachments"
              ) as string
            }
            className={`${COMPOSER_TOOLBAR_TOKENS.iconButton} -ml-px rounded-l-none border border-border bg-transparent text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus`}
          >
            <ChevronDown className="h-4 w-4" aria-hidden="true" />
          </button>
        </Popover>
      </div>
    )
  })

// ---------------------------------------------------------------------------
// Send control props
// ---------------------------------------------------------------------------

export type PlaygroundSendBlocker = {
  active: boolean
  disabled?: boolean
  title: string
  actionLabel: string
  onAction: () => void
}

export interface PlaygroundSendControlProps {
  isProMode: boolean
  isMobileViewport: boolean
  isSending: boolean
  isPreparingDocuments?: boolean
  /** A fresh chat's history selection is not idle yet (CS-01, #3106). */
  isHistorySelectionPending?: boolean
  isConnectionReady: boolean
  sendWhenEnter: boolean
  onSendWhenEnterChange: (checked: boolean) => void
  sendLabel: string
  compareNeedsMoreModels: boolean
  onStopStreaming: () => void
  onStopListening: () => void
  onSubmitForm: () => void
  submitDisabledReason?: string | null
  characterChatSendBlocker?: PlaygroundSendBlocker | null
  /** False while there is nothing to send; Send is dimmed then (CC-07). */
  hasDraftContent?: boolean
  /** The first server check is still running and nothing has failed yet (CC-03). */
  connectionPending?: boolean

  // Send menu
  sendMenuOpen: boolean
  onSendMenuChange: (open: boolean) => void

  // Horizon 3 active agent run delivery mode (Steer / Redirect / Queue + Stop)
  agentRunActive?: boolean
  agentSendMode?: "steer" | "redirect" | "queue"
  onAgentSendModeChange?: (mode: "steer" | "redirect" | "queue") => void
  onAgentSteer?: () => void
  onAgentRedirect?: () => void

  t: (key: string, defaultValue?: string, options?: any) => any
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

export const PlaygroundSendControl: React.FC<PlaygroundSendControlProps> =
  React.memo(function PlaygroundSendControl(props) {
    const {
      isProMode,
      isMobileViewport,
      isSending,
      isPreparingDocuments = false,
      isHistorySelectionPending = false,
      isConnectionReady,
      sendWhenEnter,
      onSendWhenEnterChange,
      sendLabel,
      compareNeedsMoreModels,
      onStopStreaming,
      onStopListening,
      onSubmitForm,
      characterChatSendBlocker,
      submitDisabledReason,
      hasDraftContent = true,
      connectionPending = false,
      sendMenuOpen,
      onSendMenuChange,
      agentRunActive = false,
      agentSendMode = "queue",
      onAgentSendModeChange,
      onAgentSteer,
      onAgentRedirect,
      t
    } = props

    const activeCharacterSendBlocker =
      characterChatSendBlocker?.active === true
    const shouldQueuePrimaryAction = isSending && isConnectionReady
    const activeAgentActionLabel = agentRunActive
      ? agentSendMode === "steer"
        ? (t("playground:composer.agentSteer", "Steer") as string)
        : agentSendMode === "redirect"
          ? (t("playground:composer.agentRedirect", "Redirect") as string)
          : (t("playground:composer.agentQueue", "Queue after run") as string)
      : null
    const primaryActionLabel = activeCharacterSendBlocker
      ? characterChatSendBlocker.actionLabel
      : isPreparingDocuments
        ? t(
            "playground:documentProcessing.preparingForSend",
            "Preparing documents"
          )
      : activeAgentActionLabel ?? sendLabel
    const isMac =
      typeof navigator !== "undefined" &&
      /mac/i.test(navigator.platform || "")
    const primaryActionTitle = compareNeedsMoreModels
      ? (t(
          "playground:composer.validationCompareMinModelsInline",
          "Select at least two models for Compare mode."
        ) as string)
      : activeCharacterSendBlocker
        ? characterChatSendBlocker.title
        : !isConnectionReady
          ? (connectionPending
              ? t("playground:composer.connectionPendingSend", "Still connecting to your tldw server. Your draft has not been sent.")
              : t("playground:composer.connectionRequired", "Connect to your tldw server before sending. Your draft has not been queued.")) as string
        : isPreparingDocuments
          ? (t(
              "playground:documentProcessing.preparingForSend",
              "Preparing documents"
            ) as string)
      : isHistorySelectionPending
        ? (t(
            "playground:composer.historySelectionPending",
            "Conversation history isn't ready yet. Wait for it to load, or start a new chat."
          ) as string)
      : shouldQueuePrimaryAction
        ? (t("playground:composer.queue.primaryWhileBusy", "Sends your message after the current reply finishes.") as string)
        : sendWhenEnter
          ? (t(
              "playground:composer.submitAriaEnter",
              "Send message (Enter)"
            ) as string)
          : (t(
              "playground:composer.submitAriaModEnter",
              isMac
                ? "Send message (\u2318+Enter)"
                : "Send message (Ctrl+Enter)"
            ) as string)
    const primaryActionAriaLabel = activeCharacterSendBlocker
      ? characterChatSendBlocker.actionLabel
      : isPreparingDocuments
        ? (t(
            "playground:documentProcessing.preparingForSend",
            "Preparing documents"
          ) as string)
      : shouldQueuePrimaryAction
        ? (t(
            "playground:composer.queue.primaryAria",
            "Send after this reply"
          ) as string)
        : (t(
            "playground:composer.submitAria",
            "Send message"
          ) as string)
    const compactMobileBlockerAction =
      isMobileViewport && activeCharacterSendBlocker
    const primaryDisabled =
      Boolean(submitDisabledReason) ||
      compareNeedsMoreModels ||
      isPreparingDocuments ||
      isHistorySelectionPending ||
      (!isConnectionReady && !activeCharacterSendBlocker) ||
      (activeCharacterSendBlocker && characterChatSendBlocker.disabled === true)
    // Quiet (but keep) the plain Send action while the draft is empty: a
    // default button rather than a faded primary one, so its label keeps its
    // contrast. A disabled button already has its own muted style.
    const draftEmpty =
      !hasDraftContent &&
      !primaryDisabled &&
      !activeCharacterSendBlocker &&
      !shouldQueuePrimaryAction
    const controlSize = isMobileViewport ? "large" : "middle"
    const handlePrimaryButtonClick =
      activeCharacterSendBlocker || shouldQueuePrimaryAction || agentRunActive
        ? () => {
            onStopListening()
            if (activeCharacterSendBlocker) {
              characterChatSendBlocker.onAction()
              return
            }
            if (agentRunActive && agentSendMode === "steer" && onAgentSteer) {
              onAgentSteer()
              return
            }
            if (agentRunActive && agentSendMode === "redirect" && onAgentRedirect) {
              onAgentRedirect()
              return
            }
            onSubmitForm()
          }
        : undefined

    return (
      <div className="flex items-center gap-2">
        <Space.Compact className="!justify-end !w-auto">
          <Button
            type={draftEmpty ? "default" : "primary"}
            size={controlSize}
            htmlType={
              activeCharacterSendBlocker || shouldQueuePrimaryAction
                ? "button"
                : "submit"
            }
            onClick={handlePrimaryButtonClick}
            disabled={primaryDisabled}
            className={isMobileViewport ? "min-h-[44px] min-w-[44px]" : undefined}
            data-draft-empty={draftEmpty ? "true" : undefined}
            title={submitDisabledReason ?? primaryActionTitle}
            aria-label={primaryActionAriaLabel}
          >
            <div className="inline-flex items-center gap-1.5">
              {compactMobileBlockerAction ? (
                <Settings2 className="h-5 w-5" aria-hidden="true" />
              ) : null}
              {!compactMobileBlockerAction &&
              !activeCharacterSendBlocker &&
              !shouldQueuePrimaryAction &&
              sendWhenEnter ? (
                <svg
                  xmlns="http://www.w3.org/2000/svg"
                  fill="none"
                  stroke="currentColor"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth="2"
                  className="h-5 w-5"
                  viewBox="0 0 24 24"
                >
                  <path d="M9 10L4 15 9 20"></path>
                  <path d="M20 4v7a4 4 0 01-4 4H4"></path>
                </svg>
              ) : null}
              {!compactMobileBlockerAction ? (
                <span className={COMPOSER_TOOLBAR_TOKENS.label}>
                  {primaryActionLabel}
                </span>
              ) : null}
            </div>
          </Button>
          <Dropdown
            open={sendMenuOpen}
            onOpenChange={(open) => onSendMenuChange(open)}
            disabled={compareNeedsMoreModels || isPreparingDocuments}
            trigger={["click"]}
            menu={{
              items: [
                ...(agentRunActive && onAgentSendModeChange
                  ? [
                      {
                        key: "agent-steer",
                        label: t("playground:composer.agentSteer", "Steer at next safe boundary"),
                        onClick: () => onAgentSendModeChange("steer"),
                      },
                      {
                        key: "agent-redirect",
                        label: t("playground:composer.agentRedirect", "Redirect now (interrupt)"),
                        onClick: () => onAgentSendModeChange("redirect"),
                      },
                      {
                        key: "agent-queue",
                        label: t("playground:composer.agentQueue", "Queue after run"),
                        onClick: () => onAgentSendModeChange("queue"),
                      },
                      { type: "divider" as const },
                    ]
                  : []),
                {
                  key: 1,
                  label: (
                    <Checkbox
                      checked={sendWhenEnter}
                      onChange={(e) =>
                        onSendWhenEnterChange(e.target.checked)
                      }
                    >
                      {t("sendWhenEnter")}
                    </Checkbox>
                  )
                }
              ]
            }}
          >
            <Button
              size={controlSize}
              disabled={compareNeedsMoreModels || isPreparingDocuments}
              aria-haspopup="menu"
              aria-expanded={sendMenuOpen}
              className={
                isMobileViewport
                  ? "min-h-[44px] min-w-[44px]"
                  : undefined
              }
              aria-label={
                t(
                  "playground:composer.sendOptions",
                  "Open message delivery options"
                ) as string
              }
              title={
                t(
                  "playground:composer.sendOptions",
                  "Open message delivery options"
                ) as string
              }
              icon={
                <svg
                  xmlns="http://www.w3.org/2000/svg"
                  fill="none"
                  viewBox="0 0 24 24"
                  strokeWidth={1.5}
                  stroke="currentColor"
                  className="w-4 h-4"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="m19.5 8.25-7.5 7.5-7.5-7.5"
                  />
                </svg>
              }
            />
          </Dropdown>
        </Space.Compact>
        {isSending ? (
          <Tooltip title={t("tooltip.stopStreaming") as string}>
            <TldwButton
              variant="outline"
              size={isMobileViewport ? "lg" : "md"}
              iconOnly
              onClick={onStopStreaming}
              ariaLabel={t("tooltip.stopStreaming") as string}
            >
              <StopCircleIcon className="size-5 sm:size-4" />
            </TldwButton>
          </Tooltip>
        ) : null}
      </div>
    )
  })
