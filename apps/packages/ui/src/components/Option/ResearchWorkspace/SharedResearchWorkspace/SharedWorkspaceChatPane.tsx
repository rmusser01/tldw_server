import React from "react"
import { Link, useNavigate } from "react-router-dom"
import { Loader2, Send } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useTranscriptSkipTarget } from "@/components/Common/ChatTranscriptNavigation"
import { ChatTranscriptLog, ChatTranscriptTurn } from "@/components/Common/ChatTranscriptLog"
import { ChatModelSelectorDropdown } from "@/components/Option/Playground/ChatModelSelectorDropdown"
import { useOptionalAnnounce } from "@/hooks/useAnnounce"
import { useModelSelector } from "@/hooks/playground"
import {
  getCanonicalModelKey,
  getModelId,
  getModelProvider
} from "@/hooks/playground/modelSelectorUtils"
import type { fetchChatModels } from "@/services/tldw-server"
import type { SharedCitation } from "@/types/shared-workspace"
import { resolveStartupSelectedModel } from "@/utils/model-startup-selection"
import type { SharedResearchWorkspaceController } from "./useSharedResearchWorkspace"
import { SharedWorkspaceSafeMarkdown } from "./SharedWorkspaceSafeMarkdown"
import { formatSharedActionReason } from "./shared-action-reason"

type ChatModel = Awaited<ReturnType<typeof fetchChatModels>>[number]

// Stage 3 (WP-07): rendered-history cap. The shared transcript rendered every
// loaded message; cap rendering to the newest K messages and reveal older
// windows on demand ("Show older messages"), alongside the existing
// server-side "Load older messages" pagination below. Virtualization is
// deferred: the cap bounds rendered markdown shells to K=200 — the same
// order as the virtualized panes' worst-case expanded window — so revisit it
// only if profiling still shows markdown cost dominating under the cap.
export const SHARED_WORKSPACE_CHAT_RENDER_WINDOW = 200

type SharedWorkspaceChatPaneProps = {
  controller: SharedResearchWorkspaceController
  onPreviewCitation: (
    sourceId: string,
    chunkIndex: number | undefined,
    trigger: HTMLElement
  ) => void
}

const CitationButton: React.FC<{
  citation: SharedCitation
  disabled: boolean
  index: number
  onPreviewCitation: SharedWorkspaceChatPaneProps["onPreviewCitation"]
}> = ({ citation, disabled, index, onPreviewCitation }) => {
  const { t } = useTranslation("playground")
  const activate = (target: HTMLButtonElement) =>
    onPreviewCitation(
      citation.source_id,
      citation.locator.chunk ?? undefined,
      target
    )

  return (
    <button
      type="button"
      aria-label={t(
        "sharedWorkspace.openCitation",
        "Open citation {{index}} from {{title}}",
        { index: index + 1, title: citation.source_title }
      )}
      disabled={disabled}
      onClick={(event) => activate(event.currentTarget)}
      className="min-h-10 min-w-0 rounded-lg border [@media(hover:none)]:min-h-11 border-border bg-surface2 px-2.5 py-2 text-left outline-none transition-colors hover:border-primary/50 hover:bg-surface focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50"
    >
      <span className="block truncate text-caption font-semibold text-primary">
        [{index + 1}] {citation.source_title}
      </span>
      <SharedWorkspaceSafeMarkdown compact content={citation.quote} />
    </button>
  )
}

export const SharedWorkspaceChatPane: React.FC<
  SharedWorkspaceChatPaneProps
> = ({ controller, onPreviewCitation }) => {
  const { t } = useTranslation("playground")
  const navigate = useNavigate()
  const { setModel, setProvider, state } = controller
  const [catalogModels, setCatalogModels] = React.useState<ChatModel[]>([])
  const [modelsLoading, setModelsLoading] = React.useState(true)
  const [selectedModel, setSelectedModel] = React.useState<string | null>(null)
  const announce = useOptionalAnnounce()
  const [announcement, setAnnouncement] = React.useState("")
  const notify = React.useCallback((text: string) => {
    setAnnouncement(text)
    announce?.(text)
  }, [announce])
  const seededDefaultRef = React.useRef<string | null>(null)
  const announcedAssistantIdRef = React.useRef(
    state.lastCompletedAssistantMessageId
  )
  const messagesEndRef = React.useRef<HTMLDivElement>(null)
  const messagesScrollRef = React.useRef<HTMLDivElement>(null)
  const showOlderRef = React.useRef<HTMLButtonElement>(null)
  const composerRef = React.useRef<HTMLTextAreaElement>(null)
  const [loadingHistory, setLoadingHistory] = React.useState(false)
  const historyAnchorRef = React.useRef<{
    first: HTMLElement | null
    top: number
    moveFocus: boolean
  } | null>(null)
  const [renderWindowLimit, setRenderWindowLimit] = React.useState(
    SHARED_WORKSPACE_CHAT_RENDER_WINDOW
  )
  // A reply appends two turns. Keep the reading window contiguous until focus
  // leaves so neither the active turn nor its next keyboard target is evicted.
  const [readingStart, setReadingStart] = React.useState<string | null>(null)
  const hiddenOlderMessageCount = React.useMemo(() => {
    const start = Math.max(0, state.messages.length - renderWindowLimit)
    if (!readingStart || !start) return start
    const pinned = state.messages.findIndex(message => message.message_id === readingStart)
    return pinned < 0 ? start : Math.min(start, pinned)
  }, [readingStart, renderWindowLimit, state.messages])
  const transcriptId = useTranscriptSkipTarget(state.messages.length > 0)
  const visibleMessages = React.useMemo(
    () => state.messages.slice(hiddenOlderMessageCount),
    [state.messages, hiddenOlderMessageCount]
  )

  React.useLayoutEffect(() => {
    if (renderWindowLimit > SHARED_WORKSPACE_CHAT_RENDER_WINDOW) {
      messagesScrollRef.current?.querySelector<HTMLElement>("[data-message-id]")?.focus()
    }
  }, [renderWindowLimit])

  const generationDefault = state.bootstrap?.generation_default

  React.useEffect(() => {
    let active = true
    setModelsLoading(true)
    void import("@/services/tldw-server")
      .then(({ fetchChatModels: loadChatModels }) =>
        loadChatModels({ returnEmpty: true })
      )
      .then((models) => {
        if (active) setCatalogModels(Array.isArray(models) ? models : [])
      })
      .catch(() => {
        if (active) setCatalogModels([])
      })
      .finally(() => {
        if (active) setModelsLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  const composerModels = React.useMemo<ChatModel[]>(() => {
    if (!generationDefault?.ready) return catalogModels
    const hasDefault = catalogModels.some(
      (model) =>
        getModelProvider(model) === generationDefault.provider.toLowerCase() &&
        getModelId(model) === generationDefault.model
    )
    if (hasDefault) return catalogModels
    return [
      {
        model: generationDefault.model,
        provider: generationDefault.provider,
        nickname: generationDefault.model,
        configured: true,
        is_configured: true
      },
      ...catalogModels
    ]
  }, [catalogModels, generationDefault])

  React.useEffect(() => {
    if (!generationDefault?.ready) return
    const key = getCanonicalModelKey(
      generationDefault.provider,
      generationDefault.model
    )
    if (seededDefaultRef.current === key) return
    seededDefaultRef.current = key
    setSelectedModel(key)
    setProvider(generationDefault.provider)
    setModel(generationDefault.model)
  }, [
    generationDefault?.model,
    generationDefault?.provider,
    generationDefault?.ready,
    setModel,
    setProvider
  ])

  React.useEffect(() => {
    if (generationDefault?.ready || selectedModel) return
    const startup = resolveStartupSelectedModel({
      currentModel: selectedModel,
      models: composerModels,
      preferredModelIds: [],
      isCurrentModelHydrating: false,
      arePreferencesHydrating: false
    })
    if (startup) setSelectedModel(startup)
  }, [composerModels, generationDefault?.ready, selectedModel])

  React.useEffect(() => {
    if (!selectedModel) return
    const selected = composerModels.find(
      (model) =>
        getCanonicalModelKey(model) === selectedModel
    )
    if (!selected) return
    const model = getModelId(selected)
    const seededDefaultKey = generationDefault?.ready
      ? getCanonicalModelKey(
          generationDefault.provider,
          generationDefault.model
        )
      : null
    const provider =
      seededDefaultKey === selectedModel &&
      model === generationDefault?.model
        ? generationDefault.provider
        : getModelProvider(selected)
    if (provider && provider !== state.provider) setProvider(provider)
    if (model && model !== state.model) setModel(model)
  }, [
    composerModels,
    generationDefault,
    selectedModel,
    setModel,
    setProvider,
    state.model,
    state.provider
  ])

  const modelSelector = useModelSelector({
    composerModels,
    selectedModel,
    setSelectedModel,
    navigate,
    modelsLoading
  })

  const sourceCount =
    state.sourceScopeMode === "all"
      ? state.sourceSummary?.queryable ?? 0
      : state.selectedSourceIds.length
  const invalidScope =
    sourceCount === 0 ||
    sourceCount > 500 ||
    (state.sourceScopeMode === "all" &&
      (state.sourceSummary?.queryable ?? 0) > 500)
  const submitting = state.pendingSubmission?.status === "submitting"
  const rateLimited = state.rateLimitRemainingMs > 0
  const hasSelectedModel = Boolean(state.provider && state.model && selectedModel)
  const canSubmit =
    Boolean(state.draft.trim()) &&
    state.allowedActions.ask_grounded_questions.allowed &&
    (generationDefault?.ready === true || hasSelectedModel) &&
    hasSelectedModel &&
    !invalidScope &&
    !state.selectionMaterializing &&
    !submitting &&
    !rateLimited
  const submissionCode = state.errors.submission?.code
  const showModelSetup = !generationDefault?.ready && !hasSelectedModel
  const askAction = state.allowedActions.ask_grounded_questions
  const askReason =
    askAction.allowed || (showModelSetup && askAction.reason_code === "no_provider_configured")
      ? null
      : formatSharedActionReason(t, askAction.reason_code)
  const historyError = t(
    "sharedWorkspace.historyUnavailable",
    "Older messages are temporarily unavailable."
  )
  const countdown = rateLimited
    ? t("sharedWorkspace.rateLimited", "Try again in {{count}} second", {
        count: Math.ceil(state.rateLimitRemainingMs / 1000)
      })
    : null
  const directError = (() => {
    if (!state.errors.submission) return null
    if (state.pendingSubmission?.status === "retryable") {
      return t(
        "sharedWorkspace.responseUnconfirmed",
        "The answer status is uncertain. Retry to reconcile this question without sending a duplicate."
      )
    }
    switch (submissionCode) {
      case "shared_source_changed":
        return t(
          "sharedWorkspace.sourceConflict",
          "The shared source set changed. Refresh sources before trying again."
        )
      case "no_provider_configured":
        return t(
          "sharedWorkspace.noProvider",
          "Choose a configured model before asking a question."
        )
      case "generation_failed":
        return t("sharedWorkspace.generationFailed", "Generation failed. Try again.")
      case "shared_chat_context_too_large":
        return t(
          "sharedWorkspace.contextBudget",
          "The selected sources exceed this model's context budget. Choose fewer sources and try again."
        )
      case "retrieval_unavailable":
        return t(
          "sharedWorkspace.retrievalUnavailable",
          "Shared source retrieval is temporarily unavailable. Try again."
        )
      case "shared_chat_rate_limited":
      case "request_in_progress":
        if (state.errors.submission.retry_after_ms) return null
    }
    return t("sharedWorkspace.answerFailed", "Couldn’t get an answer. Try again.")
  })()

  const previousHistoryError = React.useRef(state.errors.history)
  React.useEffect(() => {
    if (state.errors.history && state.errors.history !== previousHistoryError.current) {
      announce?.(historyError, "assertive")
    }
    previousHistoryError.current = state.errors.history
  }, [announce, historyError, state.errors.history])

  // Speak the initial wait and its end, leaving intermediate ticks visual only.
  const previousError = React.useRef<typeof state.errors.submission>(null)
  const wasLimited = React.useRef(false)
  React.useEffect(() => {
    const error = state.errors.submission
    if (countdown && !wasLimited.current) {
      notify(countdown)
    } else if (error && error !== previousError.current && directError) {
      setAnnouncement("")
      announce?.(directError, "assertive")
    } else if (wasLimited.current && !rateLimited && !submitting) {
      notify(t("sharedWorkspace.retryReady", "You can try again now."))
    }
    previousError.current = error
    wasLimited.current = rateLimited
  }, [announce, countdown, directError, notify, rateLimited, state.errors.submission, submitting, t])

  React.useEffect(() => {
    const completedAssistantId = state.lastCompletedAssistantMessageId
    if (
      !completedAssistantId ||
      announcedAssistantIdRef.current === completedAssistantId
    ) {
      return
    }
    announcedAssistantIdRef.current = completedAssistantId
    notify(t("sharedWorkspace.answerAdded", "Answer added"))
    const scroll = messagesScrollRef.current
    if (!scroll?.contains(scroll.ownerDocument.activeElement)) {
      messagesEndRef.current?.scrollIntoView?.({ block: "nearest" })
    }
  }, [notify, state.lastCompletedAssistantMessageId, t])

  React.useLayoutEffect(() => {
    const anchor = historyAnchorRef.current
    const scroll = messagesScrollRef.current
    if (loadingHistory || !anchor || !scroll) return
    historyAnchorRef.current = null
    if (state.errors.history) return

    const { first, moveFocus } = anchor
    if (first && scroll.contains(first)) {
      scroll.scrollTop += first.getBoundingClientRect().top - anchor.top
    }
    if (moveFocus) {
      // Read backward from the previous boundary, or reveal a capped page first.
      const older = first?.previousElementSibling
      const target = older instanceof HTMLElement
        ? older
        : showOlderRef.current ?? scroll.querySelector<HTMLElement>("[data-message-id]") ?? composerRef.current
      target?.focus()
    }
  }, [loadingHistory, state.errors.history, state.messages])

  const loadOlderHistory = async (button: HTMLButtonElement) => {
    if (loadingHistory || historyAnchorRef.current) return
    const first = messagesScrollRef.current?.querySelector<HTMLElement>("[data-message-id]") ?? null
    historyAnchorRef.current = {
      first,
      top: first?.getBoundingClientRect().top ?? 0,
      moveFocus: button === button.ownerDocument.activeElement
    }
    setLoadingHistory(true)
    try {
      await controller.loadOlderHistory()
    } finally {
      setLoadingHistory(false)
    }
  }

  const submit = async () => {
    if (!canSubmit) return
    notify(t("sharedWorkspace.askingStatus", "Asking shared workspace"))
    await controller.submitDraft()
  }

  const retry = async () => {
    if (state.pendingSubmission?.status !== "retryable" || rateLimited) return
    notify(t("sharedWorkspace.askingStatus", "Asking shared workspace"))
    await controller.retryPending()
  }

  return (
    <section
      data-testid="shared-workspace-chat-pane"
      aria-labelledby="shared-workspace-chat-heading"
      className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden bg-bg [overflow-wrap:anywhere]"
    >
      <div className="flex min-h-12 shrink-0 flex-wrap items-center justify-between gap-2 border-b border-border bg-surface px-3 py-1">
        <div className="min-w-0">
          <h2
            id="shared-workspace-chat-heading"
            className="text-body font-semibold"
          >
            {t("sharedWorkspace.chat", "Chat")}
          </h2>
          <p className="truncate text-caption text-text-muted">
            {t("sharedWorkspace.scopeCount", "{{count}} sources in scope", {
              count: sourceCount
            })}
          </p>
        </div>
        <ChatModelSelectorDropdown
          apiModelLabel={modelSelector.apiModelLabel}
          connectionStatusLabel={t(
            "sharedWorkspace.modelConfigured",
            "Configured"
          )}
          modelDropdownMenuItems={modelSelector.modelDropdownMenuItems}
          modelDropdownOpen={modelSelector.modelDropdownOpen}
          modelSearchQuery={modelSelector.modelSearchQuery}
          modelSelectorWarning={modelSelector.modelSelectorWarning}
          modelSortMode={modelSelector.modelSortMode}
          placement="bottomLeft"
          resolvedProviderKey={modelSelector.resolvedProviderKey}
          selectedModel={selectedModel}
          setModelDropdownOpen={modelSelector.setModelDropdownOpen}
          setModelSearchQuery={modelSelector.setModelSearchQuery}
          setModelSortMode={modelSelector.setModelSortMode}
        />
      </div>

      <div
        ref={messagesScrollRef}
        data-testid="shared-workspace-history-scroll"
        onFocusCapture={(event) => {
          if (event.target.closest('[role="log"]')) {
            setReadingStart(visibleMessages[0]?.message_id ?? null)
          }
        }}
        onBlurCapture={(event) => {
          if (!(event.relatedTarget instanceof Node && event.currentTarget.contains(event.relatedTarget))) {
            setReadingStart(null)
          }
        }}
        className="min-h-0 min-w-0 flex-1 overflow-y-auto px-3 py-4 sm:px-5"
      >
        <div className="mx-auto flex w-full max-w-3xl flex-col gap-3">
          {state.errors.history || state.nextBefore ? (
            <div className="mx-auto flex max-w-xl flex-wrap items-center justify-center gap-2 text-caption text-danger">
              {state.errors.history && (
                <span role={announce ? undefined : "alert"}>{historyError}</span>
              )}
              <button
                type="button"
                aria-busy={loadingHistory || undefined}
                aria-disabled={loadingHistory || undefined}
                onBlur={() => {
                  // A reader who moved away during the request owns the new scroll position.
                  historyAnchorRef.current = null
                }}
                onClick={(event) => void loadOlderHistory(event.currentTarget)}
                className="min-h-10 rounded-lg [@media(hover:none)]:min-h-11 px-3 font-medium text-primary outline-none hover:bg-surface2 focus-visible:ring-2 focus-visible:ring-focus aria-disabled:cursor-wait"
              >
                {state.errors.history
                  ? t("sharedWorkspace.retryOlder", "Retry older messages")
                  : t("sharedWorkspace.loadOlder", "Load older messages")}
              </button>
            </div>
          ) : null}
          {hiddenOlderMessageCount > 0 ? (
            <button
              ref={showOlderRef}
              type="button"
              onClick={() =>
                setRenderWindowLimit(
                  (current) => current + SHARED_WORKSPACE_CHAT_RENDER_WINDOW
                )
              }
              className="mx-auto min-h-10 rounded-lg [@media(hover:none)]:min-h-11 px-3 text-caption font-medium text-primary outline-none hover:bg-surface2 focus-visible:ring-2 focus-visible:ring-focus"
              aria-label={t(
                "sharedWorkspace.showOlder",
                "Show older messages"
              )}
            >
              {t("sharedWorkspace.showOlder", "Show older messages")} (
              {hiddenOlderMessageCount})
            </button>
          ) : null}
          <ChatTranscriptLog
            id={transcriptId}
            label={t("sharedWorkspace.messagesLabel", "Shared workspace messages")}
            messages={visibleMessages}
            isStreaming={false}
            live="off"
            preserveScroll
            className="flex min-w-0 flex-col gap-3"
          >
            {visibleMessages.map((message, index) => (
              <ChatTranscriptTurn
                as="article"
                speakerHeading="h3"
                position={hiddenOlderMessageCount + index + 1}
                total={state.messages.length}
                message={{
                  timestamp: Date.parse(message.created_at),
                  speaker: message.role === "user"
                    ? t("sharedWorkspace.you", "You")
                    : t("sharedWorkspace.assistant", "Assistant")
                }}
                key={message.message_id}
                data-message-id={message.message_id}
                className={
                  message.role === "user"
                    ? "ml-auto min-w-0 max-w-[85%] rounded-lg bg-primary/10 px-3 py-2"
                    : "min-w-0 max-w-[min(100%,72ch)] border-b border-border px-1 py-3"
                }
              >
                <SharedWorkspaceSafeMarkdown inChat content={message.content} />
                {message.citations.length ? (
                  <div className="mt-3 grid min-w-0 gap-2">
                    {message.citations.map((citation, index) => (
                      <CitationButton
                        key={citation.citation_id}
                        citation={citation}
                        disabled={
                          !state.allowedActions.inspect_sources.allowed
                        }
                        index={index}
                        onPreviewCitation={onPreviewCitation}
                      />
                    ))}
                  </div>
                ) : null}
              </ChatTranscriptTurn>
            ))}
          </ChatTranscriptLog>
          <div ref={messagesEndRef} />
        </div>
      </div>

      <div className="shrink-0 border-t border-border bg-surface px-3 py-3 sm:px-5">
        <div className="mx-auto w-full max-w-3xl space-y-2">
          {showModelSetup ? (
            <div className="flex flex-wrap items-center justify-between gap-2 text-body text-warn">
              <span>
                {t(
                  "sharedWorkspace.noProvider",
                  "Choose a configured model before asking a question."
                )}
              </span>
              <Link
                to="/settings/model"
                className="inline-flex min-h-10 items-center rounded-lg px-2 py-1 font-medium [@media(hover:none)]:min-h-11 text-primary outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                {t(
                  "sharedWorkspace.openModelSettings",
                  "Open model settings"
                )}
              </Link>
            </div>
          ) : null}
          {askReason ? (
            <p className="text-body text-warn">{askReason}</p>
          ) : null}
          {directError ? (
            <div className="flex flex-wrap items-center justify-between gap-2 text-body text-danger">
              <span role={announce ? undefined : "alert"}>{directError}</span>
              {state.errors.submission?.code === "shared_source_changed" ? (
                <button
                  type="button"
                  onClick={() => void controller.refreshSources()}
                  className="min-h-10 rounded-lg [@media(hover:none)]:min-h-11 px-2 font-medium text-primary outline-none focus-visible:ring-2 focus-visible:ring-focus"
                >
                  {t("sharedWorkspace.refreshSources", "Refresh sources")}
                </button>
              ) : null}
              {state.pendingSubmission?.status === "retryable" ? (
                <button
                  type="button"
                  onClick={() => void retry()}
                  disabled={rateLimited}
                  className="min-h-10 rounded-lg [@media(hover:none)]:min-h-11 px-2 font-medium text-primary outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:opacity-40"
                >
                  {t("sharedWorkspace.retry", "Retry")}
                </button>
              ) : null}
            </div>
          ) : null}
          <div className="grid min-w-0 grid-cols-[minmax(0,1fr)_auto] items-end gap-2">
            <label className="min-w-0">
              <span className="sr-only">
                {t(
                  "sharedWorkspace.composerLabel",
                  "Ask about shared sources"
                )}
              </span>
              <textarea
                ref={composerRef}
                aria-label={t(
                  "sharedWorkspace.composerLabel",
                  "Ask about shared sources"
                )}
                value={state.draft}
                onChange={(event) => controller.setDraft(event.target.value)}
                onKeyDown={(event) => {
                  if (
                    event.key === "Enter" &&
                    !event.shiftKey &&
                    !event.nativeEvent.isComposing
                  ) {
                    event.preventDefault()
                    void submit()
                  }
                }}
                rows={2}
                className="max-h-32 min-h-10 [@media(hover:none)]:min-h-11 w-full resize-none rounded-lg border border-border bg-surface2 px-3 py-2 text-body outline-none focus-visible:border-primary focus-visible:ring-2 focus-visible:ring-focus"
              />
            </label>
            <button
              type="button"
              aria-label={
                submitting
                  ? t(
                      "sharedWorkspace.askingStatus",
                      "Asking shared workspace"
                    )
                  : t(
                      "sharedWorkspace.askButton",
                      "Ask shared workspace"
                    )
              }
              disabled={!canSubmit}
              onClick={() => void submit()}
              className="inline-flex h-10 w-10 [@media(hover:none)]:min-h-11 [@media(hover:none)]:min-w-11 items-center justify-center rounded-lg bg-primary text-white outline-none transition-colors hover:bg-primary/90 focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {submitting ? (
                <Loader2 className="h-4 w-4 animate-spin motion-reduce:animate-none" aria-hidden="true" />
              ) : (
                <Send className="h-4 w-4" aria-hidden="true" />
              )}
            </button>
          </div>
          <div className="min-h-4 text-caption text-text-muted">
            {countdown && <span>{countdown}</span>}
            <span
              role={announce ? undefined : "status"}
              className={countdown ? "sr-only" : undefined}
            >
              {announce && countdown ? null : announcement}
            </span>
          </div>
        </div>
      </div>
    </section>
  )
}
