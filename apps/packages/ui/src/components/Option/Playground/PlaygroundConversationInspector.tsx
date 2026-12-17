import React from "react"
import { decodeChatErrorPayload, isChatErrorRecord } from "@/utils/chat-error-payload"
import { formatChatErrorActionText } from "@/utils/chat-error-copy"
import { toChatTurnPreview } from "@/utils/plain-text-preview"
import { useChatCopy } from "@/hooks/useChatCopy"
import { useTranslation } from "react-i18next"
import {
  Activity,
  ChevronDown,
  ChevronRight,
  Coins,
  Copy,
  Check,
  Database,
  History,
  Sparkles,
  Trash2,
  Wrench
} from "lucide-react"
import {
  clearChatRequestDebugHistory,
  getChatRequestDebugHistory,
  isChatRequestDebugEnabled,
  setChatRequestDebugEnabled,
  subscribeChatRequestDebugHistory,
  type ChatRequestDebugSnapshot
} from "@/services/tldw/chat-request-debug"
import {
  estimateCost,
  formatCost,
  getModelPricing
} from "@/utils/model-pricing"
import { PlaygroundSemanticTraceControls } from "./PlaygroundSemanticTraceControls"

export type InspectorViewId = "context" | "usage" | "exchanges"

export type InspectorContextCapacitySource =
  | "num_ctx_override"
  | "model_metadata"
  | "fallback_32k"

export interface InspectorContextCapacity {
  maxTokens: number
  source: InspectorContextCapacitySource
  estimatedConversationTokens: number
}

export interface InspectorMessageLike {
  id?: string
  serverMessageId?: string | number | null
  isBot?: boolean
  role?: string
  name?: string
  modelName?: string
  message?: string
  createdAt?: number | string
  generationInfo?: Record<string, any> | null
  toolCalls?: Array<{
    id?: string
    type?: string
    function?: { name?: string; arguments?: string }
    name?: string
    arguments?: unknown
  }>
  tool_calls?: Array<{
    id?: string
    type?: string
    function?: { name?: string; arguments?: string }
    name?: string
    arguments?: unknown
  }>
  reasoning?: string | null
}

export interface PlaygroundConversationInspectorProps {
  contextContent?: React.ReactNode
  personalContextContent?: React.ReactNode
  stagedWorkspaceContent?: React.ReactNode
  runtimeContent?: React.ReactNode
  messages: InspectorMessageLike[]
  selectedModel?: string | null
  selectedProvider?: string | null
  contextCapacity: InspectorContextCapacity
  activeView?: InspectorViewId
  onViewChange?: (view: InspectorViewId) => void
  canPromoteTemporaryChat?: boolean
  promotingTemporaryChat?: boolean
  onPromoteTemporaryChat?: () => void
  canCompactConversation?: boolean
  onOpenCompactionPreview?: () => void
}

const estimateTextTokens = (text: string | undefined | null): number => {
  const trimmed = String(text || "").trim()
  if (!trimmed) return 0
  return Math.max(1, Math.ceil(trimmed.length / 4))
}

const extractThinkingText = (msg: InspectorMessageLike): string | null => {
  if (typeof msg.reasoning === "string" && msg.reasoning.trim().length > 0) {
    return msg.reasoning.trim()
  }
  const text = String(msg.message || "")
  const match = text.match(/<think>([\s\S]*?)<\/think>/i)
  if (match && match[1]?.trim()) {
    return match[1].trim()
  }
  return null
}

type TurnUsageMetrics = {
  messageId: string
  role: string
  modelId: string
  promptTokens: number
  completionTokens: number
  cachedTokens: number
  reported: boolean
  costLabel: string
  costValue: number | null
}

const extractTurnUsage = (
  msg: InspectorMessageLike,
  index: number,
  fallbackModel: string | null | undefined,
  selectedProvider: string | null | undefined
): TurnUsageMetrics => {
  const info = msg.generationInfo || {}
  const usage =
    info && typeof info.usage === "object" && info.usage !== null
      ? info.usage
      : info

  const rawPrompt =
    typeof usage?.prompt_tokens === "number"
      ? usage.prompt_tokens
      : typeof info?.prompt_eval_count === "number"
        ? info.prompt_eval_count
        : null
  const rawCompletion =
    typeof usage?.completion_tokens === "number"
      ? usage.completion_tokens
      : typeof info?.eval_count === "number"
        ? info.eval_count
        : null
  const rawCached =
    typeof usage?.cached_tokens === "number"
      ? usage.cached_tokens
      : typeof usage?.prompt_tokens_details?.cached_tokens === "number"
        ? usage.prompt_tokens_details.cached_tokens
        : typeof usage?.cache_read_input_tokens === "number"
          ? usage.cache_read_input_tokens
          : 0

  const reported = rawPrompt !== null || rawCompletion !== null
  const promptTokens = rawPrompt ?? 0
  const completionTokens =
    rawCompletion ?? estimateTextTokens(msg.message)
  const cachedTokens = Math.max(0, rawCached)

  const modelId = String(
    msg.modelName || msg.name || fallbackModel || ""
  ).trim()
  const pricing = modelId
    ? getModelPricing(modelId, selectedProvider)
    : null

  let costLabel = "Unknown"
  let costValue: number | null = null
  if (pricing) {
    const computed = estimateCost(promptTokens, completionTokens, pricing)
    costValue = computed
    costLabel = formatCost(computed)
  }

  const messageId = String(
    msg.id ||
      (msg.serverMessageId != null ? String(msg.serverMessageId) : "") ||
      `turn-${index + 1}`
  )
  const role = msg.role || (msg.isBot ? "assistant" : "user")

  return {
    messageId,
    role,
    modelId,
    promptTokens,
    completionTokens,
    cachedTokens,
    reported,
    costLabel,
    costValue
  }
}

const formatNumber = (value: number): string =>
  Number.isFinite(value) ? value.toLocaleString() : "0"

const formatTimestamp = (value?: number | string): string | null => {
  if (value == null) return null
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return null
  return date.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit"
  })
}

export const PlaygroundConversationInspector: React.FC<
  PlaygroundConversationInspectorProps
> = ({
  contextContent,
  personalContextContent,
  stagedWorkspaceContent,
  runtimeContent,
  messages,
  selectedModel,
  selectedProvider,
  contextCapacity,
  activeView: controlledView,
  onViewChange,
  canPromoteTemporaryChat = false,
  promotingTemporaryChat = false,
  onPromoteTemporaryChat,
  canCompactConversation = false,
  onOpenCompactionPreview
}) => {
  const { t } = useTranslation(["playground", "common"])
  const [uncontrolledView, setUncontrolledView] =
    React.useState<InspectorViewId>("context")
  const activeView = controlledView ?? uncontrolledView
  const setActiveView = React.useCallback(
    (next: InspectorViewId) => {
      if (controlledView === undefined) {
        setUncontrolledView(next)
      }
      onViewChange?.(next)
    },
    [controlledView, onViewChange]
  )

  const [debugSnapshots, setDebugSnapshots] = React.useState<
    ChatRequestDebugSnapshot[]
  >(() => getChatRequestDebugHistory())
  const [expandedExchangeIds, setExpandedExchangeIds] = React.useState<
    Record<string, boolean>
  >({})
  const [expandedSnapshotKeys, setExpandedSnapshotKeys] = React.useState<
    Record<string, boolean>
  >({})
  const { copiedId, handleCopy } = useChatCopy()

  React.useEffect(() => {
    if (activeView !== "exchanges") return
    const wasAlreadyEnabled = isChatRequestDebugEnabled()
    if (!wasAlreadyEnabled) {
      setChatRequestDebugEnabled(true)
    }
    setDebugSnapshots(getChatRequestDebugHistory())
    const unsubscribe = subscribeChatRequestDebugHistory(() => {
      setDebugSnapshots(getChatRequestDebugHistory())
    })
    return () => {
      unsubscribe()
      if (!wasAlreadyEnabled) {
        setChatRequestDebugEnabled(false)
      }
    }
  }, [activeView])

  const capacityPercent = React.useMemo(() => {
    if (!contextCapacity.maxTokens || contextCapacity.maxTokens <= 0) return 0
    return Math.min(
      100,
      Math.round(
        (contextCapacity.estimatedConversationTokens /
          contextCapacity.maxTokens) *
          100
      )
    )
  }, [contextCapacity.estimatedConversationTokens, contextCapacity.maxTokens])

  const capacitySourceLabel = React.useMemo(() => {
    switch (contextCapacity.source) {
      case "num_ctx_override":
        return t("playground:inspector.sourceOverride", "Custom override")
      case "model_metadata":
        return t("playground:inspector.sourceMetadata", "Model limit")
      default:
        return t("playground:inspector.sourceFallback", "32k fallback")
    }
  }, [contextCapacity.source, t])

  const turnUsageRows = React.useMemo(() => {
    return messages
      .map((msg, index) => ({
        msg,
        index,
        metrics: extractTurnUsage(msg, index, selectedModel, selectedProvider)
      }))
      .filter(({ msg }) => msg.isBot || msg.role === "assistant")
      .reverse()
  }, [messages, selectedModel, selectedProvider])

  const usageTotals = React.useMemo(() => {
    let promptTokens = 0
    let completionTokens = 0
    let cachedTokens = 0
    let anyReported = false
    let allPriced = turnUsageRows.length > 0
    let totalCost = 0

    for (const row of turnUsageRows) {
      promptTokens += row.metrics.promptTokens
      completionTokens += row.metrics.completionTokens
      cachedTokens += row.metrics.cachedTokens
      if (row.metrics.reported) anyReported = true
      if (row.metrics.costValue === null) {
        allPriced = false
      } else {
        totalCost += row.metrics.costValue
      }
    }

    const activeModelPricing = selectedModel
      ? getModelPricing(selectedModel, selectedProvider)
      : null

    let totalCostLabel = "Unknown"
    if (turnUsageRows.length === 0) {
      if (activeModelPricing) {
        totalCostLabel =
          activeModelPricing.inputPer1K === 0 &&
          activeModelPricing.outputPer1K === 0
            ? formatCost(0)
            : "—"
      } else {
        totalCostLabel = "Unknown"
      }
    } else if (allPriced) {
      totalCostLabel = formatCost(totalCost)
    } else {
      totalCostLabel = "Unknown"
    }

    return {
      promptTokens,
      completionTokens,
      cachedTokens,
      totalTokens: promptTokens + completionTokens,
      anyReported,
      totalCostLabel
    }
  }, [selectedModel, selectedProvider, turnUsageRows])

  const reverseMessages = React.useMemo(
    () =>
      messages
        .map((msg, index) => ({ msg, index }))
        .reverse(),
    [messages]
  )

  const views: Array<{
    id: InspectorViewId
    label: string
    icon: React.ReactNode
  }> = [
    {
      id: "context",
      label: t("playground:inspector.views.context", "Context"),
      icon: <Database className="h-3.5 w-3.5" aria-hidden="true" />
    },
    {
      id: "usage",
      label: t("playground:inspector.views.usage", "Usage & Cost"),
      icon: <Coins className="h-3.5 w-3.5" aria-hidden="true" />
    },
    {
      id: "exchanges",
      label: t("playground:inspector.views.exchanges", "Exchange History"),
      icon: <History className="h-3.5 w-3.5" aria-hidden="true" />
    }
  ]

  return (
    <div
      data-testid="playground-conversation-inspector"
      data-inspector-view={activeView}
      className="flex h-full min-h-0 flex-col"
    >
      <div
        role="group"
        aria-label={t(
          "playground:inspector.viewSwitcherAria",
          "Conversation inspector views"
        )}
        className="flex shrink-0 items-stretch gap-1 border-b border-border bg-surface2/50 px-3 py-2"
      >
        {views.map((view) => {
          const isActive = activeView === view.id
          return (
            <button
              key={view.id}
              type="button"
              data-testid={`inspector-view-tab-${view.id}`}
              aria-pressed={isActive}
              onClick={() => setActiveView(view.id)}
              className={`inline-flex min-h-10 min-w-0 flex-1 flex-wrap content-center items-center justify-center gap-x-1.5 gap-y-1 rounded-lg px-2 py-1 text-caption font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                isActive
                  ? "bg-surface text-text shadow-sm border border-border"
                  : "border border-transparent text-text-muted hover:bg-surface/60 hover:text-text"
              }`}
            >
              {view.icon}
              <span className="min-w-0 [overflow-wrap:anywhere]">{view.label}</span>
            </button>
          )
        })}
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto px-3 py-3">
        {activeView === "context" && (
          <div className="space-y-4">
            <section
              data-testid="inspector-context-capacity"
              aria-label={t(
                "playground:inspector.contextCapacityTitle",
                "Context budget"
              )}
              className="rounded-lg border border-border bg-surface2/40 p-3"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-text">
                  {t(
                    "playground:inspector.contextCapacityTitle",
                    "Context budget"
                  )}
                </span>
                <span
                  data-testid="inspector-context-capacity-source"
                  className="rounded-full border border-border bg-surface px-2 py-0.5 text-caption font-medium text-text-muted"
                >
                  {capacitySourceLabel}
                </span>
              </div>
              <div className="mt-2 flex items-baseline justify-between gap-2 text-xs tabular-nums">
                <span className="font-medium text-text">
                  ~{formatNumber(contextCapacity.estimatedConversationTokens)}{" "}
                  <span className="font-normal text-text-muted">
                    / {formatNumber(contextCapacity.maxTokens)}{" "}
                    {t("playground:inspector.tokensUnit", "tokens")}
                  </span>
                </span>
                <span className="text-caption text-text-muted">
                  {capacityPercent}%
                </span>
              </div>
              <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-surface">
                <div
                  className={`h-full rounded-full transition-all ${
                    capacityPercent >= 85
                      ? "bg-danger"
                      : capacityPercent >= 65
                        ? "bg-warn"
                        : "bg-primary"
                  }`}
                  style={{ width: `${capacityPercent}%` }}
                />
              </div>
              {canPromoteTemporaryChat && onPromoteTemporaryChat && (
                <div className="mt-2.5 flex items-center justify-between gap-2 border-t border-border/70 pt-2">
                  <span className="text-caption text-text-muted">
                    {t(
                      "playground:inspector.temporaryHint",
                      "Temporary chat — not saved on server."
                    )}
                  </span>
                  <button
                    type="button"
                    data-testid="inspector-save-temporary-chat"
                    disabled={promotingTemporaryChat}
                    onClick={onPromoteTemporaryChat}
                    className="inline-flex min-h-8 shrink-0 items-center rounded-lg border border-border bg-surface px-2.5 text-xs font-medium text-text hover:bg-surface2 disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                  >
                    {promotingTemporaryChat
                      ? t("playground:temporary.saving", "Saving…")
                      : t("playground:temporary.saveChat", "Save chat")}
                  </button>
                </div>
              )}
              {canCompactConversation && onOpenCompactionPreview && (
                <div className="mt-2.5 flex items-center justify-between gap-2 border-t border-border/70 pt-2">
                  <span className="text-caption text-text-muted">
                    {t(
                      "playground:inspector.compactionHint",
                      "Summarize earlier turns for model context without deleting history."
                    )}
                  </span>
                  <button
                    type="button"
                    data-testid="inspector-open-compaction-preview"
                    onClick={onOpenCompactionPreview}
                    className="inline-flex min-h-8 shrink-0 items-center rounded-lg border border-border bg-surface px-2.5 text-xs font-medium text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                  >
                    {t("playground:inspector.compactAction", "Compact")}
                  </button>
                </div>
              )}
            </section>

            {personalContextContent}

            {stagedWorkspaceContent}

            {contextContent}
          </div>
        )}

        {activeView === "usage" && (
          <div className="space-y-4">
            <section
              data-testid="inspector-usage-summary"
              aria-label={t(
                "playground:inspector.usageSummaryTitle",
                "Session usage & estimated cost"
              )}
              className="rounded-lg border border-border bg-surface2/40 p-3"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-medium text-text">
                  <Activity className="h-3.5 w-3.5 text-text-muted" aria-hidden="true" />
                  {t(
                    "playground:inspector.usageSummaryTitle",
                    "Session usage & cost"
                  )}
                </span>
                <span className="rounded-full border border-border bg-surface px-2 py-0.5 text-caption font-medium text-text-muted">
                  {usageTotals.anyReported
                    ? t("playground:inspector.reportedBadge", "Reported")
                    : t("playground:inspector.estimatedBadge", "Estimated")}
                </span>
              </div>

              <dl className="mt-2.5 grid grid-cols-3 gap-2 text-xs tabular-nums">
                <div className="rounded-md border border-border/70 bg-surface px-2.5 py-2">
                  <dt className="text-caption text-text-muted">
                    {t("playground:inspector.totalTokens", "Tokens")}
                  </dt>
                  <dd className="mt-0.5 font-semibold text-text">
                    {formatNumber(usageTotals.totalTokens)}
                  </dd>
                </div>
                <div className="rounded-md border border-border/70 bg-surface px-2.5 py-2">
                  <dt className="text-caption text-text-muted">
                    {t("playground:inspector.cachedTokens", "Cached")}
                  </dt>
                  <dd className="mt-0.5 font-semibold text-text">
                    {formatNumber(usageTotals.cachedTokens)}
                  </dd>
                </div>
                <div className="rounded-md border border-border/70 bg-surface px-2.5 py-2">
                  <dt className="text-caption text-text-muted">
                    {t("playground:inspector.estCost", "Est. cost")}
                  </dt>
                  <dd
                    data-testid="inspector-total-cost"
                    className="mt-0.5 font-semibold text-text"
                  >
                    {usageTotals.totalCostLabel}
                  </dd>
                </div>
              </dl>

              {turnUsageRows.length > 0 && (
                <div className="mt-3 space-y-1.5 border-t border-border/70 pt-2.5">
                  <div className="text-caption font-medium text-text-muted">
                    {t("playground:inspector.turnBreakdown", "Per-turn breakdown")}
                  </div>
                  <ul className="space-y-1.5">
                    {turnUsageRows.map(({ metrics }) => (
                      <li
                        key={metrics.messageId}
                        data-testid="inspector-usage-turn-row"
                        className="rounded-md border border-border/70 bg-surface px-2.5 py-2 text-caption tabular-nums"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate font-mono text-caption text-text-muted">
                            {metrics.messageId}
                          </span>
                          <span className="shrink-0 font-medium text-text">
                            {metrics.costLabel}
                          </span>
                        </div>
                        <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-0.5 text-caption text-text-subtle">
                          <span>
                            {t("playground:inspector.inTokens", "In")}:{" "}
                            {formatNumber(metrics.promptTokens)}
                          </span>
                          <span>
                            {t("playground:inspector.outTokens", "Out")}:{" "}
                            {formatNumber(metrics.completionTokens)}
                          </span>
                          {metrics.cachedTokens > 0 && (
                            <span>
                              {t("playground:inspector.cachedTokens", "Cached")}:{" "}
                              {formatNumber(metrics.cachedTokens)}
                            </span>
                          )}
                          <span>
                            {metrics.reported
                              ? t("playground:inspector.reportedBadge", "Reported")
                              : t("playground:inspector.estimatedBadge", "Estimated")}
                          </span>
                        </div>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </section>

            {runtimeContent}
          </div>
        )}

        {activeView === "exchanges" && (
          <div className="space-y-4">
            <PlaygroundSemanticTraceControls />
            <section aria-label={t("playground:inspector.exchangesTitle", "Recent turns")}>
              <div className="mb-2 flex items-center justify-between gap-2">
                <h3 className="text-xs font-medium text-text">
                  {t("playground:inspector.exchangesTitle", "Recent turns")}
                </h3>
                <span className="text-caption text-text-muted tabular-nums">
                  {reverseMessages.length}
                </span>
              </div>

              {reverseMessages.length === 0 ? (
                <div className="rounded-lg border border-border bg-surface2/30 px-3 py-4 text-center text-xs text-text-muted">
                  {t(
                    "playground:inspector.noExchanges",
                    "Send a message to inspect turns, tool calls, and payloads."
                  )}
                </div>
              ) : (
                <ul
                  data-testid="inspector-exchange-list"
                  className="space-y-2"
                >
                  {reverseMessages.map(({ msg, index }) => {
                    const messageId = String(
                      msg.id ||
                        (msg.serverMessageId != null
                          ? String(msg.serverMessageId)
                          : "") ||
                        `turn-${index + 1}`
                    )
                    const isAssistant = Boolean(
                      msg.isBot || msg.role === "assistant"
                    )
                    const toolCalls = msg.toolCalls || msg.tool_calls || []
                    const content = String(msg.message || "")
                    const isError = isAssistant && isChatErrorRecord(content)
                    const turnText = isError
                      ? formatChatErrorActionText(decodeChatErrorPayload(content), t)
                      : content
                    const thinkingText = isError ? null : extractThinkingText(msg)
                    const previewText = toChatTurnPreview(
                      turnText, isAssistant ? "assistant" : "user"
                    )
                    const timestamp = formatTimestamp(msg.createdAt)
                    const isExpanded = Boolean(expandedExchangeIds[messageId])
                    const hasDetails =
                      toolCalls.length > 0 || Boolean(thinkingText)

                    return (
                      <li
                        key={messageId}
                        data-testid="inspector-exchange-item"
                        data-message-id={messageId}
                        className="rounded-lg border border-border bg-surface p-2.5 text-xs"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-1.5">
                            <span
                              className={`rounded px-1.5 py-0.5 text-caption font-medium ${
                                isAssistant
                                  ? "bg-primary/10 text-primaryStrong"
                                  : "bg-surface2 text-text-muted"
                              }`}
                            >
                              {isAssistant
                                ? t("playground:inspector.roleAssistant", "Assistant")
                                : t("playground:inspector.roleUser", "User")}
                            </span>
                            <span className="truncate font-mono text-caption text-text-subtle">
                              {messageId}
                            </span>
                          </div>
                          <div className="flex shrink-0 items-center gap-1">
                            {timestamp && (
                              <span className="text-caption text-text-subtle tabular-nums">
                                {timestamp}
                              </span>
                            )}
                            <button
                              type="button"
                              aria-label={t(
                                "playground:inspector.copyTurn",
                                "Copy turn content"
                              )}
                              onClick={() =>
                                void handleCopy(messageId, turnText)
                              }
                              className="inline-flex size-7 shrink-0 items-center justify-center rounded-lg text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                            >
                              {copiedId === messageId ? (
                                <Check className="h-3 w-3" aria-hidden="true" />
                              ) : (
                                <Copy className="h-3 w-3" aria-hidden="true" />
                              )}
                            </button>
                          </div>
                        </div>

                        {previewText && (
                          <p className="mt-1.5 line-clamp-3 [overflow-wrap:anywhere] text-caption leading-relaxed text-text">
                            {previewText}
                          </p>
                        )}

                        {hasDetails && (
                          <div className="mt-2 flex flex-wrap items-center gap-1.5">
                            {toolCalls.length > 0 && (
                              <span className="inline-flex items-center gap-1 rounded-full border border-border bg-surface2 px-2 py-0.5 text-caption font-medium text-text-muted">
                                <Wrench className="h-2.5 w-2.5" aria-hidden="true" />
                                {toolCalls.length === 1
                                  ? t("playground:inspector.oneToolCall", "1 tool call")
                                  : t(
                                      "playground:inspector.manyToolCalls",
                                      `${toolCalls.length} tool calls`
                                    )}
                              </span>
                            )}
                            {thinkingText && (
                              <span className="inline-flex items-center gap-1 rounded-full border border-border bg-surface2 px-2 py-0.5 text-caption font-medium text-text-muted">
                                <Sparkles className="h-2.5 w-2.5" aria-hidden="true" />
                                {t("playground:inspector.thinkingBadge", "Thinking")}
                              </span>
                            )}
                            <button
                              type="button"
                              aria-expanded={isExpanded}
                              onClick={() =>
                                setExpandedExchangeIds((prev) => ({
                                  ...prev,
                                  [messageId]: !prev[messageId]
                                }))
                              }
                              className="ml-auto inline-flex items-center gap-0.5 text-caption font-medium text-text-muted hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                            >
                              {isExpanded ? (
                                <ChevronDown className="h-3 w-3" aria-hidden="true" />
                              ) : (
                                <ChevronRight className="h-3 w-3" aria-hidden="true" />
                              )}
                              {isExpanded
                                ? t("common:hide", "Hide")
                                : t("common:details", "Details")}
                            </button>
                          </div>
                        )}

                        {isExpanded && hasDetails && (
                          <div className="mt-2 space-y-2 border-t border-border/70 pt-2">
                            {thinkingText && (
                              <div className="rounded bg-surface2/60 p-2 text-caption text-text-muted whitespace-pre-wrap">
                                {thinkingText}
                              </div>
                            )}
                            {toolCalls.map((call, callIndex) => {
                              const toolName =
                                call.function?.name || call.name || "tool"
                              const rawArgs =
                                call.function?.arguments ?? call.arguments
                              const formattedArgs =
                                typeof rawArgs === "string"
                                  ? rawArgs
                                  : JSON.stringify(rawArgs ?? {}, null, 2)
                              return (
                                <div
                                  key={call.id || `${messageId}-tool-${callIndex}`}
                                  className="rounded border border-border/70 bg-surface2/40 p-2"
                                >
                                  <div className="font-mono text-caption font-medium text-text">
                                    {toolName}
                                  </div>
                                  <pre className="mt-1 overflow-x-auto whitespace-pre-wrap break-all font-mono text-caption text-text-muted">
                                    {formattedArgs}
                                  </pre>
                                </div>
                              )
                            })}
                          </div>
                        )}
                      </li>
                    )
                  })}
                </ul>
              )}
            </section>

            <section
              data-testid="inspector-request-snapshots"
              aria-label={t(
                "playground:inspector.requestSnapshotsTitle",
                "Captured API requests"
              )}
              className="border-t border-border pt-3"
            >
              <div className="mb-2 flex items-center justify-between gap-2">
                <h3 className="text-xs font-medium text-text">
                  {t(
                    "playground:inspector.requestSnapshotsTitle",
                    "Captured API requests"
                  )}
                </h3>
                {debugSnapshots.length > 0 && (
                  <button
                    type="button"
                    onClick={() => clearChatRequestDebugHistory()}
                    className="inline-flex items-center gap-1 rounded-lg px-1.5 py-0.5 text-caption font-medium text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                  >
                    <Trash2 className="h-3 w-3" aria-hidden="true" />
                    {t("common:clear", "Clear")}
                  </button>
                )}
              </div>

              {debugSnapshots.length === 0 ? (
                <p className="text-caption text-text-muted">
                  {t(
                    "playground:inspector.noCapturedRequests",
                    "Request payloads sent while this tab is open appear here (max 25)."
                  )}
                </p>
              ) : (
                <ul className="space-y-1.5">
                  {debugSnapshots.map((snapshot, idx) => {
                    const key = `${snapshot.sentAt}-${idx}`
                    const open = Boolean(expandedSnapshotKeys[key])
                    return (
                      <li
                        key={key}
                        className="rounded-md border border-border bg-surface p-2 text-caption"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <button
                            type="button"
                            aria-expanded={open}
                            onClick={() =>
                              setExpandedSnapshotKeys((prev) => ({
                                ...prev,
                                [key]: !prev[key]
                              }))
                            }
                            className="inline-flex min-w-0 items-center gap-1 font-mono text-caption font-medium text-text hover:text-primaryStrong focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                          >
                            {open ? (
                              <ChevronDown className="h-3 w-3 shrink-0" aria-hidden="true" />
                            ) : (
                              <ChevronRight className="h-3 w-3 shrink-0" aria-hidden="true" />
                            )}
                            <span className="truncate">
                              {snapshot.method} {snapshot.endpoint}
                            </span>
                          </button>
                          <div className="flex shrink-0 items-center gap-1">
                            <span className="rounded bg-surface2 px-1.5 py-0.5 text-caption text-text-muted">
                              {snapshot.mode}
                            </span>
                            <button
                              type="button"
                              aria-label={t(
                                "playground:inspector.copyPayload",
                                "Copy request payload"
                              )}
                              onClick={() =>
                                void handleCopy(
                                  key,
                                  JSON.stringify(snapshot.body, null, 2)
                                )
                              }
                              className="inline-flex size-7 shrink-0 items-center justify-center rounded-lg text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                            >
                              {copiedId === key ? (
                                <Check className="h-3 w-3" aria-hidden="true" />
                              ) : (
                                <Copy className="h-3 w-3" aria-hidden="true" />
                              )}
                            </button>
                          </div>
                        </div>
                        {open && (
                          <pre className="mt-2 max-h-60 overflow-auto rounded bg-surface2/60 p-2 font-mono text-caption text-text-muted">
                            {JSON.stringify(snapshot.body, null, 2)}
                          </pre>
                        )}
                      </li>
                    )
                  })}
                </ul>
              )}
            </section>
          </div>
        )}
      </div>
    </div>
  )
}
