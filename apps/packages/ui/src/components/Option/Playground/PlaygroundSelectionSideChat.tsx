import React from "react"
import { useChatTurnSizes } from "@/hooks/useChatTurnSizes"
import { ChatTranscriptLog, ChatTranscriptTurn } from "@/components/Common/ChatTranscriptLog"
import { MarkdownPreview } from "@/components/Common/MarkdownPreview"
import { useChatCopy } from "@/hooks/useChatCopy"
import { useTranslation } from "react-i18next"
import {
  Check,
  Copy,
  MessageSquareQuote,
  RotateCcw,
  Send,
  Square,
  StickyNote,
  Trash2
} from "lucide-react"
import { TldwChatService, type TldwChatOptions } from "@/services/tldw/TldwChat"
import type { ChatMessage } from "@/services/tldw/TldwApiClient"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import { isExplicitRequestCancellation } from "@/services/request-events"
import { describeChatRequestError } from "@/utils/server-error-message"
import { observeReplyModel } from "@/utils/chat-model-label"
import { normalizeChatModelId } from "@/utils/chat-model-availability"
import {
  parseProviderQualifiedModelSelection,
  resolveApiProviderForModel
} from "@/utils/resolve-api-provider"
import type { TranscriptSelectionPayload } from "./TranscriptSelectionPill"

interface SideChatTurn {
  id: string
  role: "user" | "assistant"
  content: string
  timestamp: number
  model?: string
  error?: string | null
}

export interface PlaygroundSelectionSideChatProps {
  seed: TranscriptSelectionPayload | null
  selectedModel?: string | null
  /** Optional dependency injection for tests; production creates an isolated TldwChatService. */
  chatService?: Pick<TldwChatService, "streamMessage" | "cancelStream">
  onSaveTurnToNote?: (payload: TranscriptSelectionPayload) => void | Promise<void>
  onDiscard: () => void
}

/**
 * Isolated ephemeral Selection Side-Chat (Horizon 1.5 / R05).
 * Runs its own dedicated TldwChatService instance and local React state —
 * never reads or mutates the main conversation's ADR-049 history store.
 */
export const PlaygroundSelectionSideChat: React.FC<
  PlaygroundSelectionSideChatProps
> = ({ seed, selectedModel, chatService, onSaveTurnToNote, onDiscard }) => {
  const { t } = useTranslation(["playground", "common"])
  const sizes = useChatTurnSizes()
  const ownedServiceRef = React.useRef<TldwChatService | null>(null)
  const service = React.useMemo(() => {
    if (chatService) return chatService
    if (!ownedServiceRef.current) {
      ownedServiceRef.current = new TldwChatService()
    }
    return ownedServiceRef.current
  }, [chatService])

  const [turns, setTurns] = React.useState<SideChatTurn[]>([])
  const [draft, setDraft] = React.useState("")
  const [isStreaming, setIsStreaming] = React.useState(false)
  const { copiedId, handleCopy } = useChatCopy()
  const generationRef = React.useRef(0)
  const seedKey = seed
    ? `${seed.messageId ?? ""}::${seed.excerpt}`
    : ""

  // Reset ephemeral thread when quote seed changes
  React.useEffect(() => {
    generationRef.current += 1
    service.cancelStream()
    setTurns([])
    setDraft("")
    setIsStreaming(false)
  }, [seedKey, service])

  // Clear isolated ephemeral side-chat on account/server boundary switches
  React.useEffect(() => {
    return watchChatAccountChanges(() => {
      generationRef.current += 1
      service.cancelStream()
      setTurns([])
      setDraft("")
      setIsStreaming(false)
      onDiscard()
    })
  }, [onDiscard, service])

  // Cancel any in-flight stream on unmount
  React.useEffect(() => {
    return () => {
      generationRef.current += 1
      service.cancelStream()
    }
  }, [service])

  const sendQuestion = React.useCallback(
    async (questionText: string, baseTurns: SideChatTurn[]) => {
      const trimmed = questionText.trim()
      if (!trimmed || !seed || isStreaming) return
      const modelId = String(selectedModel || "").trim()
      const timestamp = Date.now()
      const assistantTurnId = `a-${timestamp}`
      const nextTurns: SideChatTurn[] = [
        ...baseTurns,
        { id: `u-${timestamp}`, role: "user", content: trimmed, timestamp },
        {
          id: assistantTurnId,
          role: "assistant",
          content: "",
          timestamp,
          model: modelId || undefined,
          error: modelId ? null : t(
            "playground:sideChat.noModelError",
            "Select a model in the main chat before asking a side-chat question."
          )
        }
      ]
      setTurns(nextTurns)
      if (!modelId) return

      const generation = ++generationRef.current
      const isCurrent = () => generationRef.current === generation
      setIsStreaming(true)

      try {
        const apiProvider = await resolveApiProviderForModel({ modelId })
        if (!isCurrent()) return
        const parsed = parseProviderQualifiedModelSelection(modelId)
        const options = {
          model: normalizeChatModelId(parsed.modelId),
          apiProvider,
          stream: true
        } satisfies TldwChatOptions

        const systemMessage: ChatMessage = {
          role: "system",
          content: [
            "You are answering a focused side-chat question about a highlighted excerpt from a conversation.",
            "Keep answers concise, grounded in the excerpt, and directly helpful.",
            `Selected excerpt:\n"""\n${seed.excerpt}\n"""`,
            seed.surroundingText
              ? `Surrounding message context:\n"""\n${seed.surroundingText}\n"""`
              : ""
          ]
            .filter(Boolean)
            .join("\n\n")
        }

        const chatHistory: ChatMessage[] = [
          systemMessage,
          ...baseTurns.map((turn) => ({
            role: turn.role,
            content: turn.content
          })),
          { role: "user", content: trimmed }
        ]

        const chunks: string[] = []
        const onChunk = observeReplyModel(model => {
          if (!isCurrent()) return
          setTurns(prev => prev.map(turn =>
            turn.id === assistantTurnId ? { ...turn, model } : turn
          ))
        })
        for await (const chunk of service.streamMessage(chatHistory, options, onChunk)) {
          if (!isCurrent()) return
          chunks.push(chunk)
          const accumulated = chunks.join("")
          setTurns((prev) =>
            prev.map((turn) =>
              turn.id === assistantTurnId
                ? { ...turn, content: accumulated, error: null }
                : turn
            )
          )
        }
      } catch (error) {
        if (!isCurrent() || isExplicitRequestCancellation(error)) return
        const message = describeChatRequestError(error, t)
        setTurns((prev) =>
          prev.map((turn) =>
            turn.id === assistantTurnId ? { ...turn, error: message } : turn
          )
        )
      } finally {
        if (isCurrent()) {
          setIsStreaming(false)
        }
      }
    },
    [isStreaming, seed, selectedModel, service, t]
  )

  const handleSubmit = (event: React.FormEvent) => {
    event.preventDefault()
    const question = draft.trim()
    if (!question || isStreaming) return
    setDraft("")
    void sendQuestion(question, turns)
  }

  const handleStop = () => {
    generationRef.current += 1
    service.cancelStream()
    setIsStreaming(false)
  }

  const handleRetryLast = () => {
    if (isStreaming) return
    const lastUserIndex = [...turns]
      .reverse()
      .findIndex((turn) => turn.role === "user")
    if (lastUserIndex < 0) return
    const actualIndex = turns.length - 1 - lastUserIndex
    const lastQuestion = turns[actualIndex].content
    const priorTurns = turns.slice(0, actualIndex)
    void sendQuestion(lastQuestion, priorTurns)
  }

  if (!seed) {
    return (
      <div
        data-testid="playground-selection-sidechat-empty"
        className="flex h-full flex-col items-center justify-center px-4 py-8 text-center text-caption text-text-muted"
      >
        <MessageSquareQuote
          className="mb-2 size-6 text-text-subtle"
          aria-hidden="true"
        />
        <p className="font-medium text-text">
          {t("playground:sideChat.emptyTitle", "Selection Side-Chat")}
        </p>
        <p className="mt-1 max-w-xs text-text-muted">
          {t(
            "playground:sideChat.emptyDescription",
            "Highlight any text in the transcript and choose Ask side-chat to explore a tangent without cluttering your main thread."
          )}
        </p>
      </div>
    )
  }

  return (
    <div
      data-testid="playground-selection-sidechat"
      className="flex h-full min-h-0 flex-col text-caption"
    >
      <div className="shrink-0 border-b border-border bg-surface2/40 px-3 py-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex min-w-0 items-center gap-1.5 font-medium text-text-muted">
            <MessageSquareQuote className="size-3.5 shrink-0" aria-hidden="true" />
            <span className="min-w-0 break-words">
              {t(
                "playground:sideChat.ephemeralBadge",
                "Ephemeral · Not saved to main chat"
              )}
            </span>
          </span>
          <button
            type="button"
            data-testid="sidechat-discard-button"
            onClick={() => {
              handleStop()
              onDiscard()
            }}
            className="inline-flex min-h-7 shrink-0 items-center gap-1 rounded-lg px-2 font-medium text-text-muted hover:bg-surface hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            <Trash2 className="size-3" aria-hidden="true" />
            <span>{t("common:discard", "Discard")}</span>
          </button>
        </div>
        <blockquote className="mt-2 line-clamp-4 break-words border-l-2 border-border pl-2.5 italic text-text">
          {seed.excerpt}
        </blockquote>
      </div>

      <ChatTranscriptLog
        messages={turns}
        label={t("playground:sideChat.emptyTitle", "Selection Side-Chat")}
        isStreaming={isStreaming}
        className="min-h-0 flex-1 space-y-3 overflow-y-auto px-3 py-3">
        {turns.length === 0 ? (
          <div className="space-y-2 text-text-muted">
            <p>
              {t(
                "playground:sideChat.promptHint",
                "Ask a focused question about the quoted passage. Responses stay isolated from the main conversation unless you save them to Notes."
              )}
            </p>
            <div className="flex flex-wrap gap-1.5">
              {[
                t(
                  "playground:sideChat.quickExplain",
                  "Explain this in simpler terms"
                ),
                t(
                  "playground:sideChat.quickVerify",
                  "What assumptions does this rely on?"
                )
              ].map((suggestion) => (
                <button
                  key={suggestion}
                  type="button"
                  onClick={() => void sendQuestion(suggestion, turns)}
                  className="max-w-full break-words rounded-lg border border-border bg-surface px-2.5 py-1 text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                >
                  {suggestion}
                </button>
              ))}
            </div>
          </div>
        ) : (
          turns.map((turn, index) => {
            const isLast = index === turns.length - 1
            return (
              <ChatTranscriptTurn
                key={turn.id}
                message={turn}
                position={index + 1}
                total={turns.length}
                data-testid={`sidechat-turn-${turn.role}`}
                className={`rounded-lg border px-3 py-2 ${
                  turn.role === "user"
                    ? "border-border bg-surface2/60 text-text"
                    : "border-border bg-surface text-text"
                }`}
              >
                <div className="mb-1 flex flex-wrap items-center justify-between gap-2 font-medium text-text-muted">
                  <span>
                    {turn.role === "user"
                      ? t("common:you", "You")
                      : t("playground:inspector.roleAssistant", "Assistant")}
                  </span>
                  {turn.role === "assistant" && turn.content && (
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        aria-label={t("common:copy", "Copy")}
                        onClick={() => void handleCopy(turn.id, turn.content)}
                        className="inline-flex size-7 shrink-0 items-center justify-center rounded-lg hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                      >
                        {copiedId === turn.id ? (
                          <Check className="size-3" aria-hidden="true" />
                        ) : (
                          <Copy className="size-3" aria-hidden="true" />
                        )}
                      </button>
                      {onSaveTurnToNote && (
                        <button
                          type="button"
                          data-testid="sidechat-save-note-button"
                          aria-label={t(
                            "playground:selection.saveToNote",
                            "Save to Note"
                          )}
                          title={t(
                            "playground:selection.saveToNote",
                            "Save to Note"
                          )}
                          onClick={() =>
                            void onSaveTurnToNote({
                              excerpt: turn.content,
                              messageId: seed.messageId,
                              serverMessageId: seed.serverMessageId,
                              role: "assistant",
                              surroundingText: seed.excerpt
                            })
                          }
                          className="inline-flex size-7 shrink-0 items-center justify-center rounded-lg hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                        >
                          <StickyNote className="size-3" aria-hidden="true" />
                        </button>
                      )}
                      {isLast && !isStreaming && (
                        <button
                          type="button"
                          aria-label={t("common:retry", "Retry")}
                          onClick={handleRetryLast}
                          className="inline-flex size-7 shrink-0 items-center justify-center rounded-lg hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                        >
                          <RotateCcw className="size-3" aria-hidden="true" />
                        </button>
                      )}
                    </div>
                  )}
                </div>
                {turn.role === "assistant" && turn.content ? (
                  <MarkdownPreview
                    content={turn.content}
                    variant="compact"
                    nestHeadings
                    allowExternalImages={false}
                    size="base"
                    className={`${sizes.assistant} [overflow-wrap:anywhere]`}
                  />
                ) : (turn.content || (isStreaming && isLast && !turn.error)) && (
                  <p className={`${sizes[turn.role]} whitespace-pre-wrap break-words leading-relaxed`}>
                    {turn.content || t("common:loading.title", "Loading…")}
                  </p>
                )}
                {turn.error && (
                  <p role="alert" className="break-words text-danger">
                    {turn.error}
                  </p>
                )}
              </ChatTranscriptTurn>
            )
          })
        )}
      </ChatTranscriptLog>

      <form
        onSubmit={handleSubmit}
        className="shrink-0 border-t border-border bg-surface p-2.5"
      >
        <div className="flex items-end gap-2">
          <textarea
            data-testid="sidechat-input"
            aria-label={t(
              "playground:sideChat.inputAria",
              "Ask about the selected text"
            )}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault()
                handleSubmit(event)
              }
            }}
            rows={2}
            placeholder={t(
              "playground:sideChat.inputPlaceholder",
              "Ask about this selection…"
            )}
            className="min-h-[44px] min-w-0 flex-1 resize-none rounded-lg border border-border bg-surface2/50 px-2.5 py-2 text-caption text-text placeholder:text-text-subtle focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          />
          {isStreaming ? (
            <button
              type="button"
              data-testid="sidechat-stop-button"
              onClick={handleStop}
              aria-label={t("common:stop", "Stop")}
              className="inline-flex min-h-11 min-w-11 items-center justify-center rounded-lg border border-border bg-surface2 text-text hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              <Square className="size-3.5" aria-hidden="true" />
            </button>
          ) : (
            <button
              type="submit"
              data-testid="sidechat-send-button"
              disabled={!draft.trim()}
              aria-label={t("common:send", "Send")}
              className="inline-flex min-h-11 min-w-11 items-center justify-center rounded-lg bg-primary text-primary-foreground hover:bg-primaryStrong disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              <Send className="size-3.5" aria-hidden="true" />
            </button>
          )}
        </div>
      </form>
    </div>
  )
}
