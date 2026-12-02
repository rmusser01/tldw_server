import React from "react"

import { PlaygroundMessage } from "@/components/Common/Playground/Message"
import {
  type ChatSubmitResult,
  isChatSubmitSuccess,
  normalizeChatSubmitResult
} from "@/hooks/chat/chat-action-utils"
import { cancelChatMacroRun } from "@/services/chat-macros"
import type { Message } from "@/store/option"
import { useMessageOption } from "@/hooks/useMessageOption"
import type { AssistantSelection } from "@/types/assistant-selection"
import type { ChatScope } from "@/types/chat-scope"
import type {
  EffectiveWorkspaceAssistantDefault,
  WorkspacePersonaMemoryMode
} from "@/types/workspace"
import { sanitizeServerErrorMessage } from "@/utils/server-error-message"

import { ContextStagingCard } from "./ContextStagingCard"
import { MacroRunDetailDrawer } from "./MacroRunDetailDrawer"
import {
  MacroStatusCard,
  isChatMacroStatusComplete,
  type ChatMacroStatusMetadata
} from "./MacroStatusCard"
import {
  formatStagedSourceInsertText,
  getReadyStagedMediaIds
} from "./staging"
import type {
  ChatWorkspaceAssistantSource,
  ChatWorkspaceRuntimeState,
  StagedWorkspaceSource
} from "./types"
import { normalizeWorkspaceId } from "./workspaceIdentity"

export type WorkspaceChatPanelProps = {
  workspaceId?: string | null
  workspaceName?: string | null
  stagedSources: StagedWorkspaceSource[]
  onClearStagedSources: () => void
  onRemoveStagedSource?: (sourceId: string) => void
  backendAvailable: boolean
  effectiveAssistantDefault?: EffectiveWorkspaceAssistantDefault | null
  onRuntimeStateChange?: (state: ChatWorkspaceRuntimeState) => void
}

const noop = () => undefined

type WorkspacePanelMessage = Message &
  Partial<{
    content: string
    text: string
  }>

const getMessageText = (message: WorkspacePanelMessage): string => {
  if (typeof message?.message === "string") return message.message
  if (typeof message?.content === "string") return message.content
  if (typeof message?.text === "string") return message.text
  return ""
}

const getMessageRole = (message: WorkspacePanelMessage): "user" | "assistant" | "system" => {
  if (message?.role === "user" || message?.isBot === false) return "user"
  if (message?.role === "system") return "system"
  return "assistant"
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === "object" && !Array.isArray(value)

const optionalString = (value: unknown): string | null =>
  typeof value === "string" && value.trim() ? value : null

const optionalNumber = (value: unknown): number | null =>
  typeof value === "number" && Number.isFinite(value) ? value : null

const getChatMacroMetadata = (
  metadataExtra: unknown
): ChatMacroStatusMetadata | null => {
  if (!isRecord(metadataExtra) || !isRecord(metadataExtra.chat_macro)) return null
  const raw = metadataExtra.chat_macro
  const runId = optionalString(raw.run_id)
  const status = optionalString(raw.status)
  if (!runId || !status) return null

  return {
    run_id: runId,
    name: optionalString(raw.name),
    command: optionalString(raw.command),
    status,
    detail_url: optionalString(raw.detail_url),
    output_profile: optionalString(raw.output_profile),
    branch_count: optionalNumber(raw.branch_count)
  }
}

type InheritedWorkspacePersonaAssistant = AssistantSelection & { kind: "persona" }

const normalizePersonaMemoryMode = (
  value: WorkspacePersonaMemoryMode | null | undefined
): WorkspacePersonaMemoryMode => {
  return value === "read_write" ? "read_write" : "read_only"
}

const buildInheritedWorkspaceAssistant = (
  effectiveAssistantDefault: EffectiveWorkspaceAssistantDefault | null | undefined,
  workspaceReady: boolean
): InheritedWorkspacePersonaAssistant | null => {
  if (!workspaceReady || effectiveAssistantDefault?.status !== "available") {
    return null
  }
  if (
    effectiveAssistantDefault.assistantKind !== "persona" ||
    !effectiveAssistantDefault.assistantId
  ) {
    return null
  }

  const personaMemoryMode = normalizePersonaMemoryMode(
    effectiveAssistantDefault.personaMemoryMode
  )

  return {
    kind: "persona",
    id: effectiveAssistantDefault.assistantId,
    name: effectiveAssistantDefault.label ?? "Workspace Persona",
    metadata: {
      selectionMode: "tracked",
      source: "workspace",
      personaMemoryMode
    }
  }
}

export const WorkspaceChatPanel = ({
  workspaceId,
  workspaceName,
  stagedSources,
  onClearStagedSources,
  onRemoveStagedSource,
  backendAvailable,
  effectiveAssistantDefault,
  onRuntimeStateChange
}: WorkspaceChatPanelProps) => {
  const [draft, setDraft] = React.useState("")
  const draftRevision = React.useRef(0)
  const pendingSend = React.useRef<{ draftRevision: number } | null>(null)
  const [sendError, setSendError] = React.useState<string | null>(null)
  const [detailRunId, setDetailRunId] = React.useState<string | null>(null)
  const [macroStatusOverrides, setMacroStatusOverrides] = React.useState<
    Record<string, string>
  >({})
  const normalizedWorkspaceId = React.useMemo(
    () => normalizeWorkspaceId(workspaceId),
    [workspaceId]
  )
  const workspaceReady = normalizedWorkspaceId !== null
  const chatBackendAvailable = backendAvailable && workspaceReady

  const scope = React.useMemo<ChatScope>(
    () =>
      normalizedWorkspaceId
        ? { type: "workspace", workspaceId: normalizedWorkspaceId }
        : { type: "global" },
    [normalizedWorkspaceId]
  )
  const inheritedAssistant = React.useMemo(
    () => buildInheritedWorkspaceAssistant(effectiveAssistantDefault, workspaceReady),
    [effectiveAssistantDefault, workspaceReady]
  )
  const inheritedPersonaMemoryMode = inheritedAssistant
    ? normalizePersonaMemoryMode(
        effectiveAssistantDefault?.personaMemoryMode ?? null
      )
    : null
  const messageOptionArgs = React.useMemo(
    () =>
      inheritedAssistant
        ? {
            scope,
            inheritedAssistant,
            inheritedPersonaMemoryMode
          }
        : { scope },
    [inheritedAssistant, inheritedPersonaMemoryMode, scope]
  )

  const {
    messages,
    onSubmit,
    streaming,
    isLoading,
    isProcessing,
    stopStreamingRequest,
    selectedModel,
    selectedAssistant,
    selectedAssistantSource,
    serverChatAssistantKind,
    serverChatAssistantId
  } = useMessageOption({ ...messageOptionArgs, hydrateServerChat: true })

  const selectedMatchesWorkspaceAssistant =
    selectedAssistantSource === "workspace" &&
    selectedAssistant?.kind === "persona" &&
    inheritedAssistant?.kind === "persona" &&
    selectedAssistant.id === inheritedAssistant.id
  const restoredWorkspaceAssistant =
    !selectedAssistant &&
    inheritedAssistant?.kind === "persona" &&
    serverChatAssistantKind === "persona" &&
    serverChatAssistantId === inheritedAssistant.id
  const usingWorkspaceAssistant =
    Boolean(inheritedAssistant) &&
    (selectedMatchesWorkspaceAssistant ||
      restoredWorkspaceAssistant ||
      (selectedAssistantSource === "workspace" &&
        !selectedAssistant &&
        messages.length === 0))
  const assistantSource: ChatWorkspaceAssistantSource = usingWorkspaceAssistant
    ? "workspace"
    : selectedAssistant || serverChatAssistantKind || serverChatAssistantId
      ? "explicit"
      : effectiveAssistantDefault?.status === "unavailable"
        ? "unavailable"
        : "none"
  const runtimeSelectedPersonaLabel =
    assistantSource === "workspace"
      ? inheritedAssistant?.name ?? selectedAssistant?.name ?? null
      : selectedAssistant?.name ??
        (assistantSource === "explicit" && serverChatAssistantKind === "persona"
          ? "Persona"
          : null)

  React.useLayoutEffect(() => {
    setDraft("")
    setSendError(null)
    setMacroStatusOverrides({})
    return () => {
      pendingSend.current = null
    }
  }, [normalizedWorkspaceId])

  React.useEffect(() => {
    onRuntimeStateChange?.({
      backendAvailable: chatBackendAvailable,
      streaming,
      sendError,
      selectedModelLabel: selectedModel || "No model selected",
      hasModelSelected: Boolean(selectedModel),
      selectedPersonaLabel: runtimeSelectedPersonaLabel,
      assistantSource,
      workspaceAssistantDegradedReason:
        assistantSource === "unavailable"
          ? effectiveAssistantDefault?.degradedReason ?? null
          : null
    })
  }, [
    assistantSource,
    chatBackendAvailable,
    effectiveAssistantDefault?.degradedReason,
    onRuntimeStateChange,
    runtimeSelectedPersonaLabel,
    selectedModel,
    sendError,
    streaming
  ])

  const isSending = streaming || isLoading || isProcessing
  const hasStagedContext = stagedSources.length > 0
  const readyMediaIds = React.useMemo(
    () => getReadyStagedMediaIds(stagedSources),
    [stagedSources]
  )
  const hasReadyMedia = readyMediaIds.length > 0
  const hasUncarriedStagedContext = stagedSources.some(
    (source) =>
      source.availability !== "ready" ||
      typeof source.mediaId !== "number" ||
      !Number.isInteger(source.mediaId) ||
      source.mediaId <= 0
  )
  const trimmedDraft = draft.trim()
  const sendDisabled =
    !chatBackendAvailable ||
    isSending ||
    (!trimmedDraft && !hasStagedContext)
  const conversationInstanceId = normalizedWorkspaceId ?? "workspace-chat"

  const insertStagedSummary = React.useCallback(() => {
    const insertText = formatStagedSourceInsertText(stagedSources)
    if (!insertText) return

    draftRevision.current++
    setDraft((current) => {
      if (!current) return insertText
      const separator = current.endsWith("\n") ? "" : "\n\n"
      return `${current}${separator}${insertText}`
    })
    onClearStagedSources()
  }, [onClearStagedSources, stagedSources])

  const submitMessage = React.useCallback(async () => {
    if (sendDisabled || pendingSend.current) return

    const attempt = { draftRevision: draftRevision.current }
    pendingSend.current = attempt
    setSendError(null)
    const fallbackContext = formatStagedSourceInsertText(stagedSources).trim()
    const sendMessage =
      trimmedDraft && hasStagedContext && hasUncarriedStagedContext && fallbackContext
        ? `${trimmedDraft}\n\n${fallbackContext}`
        : trimmedDraft || fallbackContext

    try {
      const result = normalizeChatSubmitResult(
        (await onSubmit({
          message: sendMessage,
          image: "",
          requestOverrides: {
            ragMediaIds: readyMediaIds,
            fileRetrievalEnabled: hasReadyMedia,
            chatMode: hasReadyMedia ? "rag" : "normal",
            ...(usingWorkspaceAssistant && inheritedAssistant
              ? {
                  assistant_kind: "persona",
                  assistant_id: inheritedAssistant.id,
                  persona_memory_mode: inheritedPersonaMemoryMode ?? "read_only"
                }
              : {})
          }
        })) as ChatSubmitResult | undefined
      )

      if (pendingSend.current !== attempt) return
      if (isChatSubmitSuccess(result)) {
        if (draftRevision.current === attempt.draftRevision) setDraft("")
        if (onRemoveStagedSource) {
          stagedSources.forEach((source) => onRemoveStagedSource(source.sourceId))
        } else if (hasStagedContext) {
          onClearStagedSources()
        }
        return
      }

      if (result.status === "skipped") {
        return
      }

      setSendError(result.errorMessage || "Send failed")
    } catch {
      if (pendingSend.current === attempt) setSendError("Send failed")
    } finally {
      if (pendingSend.current === attempt) pendingSend.current = null
    }
  }, [
    hasReadyMedia,
    hasStagedContext,
    hasUncarriedStagedContext,
    inheritedAssistant,
    inheritedPersonaMemoryMode,
    onClearStagedSources,
    onRemoveStagedSource,
    onSubmit,
    readyMediaIds,
    sendDisabled,
    stagedSources,
    trimmedDraft,
    usingWorkspaceAssistant
  ])

  const handleSubmit = React.useCallback(
    (event: React.FormEvent<HTMLFormElement>) => {
      event.preventDefault()
      void submitMessage()
    },
    [submitMessage]
  )

  const handleComposerKeyDown = React.useCallback(
    (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !event.nativeEvent.isComposing) {
        event.preventDefault()
        void submitMessage()
      }
    },
    [submitMessage]
  )

  const handleCancelMacroRun = React.useCallback(async (runId: string) => {
    setSendError(null)
    try {
      const response = await cancelChatMacroRun(runId)
      if (!response.ok || !response.data) {
        setSendError(
          sanitizeServerErrorMessage(
            response.error,
            `Unable to cancel macro run (${response.status})`
          )
        )
        return
      }
      setMacroStatusOverrides((current) => ({
        ...current,
        [runId]: response.data.status
      }))
    } catch (error) {
      setSendError(sanitizeServerErrorMessage(error, "Unable to cancel macro run"))
    }
  }, [])

  const handleOpenMacroRunDetail = React.useCallback((runId: string) => {
    setDetailRunId(runId)
  }, [])

  return (
    <section
      aria-label="Chat workspace panel"
      className="flex h-full min-h-0 flex-col bg-background text-text"
    >
      <div className="border-b border-border px-4 py-3">
        <h2 className="text-sm font-semibold">
          {workspaceName ? `${workspaceName} chat` : "Workspace chat"}
        </h2>
      </div>

      <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto px-4 py-3">
        {Array.isArray(messages) && messages.length > 0 ? (
          messages.map((message: WorkspacePanelMessage, index: number) => {
            const rawMacroMetadata = getChatMacroMetadata(message?.metadataExtra)
            const macroMetadata = rawMacroMetadata
              ? {
                  ...rawMacroMetadata,
                  status:
                    macroStatusOverrides[rawMacroMetadata.run_id] ||
                    rawMacroMetadata.status
                }
              : null
            if (macroMetadata && !isChatMacroStatusComplete(macroMetadata.status)) {
              return (
                <MacroStatusCard
                  key={macroMetadata.run_id}
                  metadata={macroMetadata}
                  onCancel={handleCancelMacroRun}
                  onOpenDetail={handleOpenMacroRunDetail}
                />
              )
            }

            const role = getMessageRole(message)
            const messageText = getMessageText(message)
            const messageId =
              message?.id != null ? String(message.id) : `workspace-message-${index}`

            return (
              <PlaygroundMessage
                key={messageId}
                conversationInstanceId={conversationInstanceId}
                messageId={messageId}
                message={messageText}
                images={message?.images}
                documents={message?.documents}
                toolCalls={message?.toolCalls}
                toolResults={message?.toolResults}
                currentMessageIndex={index}
                totalMessages={messages.length}
                isBot={role !== "user"}
                name={message?.name ?? (role === "user" ? "You" : "Assistant")}
                role={role}
                isProcessing={false}
                isStreaming={Boolean(streaming && index === messages.length - 1)}
                createdAt={message?.createdAt}
                metadataExtra={message?.metadataExtra}
                dynamicUISurface="workspace"
                hideEditAndRegenerate
                hideContinue
                onRegenerate={noop}
                onEditFormSubmit={noop}
                onContinue={noop}
              />
            )
          })
        ) : (
          <p className="rounded-md border border-dashed border-border bg-surface px-3 py-2 text-sm text-text-muted">
            Start a workspace chat from the composer below.
          </p>
        )}
      </div>

      <div className="flex flex-col gap-3 border-t border-border bg-surface2/40 px-4 py-3">
        {hasStagedContext ? (
          <ContextStagingCard
            sources={stagedSources}
            isSending={isSending}
            canSend={chatBackendAvailable}
            onClear={onClearStagedSources}
            onInsert={insertStagedSummary}
            onSend={submitMessage}
            onRemoveSource={onRemoveStagedSource}
          />
        ) : null}

        {(streaming || isProcessing || isLoading) ? (
          <div className="flex items-center justify-between gap-3 text-sm text-text-muted">
            <span>{streaming ? "Streaming" : "Sending"}</span>
            {streaming ? (
              <button
                type="button"
                className="inline-flex min-h-[32px] items-center rounded-md border border-border px-3 py-1.5 text-sm font-medium text-text transition-colors hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                onClick={() => stopStreamingRequest()}
                aria-label="Stop generating"
              >
                Stop generating
              </button>
            ) : null}
          </div>
        ) : null}

        {sendError ? (
          <p className="text-sm font-medium text-danger" role="alert">
            {sendError}
          </p>
        ) : null}

        {!workspaceReady ? (
          <p
            className="text-sm text-text-muted"
            role="status"
            aria-live="polite"
          >
            Loading workspace context
          </p>
        ) : null}

        <form className="flex flex-col gap-2" onSubmit={handleSubmit}>
          <textarea
            aria-label="Chat workspace message"
            className="min-h-[88px] resize-y rounded-md border border-border bg-background px-3 py-2 text-sm text-text outline-none transition-colors placeholder:text-text-muted focus:border-primary focus:ring-2 focus:ring-focus"
            value={draft}
            onChange={(event) => {
              draftRevision.current++
              setDraft(event.target.value)
            }}
            onKeyDown={handleComposerKeyDown}
            placeholder="Ask about this workspace"
          />
          <div className="flex justify-end">
            <button
              type="submit"
              className="inline-flex min-h-[36px] items-center rounded-md bg-primary px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-primaryStrong focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50"
              disabled={sendDisabled}
              aria-label="Send message"
            >
              Send message
            </button>
          </div>
        </form>
      </div>

      <MacroRunDetailDrawer
        runId={detailRunId}
        open={Boolean(detailRunId)}
        onClose={() => setDetailRunId(null)}
      />
    </section>
  )
}
