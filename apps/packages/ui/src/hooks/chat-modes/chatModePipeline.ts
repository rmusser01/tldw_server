import { WORKSPACE_RAG_SOURCES_KEY, projectWorkspaceRagSources } from "@/utils/workspace-rag-sources"
import { verifyWorkspaceAnswer, uncheckedAnswerVerification } from "@/services/workspace-claim-verification"
import { CLAIM_VERIFICATION_KEY } from "@/utils/claim-verification"
import { DOCUMENT_CHAT_SOURCES, projectDocumentChatCitations } from "@/utils/document-chat-citations"
import { NativeHistoryBranchChoice, NativeHistoryBranchRefusal, NativeHistoryEditRefusal } from "@/hooks/chat/native-character-preflight"
import type { BaseMessage } from "@/types/messages"
import {
  appendSelectedUser,
  finalizeHistorySelection,
  prepareHistoryContext,
  nativeHistoryMessagePayload,
  parseNativeHistoryAdmission
} from "@/services/chat-history-selection"
import { prepareHistoryDurableTurn, parseHistoryDurableResult } from "@/services/history-durable-turn"
import { canonicalHistoryJson } from "@/db/dexie/history-selection"
import type { ChatCompletionRequest } from "@/services/tldw/TldwApiClient"
import { excludeLocalRagDiagnostics, getLocalRagDiagnosticUser, isLocalRagDiagnosticInfo } from "@/utils/local-rag-diagnostic"
import { startTransition } from "react"
import { generateID } from "@/db/dexie/helpers"
import { getModelNicknameByID } from "@/db/dexie/nickname"
import {
  isReasoningEnded, isReasoningStarted, isReasoningOnlyResponse,
  MISSING_FINAL_ANSWER_MESSAGE
} from "@/libs/reasoning"
import { pageAssistModel } from "@/models"
import type { ActorSceneSend } from "@/hooks/chat/actor-scene-source"
import type { ActorSettings } from "@/types/actor"
import type { ChatDocuments } from "@/models/ChatTypes"
import type {
  HistorySendTurn,
  SaveMessageData,
  SaveMessageErrorData
} from "@/types/chat-modes"
import { buildAssistantErrorContent, getChatProviderErrorPayload } from "@/utils/chat-error-message"
import { formatChatModelLabel } from "@/utils/chat-model-label"
import { applyMcpModuleDisclosureFromToolCalls } from "@/utils/mcp-disclosure"
import {
  buildMessageVariant,
  getLastUserMessageId,
  normalizeMessageVariants,
  applyVariantToMessage,
  type MessageVariant,
  updateActiveVariant
} from "@/utils/message-variants"
import {
  consumeStreamingChunk,
  type StreamingChunk
} from "@/utils/streaming-chunks"
import {
  PROVIDER_CONTINUATION_KEY,
  RETAINED_THINKING_KEY,
  sanitizeProviderContinuation,
  sanitizeRetainedThinking,
  type ProviderContinuationV1,
  type RetainedThinkingBlock
} from "@/utils/retained-thinking"
import {
  CITATION_PROVENANCE_KEY,
  RESEARCH_PROVENANCE_KEY,
  buildCitationProvenanceBundle,
  verifyCitationProvenanceEntries
} from "@/utils/citation-provenance"
import { parseProviderQualifiedModelSelection } from "@/utils/resolve-api-provider"
import { buildMessageSteeringSnippet } from "@/utils/message-steering"
import { useStoreMessageOption } from "@/store/option"
import type { ChatHistory, Message, ToolChoice } from "~/store/option"
import type { ToolCall } from "@/types/tool-calls"
import type { ChatResearchContext } from "@/services/tldw/TldwApiClient"
import type {
  MessageSteeringFlags,
  MessageSteeringPromptTemplates
} from "@/types/message-steering"
import {
  IMAGE_GENERATION_ASSISTANT_MESSAGE_TYPE,
  IMAGE_GENERATION_USER_MESSAGE_TYPE,
  normalizeImageGenerationVariantBundle,
  type ImageGenerationEventSyncPolicy
} from "@/utils/image-generation-chat"
import { OPENUI_SYSTEM_PROMPT } from "@/utils/dynamic-ui-openui-prompt"
import { buildDynamicUIEnvelope } from "@/utils/dynamic-ui"
import {
  chatSubmitFailed,
  chatSubmitSkipped,
  chatSubmitSubmitted,
  type ChatSubmitResult
} from "@/hooks/chat/chat-action-utils"
import { isAbortLikeError } from "@/hooks/chat/abort-turn-cleanup"
import {
  interruptionGenerationInfo,
  DEFAULT_INTERRUPTION_REASON,
  STOPPED_INTERRUPTION_REASON
} from "@/services/history-turn-keep"
import type { HistoryTurnOutcome } from "@/db/dexie/types"
import type { DynamicUIRequest } from "@/types/dynamic-ui"
import type { MessageMetadataExtra } from "@/store/option"
import type { ServicePromptSnapshot } from "@/services/service-prompts"
import type { ChatModelSettings } from "@/store/model"
import type { ChatTurnIdentity } from "@/services/tldw/TldwApiClient"
import type { KnownServicePromptId } from "@/services/tldw/domains/service-prompts"
import { createServicePromptScopeChangedError, isRequestConfigScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import { decodeChatErrorPayload } from "@/utils/chat-error-message"
import { isOutputLimitFinishReason, markOutputLimitedReply } from "@/utils/output-limit-reply"

// Only a structured pre-admission policy refusal makes an ordinary Send safe again.
const isProviderDisabledHttpRefusal = (error: unknown): boolean => {
  let current = error
  for (let depth = 0; depth < 8 && current && typeof current === "object"; depth++) {
    const record = current as {
      status?: unknown; details?: { detail?: unknown }; detail?: unknown; cause?: unknown
    }
    const detail = record.details?.detail ?? record.detail
    if (record.status === 403 && detail && typeof detail === "object" &&
        (detail as { error_code?: unknown }).error_code === "provider_disabled") return true
    current = record.cause
  }
  return false
}

const STREAMING_UPDATE_INTERVAL_MS = 80
const EMPTY_RESPONSE_ERROR_MESSAGE = "No response text was returned."
let didLogPipelineSetHistoryMissing = false

export type ChatModeParamsBase = {
  claimVerificationWorkspaceId?: string
  saveToDb?: boolean
  onResponseDispatch?: () => void
  historyTurn?: HistorySendTurn
  actorSceneSend?: ActorSceneSend
  selectedModel: string
  useOCR: boolean
  toolChoice?: ToolChoice
  conversationId?: string
  currentChatModelSettings?: ChatModelSettings | null
  tldwTurn?: ChatTurnIdentity
  setMessages: (messages: Message[] | ((prev: Message[]) => Message[])) => void
  saveMessageOnSuccess: (data: SaveMessageData) => Promise<string | null>
  saveMessageOnError: (data: SaveMessageErrorData) => Promise<string | null>
  setHistory: (history: ChatHistory) => void
  setIsProcessing: (value: boolean) => void
  setStreaming: (value: boolean) => void
  setAbortController: (controller: AbortController | null) => void
  // Returns true (and releases ownership) only if this turn still owns the
  // shared abort controller identified by `signal`. Used so a finishing turn
  // does not clobber a newer in-flight turn's streaming flag / controller.
  // When omitted, callers get the previous unconditional reset behavior.
  ownsAbortController?: (signal: AbortSignal) => boolean
  releaseAbortControllerIfOwned?: (signal: AbortSignal) => boolean
  // Scope leases use a derived signal. When that signal aborts without a user
  // cancellation, discard the entire turn so no old-scope output is saved.
  discardCurrentTurnOnAbort?: () => boolean
  // True when the user pressed Stop, so a kept partial reply reads "Stopped"
  // rather than "Interrupted" (CS-04).
  wasStoppedByUser?: () => boolean
  historyId: string | null
  setHistoryId: (id: string, options?: { preserveServerChatId?: boolean }) => void
  actorSettings?: ActorSettings
  documents?: ChatDocuments
  clusterId?: string
  userMessageType?: string
  assistantMessageType?: string
  modelIdOverride?: string
  userMessageId?: string
  assistantMessageId?: string
  userParentMessageId?: string | null
  assistantParentMessageId?: string | null
  historyForModel?: ChatHistory
  messageForModel?: string
  regenerateFromMessage?: Message
  messageSteering?: MessageSteeringFlags
  messageSteeringPrompts?: MessageSteeringPromptTemplates
  imageEventSyncPolicy?: ImageGenerationEventSyncPolicy
  researchContext?: ChatResearchContext
  dynamicUIRequest?: DynamicUIRequest
  userMetadataExtra?: MessageMetadataExtra
  servicePromptSnapshot?: ServicePromptSnapshot
}

export type ChatModeContext<TParams extends ChatModeParamsBase> = TParams & {
  message: string
  image: string
  isRegenerate: boolean
  messages: Message[]
  history: ChatHistory
  signal: AbortSignal
  createdAt: number
  generateMessageId: string
  resolvedUserMessageId?: string
  resolvedAssistantMessageId: string
  resolvedAssistantParentMessageId: string | null
  resolvedModelId: string
  userModelId?: string
  modelInfo: { model_name: string; model_avatar?: string } | null
  regenerateVariants: MessageVariant[]
  /** Supplied by the pipeline for mode-local auxiliary preparation boundaries. */
  assertPreparationCurrent?: () => void
}

export type ChatModePrompt = {
  chatHistory: Array<BaseMessage | ChatHistory[number]>
  humanMessage?: any
  nativeCurrentInput?: Array<BaseMessage | ChatHistory[number]>
  sources?: unknown[]
  citationSources?: Array<Record<string, unknown>>
  rawRagResponse?: Record<string, unknown> | null
  promptId?: string
  promptContent?: string
  /** The answer's web search returned (with or without results). */
  webSearchRan?: boolean
  /** The answer's web search threw; it was answered without web results. */
  webSearchFailed?: boolean
}

export type ChatModePreflightResult = {
  handled: true
  fullText: string
  sources?: unknown[]
  images?: string[]
  generationInfo?: unknown
  promptId?: string
  promptContent?: string
  saveToDb?: boolean
  conversationId?: string
  skipHistoryAppend?: boolean
}

export const getRequiredServicePrompt = (
  snapshot: ServicePromptSnapshot | undefined,
  id: KnownServicePromptId
) => {
  const resolved = snapshot?.definitions[id]
  if (!resolved) {
    throw new Error(`Service Prompt snapshot is missing ${id}.`)
  }
  return resolved
}

export type ChatModeMessageSetup = {
  targetMessageId: string
  initialFullText?: string
}

export type ChatModeDefinition<TParams extends ChatModeParamsBase> = {
  id: string
  buildUserMessage?: (ctx: ChatModeContext<TParams>) => Message
  buildAssistantMessage?: (ctx: ChatModeContext<TParams>) => Message
  setupMessages?: (ctx: ChatModeContext<TParams>) => ChatModeMessageSetup
  preparePrompt: (ctx: ChatModeContext<TParams>) => Promise<ChatModePrompt>
  preflight?: (
    ctx: ChatModeContext<TParams>
  ) => Promise<ChatModePreflightResult | null>
  updateHistory?: (
    ctx: ChatModeContext<TParams>,
    fullText: string
  ) => ChatHistory
  isContinue?: boolean
  extractGenerationInfo?: (output: unknown) => unknown
}

const defaultExtractGenerationInfo = (output: any) =>
  output?.generations?.[0][0]?.generationInfo

const extractToolCalls = (generationInfo: unknown): ToolCall[] | undefined => {
  if (!generationInfo || typeof generationInfo !== "object") return undefined
  const candidate =
    (generationInfo as any).tool_calls ?? (generationInfo as any).toolCalls
  return Array.isArray(candidate) ? (candidate as ToolCall[]) : undefined
}

export const runChatPipeline = async <TParams extends ChatModeParamsBase>(
  mode: ChatModeDefinition<TParams>,
  message: string,
  image: string,
  isRegenerate: boolean,
  messages: Message[],
  history: ChatHistory,
  signal: AbortSignal,
  params: TParams
): Promise<ChatSubmitResult> => {
  const {
    selectedModel: rawSelectedModel,
    toolChoice,
    setMessages,
    saveMessageOnSuccess,
    saveMessageOnError,
    setHistory,
    setIsProcessing,
    setStreaming,
    setAbortController,
    historyId,
    setHistoryId,
    clusterId,
    userMessageType,
    assistantMessageType,
    modelIdOverride: rawModelIdOverride,
    userMessageId,
    assistantMessageId,
    userParentMessageId,
    assistantParentMessageId,
    documents,
    regenerateFromMessage,
    imageEventSyncPolicy,
    conversationId
  } = params
  const selectedModelSelection =
    parseProviderQualifiedModelSelection(rawSelectedModel)
  const selectedModel = selectedModelSelection.modelId || rawSelectedModel
  const modelIdOverride = rawModelIdOverride
    ? String(rawModelIdOverride).trim()
    : undefined

  const failedTurnError = decodeChatErrorPayload(regenerateFromMessage?.message || "")
  const diagnosticUser = isRegenerate && regenerateFromMessage
    ? getLocalRagDiagnosticUser(messages, regenerateFromMessage) : undefined
  const retryFailedTurn = Boolean(isRegenerate && (failedTurnError || diagnosticUser))
  // A local capability refusal can prove no request was dispatched. Keep the
  // local failed-user identity while avoiding server reuse of an older turn.
  const serverRetryRequired = retryFailedTurn && !diagnosticUser && failedTurnError?.serverRetryRequired !== false
  const resolvedAssistantMessageId = assistantMessageId ?? generateID()
  const resolvedUserMessageId =
    !isRegenerate
      ? params.tldwTurn?.user_message_id ?? userMessageId ?? generateID()
      : retryFailedTurn
        ? userMessageId ?? diagnosticUser?.id ?? regenerateFromMessage?.parentMessageId ?? getLastUserMessageId(messages) ?? undefined
        : undefined
  const createdAt = Date.now()
  const historyTurn = params.historyTurn
  if (historyTurn) {
    historyTurn.assistantId = resolvedAssistantMessageId
    historyTurn.createdAt = createdAt
  }
  let generateMessageId = resolvedAssistantMessageId
  const preparationIsCurrent = () => historyTurn
    ? historyTurn.validateLease() && (Boolean(historyTurn.admission) || (historyTurn.preparationIsCurrent?.() ?? historyTurn.canUpdateView()))
    : params.actorSceneSend?.isCurrent() !== false
  const skipRetiredPreparation = () => {
    const owns = params.releaseAbortControllerIfOwned ? params.releaseAbortControllerIfOwned(signal) : (!params.ownsAbortController || params.ownsAbortController(signal))
    if (owns) { setIsProcessing(false); setStreaming(false); setAbortController(null) }
    return chatSubmitSkipped("Conversation changed", {
      discardedMessageIds: [resolvedAssistantMessageId,
        ...(!isRegenerate && resolvedUserMessageId ? [resolvedUserMessageId] : [])]
    })
  }
  if (!preparationIsCurrent()) return skipRetiredPreparation()
  let modelInfo: Awaited<ReturnType<typeof getModelNicknameByID>>
  try { modelInfo = await getModelNicknameByID(selectedModel) }
  catch (error) { if (!preparationIsCurrent()) return skipRetiredPreparation(); throw error }
  if (!preparationIsCurrent()) return skipRetiredPreparation()

  const isSharedCompareUser = userMessageType === "compare:user"
  const isImageGenerationTurn =
    userMessageType === IMAGE_GENERATION_USER_MESSAGE_TYPE ||
    assistantMessageType === IMAGE_GENERATION_ASSISTANT_MESSAGE_TYPE
  const resolvedModelId = modelIdOverride || selectedModel
  const userModelId = isSharedCompareUser ? undefined : resolvedModelId
  const fallbackParentMessageId = getLastUserMessageId(messages)
  const resolvedAssistantParentMessageId =
    assistantParentMessageId ??
    (isRegenerate
      ? (regenerateFromMessage?.parentMessageId ?? fallbackParentMessageId)
      : (resolvedUserMessageId ?? null))
  const regenerateVariants =
    isRegenerate && regenerateFromMessage
      ? normalizeMessageVariants(regenerateFromMessage)
      : []
  // The variant that was active before this regenerate began. Used to restore
  // prior state if the regenerate is cancelled before any token arrives.
  const priorActiveVariantIndex =
    isRegenerate && regenerateFromMessage && regenerateVariants.length > 0
      ? Math.min(
          Math.max(
            0,
            typeof regenerateFromMessage.activeVariantIndex === "number"
              ? regenerateFromMessage.activeVariantIndex
              : regenerateVariants.length - 1
          ),
          regenerateVariants.length - 1
        )
      : 0

  const context: ChatModeContext<TParams> = {
    ...params,
    ...(selectedModelSelection.provider ? {
      currentChatModelSettings: {
        ...params.currentChatModelSettings,
        apiProvider: selectedModelSelection.provider
      }
    } : {}),
    selectedModel: rawSelectedModel,
    modelIdOverride,
    message,
    image,
    isRegenerate,
    messages,
    history,
    signal,
    createdAt,
    generateMessageId,
    resolvedUserMessageId,
    resolvedAssistantMessageId,
    resolvedAssistantParentMessageId,
    resolvedModelId,
    userModelId,
    modelInfo,
    regenerateVariants,
    assertPreparationCurrent: () => {
      if (!preparationIsCurrent()) throw new Error("stale_selection")
      signal.throwIfAborted()
      params.servicePromptSnapshot?.scopeInvalidatedSignal.throwIfAborted()
    }
  }

  let modelClient: Awaited<ReturnType<typeof pageAssistModel>> | undefined
  let fullText = ""
  let generationInfo: unknown = undefined
  let contentToSave = ""
  let timetaken = 0
  let promptContent: string | undefined = undefined
  let promptId: string | undefined = undefined
  let streamingTimer: ReturnType<typeof setTimeout> | null = null
  // The reply finished streaming; anything that fails after this point fails
  // to save a complete reply, not to generate one.
  let replyCompleted = false
  let dispatched = false
  let lastStreamingUpdateAt = 0
  let pendingStreamingText = ""
  let pendingReasoningTime = 0
  const captureServerHistoryObservations = () => {
    if (!historyTurn?.serverOwned || !modelClient) return false
    let changed = false
    if (modelClient.historyAdmission && !historyTurn.admission) {
      historyTurn.admission = modelClient.historyAdmission
      changed = true
    }
    if (modelClient.historyResult && !historyTurn.observedResult) {
      historyTurn.observedResult = modelClient.historyResult
      changed = true
    }
    return changed
  }
  const setMessagesWithTransition = (
    messagesOrUpdater: Message[] | ((prev: Message[]) => Message[])
  ) => {
    startTransition(() => {
      if (historyTurn && !historyTurn.canUpdateView()) return
      setMessages(messagesOrUpdater)
    })
  }
  const setHistorySafely = (nextHistory: ChatHistory) => {
    if (historyTurn && !historyTurn.canUpdateView()) return
    if (typeof setHistory === "function") {
      setHistory(nextHistory)
      return
    }
    const fallback = useStoreMessageOption.getState().setHistory
    if (typeof fallback === "function") {
      fallback(nextHistory)
      return
    }
    if (!didLogPipelineSetHistoryMissing) {
      didLogPipelineSetHistoryMissing = true
      console.error(
        "[chat] runChatPipeline could not resolve setHistory setter",
        {
          setHistoryType: typeof setHistory
        }
      )
    }
  }

  const normalizeImageVariantsForMessage = (messageEntry: Message): Message => {
    if (!isImageGenerationTurn) {
      return messageEntry
    }

    const variants = Array.isArray(messageEntry.variants)
      ? (messageEntry.variants as MessageVariant[])
      : []
    const normalized = normalizeImageGenerationVariantBundle({
      messageId: messageEntry.id,
      messageGenerationInfo: messageEntry.generationInfo,
      variants,
      activeVariantIndex:
        typeof messageEntry.activeVariantIndex === "number"
          ? messageEntry.activeVariantIndex
          : undefined,
      fallbackCreatedAt: createdAt,
      hasVisibleVariant:
        variants.length > 0 ||
        (Array.isArray(messageEntry.images) && messageEntry.images.length > 0)
    })

    if (variants.length === 0) {
      return {
        ...messageEntry,
        generationInfo: normalized.generationInfo ?? messageEntry.generationInfo
      }
    }

    const activeVariant = normalized.variants[normalized.activeVariantIndex] as
      | MessageVariant
      | undefined
    const withNormalizedVariants: Message = {
      ...messageEntry,
      variants: normalized.variants as MessageVariant[],
      activeVariantIndex: normalized.activeVariantIndex,
      generationInfo: normalized.generationInfo ?? messageEntry.generationInfo
    }
    if (!activeVariant) {
      return withNormalizedVariants
    }

    return applyVariantToMessage(
      withNormalizedVariants,
      activeVariant,
      normalized.activeVariantIndex
    )
  }

  const applyMetadataExtra = (
    messageEntry: Message,
    metadataExtra?: MessageMetadataExtra
  ): Message => {
    if (!metadataExtra) return messageEntry
    return {
      ...messageEntry,
      metadataExtra: {
        ...(messageEntry.metadataExtra ?? {}),
        ...metadataExtra
      }
    }
  }

  const flushStreamingUpdate = () => {
    streamingTimer = null
    lastStreamingUpdateAt = Date.now()
    setMessagesWithTransition((prev) =>
      prev.map((msg) =>
        msg.id === generateMessageId
          ? updateActiveVariant(msg, {
              message: pendingStreamingText,
              reasoning_time_taken: pendingReasoningTime
            })
          : msg.id === resolvedUserMessageId && msg.message === message && modelClient?.userServerMessageId
            ? { ...msg, serverMessageId: modelClient.userServerMessageId }
            : msg
      )
    )
  }

  // Throttle streaming UI updates to keep the input responsive.
  const scheduleStreamingUpdate = (text: string, reasoningTime: number) => {
    pendingStreamingText = text
    pendingReasoningTime = reasoningTime
    if (streamingTimer != null) return
    const now = Date.now()
    const elapsed = now - lastStreamingUpdateAt
    const delay = Math.max(0, STREAMING_UPDATE_INTERVAL_MS - elapsed)
    streamingTimer = setTimeout(flushStreamingUpdate, delay)
  }

  const cancelStreamingUpdate = () => {
    if (streamingTimer == null) return
    clearTimeout(streamingTimer)
    streamingTimer = null
  }

  const abortCancelStreamingUpdate = () => cancelStreamingUpdate()
  signal.addEventListener("abort", abortCancelStreamingUpdate)

  // Regenerate appends a new (initially empty) variant. If the regenerate is
  // cancelled before any token arrives, drop that empty variant and restore the
  // previously-active variant instead of leaving an empty interrupted variant.
  // Returns true when it handled the discard (so callers can finalize as
  // skipped), false when there was nothing to restore.
  const discardEmptyRegenerateVariant = (): boolean => {
    if (!isRegenerate) return false
    if (regenerateVariants.length === 0) {
      // No prior variant to restore to: drop the empty assistant message.
      setMessagesWithTransition((prev) =>
        prev.filter((msg) => msg.id !== generateMessageId)
      )
      return true
    }
    const restoreIndex = Math.min(
      Math.max(0, priorActiveVariantIndex),
      regenerateVariants.length - 1
    )
    const restoredVariant = regenerateVariants[restoreIndex]
    setMessagesWithTransition((prev) =>
      prev.map((msg) => {
        if (msg.id !== generateMessageId) return msg
        const variants = Array.isArray(msg.variants)
          ? (msg.variants as MessageVariant[])
          : []
        // Only trim when the appended empty stub is still the trailing variant.
        const trimmed =
          variants.length > regenerateVariants.length
            ? variants.slice(0, regenerateVariants.length)
            : variants
        const base: Message = {
          ...msg,
          variants: trimmed,
          activeVariantIndex: restoreIndex
        }
        return restoredVariant
          ? applyVariantToMessage(base, restoredVariant, restoreIndex)
          : base
      })
    )
    return true
  }

  if (mode.setupMessages) {
    const setup = mode.setupMessages(context)
    generateMessageId = setup.targetMessageId
    context.generateMessageId = generateMessageId
    context.resolvedAssistantMessageId = generateMessageId
    if (typeof setup.initialFullText === "string") {
      fullText = setup.initialFullText
      contentToSave = setup.initialFullText
    }
  } else {
    if (!mode.buildAssistantMessage || !mode.buildUserMessage) {
      throw new Error(`Chat mode "${mode.id}" is missing message builders.`)
    }
    setMessagesWithTransition((previous) => {
      const prev = historyTurn ? messages : previous
      const assistantStub = mode.buildAssistantMessage!(context)
      if (!isRegenerate && !historyTurn?.existingSelection) {
        const userMessageEntry = applyMetadataExtra(
          mode.buildUserMessage!(context),
          params.userMetadataExtra
        )
        const existingUserIndex = resolvedUserMessageId
          ? prev.findIndex(
              (messageEntry) =>
                messageEntry.id === resolvedUserMessageId && !messageEntry.isBot
            )
          : -1
        if (existingUserIndex >= 0) {
          const next = [...prev]
          const existingUserMessage = next[existingUserIndex]
          next[existingUserIndex] = applyMetadataExtra(
            {
              ...existingUserMessage,
              ...userMessageEntry,
              id: existingUserMessage.id,
              createdAt:
                existingUserMessage.createdAt ?? userMessageEntry.createdAt,
              metadataExtra: existingUserMessage.metadataExtra
            },
            params.userMetadataExtra
          )
          return [...next, assistantStub]
        }
        return [...prev, userMessageEntry, assistantStub]
      }
      return [...prev, assistantStub]
    })

    if (regenerateVariants.length > 0) {
      setMessagesWithTransition((prev) => {
        const next = [...prev]
        const lastIndex = next.findLastIndex(
          (msg) => msg.id === resolvedAssistantMessageId
        )
        if (lastIndex >= 0) {
          const stub = next[lastIndex]
          const variants = [...regenerateVariants, buildMessageVariant(stub)]
          next[lastIndex] = normalizeImageVariantsForMessage({
            ...stub,
            variants,
            activeVariantIndex: variants.length - 1
          })
        }
        return next
      })
    }
  }

  const admitHistoryInput = async (
    wire: unknown,
    diagnosticInfo?: unknown,
    durableMode: "plain" | "rag" = "plain"
  ): Promise<ChatCompletionRequest | undefined> => {
    if (!historyTurn) return undefined
      if ((isRegenerate && !historyTurn.existingSelection) || mode.isContinue)
        throw new Error("unsupported_history_action")
      const input = {
        id: resolvedUserMessageId!,
        history_id: historyTurn.capture.view.conversation_id,
        role: "user",
        name: "You",
        content: message,
        createdAt,
        images: image ? [image] : [],
        ...(params.userMetadataExtra
          ? { metadataExtra: params.userMetadataExtra }
          : {}),
        ...(documents?.length ? { documents } : {}),
        ...(diagnosticInfo !== undefined ? { generationInfo: diagnosticInfo } : {})
      }
      if (historyTurn.owner.kind === "native" && !historyTurn.serverOwned) {
        nativeHistoryMessagePayload(input)
        if ((wire as ChatCompletionRequest).tools?.length)
          throw new Error("unsupported_history_native_tool_result")
        if (params.dynamicUIRequest)
          throw new Error("unsupported_history_native_result_metadata")
      }
      const view = historyTurn.currentView()
      if (!view) throw new Error("stale_selection")
      const owner = historyTurn.owner
      if (historyTurn.serverOwned && owner.kind !== "native")
        throw new Error("unsupported_history_durable_turn")
      const durable = historyTurn.serverOwned && owner.kind === "native"
        ? prepareHistoryDurableTurn(wire, {
            owner,
            mode: durableMode,
            validate_lease: () => historyTurn.validateLease(),
            history: historyTurn.retryAdmission
              ? { kind: "admission", admission: historyTurn.retryAdmission }
              : { kind: "selection", capture: historyTurn.capture, current_view: view }
          })
        : undefined
      const prepared = durable?.prepared ?? prepareHistoryContext(wire, () =>
        historyTurn.validateLease()
      )
      const selection = finalizeHistorySelection(
        historyTurn.owner,
        historyTurn.capture,
        prepared,
        view
      )
      if (!historyTurn.validateLease() || signal.aborted)
        throw new Error("request_config_scope_changed")
      if (!durable || !historyTurn.retryAdmission) historyTurn.selection = selection
      if (durable) historyTurn.requestContextDigest = prepared.request_context_digest
      historyTurn.input = input
      historyTurn.replyModel = {
        name: selectedModel,
        id: resolvedModelId,
        label: formatChatModelLabel({ modelId: rawSelectedModel })
      }
      await historyTurn.beforeDispatch?.()
      context.assertPreparationCurrent?.()
      if (!historyTurn.validateLease() || signal.aborted)
        throw new Error("request_config_scope_changed")
      if (durable && !historyTurn.canUpdateView()) throw new Error("stale_selection")
      // Revalidate the view after the durable pending-intent write, immediately before dispatch.
      const currentView = historyTurn.currentView()
      if (!currentView) throw new Error("stale_selection")
      finalizeHistorySelection(
        historyTurn.owner,
        historyTurn.capture,
        prepared,
        currentView
      )
      if (durable) return durable.body as ChatCompletionRequest
      if (historyTurn.persistence === "server") {
        const payload = prepared.payload as ChatCompletionRequest
        const retainReasoning = historyTurn.capture.status === "captured" &&
          historyTurn.capture.native_completion_v1?.reasoning_history_supported === true
        return Object.freeze({ ...payload,
          ...(retainReasoning ? { metadata: { ...payload.metadata, tldw_retain_reasoning_history_v1: true } } : {}),
          tldw_history_selection_v1: selection,
          tldw_history_branch: historyTurn.historyBranch === true,
          ...(historyTurn.historyEdit ? { tldw_history_edit_v1: historyTurn.historyEdit } : {}) })
      }
      historyTurn.dispatched = true
      if (historyTurn.existingSelection) {
        if (selection.messages.at(-1)?.id !== input.id) throw new Error("invalid_selection")
      } else if (historyTurn.retryAdmission) {
        // Retry (CS-04): the owner already holds this question. The new reply
        // settles against its admission; admitting it again would save a
        // second copy of the question.
        if (historyTurn.retryAdmission.input_message_id !== input.id)
          throw new Error("invalid_history_retry")
        historyTurn.admission = historyTurn.retryAdmission
      } else {
        // A response received after display navigation is still the original operation's result.
        historyTurn.admission = await appendSelectedUser(
          historyTurn.owner,
          selection,
          input,
          {
            signal,
            validate_lease: () => historyTurn.validateLease(),
            ...(historyTurn.owner.kind === "local" && (mode.id === "document" || mode.id === "tab")
              ? { documentPresentation: true } : {}),
            ...(historyTurn.historyBranch !== undefined
              ? { historyBranch: historyTurn.historyBranch }
              : {}),
            ...(historyTurn.historyEdit ? { historyEdit: historyTurn.historyEdit } : {})
          }
        )
      }
      await historyTurn.afterAdmission?.()
      if (!historyTurn.validateLease() || signal.aborted)
        throw new Error("request_config_scope_changed")
      return prepared.payload as ChatCompletionRequest
  }

  try {
    if (historyTurn && params.tldwTurn && !historyTurn.serverOwned) {
      throw new Error("unsupported_history_durable_turn")
    }
    if (historyTurn?.serverOwned && (!params.tldwTurn || historyTurn.owner.kind !== "native"))
      throw new Error("unsupported_history_durable_turn")
    // The pipeline owns response preparation as well as token delivery. Compact
    // ordinary sends do not acquire streaming in their native-only caller.
    if (
      !signal.aborted &&
      (!historyTurn || historyTurn.canUpdateView()) &&
      (!params.ownsAbortController || params.ownsAbortController(signal))
    ) {
      setStreaming(true)
    }
    if (!preparationIsCurrent()) return skipRetiredPreparation()
    const preflight = mode.preflight ? await mode.preflight(context) : null
    // Image preflight has dispatched its provider request; retrieval-only diagnostics have not.
    if (!isImageGenerationTurn && !preparationIsCurrent()) return skipRetiredPreparation()
    if (historyTurn?.serverOwned && preflight?.handled)
      throw new Error(preflight.fullText)
    if (preflight?.handled) {
      if (mode.id === "rag" && historyTurn?.owner.kind === "native" && historyTurn.owner.documentTarget)
        throw new Error(preflight.fullText)
      dispatched = isImageGenerationTurn
      fullText = preflight.fullText
      const sources = preflight.sources ?? []
      const images = preflight.images ?? []
      const toolCalls = extractToolCalls(preflight.generationInfo)
      applyMcpModuleDisclosureFromToolCalls(toolCalls)
      const nextHistory = mode.updateHistory
        ? mode.updateHistory(context, fullText)
        : preflight.skipHistoryAppend
          ? history
          : ([
              ...history,
              { role: "user", content: message, image },
              { role: "assistant", content: fullText }
            ] as ChatHistory)
      if (historyTurn) {
        if (historyTurn.owner.kind !== "local" || isImageGenerationTurn)
          throw new Error("unsupported_history_native_result_metadata")
        await admitHistoryInput({
          model: rawSelectedModel,
          messages: [...history.map(row => ({ role: row.role, content: row.content })),
            { role: "user", content: message }]
        }, preflight.generationInfo)
      }
      const preflightGenerationInfoForSave = (() => {
        if (!isImageGenerationTurn) {
          return preflight.generationInfo
        }

        const normalizedBundle = normalizeImageGenerationVariantBundle({
          messageId: resolvedAssistantMessageId,
          messageGenerationInfo: preflight.generationInfo,
          variants:
            regenerateVariants.length > 0
              ? [
                  ...regenerateVariants,
                  {
                    id: resolvedAssistantMessageId,
                    generationInfo: preflight.generationInfo
                  }
                ]
              : [],
          activeVariantIndex:
            regenerateVariants.length > 0 ? regenerateVariants.length : 0,
          fallbackCreatedAt: createdAt,
          hasVisibleVariant: images.length > 0
        })
        return normalizedBundle.generationInfo ?? preflight.generationInfo
      })()

      setMessagesWithTransition((prev) =>
        prev.map((msg) =>
          msg.id === generateMessageId
            ? normalizeImageVariantsForMessage(
                updateActiveVariant(msg, {
                  message: fullText,
                  sources,
                  images,
                  generationInfo: preflightGenerationInfoForSave,
                  toolCalls,
                  reasoning_time_taken: timetaken
                })
              )
            : msg.id === resolvedUserMessageId && isLocalRagDiagnosticInfo(preflightGenerationInfoForSave)
              ? { ...msg, generationInfo: preflightGenerationInfoForSave }
              : msg
        )
      )
      if (!dispatched && !preparationIsCurrent()) return skipRetiredPreparation()
      setHistorySafely(nextHistory)
      if (!dispatched && !preparationIsCurrent()) return skipRetiredPreparation()

      replyCompleted = true
      await saveMessageOnSuccess({
        historyTurn,
        historyId,
        setHistoryId,
        isRegenerate,
        selectedModel,
        message,
        image,
        fullText,
        source: sources,
        assistantImages: images,
        userMessageType,
        assistantMessageType,
        clusterId,
        modelId: resolvedModelId,
        userModelId,
        userMessageId: resolvedUserMessageId,
        retryFailedTurn,
        assistantMessageId: resolvedAssistantMessageId,
        userParentMessageId: userParentMessageId ?? null,
        assistantParentMessageId: resolvedAssistantParentMessageId ?? null,
        documents,
        isContinue: mode.isContinue,
        generationInfo: preflightGenerationInfoForSave as any,
        prompt_content: preflight.promptContent,
        prompt_id: preflight.promptId,
        reasoning_time_taken: timetaken,
        saveToDb: preflight.saveToDb ?? false,
        conversationId: preflight.conversationId,
        imageEventSyncPolicy,
        scopeSignal: params.servicePromptSnapshot?.scopeSignal,
        scopeInvalidatedSignal:
          params.servicePromptSnapshot?.scopeInvalidatedSignal,
        requestScope: params.servicePromptSnapshot?.requestScope,
        userMetadataExtra: !isRegenerate ? params.userMetadataExtra : undefined
      })
      if (
        params.servicePromptSnapshot &&
        params.servicePromptSnapshot.scopeInvalidatedSignal.aborted
      ) {
        const error = new Error("Request scope changed")
        error.name = "AbortError"
        throw error
      }
      return chatSubmitSubmitted()
    }

    // Rewrite builders also read visible messages. Keep the context identity
    // used by preflight retrieval caches, while projecting only prompt rows.
    if (!preparationIsCurrent()) return skipRetiredPreparation()
    context.messages = excludeLocalRagDiagnostics(context.messages)
    const promptData = await mode.preparePrompt(context)
    if (!preparationIsCurrent()) return skipRetiredPreparation()
    if (params.dynamicUIRequest?.renderer === "openui") {
      promptData.chatHistory = [
        { role: "system", content: OPENUI_SYSTEM_PROMPT },
        ...promptData.chatHistory
      ]
    }
    const steeringSnippet = buildMessageSteeringSnippet(
      context.messageSteering || {
        continueAsUser: false,
        impersonateUser: false,
        forceNarrate: false
      },
      context.messageSteeringPrompts
    )
    if (steeringSnippet) {
      const steeringMessage = { role: "system", content: steeringSnippet } as const
      promptData.chatHistory = [...promptData.chatHistory, steeringMessage]
      if (promptData.nativeCurrentInput)
        promptData.nativeCurrentInput = [...promptData.nativeCurrentInput, steeringMessage]
    }
    promptContent = promptData.promptContent
    promptId = promptData.promptId
    let sources = (promptData.sources ?? []).map((entry) =>
      entry && typeof entry === "object"
        ? { ...(entry as Record<string, unknown>) }
        : entry
    )
    const documentTarget = historyTurn?.owner.kind === "native" ? historyTurn.owner.documentTarget : undefined
    const documentCitations = documentTarget && sources.length
      ? projectDocumentChatCitations(sources, documentTarget)
      : null
    const humanMessage = promptData.humanMessage
    const outgoingMessages = humanMessage
      ? [...promptData.chatHistory, humanMessage]
      : [...promptData.chatHistory]

    const requestProvider =
      selectedModelSelection.provider ?? context.currentChatModelSettings?.apiProvider
    const nativeCompletion = Boolean(!historyTurn?.serverOwned && historyTurn?.owner.kind === "native" && !documentTarget &&
      historyTurn.capture.status === "captured" && historyTurn.capture.native_completion_v1?.supported === true &&
      !historyTurn.retryAdmission && !historyTurn.existingSelection && promptData.nativeCurrentInput !== undefined && humanMessage && mode.id === "normal")
    if (nativeCompletion || historyTurn?.serverOwned) historyTurn!.persistence = "server"
    modelClient = await pageAssistModel({
      model: rawSelectedModel,
      signal,
      ...(params.tldwTurn ? {
        tldwTurn: params.tldwTurn,
        originalUserMessage: message,
        generationSettings: context.currentChatModelSettings ?? undefined,
        saveToDb: true
      } : {}),
      ...(requestProvider ? { apiProvider: requestProvider } : {}),
      toolChoice,
      conversationId,
      ...(params.saveToDb !== undefined ? { saveToDb: params.saveToDb } : {}),
      ...(historyTurn
        ? historyTurn.persistence === "server" && historyTurn.owner.kind === "native"
          ? {
              saveToDb: true,
              conversationId: historyTurn.owner.conversation_id,
              scope: historyTurn.owner.scope ? structuredClone(historyTurn.owner.scope) : undefined
            }
          : { clientManagedHistory: true, saveToDb: false }
        : {}),
      researchContext: context.researchContext,
      clientMessageId: resolvedUserMessageId,
      retryFailedTurn: serverRetryRequired,
      // A local refusal is a UI Retry even when no server request was sent.
      // Inspect prepared content so explicit OCR does not force discovery.
      refreshImageCapability: retryFailedTurn && outgoingMessages.some(
        (entry) => Array.isArray(entry.content) &&
          entry.content.some((part) => part?.type === "image_url")
      ),
      regenerateFromMessageId: isRegenerate && !retryFailedTurn
        ? regenerateFromMessage?.serverMessageId
        : undefined,
      requestScope: params.servicePromptSnapshot?.requestScope ?? params.actorSceneSend?.requestScope
    })

    if (!preparationIsCurrent()) return skipRetiredPreparation()
    if (signal.aborted || params.servicePromptSnapshot?.scopeInvalidatedSignal?.aborted) {
      const error = new Error("Request cancelled")
      error.name = "AbortError"
      throw error
    }

    const finalMessages = humanMessage
      ? [...promptData.chatHistory, humanMessage]
      : [...promptData.chatHistory]
    let preparedRequest: ChatCompletionRequest | undefined
    if (historyTurn) {
      if (historyTurn.owner.kind === "native" && !historyTurn.serverOwned && sources.length && !documentCitations)
        throw new Error("unsupported_history_native_result_metadata")
      const wire = historyTurn.serverOwned
        ? modelClient.prepareSelectedDurableRequest(
            finalMessages as BaseMessage[],
            sources.length ? parseHistoryDurableResult({ version: 1, sources }, "rag").sources : []
          )
        : nativeCompletion
          ? modelClient.prepareNativeHistoryRequest([...promptData.nativeCurrentInput!, humanMessage] as BaseMessage[])
          : modelClient.prepareClientManagedRequest(finalMessages as BaseMessage[],
              historyTurn.owner.kind === "unavailable" ? undefined : historyTurn.owner.kind)
      preparedRequest = await admitHistoryInput(wire, undefined, sources.length ? "rag" : "plain")
    }

    let nativeReplyInterrupted = false
    const observeNativeReceipt = async (value: unknown) => {
      if (!historyTurn || historyTurn.owner.kind !== "native" || !historyTurn.dispatched ||
        signal.aborted || historyTurn.owner.validate_lease?.() === false) return
      if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("invalid_native_completion_receipt")
      const chunk = value as Record<string, unknown>
      try {
        if (chunk.tldw_conversation_id !== undefined && chunk.tldw_conversation_id !== historyTurn.owner.conversation_id)
          throw new Error("invalid_native_completion_receipt")
        if (chunk.tldw_history_admission_v1 !== undefined) {
          const admission = parseNativeHistoryAdmission(historyTurn.owner, historyTurn.selection!, chunk.tldw_history_admission_v1)
          if (historyTurn.capture.snapshot.nodes.some(row => row.id === admission.input_message_id) ||
            (historyTurn.admission && canonicalHistoryJson(historyTurn.admission) !== canonicalHistoryJson(admission)))
            throw new Error("invalid_native_completion_receipt")
          if (!historyTurn.admission) {
            historyTurn.admission = admission
            modelClient!.userServerMessageId = admission.input_message_id
            void historyTurn.afterAdmission?.().catch(() => {
              console.warn("Could not checkpoint the original accepted server input.")
            })
          }
        }
        if (chunk.tldw_user_message_id !== undefined &&
          (!historyTurn.admission || chunk.tldw_user_message_id !== historyTurn.admission.input_message_id))
          throw new Error("invalid_native_completion_receipt")
        if (chunk.tldw_message_id !== undefined) {
          const id = chunk.tldw_message_id
          if (!historyTurn.admission || chunk.tldw_conversation_id !== historyTurn.owner.conversation_id ||
            chunk.tldw_user_message_id !== historyTurn.admission.input_message_id ||
            typeof id !== "string" || !id.trim() || id.trim() !== id ||
            id === historyTurn.admission.input_message_id || historyTurn.capture.snapshot.nodes.some(row => row.id === id) ||
            (historyTurn.resultId && historyTurn.resultId !== id)) throw new Error("invalid_native_completion_receipt")
          historyTurn.resultId = id
          modelClient!.serverMessageId = id
        }
        if (chunk.error !== undefined || chunk.success === false) nativeReplyInterrupted = true
      } catch (error) {
        nativeReplyInterrupted = true
        throw error
      }
    }
    context.assertPreparationCurrent?.()
    dispatched = !nativeCompletion && !historyTurn?.serverOwned
    const chunks = await modelClient.stream(finalMessages as BaseMessage[], {
      signal,
      onDispatch: () => {
        context.assertPreparationCurrent?.()
        if (historyTurn && (nativeCompletion || historyTurn.serverOwned)) {
          if (!historyTurn.canUpdateView() || !historyTurn.validateLease())
            throw new Error("stale_selection")
          historyTurn.dispatched = true
          dispatched = true
        }
        params.onResponseDispatch?.()
      },
      ...(nativeCompletion ? { onChunk: observeNativeReceipt } : {}),
      ...(preparedRequest ? { preparedRequest } : {}),
      callbacks: [
        {
          handleLLMEnd(output: unknown): void {
            const extractor =
              mode.extractGenerationInfo ?? defaultExtractGenerationInfo
            generationInfo = extractor(output)
          }
        }
      ]
    })

    let count = 0
    let reasoningStartTime: Date | null = null
    let reasoningEndTime: Date | null = null
    let apiReasoning = false
    let thinkingBlocks: RetainedThinkingBlock[] | undefined = undefined
    let providerContinuation: Partial<ProviderContinuationV1> | null | undefined =
      undefined
    let streamTransportInterrupted = false
    let streamTransportInterruptionReason: string | null = null

    for await (const chunk of chunks) {
      if (captureServerHistoryObservations())
        await historyTurn?.afterAdmission?.()
      if (signal.aborted) break

      const interruptionEvent =
        chunk && typeof chunk === "object" && !Array.isArray(chunk)
          ? (chunk as Record<string, unknown>)
          : null
      if (
        typeof interruptionEvent?.event === "string" &&
        interruptionEvent.event.toLowerCase() === "stream_transport_interrupted"
      ) {
        streamTransportInterrupted = true
        const detail =
          typeof interruptionEvent.detail === "string"
            ? interruptionEvent.detail.trim()
            : ""
        streamTransportInterruptionReason =
          detail.length > 0 ? detail : streamTransportInterruptionReason
        continue
      }

      const chunkState = consumeStreamingChunk(
        {
          fullText,
          contentToSave,
          apiReasoning,
          thinkingBlocks,
          providerContinuation
        },
        chunk as StreamingChunk
      )
      fullText = chunkState.fullText
      contentToSave = chunkState.contentToSave
      apiReasoning = chunkState.apiReasoning
      thinkingBlocks = chunkState.thinkingBlocks
      providerContinuation = chunkState.providerContinuation

      if (isReasoningStarted(fullText) && !reasoningStartTime) {
        reasoningStartTime = new Date()
      }

      if (
        reasoningStartTime &&
        !reasoningEndTime &&
        isReasoningEnded(fullText)
      ) {
        reasoningEndTime = new Date()
        const reasoningTime =
          reasoningEndTime.getTime() - reasoningStartTime.getTime()
        timetaken = reasoningTime
      }

      if (
        count === 0 &&
        (!historyTurn || historyTurn.canUpdateView()) &&
        (!params.ownsAbortController || params.ownsAbortController(signal))
      ) {
        setIsProcessing(true)
      }

      scheduleStreamingUpdate(`${fullText}▋`, timetaken)
      historyTurn?.checkpoint?.(fullText)
      count++
    }

    if (captureServerHistoryObservations())
      await historyTurn?.afterAdmission?.()

    // User abort: never fall through to the success path (which would save the
    // partial as a complete answer). Route through the interrupted path, or
    // discard entirely if nothing was streamed before the abort.
    if (signal.aborted) {
      if (historyTurn)
        throw new Error("Request cancelled after history admission")
      cancelStreamingUpdate()
      signal.removeEventListener("abort", abortCancelStreamingUpdate)
      const abortedBeforeAnyContent =
        count === 0 && fullText.trim().length === 0 && !isImageGenerationTurn
      if (abortedBeforeAnyContent) {
        if (isRegenerate) {
          // Regenerate cancelled before any token arrived: discard the empty
          // new variant and restore the previously-active variant instead of
          // persisting an empty interrupted variant.
          if (discardEmptyRegenerateVariant()) {
            return chatSubmitSkipped("Request cancelled")
          }
        } else {
          // Nothing arrived before the user aborted: drop the empty assistant
          // stub instead of persisting an empty/error bubble.
          setMessagesWithTransition((prev) =>
            prev.filter((msg) => msg.id !== generateMessageId)
          )
          return chatSubmitSkipped("Request cancelled")
        }
      }
      const abortError = new Error("Request cancelled")
      abortError.name = "AbortError"
      throw abortError
    }

    if (
      !signal.aborted &&
      count === 0 &&
      !extractToolCalls(generationInfo)?.length &&
      fullText.trim().length === 0 &&
      !isImageGenerationTurn
    ) {
      throw new Error(
        streamTransportInterruptionReason || EMPTY_RESPONSE_ERROR_MESSAGE
      )
    }

    cancelStreamingUpdate()
    signal.removeEventListener("abort", abortCancelStreamingUpdate)
    const toolCalls = extractToolCalls(generationInfo)
    if (
      !signal.aborted &&
      fullText.trim().length === 0 &&
      (!Array.isArray(toolCalls) || toolCalls.length === 0) &&
      !isImageGenerationTurn
    ) {
      throw new Error(EMPTY_RESPONSE_ERROR_MESSAGE)
    }
    if (
      isReasoningOnlyResponse(fullText) &&
      (!Array.isArray(toolCalls) || toolCalls.length === 0) &&
      !isImageGenerationTurn
    ) {
      throw new Error(MISSING_FINAL_ANSWER_MESSAGE)
    }
    if (nativeCompletion) {
      if (!historyTurn?.admission || !historyTurn.resultId) throw new Error("missing_native_completion_receipt")
      historyTurn.outcome = nativeReplyInterrupted || streamTransportInterrupted ? "interrupted" : "complete"
    }
    applyMcpModuleDisclosureFromToolCalls(toolCalls)
    const finalGenerationInfo = streamTransportInterrupted
      ? {
          ...(generationInfo &&
          typeof generationInfo === "object" &&
          !Array.isArray(generationInfo)
            ? generationInfo
            : {}),
          interrupted: true,
          partialResponseSaved: true,
          streamTransportInterrupted: true,
          streamTransportInterruptionReason:
            streamTransportInterruptionReason ||
            "Stream transport interrupted; partial response saved."
        }
      : generationInfo
    // CM-03: the model stopped at its output limit, so the reply is cut off.
    // The view marks it; a native reply's metadata is settled by the server.
    const outputLimited =
      !streamTransportInterrupted && isOutputLimitFinishReason(modelClient.finishReason)
    const viewGenerationInfo = outputLimited
      ? markOutputLimitedReply(finalGenerationInfo)
      : finalGenerationInfo
    const savedGenerationInfo =
      historyTurn?.owner.kind === "native" ? finalGenerationInfo : viewGenerationInfo
    const dynamicUIEnvelope =
      params.dynamicUIRequest?.renderer === "openui"
        ? buildDynamicUIEnvelope("openui", fullText)
        : null
    const sourceProvenance =
      !documentTarget && mode.id === "rag" && params.saveToDb === false && sources.length
        ? projectWorkspaceRagSources(sources)
        : null;
    if (
      !documentTarget && mode.id === "rag" &&
      params.saveToDb === false &&
      sources.length &&
      !sourceProvenance
    )
      throw new Error("Source history is invalid or too large to save");
    let claimVerification
    if (mode.id === "rag" && params.claimVerificationWorkspaceId) {
      if (streamTransportInterrupted || outputLimited || signal.aborted) {
        claimVerification = uncheckedAnswerVerification(fullText, "This answer was interrupted or cut off. Its citation support has not been checked.")
      } else {
        setMessagesWithTransition(previous => previous.map(msg => msg.id === generateMessageId ? updateActiveVariant(msg, {
          message: fullText, sources, generationInfo: viewGenerationInfo,
          metadataExtra: { claim_verification_pending: true }
        }) : msg))
        claimVerification = await verifyWorkspaceAnswer({ workspaceId: params.claimVerificationWorkspaceId, question: message, text: fullText, sources: promptData.citationSources ?? sources,
          provider: modelClient.apiProvider, model: modelClient.model, scope: params.servicePromptSnapshot, signal })
        params.servicePromptSnapshot?.scopeInvalidatedSignal.throwIfAborted()
      }
    }
    const parsedSelection = parseProviderQualifiedModelSelection(
      params.selectedModel
    )
    const retainedThinking =
      thinkingBlocks && thinkingBlocks.length > 0
        ? sanitizeRetainedThinking({
            blocks: thinkingBlocks,
            provider: parsedSelection.provider ?? undefined,
            model_id: parsedSelection.modelId || params.selectedModel,
            signature_intact: thinkingBlocks.every((blk) =>
              blk.type === "redacted_thinking"
                ? Boolean(blk.data && blk.data.trim().length > 0)
                : Boolean(blk.signature && blk.signature.trim().length > 0)
            )
          })
        : null
    const sanitizedContinuation = providerContinuation
      ? sanitizeProviderContinuation({
          ...providerContinuation,
          provider:
            providerContinuation.provider ??
            parsedSelection.provider ??
            undefined,
          model_id:
            providerContinuation.model_id ??
            (parsedSelection.modelId || params.selectedModel)
        })
      : null
    const rawCitationProvenance =
      sources.length > 0
        ? buildCitationProvenanceBundle(
            promptData.citationSources ?? (sources as Array<Record<string, unknown>>),
            promptData.rawRagResponse ?? null
          )
        : null
    let citationProvenance = rawCitationProvenance
    if (rawCitationProvenance && rawCitationProvenance.entries.length > 0) {
      const verifiableIndices: number[] = []
      const verifiableEntries = rawCitationProvenance.entries.filter((entry, idx) => {
        if (entry.source_type !== "web" && Boolean(entry.source_id)) {
          verifiableIndices.push(idx)
          return true
        }
        return false
      })
      if (verifiableEntries.length > 0) {
        const nextSources = sources.map((entry) =>
          entry && typeof entry === "object"
            ? { ...(entry as Record<string, unknown>) }
            : entry
        )
        try {
          const verified = await verifyCitationProvenanceEntries(
            verifiableEntries,
            signal
          )
          const mergedEntries = [...rawCitationProvenance.entries]
          verifiableIndices.forEach((origIdx, vIdx) => {
            const vEntry = verified[vIdx]
            if (!vEntry) return
            mergedEntries[origIdx] = vEntry
            const targetSource = nextSources[origIdx]
            if (targetSource && typeof targetSource === "object") {
              ;(targetSource as Record<string, unknown>).verification_status =
                vEntry.status
              ;(targetSource as Record<string, unknown>).verification_reason =
                vEntry.reason ?? null
              ;(targetSource as Record<string, unknown>).current_revision =
                vEntry.current_revision ?? null
              ;(targetSource as Record<string, unknown>).can_open =
                vEntry.can_open
            }
          })
          sources = nextSources
          citationProvenance = {
            ...rawCitationProvenance,
            entries: mergedEntries
          }
        } catch {
          // Verification network/server failures stay explicitly unverified (never promoted to verified).
          for (const origIdx of verifiableIndices) {
            const targetSource = nextSources[origIdx]
            if (targetSource && typeof targetSource === "object") {
              ;(targetSource as Record<string, unknown>).verification_status =
                "unverified"
            }
          }
          sources = nextSources
        }
      }
    }
    const researchProvenance = params.researchContext
      ? {
          version: 1,
          run_id: params.researchContext.run_id,
          query: params.researchContext.query,
          question: params.researchContext.question,
          research_url: params.researchContext.research_url,
          key_claims_count: Array.isArray(params.researchContext.key_claims)
            ? params.researchContext.key_claims.length
            : 0,
          verification_summary: params.researchContext.verification_summary ?? null,
          source_trust_summary: params.researchContext.source_trust_summary ?? null
        }
      : null
    // What the answer's notes say: whether its web search ran or failed, and whether it was asked to be interactive.
    const answerNotes = {
      ...(promptData.webSearchRan ? { webSearchRan: true } : {}),
      ...(promptData.webSearchFailed ? { webSearchFailed: true } : {}),
      ...(params.dynamicUIRequest ? { interactiveRequested: true } : {})
    }
    const assistantMetadataExtra =
      Object.keys(answerNotes).length > 0 ||
      dynamicUIEnvelope ||
      sourceProvenance || claimVerification ||
      documentCitations ||
      citationProvenance ||
      researchProvenance ||
      retainedThinking ||
      sanitizedContinuation
        ? {
            ...answerNotes,
            ...(dynamicUIEnvelope ? { dynamic_ui: dynamicUIEnvelope } : {}),
            ...(claimVerification ? { [CLAIM_VERIFICATION_KEY]: claimVerification } : {}),
            ...(sourceProvenance
              ? { [WORKSPACE_RAG_SOURCES_KEY]: sourceProvenance }
              : {}),
            ...(documentCitations
              ? { [DOCUMENT_CHAT_SOURCES]: documentCitations }
              : {}),
            ...(citationProvenance
              ? { [CITATION_PROVENANCE_KEY]: citationProvenance }
              : {}),
            ...(researchProvenance
              ? { [RESEARCH_PROVENANCE_KEY]: researchProvenance }
              : {}),
            ...(retainedThinking
              ? { [RETAINED_THINKING_KEY]: retainedThinking }
              : {}),
            ...(sanitizedContinuation
              ? { [PROVIDER_CONTINUATION_KEY]: sanitizedContinuation }
              : {}),
          }
        : undefined;
    setMessagesWithTransition((prev) =>
      prev.map((msg) =>
        msg.id === generateMessageId
          ? normalizeImageVariantsForMessage(
              updateActiveVariant(msg, {
                message: fullText,
                serverMessageId: modelClient.serverMessageId,
                sources,
                generationInfo: viewGenerationInfo,
                toolCalls,
                reasoning_time_taken: timetaken,
                ...(assistantMetadataExtra
                  ? { metadataExtra: assistantMetadataExtra }
                  : {})
              })
            )
          : msg.id === resolvedUserMessageId && msg.message === message && modelClient?.userServerMessageId
            ? { ...msg, serverMessageId: modelClient.userServerMessageId }
            : msg
      )
    )

    // Stream transport interrupted mid-answer (extension port dropped after the
    // first byte): the assistant message is already marked interrupted above.
    // Persist the partial via the interrupted/error path — never
    // saveMessageOnSuccess, which would finalize a truncated answer as COMPLETE
    // and mirror it to the server. This mirrors character chat's handling of the
    // same `stream_transport_interrupted` sentinel.
    if (streamTransportInterrupted && !nativeCompletion) {
      if (historyTurn)
        throw new Error(
          streamTransportInterruptionReason || "Stream transport interrupted"
        )
      const interruptionReason =
        streamTransportInterruptionReason ||
        "Stream transport interrupted; partial response saved."
      await saveMessageOnError({
        e: new Error(interruptionReason),
        generationInfo: finalGenerationInfo as Record<string, unknown>,
        botMessage: fullText,
        history,
        historyId,
        image,
        selectedModel,
        setHistory: setHistorySafely,
        setHistoryId,
        userMessage: message,
        isRegenerating: isRegenerate,
        userMessageType,
        assistantMessageType,
        clusterId,
        modelId: resolvedModelId,
        userModelId,
        userMessageId: resolvedUserMessageId,
        retryFailedTurn,
        userServerMessageId: modelClient?.userServerMessageId,
        assistantServerMessageId: modelClient?.serverMessageId,
        assistantMessageId: resolvedAssistantMessageId,
        userParentMessageId: userParentMessageId ?? null,
        assistantParentMessageId: resolvedAssistantParentMessageId ?? null,
        documents,
        isContinue: mode.isContinue,
        prompt_content: promptContent,
        prompt_id: promptId,
        scopeSignal: params.servicePromptSnapshot?.scopeSignal,
        scopeInvalidatedSignal:
          params.servicePromptSnapshot?.scopeInvalidatedSignal,
        requestScope: params.servicePromptSnapshot?.requestScope,
        shouldAbortForScopeChange: params.discardCurrentTurnOnAbort,
        userMetadataExtra: !isRegenerate ? params.userMetadataExtra : undefined,
        assistantMetadataExtra
      })
      if (params.discardCurrentTurnOnAbort?.() === true) {
        setMessages(messages)
        setHistorySafely(history)
        return chatSubmitSkipped("Request scope changed")
      }
      return chatSubmitSkipped(interruptionReason)
    }

    if (historyTurn?.serverOwned && (!historyTurn.admission || !historyTurn.observedResult))
      throw new Error("history_result_unverified")

    setHistorySafely(
      mode.updateHistory
        ? mode.updateHistory(context, fullText)
        : ([
            ...history,
            { role: "user", content: message, image },
            { role: "assistant", content: fullText }
          ] as ChatHistory)
    )

    // Native document history accepts its scoped citations only. Keep the
    // verification bundle on the displayed reply and preserve all other guards.
    const persistedMetadata = documentCitations
      ? { ...assistantMetadataExtra }
      : assistantMetadataExtra
    if (documentCitations && persistedMetadata) {
      delete persistedMetadata[CITATION_PROVENANCE_KEY]
    }
    replyCompleted = true
    await saveMessageOnSuccess({
      historyTurn,
      historyId,
      setHistoryId,
      isRegenerate,
      selectedModel,
      message,
      image,
      fullText,
      source: sources,
      userMessageType,
      assistantMessageType,
      clusterId,
      modelId: resolvedModelId,
      userModelId,
      userMessageId: resolvedUserMessageId,
      retryFailedTurn,
      userServerMessageId: modelClient?.userServerMessageId,
      assistantMessageId: resolvedAssistantMessageId,
      userParentMessageId: userParentMessageId ?? null,
      assistantParentMessageId: resolvedAssistantParentMessageId ?? null,
      documents,
      isContinue: mode.isContinue,
      generationInfo: savedGenerationInfo as SaveMessageData["generationInfo"],
      prompt_content: promptContent,
      prompt_id: promptId,
      reasoning_time_taken: timetaken,
      saveToDb: Boolean(modelClient.saveToDb),
      serverOwnsUserMessage: Boolean(params.tldwTurn),
      serverMessagesAlreadyPersisted:
        Boolean(modelClient.serverMessagesAlreadyPersisted &&
          (params.tldwTurn || modelClient.userServerMessageId?.trim())),
      conversationId: modelClient.conversationId,
      assistantServerMessageId: modelClient.serverMessageId,
      imageEventSyncPolicy,
      scopeSignal: params.servicePromptSnapshot?.scopeSignal,
      scopeInvalidatedSignal:
        params.servicePromptSnapshot?.scopeInvalidatedSignal,
      requestScope: params.servicePromptSnapshot?.requestScope,
      userMetadataExtra: !isRegenerate ? params.userMetadataExtra : undefined,
      assistantMetadataExtra: persistedMetadata
    })
    if (historyTurn?.serverOwned) {
      historyTurn.resultId = historyTurn.observedResult!.result_message_id
      await historyTurn.complete?.()
    }
    if (
      params.servicePromptSnapshot &&
      params.servicePromptSnapshot.scopeInvalidatedSignal.aborted
    ) {
      const error = new Error("Request scope changed")
      error.name = "AbortError"
      throw error
    }
    return chatSubmitSubmitted()
  } catch (caught) {
    const e = params.servicePromptSnapshot?.scopeInvalidatedSignal.aborted
      ? createServicePromptScopeChangedError("The server or authenticated account changed.") : caught
    const scopeInvalidated = isRequestConfigScopeChangedError(e)
    cancelStreamingUpdate()
    signal.removeEventListener("abort", abortCancelStreamingUpdate)
    const isAbort = !scopeInvalidated && (signal.aborted || isAbortLikeError(e))
    // A receipt is proof of dispatch even if the iterator fails before yielding it.
    if (historyTurn && captureServerHistoryObservations()) historyTurn.dispatched = true
    if (!dispatched && !historyTurn?.dispatched && !preparationIsCurrent()) {
      await historyTurn?.cancelPreparation?.()
      return skipRetiredPreparation()
    }
    const providerModelLabel = formatChatModelLabel({ modelId: rawSelectedModel, provider: modelClient?.apiProvider })
    const provider = modelClient?.routing ? undefined : modelClient?.apiProvider || selectedModelSelection.provider
    const providerFailure = getChatProviderErrorPayload(e, { modelLabel: providerModelLabel, provider })
    const failureReason = providerFailure && fullText.trim()
      ? [providerFailure.summary, providerFailure.hint].join(" ")
      : e instanceof Error && e.message.trim() ? e.message.trim() : undefined
    if (historyTurn) {
      if (providerFailure && historyTurn.replyModel) {
        historyTurn.replyModel.label = providerModelLabel
        historyTurn.replyModel.provider = providerFailure.provider
      }
      if (historyTurn.dispatched || e instanceof NativeHistoryBranchChoice) {
        // The question is already saved with its owner. A reply that ended
        // early, or finished after its view went away, stays in the
        // transcript (CS-04, #3104). Failures with nothing to show, and turns
        // whose account or server changed, stay in review.
        // A Stop before any text keeps the question for dev's saved-question
        // retry, instead of a kept turn with no reply to show (CM-02).
        const stoppedAfterAdmission =
          !scopeInvalidated && Boolean(historyTurn.admission) &&
          !replyCompleted && !fullText.trim() && signal.aborted &&
          params.wasStoppedByUser?.() === true
        const stoppedBeforeReply = historyTurn.persistence !== "server" && stoppedAfterAdmission
        // Keep the admitted input visible without claiming the server settled its reply.
        const stoppedNativeQuestion =
          stoppedAfterAdmission && historyTurn.persistence === "server" &&
          !historyTurn.serverOwned && !historyTurn.resultId && !historyTurn.existingSelection &&
          !historyTurn.retryAdmission
        const outcome: HistoryTurnOutcome | undefined =
          historyTurn.serverOwned || scopeInvalidated
            ? undefined
            : historyTurn.persistence === "server"
              ? historyTurn.resultId ? historyTurn.outcome ?? "interrupted" : undefined
              : (!historyTurn.admission && !historyTurn.existingSelection) || stoppedBeforeReply
                ? undefined
                : replyCompleted
                  // A definitive stale-parent refusal retains the finished text; a lost save receipt proves neither write.
                  ? historyTurn.resultId || (e instanceof Error && e.message === "stale_parent") ? "complete" : undefined
                  : signal.aborted && params.wasStoppedByUser?.() === true
                    ? "stopped"
                    : signal.aborted || fullText.trim().length > 0
                      ? "interrupted"
                      : undefined
        const keptReason =
          outcome === "stopped"
            ? STOPPED_INTERRUPTION_REASON
            : outcome === "interrupted"
              ? signal.aborted
                ? DEFAULT_INTERRUPTION_REASON
                : failureReason ?? DEFAULT_INTERRUPTION_REASON
              : undefined
        historyTurn.outcome = outcome
        try {
          await historyTurn.recover(
            {
              content: stoppedBeforeReply || stoppedNativeQuestion ? "" : fullText,
              assistantId: resolvedAssistantMessageId,
              createdAt,
              outcome,
              interruptionReason: keptReason,
              ...(stoppedBeforeReply ? { stoppedBeforeReply: true } : {})
            },
            e
          )
        } catch (refusal) {
          if (!(refusal instanceof NativeHistoryBranchRefusal || refusal instanceof NativeHistoryEditRefusal)) throw refusal
          if (refusal.isCurrent())
            setMessagesWithTransition((prev) =>
              prev.filter(
                (row) =>
                  row.id !== resolvedAssistantMessageId &&
                  row.id !== resolvedUserMessageId
              )
            )
          return chatSubmitFailed(refusal.message)
        }

        if (historyTurn.persistence === "server" && !historyTurn.resultId) {
          setMessagesWithTransition(prev => prev.filter(row =>
            row.id !== resolvedAssistantMessageId &&
            (historyTurn.existingSelection || historyTurn.retryAdmission || row.id !== resolvedUserMessageId)))
          if (stoppedNativeQuestion)
            return chatSubmitSkipped("Request cancelled", { questionKept: true })
          if (isAbort) return chatSubmitSkipped("Request cancelled")
          return {
            ...chatSubmitFailed(e instanceof Error ? e.message : "Server response outcome unknown"),
            ...(!historyTurn.admission && !historyTurn.existingSelection && !historyTurn.retryAdmission &&
              isProviderDisabledHttpRefusal(e) ? {
                restoreDraft: true as const,
                restoreDraftIsCurrent: () => historyTurn.owner.kind !== "unavailable" &&
                  historyTurn.canUpdateView() && historyTurn.owner.validate_lease?.() !== false
              } : {})
          }
        }
        if (outcome) {
          const marker = interruptionGenerationInfo(outcome, keptReason)
          setMessagesWithTransition((prev) =>
            fullText.trim()
              ? prev.map((row) =>
                  row.id === resolvedAssistantMessageId
                    ? updateActiveVariant(row, {
                        message: fullText,
                        ...(marker
                          ? {
                              generationInfo: {
                                ...(row.generationInfo || {}),
                                ...marker,
                                ...(providerFailure?.provider ? { failedProvider: providerFailure.provider } : {})
                              }
                            }
                          : {})
                      })
                    : row
                )
              : prev.filter((row) => row.id !== resolvedAssistantMessageId)
          )
          return (outcome === "complete" || historyTurn.persistence === "server") && historyTurn.resultId
            ? chatSubmitSubmitted()
            : outcome === "stopped"
              ? chatSubmitSkipped("Request cancelled")
              : chatSubmitFailed(
                  outcome === "complete" && e instanceof Error
                    ? e.message
                    : keptReason ?? DEFAULT_INTERRUPTION_REASON
                )
        }
        // Pending/unknown responses are inspected in scoped recovery, never ordinary retry controls.
        setMessagesWithTransition((prev) =>
          prev.filter(
            (row) =>
              row.id !== resolvedAssistantMessageId &&
              (historyTurn.admission || historyTurn.existingSelection || row.id !== resolvedUserMessageId)
          )
        )
        // The question stays on screen, so the composer doesn't get it back.
        if (stoppedBeforeReply && historyTurn.admission)
          return chatSubmitSkipped("Request cancelled", { questionKept: true })
      } else {
        await historyTurn.cancelPreparation?.()
        setMessagesWithTransition(messages)
      }
      if (historyTurn.dispatched && isAbort)
        return chatSubmitSkipped("Request cancelled")
      return chatSubmitFailed(
        e instanceof Error ? e.message : "History send failed"
      )
    }
    if (scopeInvalidated) {
      setMessages(messages)
      setHistorySafely(history)
      return chatSubmitSkipped("Request scope changed")
    }
    if (isAbort && params.discardCurrentTurnOnAbort?.() === true) {
      setMessages(messages)
      setHistorySafely(history)
      return chatSubmitSkipped("Request cancelled")
    }
    if (isAbort && !isImageGenerationTurn && fullText.trim().length === 0) {
      // Aborted before any content arrived (the pull was still in flight).
      if (isRegenerate) {
        // Regenerate: discard the empty new variant and restore the
        // previously-active variant instead of persisting an empty interrupted
        // variant.
        if (discardEmptyRegenerateVariant()) {
          return chatSubmitSkipped("Request cancelled")
        }
      } else {
        // Drop the empty assistant stub instead of persisting an empty bubble.
        setMessagesWithTransition((prev) =>
          prev.filter((msg) => msg.id !== generateMessageId)
        )
        return chatSubmitSkipped("Request cancelled")
      }
    }
    const assistantContent = isAbort
      ? fullText
      : buildAssistantErrorContent(fullText, e, {
          modelLabel: providerFailure ? providerModelLabel : formatChatModelLabel({ modelId: rawSelectedModel }),
          provider
        })
    const assistantErrorDynamicUIEnvelope =
      params.dynamicUIRequest?.renderer === "openui"
        ? buildDynamicUIEnvelope("openui", assistantContent)
        : null
    const assistantErrorMetadataExtra = assistantErrorDynamicUIEnvelope
      ? { dynamic_ui: assistantErrorDynamicUIEnvelope }
      : undefined
    const interruptionReason = isAbort ? "Request cancelled" : failureReason ?? "Something went wrong."
    const stoppedByUser = isAbort && params.wasStoppedByUser?.() === true
    const errorGenerationInfo = {
      ...(generationInfo && typeof generationInfo === "object" && !Array.isArray(generationInfo)
        ? generationInfo as Record<string, unknown>
        : {}),
      interrupted: true,
      ...(stoppedByUser ? { stopped: true } : {}),
      ...(providerFailure?.provider ? { failedProvider: providerFailure.provider } : {}),
      interruptionReason,
      interruptedAt: Date.now()
    }
    setMessagesWithTransition((prev) =>
      prev.map((msg) =>
        msg.id === generateMessageId
          ? normalizeImageVariantsForMessage(
              updateActiveVariant(msg, {
                message: assistantContent,
                ...(modelClient?.serverMessageId ? { serverMessageId: modelClient.serverMessageId } : {}),
                generationInfo: {
                  ...(msg.generationInfo || {}),
                  ...errorGenerationInfo
                }
              })
            )
          : msg.id === resolvedUserMessageId && msg.message === message && modelClient?.userServerMessageId
            ? { ...msg, serverMessageId: modelClient.userServerMessageId }
            : msg
      )
    )

    let errorSave: string | null
    try {
      errorSave = await saveMessageOnError({
        e,
        generationInfo: errorGenerationInfo,
        botMessage: assistantContent,
        history,
        historyId,
        image,
        selectedModel,
        setHistory: setHistorySafely,
        setHistoryId,
        userMessage: message,
        isRegenerating: isRegenerate,
        userMessageType,
        assistantMessageType,
        clusterId,
        modelId: resolvedModelId,
        userModelId,
        userMessageId: resolvedUserMessageId,
        retryFailedTurn,
        userServerMessageId: modelClient?.userServerMessageId,
        assistantServerMessageId: modelClient?.serverMessageId,
        assistantMessageId: resolvedAssistantMessageId,
        userParentMessageId: userParentMessageId ?? null,
        assistantParentMessageId: resolvedAssistantParentMessageId ?? null,
        documents,
        isContinue: mode.isContinue,
        prompt_content: promptContent,
        prompt_id: promptId,
        scopeSignal: params.servicePromptSnapshot?.scopeSignal,
        scopeInvalidatedSignal:
          params.servicePromptSnapshot?.scopeInvalidatedSignal,
        requestScope: params.servicePromptSnapshot?.requestScope,
        shouldAbortForScopeChange: params.discardCurrentTurnOnAbort,
        userMetadataExtra: !isRegenerate ? params.userMetadataExtra : undefined,
        assistantMetadataExtra: assistantErrorMetadataExtra
      })
    } catch (persistenceError) {
      if (
        isRequestConfigScopeChangedError(persistenceError) ||
        params.discardCurrentTurnOnAbort?.() === true
      ) {
        setMessages(messages)
        setHistorySafely(history)
        return chatSubmitSkipped("Request scope changed")
      }
      throw persistenceError
    }

    if (params.discardCurrentTurnOnAbort?.() === true) {
      setMessages(messages)
      setHistorySafely(history)
      return chatSubmitSkipped("Request scope changed")
    }

    if (isAbort) {
      return chatSubmitSkipped(interruptionReason)
    }

    if (!errorSave) {
      throw e
    }
    return chatSubmitFailed(interruptionReason)
  } finally {
    signal.removeEventListener("abort", abortCancelStreamingUpdate)
    // Only reset the shared streaming flag / controller if this turn still owns
    // it. A newer in-flight turn may have replaced the controller; clobbering it
    // would re-enable the send button and orphan the newer turn's Stop button.
    const stillOwnsTurn = params.releaseAbortControllerIfOwned
      ? params.releaseAbortControllerIfOwned(signal)
      : true
    if (stillOwnsTurn) {
      setIsProcessing(false)
      setStreaming(false)
      setAbortController(null)
    }
  }
}
