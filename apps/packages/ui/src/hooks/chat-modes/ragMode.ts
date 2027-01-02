import i18n from "i18next"
import { formatServerRequestErrorToast } from "@/utils/server-error-message"
import { captureNormalChatPreparation, runChatModeWithHistory, type HistoryChatModeParams } from "./normalChatMode"
import type { ActorSceneSend } from "@/hooks/chat/actor-scene-source"
import type { ActorSceneRead } from "@/services/actor-settings"
import {
  type ChatHistory,
  type Message,
  type ToolChoice,
  type Knowledge
} from "~/store/option"
import { generateHistory } from "@/utils/generate-history"
import { parseProviderQualifiedModelSelection } from "@/utils/resolve-api-provider"
import { pageAssistModel } from "@/models"
import { humanMessageFormatter } from "@/utils/human-message"
import { removeReasoning } from "@/libs/reasoning"
import { formatDocs } from "@/utils/format-docs"
import { workspaceAnswerContext } from "@/services/workspace-claim-verification"
import { getNoOfRetrievedDocs } from "@/services/app"
import { DEFAULT_RAG_SETTINGS } from "@/services/rag/unified-rag"
import { coerceBooleanOrNull } from "@/services/settings/registry"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { ActorSettings } from "@/types/actor"
import { maybeInjectActorMessage } from "@/utils/actor"
import type { ChatModelSettings } from "@/store/model"
import type { SaveMessageData, SaveMessageErrorData } from "@/types/chat-modes"
import {
  getRequiredServicePrompt,
  type ChatModeContext,
  type ChatModeDefinition
} from "./chatModePipeline"
import { appendSystemPromptSuffix } from "@/utils/output-formatting-guide"
import type { ChatSubmitResult } from "@/hooks/chat/chat-action-utils"
import { isAbortLikeError } from "@/hooks/chat/abort-turn-cleanup"
import {
  loadServicePromptSnapshot,
  renderServicePromptPart,
  type ServicePromptSnapshot
} from "@/services/service-prompts"
import { isRequestConfigScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import type { ChatTurnIdentity } from "@/services/tldw/TldwApiClient"
import { projectHistoryDurableSources } from "@/services/history-durable-turn"
import { rawMetadataKeys } from "@/utils/history-durable-sources"

const RAG_STRING_ARRAY_KEYS = new Set([
  "sources",
  "include_note_ids",
  "expansion_strategies",
  "chunk_type_filter",
  "content_policy_types",
  "html_allowed_tags",
  "html_allowed_attrs",
  "batch_queries",
  "ground_truth_doc_ids"
])
const RAG_NUMBER_ARRAY_KEYS = new Set(["include_media_ids"])
const RAG_NULLABLE_STRING_KEYS = new Set([
  "generation_model",
  "generation_provider",
  "generation_prompt",
  "user_id",
  "session_id",
  "grading_model",
  "grading_provider",
  "fast_hallucination_provider",
  "fast_hallucination_model",
  "utility_grading_provider",
  "utility_grading_model"
])
const RAG_NULLABLE_NUMBER_KEYS = new Set([
  "collection_id",
  "accumulation_time_budget_sec",
  "subquery_time_budget_sec",
  "subquery_doc_budget"
])
const RAG_ALLOWED_KEYS = new Set([
  ...Object.keys(DEFAULT_RAG_SETTINGS).filter((key) => key !== "query")
])

const normalizeStringArray = (values: unknown[]) => {
  if (values.length === 0) return null
  const normalized: string[] = []
  for (const entry of values) {
    if (typeof entry !== "string") return null
    const trimmed = entry.trim()
    if (!trimmed) return null
    normalized.push(trimmed)
  }
  return normalized
}

const normalizePositiveIntArray = (values: unknown[]) => {
  if (values.length === 0) return null
  const normalized: number[] = []
  for (const entry of values) {
    if (typeof entry !== "number" || !Number.isInteger(entry) || entry <= 0) {
      return null
    }
    normalized.push(entry)
  }
  return normalized
}

const sanitizeRagAdvancedOptions = (options?: Record<string, unknown>) => {
  if (!options) return {}
  const sanitized: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(options)) {
    if (value === undefined) continue
    if (!RAG_ALLOWED_KEYS.has(key)) continue
    if (value === null) {
      if (
        RAG_NULLABLE_STRING_KEYS.has(key) ||
        RAG_NULLABLE_NUMBER_KEYS.has(key)
      ) {
        sanitized[key] = null
      }
      continue
    }
    if (typeof value === "string" && value.trim() === "") continue

    if (RAG_STRING_ARRAY_KEYS.has(key)) {
      if (!Array.isArray(value)) continue
      if (key === "include_note_ids") {
        if (
          value.length > 0 &&
          value.every(
            (entry) => typeof entry === "number" && Number.isFinite(entry)
          )
        ) {
          sanitized[key] = value
          continue
        }

        const normalizedLegacyIds = normalizeStringArray(
          value.map((entry) =>
            typeof entry === "number" && Number.isFinite(entry)
              ? String(entry)
              : entry
          )
        )
        if (!normalizedLegacyIds) continue
        sanitized[key] = normalizedLegacyIds
        continue
      }
      const normalized = normalizeStringArray(value)
      if (!normalized) continue
      sanitized[key] = normalized
      continue
    }
    if (RAG_NUMBER_ARRAY_KEYS.has(key)) {
      if (!Array.isArray(value)) continue
      const normalized = normalizePositiveIntArray(value)
      if (!normalized) continue
      sanitized[key] = normalized
      continue
    }

    if (key === "top_k") {
      if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
        continue
      }
      sanitized[key] = value
      continue
    }

    if (RAG_NULLABLE_NUMBER_KEYS.has(key)) {
      if (typeof value !== "number" || !Number.isFinite(value)) continue
      sanitized[key] = value
      continue
    }

    const defaultValue = (DEFAULT_RAG_SETTINGS as Record<string, unknown>)[key]
    if (typeof defaultValue === "boolean" || key === "enable_pre_retrieval_clarification") {
      const coerced = coerceBooleanOrNull(value)
      if (coerced === null) continue
      sanitized[key] = coerced
      continue
    }
    if (typeof defaultValue === "number") {
      if (typeof value !== "number" || !Number.isFinite(value)) continue
      sanitized[key] = value
      continue
    }
    if (typeof defaultValue === "string" || RAG_NULLABLE_STRING_KEYS.has(key)) {
      if (typeof value !== "string") continue
      const trimmed = value.trim()
      if (!trimmed) continue
      sanitized[key] = trimmed
      continue
    }
    if (
      defaultValue &&
      typeof defaultValue === "object" &&
      !Array.isArray(defaultValue)
    ) {
      if (typeof value !== "object" || Array.isArray(value)) continue
      sanitized[key] = value
    }
  }
  return sanitized
}

interface RagDocumentMetadata {
  source?: string
  title?: string
  type?: string
  url?: string
  [key: string]: unknown
}

interface RagDocument {
  media_id?: string | number
  id?: string | number
  source_id?: string | number
  chunk_id?: string | number
  revision_id?: string | number
  content_hash?: string
  score?: number
  content?: string
  text?: string
  chunk?: string
  metadata?: RagDocumentMetadata
}

interface RagResponse {
  results?: RagDocument[]
  documents?: RagDocument[]
  docs?: RagDocument[]
  generated_answer?: string | null
  metadata?: Record<string, unknown>
  citations?: unknown[]
  academic_citations?: unknown[]
  chunk_citations?: unknown[]
  errors?: unknown[]
}

type RagSourceEntry = {
  name: string
  type: string
  mode: "rag"
  url: string
  pageContent: string
  metadata: RagDocumentMetadata
}

type RagModeParams = HistoryChatModeParams & {
  claimVerificationWorkspaceId?: string
  ragQuery?: string
  tldwTurn?: ChatTurnIdentity
  conversationId?: string
  selectedModel: string
  useOCR: boolean
  selectedKnowledge: Knowledge | null
  currentChatModelSettings: ChatModelSettings | null
  toolChoice?: ToolChoice
  setMessages: (messages: Message[] | ((prev: Message[]) => Message[])) => void
  saveMessageOnSuccess: (data: SaveMessageData) => Promise<string | null>
  saveMessageOnError: (data: SaveMessageErrorData) => Promise<string | null>
  setHistory: (history: ChatHistory) => void
  setIsProcessing: (value: boolean) => void
  setStreaming: (value: boolean) => void
  setAbortController: (controller: AbortController | null) => void
  releaseAbortControllerIfOwned?: (signal: AbortSignal) => boolean
  discardCurrentTurnOnAbort?: () => boolean
  historyId: string | null
  setHistoryId: (id: string) => void
  ragMediaIds: number[] | null
  ragSearchMode: "hybrid" | "vector" | "fts"
  ragTopK: number | null
  ragEnableGeneration: boolean
  ragEnableCitations: boolean
  ragSources: string[]
  ragAdvancedOptions?: Record<string, unknown>
  systemPromptAppendix?: string
  actorSceneSend?: ActorSceneSend
  actorScene?: ActorSceneRead
  actorSettings?: ActorSettings
  clusterId?: string
  userMessageType?: string
  assistantMessageType?: string
  modelIdOverride?: string
  userMessageId?: string
  assistantMessageId?: string
  userParentMessageId?: string | null
  assistantParentMessageId?: string | null
  historyForModel?: ChatHistory
  regenerateFromMessage?: Message
  servicePromptSnapshot?: ServicePromptSnapshot
  requestScope?: ServicePromptRequestScope
}

type PreparedRagRetrieval = {
  query: string
  context: string
  source: RagSourceEntry[]
  citationSources?: RagSourceEntry[]
  rawResponse?: RagResponse
}

const selectedSourceRetrievalCache = new WeakMap<object, PreparedRagRetrieval>()

type RagMediaSelection = Pick<RagModeParams, "historyTurn" | "ragMediaIds">

const selectedMediaIds = (ctx: RagMediaSelection) =>
  ctx.historyTurn?.owner.kind === "native" && ctx.historyTurn.owner.documentTarget
    ? [ctx.historyTurn.owner.documentTarget.mediaId]
    : ctx.ragMediaIds

const hasSelectedMediaSources = (ctx: RagMediaSelection) => Boolean(selectedMediaIds(ctx)?.length)

const getRagDocuments = (ragRes: RagResponse | null | undefined) => {
  const docs = ragRes?.results || ragRes?.documents || ragRes?.docs || []
  return Array.isArray(docs) ? docs : []
}

const getMetadataString = (
  metadata: RagDocumentMetadata | undefined,
  key: string
) => {
  const value = metadata?.[key]
  return typeof value === "string" && value.trim() ? value.trim() : ""
}

const translateRecovery = (key: string, { defaultValue }: { defaultValue: string }) =>
  i18n.t(key, { defaultValue }) || defaultValue

const buildSelectedSourceNoEvidenceText = () =>
  translateRecovery("common:requestError.selectedSourcesEmpty", {
    defaultValue: "I couldn't find supporting evidence in the selected sources. I did not send this as general chat. Try rephrasing your question or selecting different sources."
  })

const buildSelectedSourceRetrievalErrorText = (error: unknown) => {
  const summary = translateRecovery("common:requestError.selectedSourcesFailed", {
    defaultValue: "I couldn't retrieve evidence from the selected sources. I did not send this as general chat."
  })
  return formatServerRequestErrorToast(error, summary, translateRecovery, "checkSelectedSources")
}

const buildSelectedSourceGroundingResponse = (
  fullText: string,
  reason: string,
  rawResponse?: RagResponse,
  error?: unknown
) => ({
  handled: true as const,
  fullText,
  sources: [],
  generationInfo: {
    mode: "rag",
    grounded: false,
    reason,
    retrievalMetadata: rawResponse?.metadata,
    retrievalErrors: rawResponse?.errors,
    retrievalError:
      error instanceof Error
        ? error.message
        : typeof error === "string"
          ? error
          : undefined
  },
  saveToDb: false,
  skipHistoryAppend: true
})

const buildRagRewritePrompt = (ctx: ChatModeContext<RagModeParams>) => {
  if (hasSelectedMediaSources(ctx) || ctx.ragQuery?.trim()) {
    return null
  }

  const contextMessages = ctx.isRegenerate
    ? ctx.messages
    : [
        ...ctx.messages,
        {
          isBot: false,
          name: "You",
          message: ctx.message,
          sources: [],
          images: ctx.image ? [ctx.image] : []
        }
      ]

  if (contextMessages.length <= 2) {
    return null
  }

  const lastTenMessages = contextMessages.slice(-10)
  lastTenMessages.pop()
  const chat_history = lastTenMessages
    .map((message) => {
      return `${message.isBot ? "Assistant: " : "Human: "}${message.message}`
    })
    .join("\n")
  const rewritePrompt = getRequiredServicePrompt(
    ctx.servicePromptSnapshot,
    "chat.rag.question_rewrite"
  )
  return renderServicePromptPart(
    rewritePrompt.definition,
    "template",
    rewritePrompt.parts.template,
    { chat_history, question: ctx.message }
  )
}

const resolveRagQuery = async (
  ctx: ChatModeContext<RagModeParams>,
  promptForQuestion: string | null
) => {
  ctx.assertPreparationCurrent?.()
  if (!promptForQuestion) return ctx.ragQuery?.trim() || ctx.message
  const questionOllama = await pageAssistModel({
    model: ctx.selectedModel,
    toolChoice: "none",
    tools: [],
    saveToDb: false,
    requestScope: ctx.servicePromptSnapshot?.requestScope
  })
  ctx.assertPreparationCurrent?.()
  const questionMessage = await humanMessageFormatter({
    content: [
      {
        text: promptForQuestion,
        type: "text"
      }
    ],
    model: ctx.selectedModel,
    useOCR: ctx.useOCR
  })
  ctx.assertPreparationCurrent?.()
  const response = await questionOllama.invoke(
    [questionMessage],
    { signal: ctx.signal }
  )
  ctx.assertPreparationCurrent?.()
  return removeReasoning(response.content.toString())
}

const buildRagOptions = async (
  ctx: ChatModeContext<RagModeParams>,
  defaultTopK: number
) => {
  const top_k =
    typeof ctx.ragTopK === "number" && ctx.ragTopK > 0
      ? ctx.ragTopK
      : defaultTopK
  const ragOptions: Record<string, unknown> = sanitizeRagAdvancedOptions(
    ctx.ragAdvancedOptions
  )
  // Precedence for top_k: (1) ctx.ragTopK if valid > 0, (2) ragOptions.top_k if valid > 0,
  // (3) defaultTopK fallback. ctx.ragSearchMode always overrides ragOptions.search_mode.
  // Chat generates its answer through the streaming completion below. RAG is
  // retrieval only here; requesting another answer delays evidence and the
  // backend answer is never consumed by this path.
  if (typeof ctx.ragTopK === "number" && ctx.ragTopK > 0) {
    ragOptions.top_k = ctx.ragTopK
  } else if (ragOptions.top_k == null) {
    ragOptions.top_k = top_k
  }
  ragOptions.search_mode = ctx.ragSearchMode
  ragOptions.enable_generation = false
  delete ragOptions.generation_model
  delete ragOptions.generation_provider
  delete ragOptions.generation_prompt
  if (ctx.ragEnableCitations) {
    ragOptions.enable_citations = true
  } else {
    delete ragOptions.enable_citations
  }
  // Precedence: ctx.ragSources overrides ragAdvancedOptions.sources; ctx.ragMediaIds
  // overrides include_media_ids and forces sources to ["media_db"].
  if (Array.isArray(ctx.ragSources) && ctx.ragSources.length > 0) {
    ragOptions.sources = ctx.ragSources
  }
  if (hasSelectedMediaSources(ctx)) {
    ragOptions.include_media_ids = selectedMediaIds(ctx)
    ragOptions.sources = ["media_db"]
    // Explicit source selection is already the user's disambiguation context.
    // Backend intent routing can otherwise bypass retrieval and produce an
    // ungrounded clarification for source-bound questions.
    ragOptions.enable_intent_routing = false
    ragOptions.enable_pre_retrieval_clarification ??= false
  }
  ragOptions.signal = ctx.signal
  ragOptions.requestScope = ctx.servicePromptSnapshot?.requestScope
  return ragOptions
}

const prepareRagRetrieval = async (
  ctx: ChatModeContext<RagModeParams>,
  rewritePrompt: string | null
): Promise<PreparedRagRetrieval> => {
  ctx.assertPreparationCurrent?.()
  const query = await resolveRagQuery(ctx, rewritePrompt)
  ctx.assertPreparationCurrent?.()
  await tldwClient.initialize()
  ctx.assertPreparationCurrent?.()
  const defaultTopK = await getNoOfRetrievedDocs()
  ctx.assertPreparationCurrent?.()
  const ragOptions = await buildRagOptions(ctx, defaultTopK)
  ctx.assertPreparationCurrent?.()
  const ragRes = (await tldwClient.ragSearch(query, ragOptions)) as RagResponse
  ctx.assertPreparationCurrent?.()
  const found = getRagDocuments(ragRes)
  const text = (doc: (typeof found)[number]) => doc.content || doc.text || doc.chunk || ""
  // Saved turns refuse repeated text; drop repeats before numbering so prompt and sources agree.
  const docs = ctx.historyTurn?.serverOwned
    ? found.filter((doc, index) => found.findIndex((other) => text(other) === text(doc)) === index)
    : found
  const rawSources = docs.map((doc, index) => {
    const sourceId = doc.source_id ?? doc.metadata?.source_id ?? doc.id
    const identity = {
      ...(typeof sourceId === "string" || typeof sourceId === "number"
        ? { source_id: String(sourceId) } : {}),
      ...(doc.chunk_id != null ? { chunk_id: String(doc.chunk_id) } : {}),
      ...(doc.revision_id != null ? { revision_id: String(doc.revision_id) } : {}),
      ...(doc.content_hash != null ? { content_hash: String(doc.content_hash) } : {}),
      ...(typeof doc.score === "number" ? { score: doc.score } : {})
    }
    const metadata: RagDocumentMetadata = {
      ...doc.metadata,
      ...(doc.media_id != null ? { media_id: doc.media_id } : {}),
      citation_index: index + 1,
      ...(doc.id != null ? { id: doc.id } : {}),
      ...identity
    }
    return {
      ...(doc.id != null ? { id: String(doc.id) } : {}),
      ...identity,
      name:
        getMetadataString(doc.metadata, "title") ||
        getMetadataString(doc.metadata, "source") ||
        "untitled",
      type:
        getMetadataString(doc.metadata, "type") ||
        getMetadataString(doc.metadata, "media_type") ||
        getMetadataString(doc.metadata, "source_type") ||
        "unknown",
      mode: "rag" as const,
      url: getMetadataString(doc.metadata, "url"),
      pageContent: text(doc),
      metadata
    }
  })
  const durable = ctx.historyTurn?.serverOwned && rawSources.length > 0
  const source = durable
    ? [...projectHistoryDurableSources(rawSources.map(({ name, type, mode, url, pageContent, metadata }) => {
        // Search steps attach their own details (page, ranking, policy flags). Saved turns
        // refuse unknown fields, so send only what they use; citationSources keeps the rest.
        const durableMetadata = Object.fromEntries(Object.entries(metadata).filter(([key, value]) =>
          value != null && rawMetadataKeys.includes(key)))
        return { name, type, mode, url, pageContent, metadata: durableMetadata }
      }))] as RagSourceEntry[]
    : rawSources
  return {
    query,
    context: formatDocs(rawSources),
    source,
    ...(durable ? { citationSources: rawSources } : {}),
    rawResponse: ragRes
  }
}

const ragModeDefinition: ChatModeDefinition<RagModeParams> = {
  id: "rag",
  buildUserMessage: (ctx) => ({
    isBot: false,
    name: "You",
    message: ctx.message,
    sources: [],
    images: ctx.image ? [ctx.image] : [],
    createdAt: ctx.createdAt,
    id: ctx.resolvedUserMessageId,
    messageType: ctx.userMessageType,
    clusterId: ctx.clusterId,
    modelId: ctx.userModelId,
    parentMessageId: ctx.userParentMessageId ?? null
  }),
  buildAssistantMessage: (ctx) => ({
    isBot: true,
    name: ctx.selectedModel,
    message: "▋",
    sources: [],
    createdAt: ctx.createdAt,
    id: ctx.resolvedAssistantMessageId,
    modelImage: ctx.modelInfo?.model_avatar,
    modelName: ctx.modelInfo?.model_name || ctx.selectedModel,
    messageType: ctx.assistantMessageType,
    clusterId: ctx.clusterId,
    modelId: ctx.resolvedModelId,
    parentMessageId: ctx.resolvedAssistantParentMessageId ?? null
  }),
  preflight: async (ctx) => {
    if (!hasSelectedMediaSources(ctx)) {
      return null
    }

    try {
      const retrieval = await prepareRagRetrieval(ctx, null)
      ctx.assertPreparationCurrent?.()
      if (retrieval.source.length > 0) {
        selectedSourceRetrievalCache.set(ctx, retrieval)
        return null
      }

      const clarification = retrieval.rawResponse?.metadata?.clarification
      if (
        sanitizeRagAdvancedOptions(ctx.ragAdvancedOptions).enable_pre_retrieval_clarification === true &&
        clarification && typeof clarification === "object" &&
        "required" in clarification && clarification.required === true &&
        retrieval.rawResponse?.generated_answer?.trim()
      ) {
        return buildSelectedSourceGroundingResponse(
          retrieval.rawResponse.generated_answer,
          "clarification_required",
          retrieval.rawResponse
        )
      }

      return buildSelectedSourceGroundingResponse(
        buildSelectedSourceNoEvidenceText(),
        "selected_source_evidence_not_found",
        retrieval.rawResponse
      )
    } catch (error) {
      ctx.assertPreparationCurrent?.()
      if (
        ctx.signal.aborted || isAbortLikeError(error) ||
        isRequestConfigScopeChangedError(error) ||
        typeof (error as { status?: unknown })?.status === "number"
      ) {
        throw error
      }
      return buildSelectedSourceGroundingResponse(
        buildSelectedSourceRetrievalErrorText(error),
        "selected_source_retrieval_failed",
        undefined,
        error
      )
    }
  },
  preparePrompt: async (ctx) => {
    ctx.assertPreparationCurrent?.()
    const answerPrompt = getRequiredServicePrompt(
      ctx.servicePromptSnapshot,
      "chat.rag.answer"
    )
    const rewritePrompt = buildRagRewritePrompt(ctx)

    let context = ""
    let source: RagSourceEntry[] = []
    let citationSources: RagSourceEntry[] | undefined
    let rawRagResponse: Record<string, unknown> | null = null
    try {
      const cachedRetrieval = selectedSourceRetrievalCache.get(ctx)
      if (cachedRetrieval) {
        selectedSourceRetrievalCache.delete(ctx)
      }
      const retrieval =
        cachedRetrieval || (await prepareRagRetrieval(ctx, rewritePrompt))
      ctx.assertPreparationCurrent?.()
      context = retrieval.context
      source = retrieval.source
      citationSources = retrieval.citationSources
      rawRagResponse =
        retrieval.rawResponse && typeof retrieval.rawResponse === "object"
          ? (retrieval.rawResponse as unknown as Record<string, unknown>)
          : null
      if (hasSelectedMediaSources(ctx) && source.length === 0) {
        throw new Error(buildSelectedSourceNoEvidenceText())
      }
    } catch (e) {
      ctx.assertPreparationCurrent?.()
      if (ctx.signal.aborted || isRequestConfigScopeChangedError(e)) throw e
      if (hasSelectedMediaSources(ctx)) {
        throw e
      }
      console.error("tldw ragSearch failed, continuing without context", e)
      context = ""
      source = []
      citationSources = undefined
      rawRagResponse = null
    }

    if (ctx.claimVerificationWorkspaceId && source.length) {
      const headings = await workspaceAnswerContext({
        workspaceId: ctx.claimVerificationWorkspaceId, sources: citationSources ?? source,
        scope: ctx.servicePromptSnapshot, signal: ctx.signal
      })
      ctx.assertPreparationCurrent?.()
      if (headings) context = headings + "\n\n" + context
    }
    const renderedSystemPrompt = renderServicePromptPart(
      answerPrompt.definition,
      "template",
      answerPrompt.parts.template,
      { context, question: ctx.message }
    )
    const resolvedSystemPrompt = appendSystemPromptSuffix(
      renderedSystemPrompt,
      ctx.systemPromptAppendix
    )

    const humanMessage = await humanMessageFormatter({
      content: [
        {
          text: resolvedSystemPrompt,
          type: "text"
        }
      ],
      model: ctx.selectedModel,
      useOCR: ctx.useOCR
    })
    ctx.assertPreparationCurrent?.()

    const parsedTarget = parseProviderQualifiedModelSelection(ctx.selectedModel)
    let applicationChatHistory = generateHistory(
      ctx.historyTurn?.serverOwned ? [] : ctx.historyForModel ?? ctx.history,
      ctx.selectedModel,
      {
        targetProvider: parsedTarget.provider,
        targetModel: parsedTarget.modelId || ctx.selectedModel
      }
    )

    const templatesActive = false
    applicationChatHistory = await maybeInjectActorMessage(
      applicationChatHistory,
      ctx.actorSettings || null,
      templatesActive
    )
    ctx.assertPreparationCurrent?.()

    return {
      chatHistory: applicationChatHistory,
      humanMessage,
      sources: source,
      ...(citationSources ? { citationSources } : {}),
      rawRagResponse
    }
  }
}

export const ragMode = async (
  message: string,
  image: string,
  isRegenerate: boolean,
  messages: Message[],
  history: ChatHistory,
  signal: AbortSignal,
  params: RagModeParams
): Promise<ChatSubmitResult> => {
  console.log("Using ragMode")
  if (params.historySelection && params.tldwTurn &&
      (isRegenerate || image || !hasSelectedMediaSources(params) || params.actorSettings?.isEnabled))
    throw new Error("unsupported_history_action_context")
  const historyPreparation = params.historySelection
    ? params.historyPreparation ?? captureNormalChatPreparation(params)
    : undefined
  const requestScope = params.requestScope ?? params.actorSceneSend?.requestScope
  const ownsServicePromptSnapshot = !params.servicePromptSnapshot
  const servicePromptSnapshot =
    params.servicePromptSnapshot ??
    (await loadServicePromptSnapshot(
      ["chat.rag.answer", "chat.rag.question_rewrite"],
      { signal, ...(requestScope ? { requestScope } : {}) }
    ))
  const scopeInvalidatedSignal = servicePromptSnapshot.scopeInvalidatedSignal
  try {
    getRequiredServicePrompt(servicePromptSnapshot, "chat.rag.answer")
    getRequiredServicePrompt(servicePromptSnapshot, "chat.rag.question_rewrite")
    return await runChatModeWithHistory(
      ragModeDefinition,
      message,
      image,
      isRegenerate,
      messages,
      history,
      signal,
      {
        ...params,
        historyPreparation,
        servicePromptSnapshot,
        discardCurrentTurnOnAbort: () =>
          scopeInvalidatedSignal.aborted,
        releaseAbortControllerIfOwned: params.releaseAbortControllerIfOwned
          ? () => params.releaseAbortControllerIfOwned!(signal)
          : undefined
      }
    )
  } finally {
    if (ownsServicePromptSnapshot) servicePromptSnapshot.release()
  }
}

export const __testing__ = {
  sanitizeRagAdvancedOptions,
  ragModeDefinition
}
