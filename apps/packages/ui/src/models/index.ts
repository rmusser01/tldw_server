import { ChatTldw } from "./ChatTldw"
import type { ChatResearchContext, ChatTurnIdentity } from "@/services/tldw/TldwApiClient"
import { getChatTurnIdentitySupport } from "@/services/tldw/server-capabilities"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import type { ChatScope } from "@/types/chat-scope"
import {
  DEFAULT_CHAT_SETTINGS,
  MAX_TOOL_CALLS_PER_TURN_KEY,
  normalizeMaxToolCallsPerTurn
} from "@/types/chat-settings"
import { createSafeStorage } from "@/utils/safe-storage"
import {
  getAllDefaultModelSettings,
  getModelSettings
} from "@/services/model-settings"
import { getDefaultApiProvider } from "@/services/tldw-server"
import { tldwModels } from "@/services/tldw"
import { normalizeProviderAvailabilityKey } from "@/services/tldw/model-provider-availability"
import { useStoreChatModelSettings, type ChatModelSettings } from "@/store/model"
import { useStoreMessageOption, type ToolChoice } from "@/store/option"
import { useMcpToolsStore } from "@/store/mcp-tools"
import { resolveChatToolRequest } from "@/utils/chat-tools"
import { parseProviderQualifiedModelSelection, resolveApiProviderForModel } from "@/utils/resolve-api-provider"

const isValidReasoningEffort = (
  value: unknown
): value is "low" | "medium" | "high" => {
  return value === "low" || value === "medium" || value === "high"
}

type PageAssistModelOptions = {
  clientManagedHistory?: boolean
  model: string
  toolChoice?: ToolChoice
  tools?: Record<string, unknown>[]
  maxToolCalls?: number
  saveToDb?: boolean
  conversationId?: string
  tldwTurn?: ChatTurnIdentity
  originalUserMessage?: string
  generationSettings?: Readonly<ChatModelSettings>
  historyMessageLimit?: number
  historyMessageOrder?: string
  slashCommandInjectionMode?: string
  apiProvider?: string
  extraHeaders?: string
  extraBody?: string
  researchContext?: ChatResearchContext
  requestScope?: ServicePromptRequestScope
  scope?: ChatScope
  signal?: AbortSignal
  retryFailedTurn?: boolean
  refreshImageCapability?: boolean
  clientMessageId?: string
  regenerateFromMessageId?: string
}

const parseJsonObject = (value?: string) => {
  if (!value || typeof value !== "string") return undefined
  const trimmed = value.trim()
  if (!trimmed) return undefined
  try {
    const parsed = JSON.parse(trimmed)
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>
    }
  } catch {
    return undefined
  }
  return undefined
}

export const pageAssistModel = async ({
  clientManagedHistory,
  model,
  toolChoice,
  tools,
  maxToolCalls,
  saveToDb,
  conversationId,
  tldwTurn,
  originalUserMessage,
  generationSettings,
  historyMessageLimit,
  historyMessageOrder,
  slashCommandInjectionMode,
  apiProvider,
  extraHeaders,
  extraBody,
  researchContext,
  requestScope,
  scope,
  signal,
  retryFailedTurn,
  refreshImageCapability,
  clientMessageId,
  regenerateFromMessageId
}: PageAssistModelOptions): Promise<ChatTldw> => {
  signal?.throwIfAborted()
  if (tldwTurn) {
    if (!conversationId?.trim() || saveToDb !== true) {
      throw new Error("A durable user turn requires an explicitly bound persisted conversation.")
    }
    if (!requestScope) {
      throw new Error("A durable user turn requires a captured server scope.")
    }
    const supportsDurableTurns = await getChatTurnIdentitySupport(requestScope, signal)
    signal?.throwIfAborted()
    if (supportsDurableTurns !== true) {
      throw new Error("This server does not support durable workspace turns. Update the server before retrying.")
    }
  }
  const currentChatModelSettings = generationSettings ?? useStoreChatModelSettings.getState()
  const {
    toolChoice: storedToolChoice,
    serverChatId,
    temporaryChat
  } = useStoreMessageOption.getState()
  const {
    tools: storedTools,
    chatTools: storedChatTools,
    toolCounts,
    healthState: mcpHealthState
  } = useMcpToolsStore.getState()
  const resolvedToolChoice = toolChoice ?? storedToolChoice
  const selectedModel = parseProviderQualifiedModelSelection(model)
  const normalizedModelId = selectedModel.modelId.replace(/^tldw:/, "")
  const rawProvider = apiProvider ?? currentChatModelSettings.apiProvider
  const explicitProvider =
    typeof rawProvider === "string" && rawProvider.trim().length > 0
      ? rawProvider.trim()
      : undefined
  const defaultApiProvider =
    !explicitProvider ? await getDefaultApiProvider() : null
  const normalizedApiProvider = await resolveApiProviderForModel({
    modelId: model,
    explicitProvider: explicitProvider ?? defaultApiProvider ?? undefined
  })
  let modelSupportsTools = false
  let modelSupportsMultimodal = false
  // Optional sampling fields the model's provider accepts (#3283).
  let modelSamplingFields: readonly string[] = []
  try {
    const matchesModel = (info: { id: string; provider?: string }) =>
      info.id === normalizedModelId &&
      (!normalizedApiProvider ||
        normalizeProviderAvailabilityKey(info.provider) ===
          normalizeProviderAvailabilityKey(normalizedApiProvider))
    let modelInfo = selectedModel.provider
      ? (await tldwModels.getModels()).find(matchesModel)
      : await tldwModels.getModel(normalizedModelId)
    if (modelInfo && !matchesModel(modelInfo)) {
      modelInfo = (await tldwModels.getModels()).find(matchesModel)
    }
    if (refreshImageCapability && !modelInfo?.capabilities?.includes("vision")) {
      modelInfo = (await tldwModels.getModels(true, { requireFresh: true })).find(matchesModel)
    }
    modelSupportsTools = Boolean(modelInfo?.capabilities?.includes("tools"))
    modelSupportsMultimodal = Boolean(
      modelInfo?.capabilities?.includes("vision")
    )
    modelSamplingFields = modelInfo?.samplingFields ?? []
  } catch {
    modelSupportsTools = false
    modelSupportsMultimodal = false
  }
  const resolvedToolCandidates = tools ?? storedChatTools ?? storedTools
  const hasStoredFilterCounts = Object.values(toolCounts).some(
    (count) => count > 0
  )
  const toolRequest = resolveChatToolRequest({
    tools: resolvedToolCandidates,
    toolChoice: resolvedToolChoice,
    modelSupportsTools,
    mcpHealthState,
    hasMcp: mcpHealthState !== "unavailable",
    counts: !tools && hasStoredFilterCounts ? toolCounts : undefined
  })
  let storedMaxToolCalls: number | undefined
  if (!tldwTurn && maxToolCalls === undefined) {
    try {
      const chatSettingsStorage = createSafeStorage()
      storedMaxToolCalls = normalizeMaxToolCallsPerTurn(
        await chatSettingsStorage.get(MAX_TOOL_CALLS_PER_TURN_KEY)
      )
    } catch {
      storedMaxToolCalls = undefined
    }
  }
  const hasToolsAttached = Array.isArray(toolRequest.tools) && toolRequest.tools.length > 0
  const normalizedMaxToolCalls =
    normalizeMaxToolCallsPerTurn(maxToolCalls) ??
    storedMaxToolCalls ??
    (hasToolsAttached ? DEFAULT_CHAT_SETTINGS.maxToolCallsPerTurn : undefined)
  const resolvedConversationId =
    conversationId && conversationId.trim().length > 0
      ? conversationId.trim()
      : (serverChatId ?? undefined)
  const resolvedSaveToDb =
    typeof saveToDb === "boolean"
      ? saveToDb
      : !temporaryChat
  const finalConversationId = resolvedSaveToDb
    ? resolvedConversationId
    : undefined
  const resolvedHistoryMessageLimit =
    typeof historyMessageLimit === "number"
      ? historyMessageLimit
      : currentChatModelSettings.historyMessageLimit
  const normalizedHistoryMessageLimit =
    typeof resolvedHistoryMessageLimit === "number" &&
    resolvedHistoryMessageLimit > 0
      ? resolvedHistoryMessageLimit
      : undefined
  const resolvedHistoryMessageOrder =
    historyMessageOrder ?? currentChatModelSettings.historyMessageOrder
  const normalizedHistoryMessageOrder =
    resolvedHistoryMessageOrder && resolvedHistoryMessageOrder.trim().length > 0
      ? resolvedHistoryMessageOrder.trim()
      : undefined
  const resolvedSlashInjectionMode =
    slashCommandInjectionMode ??
    currentChatModelSettings.slashCommandInjectionMode
  const normalizedSlashInjectionMode =
    resolvedSlashInjectionMode && resolvedSlashInjectionMode.trim().length > 0
      ? resolvedSlashInjectionMode.trim()
      : undefined
  const resolvedExtraHeadersBase = parseJsonObject(
    extraHeaders ?? currentChatModelSettings.extraHeaders
  )
  const resolvedExtraHeaders = (() => {
    const headers = {
      ...(resolvedExtraHeadersBase ?? {})
    } as Record<string, unknown>
    if (toolRequest.tools) {
      headers["X-TLDW-Loop-Compat"] = "1"
    }
    return Object.keys(headers).length > 0 ? headers : undefined
  })()
  const resolvedExtraBody = parseJsonObject(
    extraBody ?? currentChatModelSettings.extraBody
  )
  const userDefaultModelSettings = await getAllDefaultModelSettings()

  const {
    keepAlive,
    temperature,
    frequencyPenalty,
    presencePenalty,
    topK,
    topP,
    numCtx,
    seed,
    numGpu,
    numPredict,
    useMMap,
    minP,
    repeatLastN,
    repeatPenalty,
    tfsZ,
    numKeep,
    numThread,
    useMlock,
    reasoningEffort
  } = {
    keepAlive:
      currentChatModelSettings?.keepAlive ??
      userDefaultModelSettings?.keepAlive,
    temperature:
      currentChatModelSettings?.temperature ??
      userDefaultModelSettings?.temperature,
    frequencyPenalty:
      currentChatModelSettings?.frequencyPenalty ??
      userDefaultModelSettings?.frequencyPenalty,
    presencePenalty:
      currentChatModelSettings?.presencePenalty ??
      userDefaultModelSettings?.presencePenalty,
    topK: currentChatModelSettings?.topK ?? userDefaultModelSettings?.topK,
    topP: currentChatModelSettings?.topP ?? userDefaultModelSettings?.topP,
    numCtx:
      currentChatModelSettings?.numCtx ?? userDefaultModelSettings?.numCtx,
    seed: currentChatModelSettings?.seed,
    numGpu:
      currentChatModelSettings?.numGpu ?? userDefaultModelSettings?.numGpu,
    numPredict:
      currentChatModelSettings?.numPredict ??
      userDefaultModelSettings?.numPredict,
    useMMap:
      currentChatModelSettings?.useMMap ?? userDefaultModelSettings?.useMMap,
    minP: currentChatModelSettings?.minP ?? userDefaultModelSettings?.minP,
    repeatLastN:
      currentChatModelSettings?.repeatLastN ??
      userDefaultModelSettings?.repeatLastN,
    repeatPenalty:
      currentChatModelSettings?.repeatPenalty ??
      userDefaultModelSettings?.repeatPenalty,
    tfsZ: currentChatModelSettings?.tfsZ ?? userDefaultModelSettings?.tfsZ,
    numKeep:
      currentChatModelSettings?.numKeep ?? userDefaultModelSettings?.numKeep,
    numThread:
      currentChatModelSettings?.numThread ??
      userDefaultModelSettings?.numThread,
    useMlock:
      currentChatModelSettings?.useMlock ?? userDefaultModelSettings?.useMlock,
    reasoningEffort:
      currentChatModelSettings?.reasoningEffort ??
      userDefaultModelSettings?.reasoningEffort
  }

  let modelSettings = await getModelSettings(model)
  if (selectedModel.provider && Object.keys(modelSettings).length === 0) {
    // Normal Chat previously stored these settings under the unqualified ID.
    modelSettings = await getModelSettings(selectedModel.modelId)
  }

  const _keepAlive = modelSettings?.keepAlive || keepAlive || ""
  const payload = {
    keepAlive: _keepAlive.length > 0 ? _keepAlive : undefined,
    temperature: generationSettings ? modelSettings?.temperature ?? temperature : modelSettings?.temperature || temperature,
    topK: modelSettings?.topK || topK,
    topP: generationSettings ? modelSettings?.topP ?? topP : modelSettings?.topP || topP,
    numCtx: modelSettings?.numCtx || numCtx,
    numGpu: modelSettings?.numGpu || numGpu,
    numPredict: generationSettings ? modelSettings?.numPredict ?? numPredict : modelSettings?.numPredict || numPredict,
    useMMap: modelSettings?.useMMap || useMMap,
    minP: modelSettings?.minP || minP,
    repeatPenalty: modelSettings?.repeatPenalty || repeatPenalty,
    repeatLastN: modelSettings?.repeatLastN || repeatLastN,
    tfsZ: modelSettings?.tfsZ || tfsZ,
    numKeep: modelSettings?.numKeep || numKeep,
    numThread: modelSettings?.numThread || numThread,
    useMlock: modelSettings?.useMlock || useMlock
  }

  signal?.throwIfAborted()
  // Default to tldw_server chat model
  return new ChatTldw({
    clientManagedHistory,
    model: normalizedModelId,
    temperature: payload.temperature,
    topP: payload.topP,
    frequencyPenalty: modelSettings?.frequencyPenalty ?? frequencyPenalty,
    presencePenalty: modelSettings?.presencePenalty ?? presencePenalty,
    // Providers reject fields they don't support, so these go only where the
    // server says they are accepted (#3283).
    // The server takes a whole number for top_k.
    topK:
      modelSamplingFields.includes("top_k") && typeof payload.topK === "number"
        ? Math.round(payload.topK)
        : undefined,
    minP: modelSamplingFields.includes("min_p") ? payload.minP : undefined,
    maxTokens: payload.numPredict,
    streaming: true,
    reasoningEffort: isValidReasoningEffort(modelSettings?.reasoningEffort)
      ? modelSettings.reasoningEffort
      : isValidReasoningEffort(reasoningEffort)
        ? reasoningEffort
        : undefined,
    toolChoice: toolRequest.toolChoice,
    tools: toolRequest.tools,
    // Durable workspace turns do not use tools or the mutable tool budget.
    maxToolCalls: tldwTurn ? undefined : normalizedMaxToolCalls,
    supportsMultimodal: modelSupportsMultimodal,
    saveToDb: resolvedSaveToDb,
    conversationId: finalConversationId,
    tldwTurn,
    originalUserMessage,
    historyMessageLimit: normalizedHistoryMessageLimit,
    historyMessageOrder: normalizedHistoryMessageOrder,
    slashCommandInjectionMode: normalizedSlashInjectionMode,
    apiProvider: normalizedApiProvider,
    extraHeaders: resolvedExtraHeaders,
    extraBody: resolvedExtraBody,
    researchContext,
    requestScope,
    scope,
    retryFailedTurn,
    clientMessageId,
    regenerateFromMessageId,
    chatDebugMetadata: {
      toolChoice: toolRequest.toolChoice,
      toolOmissionReason: toolRequest.omittedReason,
      toolCounts: toolRequest.counts
    }
  })
}
