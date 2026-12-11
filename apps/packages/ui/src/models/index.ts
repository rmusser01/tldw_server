import { ChatTldw } from "./ChatTldw"
import type { ChatScope } from "@/types/chat-scope"
import {
  DEFAULT_CHAT_SETTINGS,
  MAX_TOOL_CALLS_PER_TURN_KEY,
  normalizeMaxToolCallsPerTurn
} from "@/types/chat-settings"
import type { ChatResearchContext } from "@/services/tldw/TldwApiClient"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import { createSafeStorage } from "@/utils/safe-storage"
import {
  getAllDefaultModelSettings,
  getModelSettings
} from "@/services/model-settings"
import { getDefaultApiProvider } from "@/services/tldw-server"
import { tldwModels } from "@/services/tldw"
import { normalizeProviderAvailabilityKey } from "@/services/tldw/model-provider-availability"
import { useStoreChatModelSettings } from "@/store/model"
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
  historyMessageLimit?: number
  historyMessageOrder?: string
  slashCommandInjectionMode?: string
  apiProvider?: string
  extraHeaders?: string
  extraBody?: string
  researchContext?: ChatResearchContext
  requestScope?: ServicePromptRequestScope
  scope?: ChatScope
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
  historyMessageLimit,
  historyMessageOrder,
  slashCommandInjectionMode,
  apiProvider,
  extraHeaders,
  extraBody,
  researchContext,
  requestScope,
  scope,
  retryFailedTurn,
  refreshImageCapability,
  clientMessageId,
  regenerateFromMessageId
}: PageAssistModelOptions): Promise<ChatTldw> => {
  const currentChatModelSettings = useStoreChatModelSettings.getState()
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
  if (maxToolCalls === undefined) {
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
  let modelSettings = await getModelSettings(model)
  if (selectedModel.provider && Object.keys(modelSettings).length === 0) {
    // Normal Chat previously stored these settings under the unqualified ID.
    modelSettings = await getModelSettings(selectedModel.modelId)
  }

  // This chat's value wins; saved per-model settings are the starting point
  // when the chat sets nothing, then device defaults. `??` keeps a saved 0.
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
      modelSettings?.keepAlive ??
      userDefaultModelSettings?.keepAlive,
    temperature:
      currentChatModelSettings?.temperature ??
      modelSettings?.temperature ??
      userDefaultModelSettings?.temperature,
    frequencyPenalty:
      currentChatModelSettings?.frequencyPenalty ??
      modelSettings?.frequencyPenalty ??
      userDefaultModelSettings?.frequencyPenalty,
    presencePenalty:
      currentChatModelSettings?.presencePenalty ??
      modelSettings?.presencePenalty ??
      userDefaultModelSettings?.presencePenalty,
    topK:
      currentChatModelSettings?.topK ??
      modelSettings?.topK ??
      userDefaultModelSettings?.topK,
    topP:
      currentChatModelSettings?.topP ??
      modelSettings?.topP ??
      userDefaultModelSettings?.topP,
    numCtx:
      currentChatModelSettings?.numCtx ??
      modelSettings?.numCtx ??
      userDefaultModelSettings?.numCtx,
    seed: currentChatModelSettings?.seed,
    numGpu:
      currentChatModelSettings?.numGpu ??
      modelSettings?.numGpu ??
      userDefaultModelSettings?.numGpu,
    numPredict:
      currentChatModelSettings?.numPredict ??
      modelSettings?.numPredict ??
      userDefaultModelSettings?.numPredict,
    useMMap:
      currentChatModelSettings?.useMMap ??
      modelSettings?.useMMap ??
      userDefaultModelSettings?.useMMap,
    minP:
      currentChatModelSettings?.minP ??
      modelSettings?.minP ??
      userDefaultModelSettings?.minP,
    repeatLastN:
      currentChatModelSettings?.repeatLastN ??
      modelSettings?.repeatLastN ??
      userDefaultModelSettings?.repeatLastN,
    repeatPenalty:
      currentChatModelSettings?.repeatPenalty ??
      modelSettings?.repeatPenalty ??
      userDefaultModelSettings?.repeatPenalty,
    tfsZ:
      currentChatModelSettings?.tfsZ ??
      modelSettings?.tfsZ ??
      userDefaultModelSettings?.tfsZ,
    numKeep:
      currentChatModelSettings?.numKeep ??
      modelSettings?.numKeep ??
      userDefaultModelSettings?.numKeep,
    numThread:
      currentChatModelSettings?.numThread ??
      modelSettings?.numThread ??
      userDefaultModelSettings?.numThread,
    useMlock:
      currentChatModelSettings?.useMlock ??
      modelSettings?.useMlock ??
      userDefaultModelSettings?.useMlock,
    reasoningEffort:
      currentChatModelSettings?.reasoningEffort ??
      modelSettings?.reasoningEffort ??
      userDefaultModelSettings?.reasoningEffort
  }

  const _keepAlive = keepAlive || ""
  const payload = {
    keepAlive: _keepAlive.length > 0 ? _keepAlive : undefined,
    temperature,
    topK,
    topP,
    numCtx,
    numGpu,
    numPredict,
    useMMap,
    minP,
    repeatPenalty,
    repeatLastN,
    tfsZ,
    numKeep,
    numThread,
    useMlock
  }

  // Default to tldw_server chat model
  return new ChatTldw({
    clientManagedHistory,
    model: normalizedModelId,
    temperature: payload.temperature,
    topP: payload.topP,
    frequencyPenalty,
    presencePenalty,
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
    reasoningEffort: isValidReasoningEffort(reasoningEffort)
      ? reasoningEffort
      : undefined,
    toolChoice: toolRequest.toolChoice,
    tools: toolRequest.tools,
    maxToolCalls: normalizedMaxToolCalls,
    supportsMultimodal: modelSupportsMultimodal,
    saveToDb: resolvedSaveToDb,
    conversationId: finalConversationId,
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
