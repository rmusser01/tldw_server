import type { HistorySendTurn } from "@/types/chat-modes"
import { DOCUMENT_CHAT_SOURCES, readDocumentChatCitations } from "@/utils/document-chat-citations"
import { settleAcceptedAssistant, settleSelectedExistingInput } from "@/services/chat-history-selection"
import {
  getLastChatHistory,
  saveHistory,
  saveMessage,
  updateMessage,
  acknowledgeSavedUserMessage,
  addFileToSession,
  updateLastUsedModel as setLastUsedChatModel,
  updateLastUsedPrompt as setLastUsedChatSystemPrompt,
  updateChatHistoryCreatedAt
} from "@/db/dexie/helpers"
import { ChatDocuments } from "@/models/ChatTypes"
import { generateTitle } from "@/services/title"
import { ChatHistory, useStoreMessageOption } from "@/store/option"
import { updatePageTitle } from "@/utils/update-page-title"
import { buildAssistantErrorContent } from "@/utils/chat-error-message"
import { runChatPersistenceTransaction } from "@/db/dexie/chat-persistence-transaction"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import type { UploadedFile } from "@/db/dexie/types"
import { db } from "@/db/dexie/schema"
import { serverChatMirrorOwnerKey } from "@/db/dexie/server-chat-mirror"
import { createServicePromptScopeChangedError, isRequestConfigScopeChangedError } from "@/services/tldw/service-prompt-scope-error"

let didLogSetHistoryMissing = false

const buildFallbackHistoryTitle = (userMessage: string): string => {
  const normalized = userMessage.replace(/\s+/g, " ").trim()
  return normalized.length > 0 ? normalized.slice(0, 80) : "Untitled Chat"
}

const generateTitleWithFallback = async (
  selectedModel: string,
  userMessage: string,
  requestScope?: ServicePromptRequestScope,
  signal?: AbortSignal
): Promise<string> => {
  try {
    const title = requestScope
      ? await generateTitle(selectedModel, userMessage, userMessage, {
          requestScope,
          signal
        })
      : await generateTitle(selectedModel, userMessage, userMessage)
    const trimmed = typeof title === "string" ? title.trim() : ""
    return trimmed.length > 0 ? trimmed : buildFallbackHistoryTitle(userMessage)
  } catch (error) {
    if (isRequestConfigScopeChangedError(error)) throw error
    return buildFallbackHistoryTitle(userMessage)
  }
}

const resolveHistorySetter = (
  candidate: unknown
): ((history: ChatHistory) => void) | null => {
  if (typeof candidate === "function") {
    return candidate as (history: ChatHistory) => void
  }

  const fallback = useStoreMessageOption.getState().setHistory
  if (typeof fallback === "function") {
    return fallback
  }

  if (!didLogSetHistoryMissing) {
    didLogSetHistoryMissing = true
    console.error(
      "[chat] saveMessageOnError could not resolve setHistory setter",
      {
        setHistoryType: typeof candidate
      }
    )
  }
  return null
}

const indexDocumentHistory = async (
  historyId: string | null,
  historyDocumentId: string | undefined,
  requestScope: ServicePromptRequestScope | undefined
) => {
  if (!historyDocumentId) return
  if (!requestScope) throw createServicePromptScopeChangedError()
  if (!historyId) return

  const header = await db.chatHistories.get(historyId)
  if (!header || header.server_scope_key !== serverChatMirrorOwnerKey({ requestScope }) ||
      (header.doc_id && header.doc_id !== historyDocumentId)) {
    throw createServicePromptScopeChangedError()
  }
  if (!header.doc_id) await db.chatHistories.update(historyId, { doc_id: historyDocumentId })
}

export const saveMessageOnError = async ({
  historyTurn,
  e,
  history,
  setHistory,
  image,
  userMessage,
  botMessage,
  historyId,
  historyDocumentId,
  historyServerChatId,
  selectedModel,
  setHistoryId,
  isRegenerating,
  message_source = "web-ui",
  message_type,
  userMessageType,
  assistantMessageType,
  clusterId,
  modelId,
  userModelId,
  userMessageId,
  userServerMessageId,
  retryFailedTurn = false,
  assistantMessageId,
  assistantServerMessageId,
  userParentMessageId,
  assistantParentMessageId,
  generationInfo,
  userMetadataExtra,
  assistantMetadataExtra,
  prompt_content,
  prompt_id,
  reasoning_time_taken,
  isContinue,
  documents = [],
  scopeSignal,
  scopeInvalidatedSignal,
  requestScope,
  shouldAbortForScopeChange,
  deferHistoryMetadata = false
}: {
  historyTurn?: HistorySendTurn
  e: any
  setHistory: (history: ChatHistory) => void
  history: ChatHistory
  userMessage: string
  image: string
  botMessage: string
  historyId: string | null
  historyDocumentId?: string
  historyServerChatId?: string
  selectedModel: string
  setHistoryId: (
    historyId: string,
    options?: { preserveServerChatId?: boolean }
  ) => void
  isRegenerating: boolean
  message_source?: "copilot" | "web-ui" | "server" | "branch"
  message_type?: string
  userMessageType?: string
  assistantMessageType?: string
  clusterId?: string
  modelId?: string
  userModelId?: string
  userMessageId?: string
  userServerMessageId?: string
  retryFailedTurn?: boolean
  assistantServerMessageId?: string
  assistantMessageId?: string
  userParentMessageId?: string | null
  assistantParentMessageId?: string | null
  generationInfo?: any
  userMetadataExtra?: Record<string, unknown>
  assistantMetadataExtra?: Record<string, unknown>
  prompt_id?: string
  prompt_content?: string
  reasoning_time_taken?: number
  isContinue?: boolean
  documents?: ChatDocuments
  scopeSignal?: AbortSignal
  scopeInvalidatedSignal?: AbortSignal
  requestScope?: ServicePromptRequestScope
  shouldAbortForScopeChange?: () => boolean
  deferHistoryMetadata?: boolean
}) => {
  if (historyTurn) {
    await historyTurn.recover(
      {
        content: botMessage,
        assistantId: assistantMessageId!,
        createdAt: historyTurn.createdAt!
      },
      e
    )
    return (
      historyTurn.capture?.view.conversation_id ??
      historyTurn.admission?.conversation_id ??
      historyId
    )
  }
  const isAbort =
    e?.name === "AbortError" ||
    e?.message === "AbortError" ||
    e?.name?.includes?.("AbortError") ||
    e?.message?.includes?.("AbortError")

  const assistantContent = buildAssistantErrorContent(botMessage, e)
  const userGenerationInfo = generationInfo &&
    typeof generationInfo === "object" && !Array.isArray(generationInfo)
    ? Object.fromEntries(Object.entries(generationInfo).filter(([key]) => ![
        "interrupted", "interruptionReason", "interruptedAt",
        "partialResponseSaved", "streamTransportInterrupted",
        "streamTransportInterruptionReason"
      ].includes(key)))
    : generationInfo
  const safeSetHistory = resolveHistorySetter(setHistory)
  const errorHistory: ChatHistory = [
    ...history,
    {
      role: "user",
      content: userMessage,
      image,
      messageType: userMessageType ?? message_type
    },
    {
      role: "assistant",
      content: assistantContent,
      messageType: assistantMessageType ?? message_type
    }
  ]
  const persistHistoryMetadata = async (targetHistoryId: string) => {
    if (deferHistoryMetadata) return
    await setLastUsedChatModel(targetHistoryId, selectedModel)
    if (prompt_id || prompt_content) {
      await setLastUsedChatSystemPrompt(targetHistoryId, {
        prompt_content,
        prompt_id
      })
    }
  }

  if (scopeSignal || scopeInvalidatedSignal || historyDocumentId) {
    if (
      scopeInvalidatedSignal?.aborted &&
      (shouldAbortForScopeChange?.() ?? true)
    ) {
      const error = new Error("Request scope changed")
      error.name = "AbortError"
      throw error
    }

    const title = historyId
      ? null
      : await generateTitleWithFallback(
          selectedModel,
          userMessage,
          requestScope,
          scopeSignal
        )
    const persistedHistoryId = await runChatPersistenceTransaction(
      scopeInvalidatedSignal,
      async () => {
        await indexDocumentHistory(historyId, historyDocumentId, requestScope)
        const targetHistoryId = historyId ?? (
          await saveHistory(title!, false, message_source, historyDocumentId, historyServerChatId, requestScope)
        ).id
        const shouldSaveUser = !isRegenerating && (
          !historyId || !isAbort || !isContinue
        )

        if (isRegenerating && retryFailedTurn && userMessageId && userServerMessageId) {
          await acknowledgeSavedUserMessage(targetHistoryId, userMessageId, userServerMessageId, userMessage)
        }

        if (shouldSaveUser) {
          await saveMessage({
            id: userMessageId,
            serverMessageId: userServerMessageId,
            history_id: targetHistoryId,
            name: selectedModel,
            role: "user",
            content: userMessage,
            images: [image],
            time: 1,
            message_type: userMessageType ?? message_type,
            clusterId,
            modelId: userModelId,
            parent_message_id: userParentMessageId ?? null,
            generationInfo: userGenerationInfo,
            metadataExtra: userMetadataExtra,
            reasoning_time_taken,
            documents
          })
        }

        if (isAbort && isContinue && historyId) {
          const lastMessage = await getLastChatHistory(targetHistoryId)
          await updateMessage(targetHistoryId, lastMessage.id, botMessage)
        } else {
          await saveMessage({
            id: assistantMessageId,
            serverMessageId: assistantServerMessageId,
            history_id: targetHistoryId,
            name: selectedModel,
            role: "assistant",
            content: assistantContent,
            images: [],
            source: [],
            time: 2,
            message_type: assistantMessageType ?? message_type,
            clusterId,
            modelId,
            parent_message_id: assistantParentMessageId ?? null,
            generationInfo,
            metadataExtra: assistantMetadataExtra,
            reasoning_time_taken
          })
        }

        await persistHistoryMetadata(targetHistoryId)
        return targetHistoryId
      },
      shouldAbortForScopeChange
    )

    safeSetHistory?.(errorHistory)
    if (!historyId) {
      updatePageTitle(title!)
      setHistoryId(persistedHistoryId)
    }
    return persistedHistoryId
  }

  if (isAbort) {
    safeSetHistory?.(errorHistory)

    if (historyId) {
      if (!isRegenerating && !isContinue) {
        await saveMessage({
          id: userMessageId,
          serverMessageId: userServerMessageId,
          history_id: historyId,
          name: selectedModel,
          role: "user",
          content: userMessage,
          images: [image],
          time: 1,
          message_type: userMessageType ?? message_type,
          clusterId,
          modelId: userModelId,
          parent_message_id: userParentMessageId ?? null,
          generationInfo: userGenerationInfo,
          metadataExtra: userMetadataExtra,
          reasoning_time_taken,
          documents
        })
      }

      if (isContinue) {
        console.log("Saving Last Message")
        const lastMessage = await getLastChatHistory(historyId)
        await updateMessage(historyId, lastMessage.id, botMessage)
      } else {
        await saveMessage({
          id: assistantMessageId,
          serverMessageId: assistantServerMessageId,
          history_id: historyId,
          name: selectedModel,
          role: "assistant",
          content: assistantContent,
          images: [],
          source: [],
          time: 2,
          message_type: assistantMessageType ?? message_type,
          clusterId,
          modelId,
          parent_message_id: assistantParentMessageId ?? null,
          generationInfo,
          metadataExtra: assistantMetadataExtra,
          reasoning_time_taken
        })
      }
      await persistHistoryMetadata(historyId)

      return historyId
    } else {
      const title = await generateTitleWithFallback(selectedModel, userMessage)
      const newHistoryId = await saveHistory(title, false, message_source, undefined, undefined, requestScope)
      updatePageTitle(title)
      if (!isRegenerating) {
        await saveMessage({
          id: userMessageId,
          serverMessageId: userServerMessageId,
          history_id: newHistoryId.id,
          name: selectedModel,
          role: "user",
          content: userMessage,
          images: [image],
          time: 1,
          message_type: userMessageType ?? message_type,
          clusterId,
          modelId: userModelId,
          parent_message_id: userParentMessageId ?? null,
          generationInfo: userGenerationInfo,
          metadataExtra: userMetadataExtra,
          reasoning_time_taken,
          documents
        })
      }

      await saveMessage({
        id: assistantMessageId,
        serverMessageId: assistantServerMessageId,
        history_id: newHistoryId.id,
        name: selectedModel,
        role: "assistant",
        content: assistantContent,
        images: [],
        source: [],
        time: 2,
        message_type: assistantMessageType ?? message_type,
        clusterId,
        modelId,
        parent_message_id: assistantParentMessageId ?? null,
        generationInfo,
        metadataExtra: assistantMetadataExtra,
        reasoning_time_taken
      })
      setHistoryId(newHistoryId.id)
      await persistHistoryMetadata(newHistoryId.id)

      return newHistoryId.id
    }
  }

  // Non-abort errors: append user + assistant with error content as well
  safeSetHistory?.(errorHistory)

  if (historyId) {
    try {
      // Save user message if not regenerating
      if (!isRegenerating) {
        await saveMessage({
          id: userMessageId,
          serverMessageId: userServerMessageId,
          history_id: historyId,
          name: selectedModel,
          role: "user",
          content: userMessage,
          images: [image],
          time: 1,
          message_type: userMessageType ?? message_type,
          clusterId,
          modelId: userModelId,
          parent_message_id: userParentMessageId ?? null,
          generationInfo: userGenerationInfo,
          metadataExtra: userMetadataExtra,
          reasoning_time_taken,
          documents
        })
      }
      // Save assistant error message
      await saveMessage({
        id: assistantMessageId,
        serverMessageId: assistantServerMessageId,
        history_id: historyId,
        name: selectedModel,
        role: "assistant",
        content: assistantContent,
        images: [],
        source: [],
        time: 2,
        message_type: assistantMessageType ?? message_type,
        clusterId,
        modelId,
        parent_message_id: assistantParentMessageId ?? null,
        generationInfo,
        metadataExtra: assistantMetadataExtra,
        reasoning_time_taken
      })
    } catch {}
    await persistHistoryMetadata(historyId)
    return historyId
  } else {
    // Create new history on error
    const title = await generateTitleWithFallback(selectedModel, userMessage)
    const newHistoryId = await saveHistory(title, false, message_source, undefined, undefined, requestScope)
    updatePageTitle(title)
    try {
      if (!isRegenerating) {
        await saveMessage({
          id: userMessageId,
          serverMessageId: userServerMessageId,
          history_id: newHistoryId.id,
          name: selectedModel,
          role: "user",
          content: userMessage,
          images: [image],
          time: 1,
          message_type: userMessageType ?? message_type,
          clusterId,
          modelId: userModelId,
          parent_message_id: userParentMessageId ?? null,
          generationInfo: userGenerationInfo,
          metadataExtra: userMetadataExtra,
          reasoning_time_taken,
          documents
        })
      }
      await saveMessage({
        id: assistantMessageId,
        serverMessageId: assistantServerMessageId,
        history_id: newHistoryId.id,
        name: selectedModel,
        role: "assistant",
        content: assistantContent,
        images: [],
        source: [],
        time: 2,
        message_type: assistantMessageType ?? message_type,
        clusterId,
        modelId,
        parent_message_id: assistantParentMessageId ?? null,
        generationInfo,
        metadataExtra: assistantMetadataExtra,
        reasoning_time_taken
      })
    } catch {}
    setHistoryId(newHistoryId.id)
    await persistHistoryMetadata(newHistoryId.id)
    return newHistoryId.id
  }
}

export const saveMessageOnSuccess = async ({
  historyTurn,
  historyId,
  historyDocumentId,
  historyServerChatId,
  setHistoryId,
  isRegenerate,
  selectedModel,
  message,
  image,
  fullText,
  source,
  assistantImages,
  resolveAssistantMedia,
  message_source = "web-ui",
  message_type,
  userMessageType,
  assistantMessageType,
  clusterId,
  modelId,
  userModelId,
  userMessageId,
  userServerMessageId,
  retryFailedTurn = false,
  assistantMessageId,
  assistantServerMessageId,
  userParentMessageId,
  assistantParentMessageId,
  generationInfo,
  userMetadataExtra,
  assistantMetadataExtra,
  prompt_id,
  prompt_content,
  reasoning_time_taken = 0,
  isContinue,
  documents = [],
  scopeSignal,
  scopeInvalidatedSignal,
  requestScope,
  deferHistoryMetadata = false,
  sessionFilesToAdd = []
}: {
  historyTurn?: HistorySendTurn
  historyId: string | null
  historyDocumentId?: string
  historyServerChatId?: string
  setHistoryId: (
    historyId: string,
    options?: { preserveServerChatId?: boolean }
  ) => void
  isRegenerate: boolean
  selectedModel: string | null
  message: string
  image: string
  fullText: string
  source: any[]
  assistantImages?: string[]
  resolveAssistantMedia?: () => { assistantImages?: string[]; generationInfo?: unknown }
  message_source?: "copilot" | "web-ui" | "server" | "branch"
  message_type?: string
  userMessageType?: string
  assistantMessageType?: string
  clusterId?: string
  modelId?: string
  userModelId?: string
  userMessageId?: string
  userServerMessageId?: string
  retryFailedTurn?: boolean
  assistantMessageId?: string
  assistantServerMessageId?: string
  userParentMessageId?: string | null
  assistantParentMessageId?: string | null
  generationInfo?: any
  userMetadataExtra?: Record<string, unknown>
  assistantMetadataExtra?: Record<string, unknown>
  prompt_id?: string
  prompt_content?: string
  reasoning_time_taken?: number
  isContinue?: boolean
  documents?: ChatDocuments
  scopeSignal?: AbortSignal
  scopeInvalidatedSignal?: AbortSignal
  requestScope?: ServicePromptRequestScope
  deferHistoryMetadata?: boolean
  sessionFilesToAdd?: UploadedFile[]
}) => {
  if (historyTurn) {
    if (!historyTurn.admission && !historyTurn.existingSelection)
      throw new Error("missing_history_admission")
    if (historyTurn.existingSelection && !historyTurn.selection)
      throw new Error("missing_history_selection")
    if (historyTurn.persistence === 'server' && !historyTurn.existingSelection) {
      if (!historyTurn.resultId) throw new Error('missing_native_completion_receipt');
      await historyTurn.complete?.(fullText);
      return historyId ?? historyTurn.admission.conversation_id;
    }
    const native = historyTurn.owner.kind === "native"
    const target = historyTurn.owner.kind === "native" ? historyTurn.owner.documentTarget : undefined
    const citations = target && readDocumentChatCitations(assistantMetadataExtra?.[DOCUMENT_CHAT_SOURCES], target)
    // ponytail: native history retains full reasoning text, not client elapsed-time telemetry.
    // Add a negotiated metadata field if cross-client timing becomes required.
    if (
      native &&
      ((source?.length && !citations) ||
        Object.keys(assistantMetadataExtra ?? {}).some(key => key !== DOCUMENT_CHAT_SOURCES || !citations) ||
        generationInfo || sessionFilesToAdd.length)
    ) {
      throw new Error("unsupported_history_native_result_metadata")
    }
    const assistant = {
      id: assistantMessageId!,
      history_id:
        historyTurn.owner.kind === "unavailable"
          ? ""
          : historyTurn.owner.conversation_id,
      role: "assistant",
      name: selectedModel ?? "Assistant",
      content: fullText,
      createdAt: historyTurn.createdAt!,
      images: assistantImages ?? [],
      parent_message_id: historyTurn.existingSelection
        ? historyTurn.selection!.messages.at(-1)!.id
        : historyTurn.admission!.input_message_id,
      ...(citations ? { metadataExtra: { [DOCUMENT_CHAT_SOURCES]: citations } } : {}),
      ...(!native
        ? {
            sources: source,
            generationInfo,
            metadataExtra: {
              ...assistantMetadataExtra,
              ...(Array.isArray(generationInfo?.tool_calls)
                ? { tool_calls: generationInfo.tool_calls }
                : {})
            },
            reasoning_time_taken,
            modelId,
            messageType: assistantMessageType ?? message_type
          }
        : {})
    }
    if (historyTurn.existingSelection) {
      if (!historyTurn.stageSettlementPayload)
        throw new Error("missing_history_recovery")
      await historyTurn.stageSettlementPayload(assistant)
      await settleSelectedExistingInput(historyTurn.owner, historyTurn.selection!, assistant)
    } else {
      if (citations) await historyTurn.stageSettlementPayload?.(assistant)
      await settleAcceptedAssistant(
        historyTurn.owner,
        historyTurn.admission!,
        assistant,
        undefined,
        sessionFilesToAdd
      )
    }
    historyTurn.resultId = assistant.id
    await historyTurn.complete?.(assistant.content)
    return historyId ?? assistant.history_id
  }
  if (scopeInvalidatedSignal?.aborted) {
    const error = new Error("Request scope changed")
    error.name = "AbortError"
    throw error
  }

  let title = historyId
    ? null
    : scopeSignal || requestScope
      ? await generateTitle(selectedModel, message, message, {
          signal: scopeInvalidatedSignal,
          requestScope
        })
      : await generateTitle(selectedModel, message, message)

  if (!historyId && !title?.trim()) {
    title = buildFallbackHistoryTitle(message)
  }

  const persistedHistoryId = await runChatPersistenceTransaction(
    scopeInvalidatedSignal,
    async () => {
      await indexDocumentHistory(historyId, historyDocumentId, requestScope)
      const targetHistoryId = historyId ?? (
        await saveHistory(title!, false, message_source, historyDocumentId, historyServerChatId, requestScope)
      ).id

      if (isRegenerate && retryFailedTurn && userMessageId && userServerMessageId) {
        await acknowledgeSavedUserMessage(targetHistoryId, userMessageId, userServerMessageId, message)
      }

      if (!historyId || (!isRegenerate && !isContinue)) {
        await saveMessage({
          id: userMessageId,
          serverMessageId: userServerMessageId,
          history_id: targetHistoryId,
          name: selectedModel,
          role: "user",
          content: message,
          images: [image],
          time: 1,
          message_type: userMessageType ?? message_type,
          clusterId,
          modelId: userModelId,
          parent_message_id: userParentMessageId ?? null,
          generationInfo,
          metadataExtra: userMetadataExtra,
          reasoning_time_taken,
          documents
        })
      }

      if (isContinue && historyId) {
        const lastMessage = await getLastChatHistory(targetHistoryId)
        await updateMessage(targetHistoryId, lastMessage.id, fullText)
      } else {
        const media = resolveAssistantMedia?.()
        await saveMessage({
          id: assistantMessageId,
          serverMessageId: assistantServerMessageId,
          history_id: targetHistoryId,
          name: selectedModel,
          role: "assistant",
          content: fullText,
          images: media?.assistantImages ?? assistantImages ?? [],
          source,
          time: 2,
          message_type: assistantMessageType ?? message_type,
          clusterId,
          modelId,
          parent_message_id: assistantParentMessageId ?? null,
          generationInfo: media?.generationInfo ?? generationInfo,
          metadataExtra: assistantMetadataExtra,
          reasoning_time_taken
        })
      }

      if (!deferHistoryMetadata) {
        await setLastUsedChatModel(targetHistoryId, selectedModel!)
        if (prompt_id || prompt_content) {
          await setLastUsedChatSystemPrompt(targetHistoryId, {
            prompt_content,
            prompt_id
          })
        }
        if (historyId) {
          await updateChatHistoryCreatedAt(targetHistoryId)
        }
      }
      for (const file of sessionFilesToAdd) {
        await addFileToSession(targetHistoryId, file)
      }
      return targetHistoryId
    }
  )

  if (!historyId) {
    updatePageTitle(title!)
    setHistoryId(persistedHistoryId)
  }
  return persistedHistoryId
}
