import { useCallback, useEffect, useMemo, useRef } from "react"
import { useTranslation } from "react-i18next"
import { describeChatRequestError, formatServerRequestErrorToast } from "@/utils/server-error-message"
import { useStorage } from "@plasmohq/storage/hook"
import { useSelectedModel } from "@/hooks/chat/useSelectedModel"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import { observeReplyModel } from "@/utils/chat-model-label"
import { normalizeChatModelId } from "@/utils/chat-model-availability"
import {
  parseProviderQualifiedModelSelection,
  resolveApiProviderForModel
} from "@/utils/resolve-api-provider"
import {
  useQuickChatStore,
  QuickChatMessage,
  type QuickChatAssistantMode
} from "@/store/quick-chat"
import { TldwChatService, TldwChatOptions } from "@/services/tldw/TldwChat"
import { ChatMessage, tldwClient } from "@/services/tldw/TldwApiClient"
import { buildQuickChatRagReply } from "@/components/Common/QuickChatHelper/rag-response"
import {
  buildQuickChatDocsRagProfile,
  normalizeQuickChatDocsMediaIds,
  QUICK_CHAT_DEFAULT_PROJECT_DOCS_NAMESPACE
} from "@/components/Common/QuickChatHelper/docs-rag-profile"
import {
  QUICK_CHAT_WORKFLOW_GUIDES,
  QUICK_CHAT_WORKFLOW_GUIDES_STORAGE_KEY,
  resolveQuickChatWorkflowGuides
} from "@/components/Common/QuickChatHelper/workflow-guides"

// Create a dedicated chat service instance for quick chat
const quickChatService = new TldwChatService()

export type QuickChatSendOptions = {
  mode?: QuickChatAssistantMode
  currentRoute?: string | null
}

export const useQuickChat = () => {
  const { t } = useTranslation(["option", "common"])
  const { selectedModel } = useSelectedModel()
  const [quickChatStrictDocsOnly] = useStorage<boolean>(
    "quickChatStrictDocsOnly",
    true
  )
  const [quickChatDocsNamespace] = useStorage<string>(
    "quickChatDocsIndexNamespace",
    QUICK_CHAT_DEFAULT_PROJECT_DOCS_NAMESPACE
  )
  const [quickChatDocsMediaIdsRaw] = useStorage<unknown>(
    "quickChatDocsProjectMediaIds",
    []
  )
  const [quickChatWorkflowGuidesRaw] = useStorage<unknown>(
    QUICK_CHAT_WORKFLOW_GUIDES_STORAGE_KEY,
    QUICK_CHAT_WORKFLOW_GUIDES
  )
  const ragControllerRef = useRef<AbortController | null>(null)
  const generationRef = useRef(0)
  const quickChatWorkflowGuides = useMemo(
    () => resolveQuickChatWorkflowGuides(quickChatWorkflowGuidesRaw),
    [quickChatWorkflowGuidesRaw]
  )

  const {
    messages,
    addMessage,
    updateLastMessage,
    clearMessages,
    isStreaming,
    setIsStreaming,
    isOpen,
    setIsOpen,
    modelOverride,
    setModelOverride
  } = useQuickChatStore()
  const activeModel = modelOverride || selectedModel || null

  const sendMessage = useCallback(
    async (content: string, sendOptions?: QuickChatSendOptions) => {
      const mode = sendOptions?.mode || "chat"
      const requiresChatModel = mode !== "docs_rag"
      if (!content.trim() || isStreaming || (requiresChatModel && !activeModel)) {
        return
      }

      const generation = ++generationRef.current
      const isCurrent = () => generationRef.current === generation

      // Add user message
      addMessage("user", content)

      // Add placeholder for assistant message
      addMessage("assistant", "", mode === "docs_rag" ? null : activeModel)

      setIsStreaming(true)
      const chunks: string[] = []

      try {
        if (mode === "docs_rag") {
          await tldwClient.initialize()
          if (!isCurrent()) return
          const ragController = new AbortController()
          ragControllerRef.current = ragController
          const docsProfile = buildQuickChatDocsRagProfile({
            query: content,
            currentRoute: sendOptions?.currentRoute ?? null,
            scope: {
              strictProjectDocsOnly: quickChatStrictDocsOnly !== false,
              projectDocsNamespace: quickChatDocsNamespace,
              projectDocsMediaIds: normalizeQuickChatDocsMediaIds(
                quickChatDocsMediaIdsRaw
              )
            }
          })
          const ragResponse = await tldwClient.ragSearch(docsProfile.query, {
            ...docsProfile.options,
            signal: ragController.signal
          })
          if (!isCurrent()) return
          const ragReply = buildQuickChatRagReply(ragResponse, {
            query: content,
            currentRoute: sendOptions?.currentRoute ?? null,
            guides: quickChatWorkflowGuides
          })
          updateLastMessage(ragReply.message)
          return
        }

        // Build chat history for the API
        const currentMessages = useQuickChatStore.getState().messages
        const chatHistory: ChatMessage[] = currentMessages
          .slice(0, -1) // Exclude the empty assistant placeholder
          // A failed exchange stays visible locally, but its prompt must not be resent.
          .filter((msg, index, history) =>
            !msg.failure && !(msg.role === "user" && history[index + 1]?.failure)
          )
          .map((msg: QuickChatMessage) =>
            msg.role === "user"
              ? { role: "user", content: msg.content }
              : { role: "assistant", content: msg.content }
          )

        const resolvedModel = activeModel
        if (!resolvedModel) {
          return
        }

        const apiProvider = await resolveApiProviderForModel({ modelId: resolvedModel })
        if (!isCurrent()) return
        const selection = parseProviderQualifiedModelSelection(resolvedModel)
        const options: TldwChatOptions = {
          model: normalizeChatModelId(selection.modelId),
          apiProvider,
          stream: true
        }

        // Stream the response
        for await (const chunk of quickChatService.streamMessage(
          chatHistory,
          options,
          observeReplyModel(model => {
            if (isCurrent()) updateLastMessage(chunks.join(""), undefined, model)
          })
        )) {
          if (!isCurrent()) return
          if (typeof chunk !== "string") continue
          chunks.push(chunk)
          updateLastMessage(chunks.join(""))
        }
      } catch (error) {
        if (!isCurrent()) return
        // Check if it's an abort error
        if (error instanceof Error && error.name === "AbortError") {
          // Stream was cancelled, don't show error
          return
        }

        const failure = mode === "docs_rag"
          ? formatServerRequestErrorToast(
              error,
              t("option:quickChatHelper.docsSearchFailed", {
                defaultValue: "Could not search the documentation."
              }),
              t,
              "browseQuickChatGuides"
            )
          : describeChatRequestError(error, t)
        updateLastMessage(chunks.join(""), failure)
      } finally {
        if (isCurrent()) {
          ragControllerRef.current = null
          setIsStreaming(false)
        }
      }
    },
    [
      activeModel,
      isStreaming,
      addMessage,
      quickChatDocsMediaIdsRaw,
      quickChatDocsNamespace,
      quickChatStrictDocsOnly,
      quickChatWorkflowGuides,
      updateLastMessage,
      t,
      setIsStreaming
    ]
  )

  const cancelStream = useCallback(() => {
    generationRef.current += 1
    quickChatService.cancelStream()
    if (ragControllerRef.current) {
      ragControllerRef.current.abort()
      ragControllerRef.current = null
    }
    setIsStreaming(false)
  }, [setIsStreaming])

  useEffect(() => watchChatAccountChanges((invalidated) => {
    if (!invalidated) return
    cancelStream()
  }), [cancelStream])

  const openModal = useCallback(() => {
    setIsOpen(true)
  }, [setIsOpen])

  const closeModal = useCallback(() => {
    cancelStream()
    setIsOpen(false)
  }, [cancelStream, setIsOpen])

  // Abort in-flight streams on unmount to prevent state updates on unmounted component
  useEffect(() => {
    return () => {
      generationRef.current += 1
      quickChatService.cancelStream()
      if (ragControllerRef.current) {
        ragControllerRef.current.abort()
        ragControllerRef.current = null
      }
    }
  }, [])

  return {
    messages,
    sendMessage,
    cancelStream,
    clearMessages,
    isStreaming,
    isOpen,
    openModal,
    closeModal,
    hasModel: !!activeModel,
    activeModel,
    currentModel: selectedModel || null,
    modelOverride,
    setModelOverride
  }
}
