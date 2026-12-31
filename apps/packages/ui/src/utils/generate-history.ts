import { isCustomModel } from "@/db/dexie/models"
import { removeReasoning } from "@/libs/reasoning"
import { isImageGenerationMessageType } from "@/utils/image-generation-chat"
import { decodeChatErrorPayload } from "@/utils/chat-error-message"
import {
  RETAINED_THINKING_KEY,
  buildRetainedThinkingReplayKwargs
} from "@/utils/retained-thinking"
import { parseProviderQualifiedModelSelection } from "@/utils/resolve-api-provider"
import {
  HumanMessage,
  AIMessage,
  ToolMessage,
  type BaseMessage,
  type MessageContent
} from "@/types/messages"

export const generateHistory = (
  messages: {
    id?: string
    role: string
    content: string
    image?: string
    images?: string[]
    tool_calls?: Record<string, unknown>[] | null
    tool_call_id?: string
    moonshotReasoning?: string
    function_call?: Record<string, unknown>
    messageType?: string
    metadataExtra?: Record<string, unknown>
  }[],
  model: string,
  options?: {
    versioned?: boolean
    targetProvider?: string | null
    targetModel?: string | null
  }
) => {
  const history: BaseMessage[] = []
  const isCustom = isCustomModel(model)
  for (const message of messages) {
    if (isImageGenerationMessageType(message.messageType)) {
      continue
    }
    if (
      options?.versioned &&
      !["system", "user", "assistant", "tool", "function"].includes(
        message.role
      )
    ) {
      throw new Error("unsupported_history_message_role")
    }
    if (
      options?.versioned &&
      message.role !== "user" &&
      message.role !== "system" &&
      (message.images?.some(Boolean) || message.image)
    ) {
      throw new Error("unsupported_history_message_images")
    }
    if (
      options?.versioned &&
      (message.role === "function" || message.function_call)
    ) {
      throw new Error("unsupported_history_function_message")
    }
    if (options?.versioned && message.role === "tool") {
      if (!message.tool_call_id) throw new Error("missing_history_tool_call_id")
      history.push(
        new ToolMessage({
          content: message.content,
          tool_call_id: message.tool_call_id
        })
      )
      continue
    }
    if (message.role === "user") {
      let content: MessageContent = isCustom
        ? message.content
        : [
            {
              type: "text",
              text: message.content
            }
          ]

      const images = message.images?.filter(Boolean).length
        ? message.images.filter(Boolean)
        : message.image
          ? [message.image]
          : []
      if (images.length > 0) {
        content = [
          ...images.map((url) => ({
            type: "image_url" as const,
            image_url: isCustom ? { url } : url
          })),
          {
            type: "text",
            text: message.content
          }
        ]
      }
      history.push(
        new HumanMessage({
          content: content
        })
      )
    } else if (message.role === "assistant") {
      if (decodeChatErrorPayload(message.content)) continue
      const parsedSelection = parseProviderQualifiedModelSelection(model)
      const effectiveTargetProvider =
        options?.targetProvider ?? parsedSelection.provider
      const effectiveTargetModel =
        options?.targetModel ?? (parsedSelection.modelId || model)
      const replayThinkingKwargs =
        effectiveTargetProvider && message.metadataExtra?.[RETAINED_THINKING_KEY]
          ? buildRetainedThinkingReplayKwargs(
              message.metadataExtra[RETAINED_THINKING_KEY],
              {
                targetProvider: effectiveTargetProvider,
                targetModel: effectiveTargetModel
              }
            )
          : {}
      const additionalKwargs: Record<string, unknown> = {
        ...(options?.versioned && message.tool_calls
          ? { tool_calls: message.tool_calls }
          : {}),
        ...(options?.versioned && message.moonshotReasoning
          ? { moonshotReasoning: message.moonshotReasoning }
          : {}),
        ...replayThinkingKwargs
      }
      history.push(
        new AIMessage({
          ...(Object.keys(additionalKwargs).length > 0
            ? { additional_kwargs: additionalKwargs }
            : {}),
          content: isCustom
            ? removeReasoning(message.content)
            : [
                {
                  type: "text",
                  text: removeReasoning(message.content)
                }
              ]
        })
      )
    }
  }
  return history
}
