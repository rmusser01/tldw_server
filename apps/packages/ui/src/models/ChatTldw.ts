import {
  BaseMessage,
  AIMessage,
  HumanMessage,
  SystemMessage,
  ToolMessage,
  FunctionMessage
} from "@/types/messages"
import {
  tldwChat,
  ChatMessage,
  type ChatCompletionContentPart,
  type ChatResearchContext
} from "@/services/tldw"
import type { ToolCall } from "@/types/tool-calls"
import { preserveGoogleToolCallSignature } from "@/utils/chat-tools"
import type { ChatScope } from "@/types/chat-scope"
import { publishChatLoopEvent } from "@/services/chat-loop/bridge"
import { extractChatLoopEvent } from "@/services/chat-loop/stream"
import { extractStreamTransportInterruption, extractTokenFromChunk } from "@/utils/extract-token-from-chunk"
import { readChunkFinishReason } from "@/utils/output-limit-reply"
import type { ChatRequestDebugMetadata } from "@/services/tldw/chat-request-debug"
import { prepareChatCompletionRequest } from "@/services/tldw/TldwChat"
import type { ChatCompletionRequest } from "@/services/tldw/TldwApiClient"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import { ImageSupportUnconfirmedError } from "@/utils/chat-error-message"
import {
  beginServerChatWrite,
  type ServerChatWriteOutcome
} from "@/store/server-chat-save-status"
import { CHAT_REQUEST_SAMPLING_FALLBACKS } from "./chat-sampling-defaults"

export interface ChatTldwOptions {
  model: string
  clientManagedHistory?: boolean
  routing?: {
    strategy?: "llm_router" | "rules_router"
    objective?:
      | "highest_quality"
      | "lowest_cost"
      | "lowest_latency"
      | "balanced"
    mode?: "per_turn" | "sticky_session"
    cross_provider?: boolean
    failure_mode?: "fallback_then_error" | "error"
  }
  temperature?: number
  maxTokens?: number
  topP?: number
  frequencyPenalty?: number
  presencePenalty?: number
  /** Top-K and Min-P, set only when the model's provider accepts them (#3283). */
  topK?: number
  minP?: number
  systemPrompt?: string
  streaming?: boolean
  reasoningEffort?: "low" | "medium" | "high"
  toolChoice?: "auto" | "none" | "required"
  tools?: Record<string, unknown>[]
  maxToolCalls?: number
  supportsMultimodal?: boolean
  saveToDb?: boolean
  conversationId?: string
  historyMessageLimit?: number
  historyMessageOrder?: string
  slashCommandInjectionMode?: string
  apiProvider?: string
  extraHeaders?: Record<string, unknown>
  extraBody?: Record<string, unknown>
  researchContext?: ChatResearchContext
  chatDebugMetadata?: ChatRequestDebugMetadata
  requestScope?: ServicePromptRequestScope
  scope?: ChatScope
  retryFailedTurn?: boolean
  clientMessageId?: string
  regenerateFromMessageId?: string
}

export class ChatTldw {
  model: string
  clientManagedHistory?: boolean
  routing?: ChatTldwOptions["routing"]
  temperature?: number
  maxTokens?: number
  topP?: number
  frequencyPenalty?: number
  presencePenalty?: number
  topK?: number
  minP?: number
  systemPrompt?: string
  streaming: boolean
  reasoningEffort?: "low" | "medium" | "high"
  toolChoice?: "auto" | "none" | "required"
  tools?: Record<string, unknown>[]
  maxToolCalls?: number
  supportsMultimodal: boolean
  saveToDb?: boolean
  conversationId?: string
  serverMessageId?: string
  userServerMessageId?: string
  /** The last stream's `finish_reason` ("length" when the output limit cut it off, CM-03). */
  finishReason?: string
  historyMessageLimit?: number
  historyMessageOrder?: string
  slashCommandInjectionMode?: string
  apiProvider?: string
  extraHeaders?: Record<string, unknown>
  extraBody?: Record<string, unknown>
  researchContext?: ChatResearchContext
  chatDebugMetadata?: ChatRequestDebugMetadata
  requestScope?: ServicePromptRequestScope
  scope?: ChatScope
  retryFailedTurn?: boolean
  clientMessageId?: string
  regenerateFromMessageId?: string

  constructor(options: ChatTldwOptions) {
    // Normalize model id: drop internal prefix like "tldw:" so server receives provider/model
    this.model = String(options.model || "").replace(/^tldw:/, "")
    this.routing = options.routing
    this.temperature =
      options.temperature ?? CHAT_REQUEST_SAMPLING_FALLBACKS.temperature
    this.maxTokens = options.maxTokens
    this.topP = options.topP ?? CHAT_REQUEST_SAMPLING_FALLBACKS.topP
    this.frequencyPenalty =
      options.frequencyPenalty ??
      CHAT_REQUEST_SAMPLING_FALLBACKS.frequencyPenalty
    this.presencePenalty =
      options.presencePenalty ?? CHAT_REQUEST_SAMPLING_FALLBACKS.presencePenalty
    this.topK = options.topK
    this.minP = options.minP
    this.systemPrompt = options.systemPrompt
    this.streaming = options.streaming ?? false
    this.reasoningEffort = options.reasoningEffort
    this.toolChoice = options.toolChoice
    this.tools = options.tools
    this.maxToolCalls = options.maxToolCalls
    this.supportsMultimodal = Boolean(options.supportsMultimodal)
    this.clientManagedHistory = options.clientManagedHistory
    this.saveToDb = options.clientManagedHistory ? false : options.saveToDb
    this.conversationId = options.clientManagedHistory
      ? undefined
      : options.conversationId
    this.historyMessageLimit = options.clientManagedHistory
      ? undefined
      : options.historyMessageLimit
    this.historyMessageOrder = options.clientManagedHistory
      ? undefined
      : options.historyMessageOrder
    this.slashCommandInjectionMode = options.slashCommandInjectionMode
    this.apiProvider = options.apiProvider
    this.extraHeaders = options.extraHeaders
    this.extraBody = options.extraBody
    this.researchContext = options.researchContext
    this.chatDebugMetadata = options.chatDebugMetadata
    this.requestScope = options.requestScope
    this.scope = options.scope
    this.retryFailedTurn = options.retryFailedTurn
    this.clientMessageId = options.clientMessageId
    this.regenerateFromMessageId = options.regenerateFromMessageId
  }

  /**
   * Streaming API used by existing chat modes.
   *
   * This intentionally mirrors the previous `ollama.stream(...)` contract:
   * - yields text tokens and optional reasoning frames
   * - optionally calls `callbacks[i].handleLLMEnd(result)` once at the end
   */
  async stream(
    messages: BaseMessage[],
    options?: {
      signal?: AbortSignal
      preparedRequest?: ChatCompletionRequest
      onDispatch?: () => void
      onChunk?: (chunk: unknown) => Promise<void>
      // Matches the shape used in normalChatMode/search/rag, where
      // callbacks: [{ handleLLMEnd(output) { ... } }]
      callbacks?: Array<{ handleLLMEnd?: (output: any) => any }>
    }
  ): Promise<AsyncGenerator<any, void, unknown>> {
    const { signal, callbacks } = options || {}
    this.serverMessageId = undefined
    this.userServerMessageId = undefined
    this.finishReason = undefined

    const tldwMessages = options?.preparedRequest
      ? []
      : this.convertToTldwMessages(messages)
    const toolCalls: ToolCall[] = []
    let moonshotReasoning: string | undefined
    // Captures the background transport's `stream_transport_interrupted`
    // sentinel. TldwChat surfaces it via onChunk (not as a text token), so we
    // hold onto the raw chunk here and re-emit it after the token loop so the
    // chat pipeline can finalize a truncated answer as interrupted.
    let interruptionChunk: Record<string, unknown> | null = null

    const applyToolCallDelta = (deltas: any[]) => {
      deltas.forEach((delta, fallbackIndex) => {
        const index =
          typeof delta?.index === "number" ? delta.index : fallbackIndex
        if (!toolCalls[index]) {
          toolCalls[index] = {
            id: typeof delta?.id === "string" ? delta.id : `tool-${index}`,
            type: "function",
            function: { name: "", arguments: "" }
          }
        }
        if (typeof delta?.id === "string") {
          toolCalls[index].id = delta.id
        }
        if (typeof delta?.type === "string") {
          toolCalls[index].type = delta.type as ToolCall["type"]
        }
        preserveGoogleToolCallSignature(
          toolCalls[index],
          delta?.extra_content?.google?.thought_signature
        )
        if (delta?.function) {
          if (typeof delta.function.name === "string") {
            toolCalls[index].function.name += delta.function.name
          }
          if (typeof delta.function.arguments === "string") {
            const prevArgs = toolCalls[index].function.arguments || ""
            toolCalls[index].function.arguments =
              prevArgs + delta.function.arguments
          }
        }
      })
    }

    const consumeChunk = (chunk: any) => {
      if (signal?.aborted) return
      if (
        options?.preparedRequest?.metadata?.tldw_moonshot_reasoning_history_v1 === true &&
        chunk?.event === "moonshot_history_reasoning" &&
        typeof chunk.data?.reasoning_content === "string"
      ) {
        moonshotReasoning = chunk.data.reasoning_content
      }
      const streamedConversationId =
        typeof chunk?.tldw_conversation_id === "string" &&
        chunk.tldw_conversation_id.trim().length > 0
          ? chunk.tldw_conversation_id.trim()
          : typeof chunk?.conversation_id === "string" &&
              chunk.conversation_id.trim().length > 0
            ? chunk.conversation_id.trim()
            : null
      // Nonpersisted completions also carry a request-scoped conversation UUID.
      // It must not turn local history into a link to a nonexistent server chat.
      if (!options?.onChunk && streamedConversationId && this.saveToDb !== false) {
        this.conversationId = streamedConversationId
        this.saveToDb = true
      }
      if (!options?.onChunk && this.saveToDb !== false && typeof chunk?.tldw_message_id === "string") {
        const savedMessageId = chunk.tldw_message_id.trim()
        if (savedMessageId) this.serverMessageId = savedMessageId
      }

      if (!options?.onChunk && this.saveToDb !== false && typeof chunk?.tldw_user_message_id === "string") {
        const savedUserMessageId = chunk.tldw_user_message_id.trim()
        if (savedUserMessageId) this.userServerMessageId = savedUserMessageId
      }

      const loopEvent = extractChatLoopEvent(chunk)
      if (loopEvent) {
        publishChatLoopEvent(loopEvent)
      }

      if (extractStreamTransportInterruption(chunk)) {
        interruptionChunk = chunk as Record<string, unknown>
      }

      const finishReason = readChunkFinishReason(chunk)
      if (finishReason) this.finishReason = finishReason

      const deltas =
        chunk?.choices?.[0]?.delta?.tool_calls ??
        chunk?.choices?.[0]?.tool_calls ??
        chunk?.tool_calls
      if (Array.isArray(deltas)) {
        applyToolCallDelta(deltas)
      }
    }

    const handleChunk = (chunk: unknown) => options?.onChunk
      ? options.onChunk(chunk).then(() => consumeChunk(chunk)) : consumeChunk(chunk)

    const stream = tldwChat.streamMessage(
      tldwMessages,
      {
        // Thread the UI AbortSignal so Stop aborts the underlying request in
        // all modes (not just polling `signal.aborted` at the loop top).
        signal,
        preparedRequest: options?.preparedRequest,
        onDispatch: options?.onDispatch,
        model: this.model,
        temperature: this.temperature,
        maxTokens: this.maxTokens,
        topP: this.topP,
        frequencyPenalty: this.frequencyPenalty,
        presencePenalty: this.presencePenalty,
        topK: this.topK,
        minP: this.minP,
        systemPrompt: this.systemPrompt,
        stream: true,
        reasoningEffort: this.reasoningEffort,
        routing: this.routing,
        toolChoice: this.toolChoice,
        tools: this.tools,
        maxToolCalls: this.maxToolCalls,
        saveToDb: this.saveToDb,
        retryFailedTurn: this.retryFailedTurn,
        clientMessageId: this.clientMessageId,
        regenerateFromMessageId: this.regenerateFromMessageId,
        conversationId: this.conversationId,
        historyMessageLimit: this.historyMessageLimit,
        historyMessageOrder: this.historyMessageOrder,
        slashCommandInjectionMode: this.slashCommandInjectionMode,
        apiProvider: this.apiProvider,
        extraHeaders: this.extraHeaders,
        extraBody: this.extraBody,
        researchContext: this.researchContext,
        chatDebugMetadata: this.chatDebugMetadata,
        requestScope: this.requestScope,
        scope: this.scope
      },
      handleChunk,
      true
    )

    // A completion the server persists into an existing server chat is a
    // server write. Record its outcome so chat persistence labels only claim
    // the server once it has acknowledged the turn (CS-03 / XS-05, #3104).
    const serverWriteChatId =
      this.saveToDb === true && !this.clientManagedHistory && !options?.onChunk
        ? this.conversationId
        : undefined

    async function* generator() {
      const endServerWrite = serverWriteChatId
        ? beginServerChatWrite(serverWriteChatId)
        : null
      // Stops and dropped transports leave the server outcome unknown.
      let serverWriteOutcome: ServerChatWriteOutcome = "unknown"
      let fullText = ""
      try {
        signal?.throwIfAborted()
        for await (const token of stream) {
          if (signal?.aborted) {
            break
          }
          fullText += extractTokenFromChunk(token)
          yield token
        }
        // The extension port can drop after the first byte; TldwChat surfaces a
        // synthesized `stream_transport_interrupted` sentinel via onChunk rather
        // than as a text token. Re-emit it (as an object chunk) so downstream
        // chat-modes finalize the partial answer as interrupted, not complete.
        if (interruptionChunk && !signal?.aborted) {
          yield interruptionChunk
        }
        if (!interruptionChunk && !signal?.aborted) {
          serverWriteOutcome = "saved"
        }
      } catch (error) {
        if (!signal?.aborted) serverWriteOutcome = "failed"
        throw error
      } finally {
        endServerWrite?.(serverWriteOutcome)
        // Synthesize a minimal LangChain-style result for handleLLMEnd
        if (callbacks && callbacks.length > 0) {
          const approvedReasoning = serverWriteOutcome === "saved" && moonshotReasoning
          const generationInfo = toolCalls.length > 0 || approvedReasoning
            ? {
                ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
                ...(approvedReasoning ? { moonshotReasoning: approvedReasoning } : {})
              }
            : undefined
          const result = {
            generations: [[{ text: fullText, generationInfo }]]
          }
          for (const cb of callbacks) {
            try {
              await cb?.handleLLMEnd?.(result)
            } catch {
              // Ignore callback errors to avoid breaking chat flow
            }
          }
        }
      }
    }

    return generator()
  }

  /** Freeze after the existing builder resolves tools/settings, before owner admission. */
  prepareClientManagedRequest(messages: BaseMessage[], historyOwner?: "local" | "native"): ChatCompletionRequest {
    if (!this.clientManagedHistory)
      throw new Error("client_managed_history_required")
    const provider = this.apiProvider?.trim().toLowerCase()
    const mayUseMoonshot = !provider || provider === "moonshot" || provider === "auto"
    const request = this.prepareHistoryRequest(messages, historyOwner !== undefined && mayUseMoonshot)
    if (historyOwner === "local") {
      request.metadata = { ...request.metadata, tldw_moonshot_reasoning_history_v1: true }
    }
    return request
  }

  prepareNativeHistoryRequest(messages: BaseMessage[]): ChatCompletionRequest {
    if (this.clientManagedHistory || this.saveToDb !== true || !this.conversationId)
      throw new Error("native_history_persistence_required")
    return this.prepareHistoryRequest(messages)
  }

  private prepareHistoryRequest(messages: BaseMessage[], preserveMoonshotReasoning = false): ChatCompletionRequest {
    // Custom provider objects can contain credentials. No implicit redaction/projection.
    if (this.extraBody && Object.keys(this.extraBody).length) {
      throw new Error("unsupported_history_custom_provider_body")
    }
    if (
      this.extraHeaders &&
      Object.entries(this.extraHeaders).some(
        ([key, value]) => key !== "X-TLDW-Loop-Compat" || value !== "1"
      )
    ) {
      throw new Error("unsupported_history_custom_provider_headers")
    }
    if (
      !this.supportsMultimodal &&
      messages.some(
        (message) =>
          Array.isArray(message.content) &&
          message.content.some((part) => part.type === "image_url")
      )
    ) {
      throw new Error("unsupported_history_model_images")
    }
    return prepareChatCompletionRequest(this.convertToTldwMessages(messages, preserveMoonshotReasoning), {
      model: this.model,
      routing: this.routing,
      temperature: this.temperature,
      maxTokens: this.maxTokens,
      topP: this.topP,
      frequencyPenalty: this.frequencyPenalty,
      presencePenalty: this.presencePenalty,
      topK: this.topK,
      minP: this.minP,
      systemPrompt: this.systemPrompt,
      reasoningEffort: this.reasoningEffort,
      toolChoice: this.toolChoice,
      tools: this.tools,
      maxToolCalls: this.maxToolCalls,
      apiProvider: this.apiProvider,
      extraHeaders: this.extraHeaders,
      saveToDb: this.clientManagedHistory ? false : this.saveToDb,
      ...(!this.clientManagedHistory ? { conversationId: this.conversationId } : {}),
      researchContext: this.researchContext,
      slashCommandInjectionMode: this.slashCommandInjectionMode
    })
  }

  // Non-streaming helper mirroring the LangChain-style _generate,
  // used only internally if needed.
  async generateOnce(
    messages: BaseMessage[],
    options?: { signal?: AbortSignal }
  ): Promise<{ text: string; message: AIMessage }> {
    const tldwMessages = this.convertToTldwMessages(messages)

    const response = await tldwChat.sendMessage(tldwMessages, {
      model: this.model,
      temperature: this.temperature,
      maxTokens: this.maxTokens,
      topP: this.topP,
      frequencyPenalty: this.frequencyPenalty,
      presencePenalty: this.presencePenalty,
      topK: this.topK,
      minP: this.minP,
      systemPrompt: this.systemPrompt,
      stream: false,
      reasoningEffort: this.reasoningEffort,
      routing: this.routing,
      toolChoice: this.toolChoice,
      tools: this.tools,
      maxToolCalls: this.maxToolCalls,
      saveToDb: this.saveToDb,
      retryFailedTurn: this.retryFailedTurn,
      clientMessageId: this.clientMessageId,
      regenerateFromMessageId: this.regenerateFromMessageId,
      conversationId: this.conversationId,
      historyMessageLimit: this.historyMessageLimit,
      historyMessageOrder: this.historyMessageOrder,
      slashCommandInjectionMode: this.slashCommandInjectionMode,
      apiProvider: this.apiProvider,
      extraHeaders: this.extraHeaders,
      extraBody: this.extraBody,
      researchContext: this.researchContext,
      chatDebugMetadata: this.chatDebugMetadata,
      requestScope: this.requestScope,
      scope: this.scope,
      signal: options?.signal
    })

    return {
      text: response,
      message: new AIMessage(response)
    }
  }

  // We don't rely on BaseChatModel's default stream helper in the current
  // chat pipeline; see the custom `stream` implementation above which
  // matches the expected `ollama.stream` contract.

  /**
   * Non-streaming invoke helper to match the simple `.invoke()` shape used
   * by title generation and other one-off calls.
   */
  async invoke(
    messages: BaseMessage[],
    options?: { signal?: AbortSignal }
  ): Promise<{ content: string }> {
    const { text } = await this.generateOnce(messages, options)
    return { content: text }
  }

  private normalizeImageUrl(
    value: unknown
  ): { url: string; detail?: "auto" | "low" | "high" | null } | null {
    if (typeof value === "string") {
      return { url: value }
    }
    if (value && typeof value === "object") {
      const candidate = value as { url?: unknown; detail?: unknown }
      if (typeof candidate.url === "string") {
        let detail: "auto" | "low" | "high" | null | undefined
        if (
          candidate.detail === "auto" ||
          candidate.detail === "low" ||
          candidate.detail === "high" ||
          candidate.detail === null
        ) {
          detail = candidate.detail as "auto" | "low" | "high" | null
        }
        return detail === undefined
          ? { url: candidate.url }
          : { url: candidate.url, detail }
      }
    }
    return null
  }

  private normalizeContentPart(
    part: unknown
  ): ChatCompletionContentPart | null {
    if (typeof part === "string") {
      return { type: "text", text: part }
    }
    if (!part || typeof part !== "object") {
      return null
    }
    const candidate = part as {
      type?: unknown
      text?: unknown
      image_url?: unknown
    }
    if (candidate.type === "text" && typeof candidate.text === "string") {
      return { type: "text", text: candidate.text }
    }
    if (candidate.type === "image_url") {
      const imageUrl = this.normalizeImageUrl(candidate.image_url)
      if (!imageUrl) return null
      return { type: "image_url", image_url: imageUrl }
    }
    return null
  }

  private coerceTextContent(content: unknown): string {
    if (typeof content === "string") {
      return content
    }
    if (!Array.isArray(content)) {
      return ""
    }
    return content
      .map((item) => {
        if (typeof item === "string") return item
        if (item && typeof item === "object") {
          const candidate = item as { type?: unknown; text?: unknown }
          if (candidate.type === "text" && typeof candidate.text === "string") {
            return candidate.text
          }
        }
        return ""
      })
      .filter(Boolean)
      .join(" ")
  }

  private normalizeUserContent(
    content: unknown
  ): string | ChatCompletionContentPart[] {
    if (typeof content === "string") {
      return content
    }
    if (!Array.isArray(content)) {
      return ""
    }
    const parts = content
      .map((item) => this.normalizeContentPart(item))
      .filter(Boolean) as ChatCompletionContentPart[]
    if (parts.length === 0) {
      return ""
    }
    const hasImage = parts.some((part) => part.type === "image_url")
    if (!hasImage) {
      return this.coerceTextContent(content)
    }
    return parts
  }

  private convertToTldwMessages(messages: BaseMessage[], preserveMoonshotReasoning = false): ChatMessage[] {
    return messages.map((msg) => {
      if (
        msg instanceof SystemMessage ||
        (msg as unknown as { role?: string }).role === "system"
      ) {
        return {
          role: "system",
          content: this.coerceTextContent(msg.content)
        }
      }
      if (msg instanceof ToolMessage) {
        return {
          role: "tool",
          content: this.coerceTextContent(msg.content),
          tool_call_id: msg.tool_call_id
        }
      }
      if (
        msg instanceof FunctionMessage ||
        msg.additional_kwargs?.function_call
      ) {
        throw new Error("unsupported_history_function_message")
      }
      if (msg instanceof AIMessage) {
        const moonshotReasoning = msg.additional_kwargs?.moonshotReasoning
        const reasoningContent = msg.additional_kwargs?.reasoning_content
        const reasoningDetails = msg.additional_kwargs?.reasoning_details
        return {
          role: "assistant",
          content: this.coerceTextContent(msg.content),
          ...(preserveMoonshotReasoning && typeof moonshotReasoning === "string" && moonshotReasoning
            ? { moonshot_reasoning_content: moonshotReasoning }
            : {}),
          ...(typeof reasoningContent === "string" && reasoningContent.length > 0
            ? { reasoning_content: reasoningContent }
            : {}),
          ...(Array.isArray(reasoningDetails) && reasoningDetails.length > 0
            ? {
                reasoning_details: reasoningDetails as Array<
                  Record<string, unknown>
                >
              }
            : {}),
          ...(Array.isArray(msg.additional_kwargs?.tool_calls)
            ? { tool_calls: msg.additional_kwargs.tool_calls as ToolCall[] }
            : {})
        }
      }
      if (msg instanceof HumanMessage) {
        if (
          !this.supportsMultimodal &&
          Array.isArray(msg.content) &&
          msg.content.some((part) => part?.type === "image_url")
        ) {
          throw new ImageSupportUnconfirmedError(this.retryFailedTurn === true)
        }
        return {
          role: "user",
          content: this.supportsMultimodal
            ? this.normalizeUserContent(msg.content)
            : this.coerceTextContent(msg.content)
        }
      }

      return {
        role: "user",
        content: this.coerceTextContent(msg.content)
      }
    })
  }

  // Method to check if tldw is available
  static async isAvailable(): Promise<boolean> {
    try {
      return await tldwChat.isReady()
    } catch {
      return false
    }
  }

  // Method to cancel the current stream
  cancelStream(): void {
    tldwChat.cancelStream()
  }
}
