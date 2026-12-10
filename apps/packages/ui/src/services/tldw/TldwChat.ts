import type { ChatScope } from '@/types/chat-scope';
import type { HistoryAdmissionV1 } from "@/types/history-selection";
import {
  tldwClient,
  ChatMessage,
  ChatCompletionRequest,
  type ChatCompletionContentPart,
  type ChatCompletionToolCall,
  type ChatResearchContext
} from "./TldwApiClient"
import { extractTokenFromChunk } from "@/utils/extract-token-from-chunk"
import { chatProviderFailureKind } from "@/utils/chat-model-readiness"
import { extractStreamingChunkError } from "@/utils/streaming-chunks"
import {
  captureChatRequestDebugSnapshot,
  getLastChatCompletionDebugSnapshot,
  type ChatCompletionDebugSnapshot,
  type ChatRequestDebugMetadata
} from "./chat-request-debug"
import { normalizeChatToolsForRequest } from "@/utils/chat-tools"
import type { ServicePromptRequestScope } from "./domains/service-prompts"
import { isRequestConfigScopeChangedError } from "./service-prompt-scope-error"
import { CHAT_STARTUP_TIMEOUT_DEFAULT_MS, ChatStreamTimeoutError } from "./chat-timeouts"

const normalizeProvider = (value?: string): string =>
  String(value || "").trim().toLowerCase()

const shouldUseTextParts = (provider?: string, model?: string): boolean => {
  const normalized = normalizeProvider(provider)
  if (normalized) return normalized === "google" || normalized === "gemini"
  const normalizedModel = String(model || "").toLowerCase()
  return normalizedModel.includes("gemini")
}

const normalizeMessagesForProvider = (
  messages: ChatMessage[],
  provider?: string,
  model?: string
): ChatMessage[] => {
  if (!shouldUseTextParts(provider, model)) return messages
  return messages.map((msg) => {
    if (msg.role !== "user") return msg
    if (typeof msg.content === "string") {
      return {
        ...msg,
        content: [{ type: "text", text: msg.content }]
      }
    }
    return msg
  })
}

const normalizeSystemPrompt = (value?: string): string | undefined => {
  if (typeof value !== "string") return undefined
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : undefined
}

const coercePositiveTimeout = (
  value: unknown,
  fallback: number
): number => {
  if (typeof value === "number" && Number.isFinite(value) && value > 0) {
    return Math.trunc(value)
  }
  return fallback
}

const hasNonEmptyStringField = (
  record: Record<string, unknown> | null | undefined,
  keys: readonly string[]
): boolean => {
  if (!record) return false
  return keys.some((key) => {
    const val = record[key]
    return typeof val === "string" && val.length > 0
  })
}

const hasReasoningProgress = (chunk: unknown): boolean => {
  if (!chunk || typeof chunk !== "object") return false
  const record = chunk as Record<string, unknown>
  const firstChoice = Array.isArray(record.choices)
    ? (record.choices[0] as Record<string, unknown> | undefined)
    : undefined
  const delta =
    firstChoice?.delta && typeof firstChoice.delta === "object"
      ? (firstChoice.delta as Record<string, unknown>)
      : null
  if (
    hasNonEmptyStringField(delta, [
      "reasoning_content",
      "thinking",
      "reasoning",
      "thinking_signature",
      "signature"
    ])
  ) {
    return true
  }
  if (Array.isArray(delta?.reasoning_details) && delta.reasoning_details.length > 0) {
    return true
  }
  const additionalKwargs =
    typeof record.additional_kwargs === "object" &&
    record.additional_kwargs !== null
      ? (record.additional_kwargs as Record<string, unknown>)
      : null
  if (
    hasNonEmptyStringField(additionalKwargs, [
      "reasoning_content",
      "thinking",
      "reasoning",
      "thinking_signature",
      "signature"
    ])
  ) {
    return true
  }
  if (
    Array.isArray(additionalKwargs?.reasoning_details) &&
    additionalKwargs.reasoning_details.length > 0
  ) {
    return true
  }
  if (
    record.provider_continuation_v1 &&
    typeof record.provider_continuation_v1 === "object" &&
    !Array.isArray(record.provider_continuation_v1)
  ) {
    return true
  }
  if (
    hasNonEmptyStringField(record, [
      "response_id",
      "previous_response_id",
      "thread_id",
      "state_token"
    ])
  ) {
    return true
  }
  if (typeof record.id === "string" && record.id.startsWith("resp_")) {
    return true
  }
  return false
}

// The native Chat display withholds typed reasoning; only answer text is visible.
const hasVisibleAssistantProgress = (chunk: unknown): boolean =>
  extractTokenFromChunk(chunk).length > 0;

export const hasToolCallProgress = (chunk: unknown): boolean => {
  if (!chunk || typeof chunk !== "object" || Array.isArray(chunk)) return false
  const record = chunk as Record<string, unknown>
  if (Array.isArray(record.tool_results) && record.tool_results.length > 0) {
    return true
  }
  const firstChoice = Array.isArray(record.choices)
    ? record.choices[0]
    : undefined
  if (!firstChoice || typeof firstChoice !== "object") return false
  const choice = firstChoice as Record<string, unknown>
  const delta =
    choice.delta && typeof choice.delta === "object"
      ? (choice.delta as Record<string, unknown>)
      : null
  if (delta && Array.isArray(delta.tool_calls) && delta.tool_calls.length > 0) {
    return true
  }
  const message =
    choice.message && typeof choice.message === "object"
      ? (choice.message as Record<string, unknown>)
      : null
  if (
    message &&
    Array.isArray(message.tool_calls) &&
    message.tool_calls.length > 0
  ) {
    return true
  }
  const functionCall =
    delta?.function_call && typeof delta.function_call === "object"
      ? (delta.function_call as Record<string, unknown>)
      : null
  if (functionCall) {
    const hasName =
      typeof functionCall.name === "string" && functionCall.name.length > 0
    const hasArgs =
      typeof functionCall.arguments === "string" &&
      functionCall.arguments.length > 0
    if (hasName || hasArgs) return true
  }
  return false
}

const readErrorMessage = (error: unknown, fallback = "Aborted"): string => {
  const seen = new Set<unknown>()
  let current: unknown = error
  let firstMessage: string | null = null

  while (current && !seen.has(current)) {
    seen.add(current)
    if (current instanceof Error && current.message) {
      firstMessage ??= current.message
      if (current.name === "AbortError") return current.message
      if (current.message.toLowerCase().includes("abort")) return current.message
    }
    current = (current as { cause?: unknown } | null)?.cause
  }

  return firstMessage ?? fallback
}

const isAbortLikeError = (error: unknown): boolean => {
  const seen = new Set<unknown>()
  let current: unknown = error

  while (current && !seen.has(current)) {
    seen.add(current)
    if (current instanceof Error) {
      if (current.name === "AbortError") return true
      if (current.message.toLowerCase().includes("abort")) return true
    }
    current = (current as { cause?: unknown } | null)?.cause
  }
  return false
}

const createAbortError = (message = "Aborted"): Error => {
  const abortError = new Error(message)
  abortError.name = "AbortError"
  return abortError
}

const resolveStreamTimeoutError = (
  reason: "startup" | "idle" | null,
  sawVisibleProgress: boolean,
  startupTimeoutMs: number,
  idleTimeoutMs: number
): Error | null => {
  if (reason === "startup" && !sawVisibleProgress) {
    return new ChatStreamTimeoutError("startup", startupTimeoutMs)
  }
  if (reason === "idle") {
    return new ChatStreamTimeoutError("idle", idleTimeoutMs)
  }
  return null
}

const sanitizeUserContent = (
  content: string | ChatCompletionContentPart[],
  preserveTextWhitespace = false
): string | ChatCompletionContentPart[] | null => {
  if (typeof content === "string") {
    const trimmed = content.trim()
    return trimmed.length > 0 ? content : null
  }
  if (!Array.isArray(content)) return null

  const cleaned = content
    .map((part) => {
      if (!part || typeof part !== "object") return null
      if (part.type === "text") {
        const text = typeof part.text === "string" ? part.text : ""
        return (preserveTextWhitespace ? text.length : text.trim().length) > 0 ? { type: "text", text } : null
      }
      if (part.type === "image_url") {
        const candidate = part.image_url
        const url = typeof candidate?.url === "string" ? candidate.url.trim() : ""
        if (!url) return null
        const detail = candidate?.detail
        if (detail === "auto" || detail === "low" || detail === "high" || detail === null) {
          return { type: "image_url", image_url: { url, detail } }
        }
        return { type: "image_url", image_url: { url } }
      }
      return null
    })
    .filter(Boolean) as ChatCompletionContentPart[]

  return cleaned.length > 0 ? cleaned : null
}

const sanitizeMessages = (messages: ChatMessage[], preserveTextWhitespace = false): ChatMessage[] => {
  return messages
    .map((message) => {
      if (message.role === "system") {
        const content = message.content.trim()
        if (!content) return null
        return { ...message, content }
      }

      if (message.role === "user") {
        const content = sanitizeUserContent(message.content, preserveTextWhitespace)
        if (content == null) return null
        return { ...message, content } as ChatMessage
      }

      if (message.role === "assistant") {
        const content =
          typeof message.content === "string"
            ? message.content.trim()
            : message.content
        const hasToolCalls =
          Array.isArray(message.tool_calls) && message.tool_calls.length > 0
        const hasFunctionCall =
          typeof message.function_call?.name === "string" &&
          message.function_call.name.trim().length > 0
        const hasReasoning =
          (typeof message.reasoning_content === "string" &&
            message.reasoning_content.length > 0) ||
          (Array.isArray(message.reasoning_details) &&
            message.reasoning_details.length > 0)
        if (typeof content === "string" && content.length > 0) {
          return { ...message, content }
        }
        if (hasToolCalls || hasFunctionCall || hasReasoning) {
          return { ...message, content: null }
        }
        return null
      }

      const rawToolCallId = (message as any).tool_call_id
      const toolCallId =
        typeof rawToolCallId === "string" ? rawToolCallId.trim() : ""
      const rawContent = message.content
      const content =
        typeof rawContent === "string" ? rawContent.trim() : ""
      if (!toolCallId || !content) return null
      return { ...message, tool_call_id: toolCallId, content }
    })
    .filter(Boolean) as ChatMessage[]
}

const buildRequestMessages = (
  messages: ChatMessage[],
  options: TldwChatOptions
): ChatMessage[] => {
  const savedReplyAction = Boolean(options.regenerateFromMessageId || options.continueFromMessageId)
  const sanitizedMessages = sanitizeMessages(messages, savedReplyAction)
  const systemPrompt = normalizeSystemPrompt(options.systemPrompt)
  let withSystemPrompt: ChatMessage[]
  if (systemPrompt) {
    if (sanitizedMessages[0]?.role === "system") {
      // Replace existing system message with the user-configured one
      withSystemPrompt = [
        { role: "system", content: systemPrompt } as ChatMessage,
        ...sanitizedMessages.slice(1)
      ]
    } else {
      withSystemPrompt = [
        { role: "system", content: systemPrompt } as ChatMessage,
        ...sanitizedMessages
      ]
    }
  } else {
    withSystemPrompt = sanitizedMessages
  }

  if (savedReplyAction) {
    // Saved regeneration and continuation use canonical server history. Sending the local
    // prefix again would turn response variants into new persisted turns.
    const originalUser = withSystemPrompt.at(-1)
    if (originalUser?.role !== "user") {
      throw new Error(options.continueFromMessageId
        ? "Reload the saved user turn before continuing its reply."
        : "Reload the saved user turn before regenerating its reply.")
    }
    withSystemPrompt = [...withSystemPrompt.filter(message => message.role === "system"), originalUser]
  }

  return normalizeMessagesForProvider(
    withSystemPrompt,
    options.apiProvider,
    options.model
  )
}

/** Pure final wire projection shared by preparation and legacy streaming. */
export const prepareChatCompletionRequest = (
  messages: ChatMessage[], options: TldwChatOptions, stream = true
): ChatCompletionRequest => {
      const normalizedTools =
        options.toolChoice === "none"
          ? undefined
          : normalizeChatToolsForRequest(options.tools)
      const toolChoice =
        normalizedTools &&
        (options.toolChoice === "auto" || options.toolChoice === "required")
          ? options.toolChoice
          : undefined
      const requestMessages = buildRequestMessages(messages, options)
      if (requestMessages.length === 0) {
        throw new Error(
          "Cannot send chat request without any messages. Add a user message or a system prompt."
        )
      }

      const request: ChatCompletionRequest = {
        messages: requestMessages,
        model: options.model,
        routing: options.routing,
        stream,
        temperature: options.temperature,
        logprobs: options.logprobs,
        top_logprobs:
          options.logprobs && Number.isFinite(options.topLogprobs)
            ? options.topLogprobs
            : undefined,
        max_tokens: options.maxTokens,
        top_p: options.topP,
        frequency_penalty: options.frequencyPenalty,
        presence_penalty: options.presencePenalty,
        topk: options.topK,
        minp: options.minP,
        reasoning_effort: options.reasoningEffort,
        ...(normalizedTools
          ? {
              ...(toolChoice ? { tool_choice: toolChoice } : {}),
              tools: normalizedTools
            }
          : {}),
        ...(typeof options.maxToolCalls === "number" &&
        Number.isFinite(options.maxToolCalls) &&
        options.maxToolCalls >= 1
          ? { max_tool_calls: Math.trunc(options.maxToolCalls) }
          : {}),
        save_to_db: options.saveToDb,
        ...(options.retryFailedTurn || options.clientMessageId || options.regenerateFromMessageId ||
          options.continueFromMessageId ? { metadata: {
          ...(options.retryFailedTurn ? { tldw_retry_failed_turn: true } : {}),
          ...(options.clientMessageId ? { tldw_client_message_id: options.clientMessageId } : {}),
          ...(options.regenerateFromMessageId ? { tldw_regenerate_from_message_id: options.regenerateFromMessageId } : {}),
          ...(options.continueFromMessageId ? { tldw_continue_from_message_id: options.continueFromMessageId } : {})
        } } : {}),
        conversation_id: options.conversationId,
        history_message_limit: options.historyMessageLimit,
        history_message_order: options.historyMessageOrder,
        slash_command_injection_mode: options.slashCommandInjectionMode,
        api_provider: options.apiProvider,
        extra_headers: options.extraHeaders,
        extra_body: options.extraBody,
        thinking_budget_tokens: options.thinkingBudgetTokens,
        grammar_mode: options.grammarMode,
        grammar_id: options.grammarId,
        grammar_inline: options.grammarInline,
        grammar_override: options.grammarOverride,
        response_format: options.jsonMode ? { type: "json_object" } : undefined,
        research_context: options.researchContext
      }
      return request
}

export interface TldwChatOptions {
  onDispatch?: () => void
  preparedRequest?: ChatCompletionRequest
  model: string
  routing?: ChatCompletionRequest["routing"]
  temperature?: number
  logprobs?: boolean
  topLogprobs?: number
  maxTokens?: number
  topP?: number
  frequencyPenalty?: number
  presencePenalty?: number
  /** Sent only when the provider accepts it; see ChatTldw (#3283). */
  topK?: number
  minP?: number
  stream?: boolean
  systemPrompt?: string
  reasoningEffort?: "low" | "medium" | "high"
  toolChoice?: "auto" | "none" | "required"
  tools?: Record<string, unknown>[]
  maxToolCalls?: number
  saveToDb?: boolean
  retryFailedTurn?: boolean
  clientMessageId?: string
  regenerateFromMessageId?: string
  /** Native Continue (CM-01): extend this saved reply as a new server-settled alternative. */
  continueFromMessageId?: string
  conversationId?: string
  historyMessageLimit?: number
  historyMessageOrder?: string
  slashCommandInjectionMode?: string
  apiProvider?: string
  extraHeaders?: Record<string, unknown>
  extraBody?: Record<string, unknown>
  thinkingBudgetTokens?: number
  grammarMode?: "none" | "library" | "inline"
  grammarId?: string
  grammarInline?: string
  grammarOverride?: string
  jsonMode?: boolean
  researchContext?: ChatResearchContext
  chatDebugMetadata?: ChatRequestDebugMetadata
  // Caller-owned AbortSignal (e.g. the UI Stop signal). When it fires, the
  // internal per-call controller is aborted so the underlying request stops.
  signal?: AbortSignal;
  requestScope?: ServicePromptRequestScope;
  scope?: ChatScope;
}
export { getLastChatCompletionDebugSnapshot }
export type { ChatCompletionDebugSnapshot }

export interface ChatStreamChunk {
  tldw_history_admission_v1?: HistoryAdmissionV1
  tldw_conversation_id?: string
  tldw_user_message_id?: string
  tldw_message_id?: string
  success?: boolean
  error?: unknown
  additional_kwargs?: { reasoning_content?: string }
  id?: string
  object?: string
  created?: number
  model?: string
  choices?: Array<{
    index: number
    delta: {
      role?: string
      content?: string
      reasoning_content?: string
      tool_calls?: Array<{
        index?: number
        id?: string
        type?: "function"
        extra_content?: ChatCompletionToolCall["extra_content"]
        function?: {
          name?: string
          arguments?: string
        }
      }>
    }
    logprobs?: {
      content?: Array<{
        token?: string
        logprob?: number
        top_logprobs?: Array<{
          token?: string
          logprob?: number
        }>
      }>
      tokens?: string[]
      token_logprobs?: number[]
      top_logprobs?: Array<Record<string, number>>
    }
    finish_reason?: string | null
  }>
}

export class TldwChatService {
  // Per-call controllers are tracked here so that `cancelStream()` can act as a
  // global "stop everything" without any single call clobbering another. Each
  // `streamMessage` invocation owns its own controller (see below); we never
  // share one controller across concurrent streams (Compare mode, double-send).
  private activeControllers: Set<AbortController> = new Set()

  /**
   * Send a chat completion request
   */
  async sendMessage(
    messages: ChatMessage[],
    options: TldwChatOptions,
    onResponse?: (response: unknown) => void
  ): Promise<string> {
    try {
      await tldwClient.initialize()
      const normalizedTools =
        options.toolChoice === "none"
          ? undefined
          : normalizeChatToolsForRequest(options.tools)
      const toolChoice =
        normalizedTools &&
        (options.toolChoice === "auto" || options.toolChoice === "required")
          ? options.toolChoice
          : undefined
      const requestMessages = buildRequestMessages(messages, options)
      if (requestMessages.length === 0) {
        throw new Error(
          "Cannot send chat request without any messages. Add a user message or a system prompt."
        )
      }

      const request: ChatCompletionRequest = {
        messages: requestMessages,
        model: options.model,
        routing: options.routing,
        stream: false,
        temperature: options.temperature,
        logprobs: options.logprobs,
        top_logprobs:
          options.logprobs && Number.isFinite(options.topLogprobs)
            ? options.topLogprobs
            : undefined,
        max_tokens: options.maxTokens,
        top_p: options.topP,
        frequency_penalty: options.frequencyPenalty,
        presence_penalty: options.presencePenalty,
        topk: options.topK,
        minp: options.minP,
        reasoning_effort: options.reasoningEffort,
        ...(normalizedTools
          ? {
              ...(toolChoice ? { tool_choice: toolChoice } : {}),
              tools: normalizedTools
            }
          : {}),
        ...(typeof options.maxToolCalls === "number" &&
        Number.isFinite(options.maxToolCalls) &&
        options.maxToolCalls >= 1
          ? { max_tool_calls: Math.trunc(options.maxToolCalls) }
          : {}),
        save_to_db: options.saveToDb,
        ...(options.retryFailedTurn || options.clientMessageId || options.regenerateFromMessageId ? { metadata: {
          ...(options.retryFailedTurn ? { tldw_retry_failed_turn: true } : {}),
          ...(options.clientMessageId ? { tldw_client_message_id: options.clientMessageId } : {}),
          ...(options.regenerateFromMessageId ? { tldw_regenerate_from_message_id: options.regenerateFromMessageId } : {})
        } } : {}),
        conversation_id: options.conversationId,
        history_message_limit: options.historyMessageLimit,
        history_message_order: options.historyMessageOrder,
        slash_command_injection_mode: options.slashCommandInjectionMode,
        api_provider: options.apiProvider,
        extra_headers: options.extraHeaders,
        extra_body: options.extraBody,
        thinking_budget_tokens: options.thinkingBudgetTokens,
        grammar_mode: options.grammarMode,
        grammar_id: options.grammarId,
        grammar_inline: options.grammarInline,
        grammar_override: options.grammarOverride,
        response_format: options.jsonMode ? { type: "json_object" } : undefined,
        research_context: options.researchContext
      }
      captureChatRequestDebugSnapshot({
        endpoint: "/api/v1/chat/completions",
        method: "POST",
        mode: "non-stream",
        body: request,
        metadata: options.chatDebugMetadata
      })

      const response = await tldwClient.createChatCompletion(request, {
        debugMetadata: options.chatDebugMetadata,
        signal: options.signal,
        requestScope: options.requestScope,
        scope: options.scope,
      });
      const data = await response.json().catch(() => null);
      if (onResponse) {
        onResponse(data)
      }
      const content = data?.choices?.[0]?.message?.content || data?.content || data?.text
      if (typeof content === 'string') {
        return content
      }
      throw new Error('Invalid response format from tldw server')
    } catch (error) {
      if (isAbortLikeError(error) || isRequestConfigScopeChangedError(error)) {
        throw error
      }
      console.error('Chat completion failed:', error)
      throw new Error('Chat completion failed', { cause: error })
    }
  }

  /**
   * Send a streaming chat completion request
   */
  streamMessage(
    messages: ChatMessage[],
    options: TldwChatOptions,
    onChunk?: (chunk: ChatStreamChunk) => void | Promise<void>
  ): AsyncGenerator<string, void, unknown>
  streamMessage(
    messages: ChatMessage[],
    options: TldwChatOptions,
    onChunk: ((chunk: ChatStreamChunk) => void | Promise<void>) | undefined,
    includeReasoning: true
  ): AsyncGenerator<string | ChatStreamChunk, void, unknown>
  async *streamMessage(
    messages: ChatMessage[],
    options: TldwChatOptions,
    onChunk?: (chunk: ChatStreamChunk) => void | Promise<void>,
    includeReasoning = false
  ): AsyncGenerator<string | ChatStreamChunk, void, unknown> {
    // Per-call abort controller: concurrent streams must not cancel each other.
    const controller = new AbortController()
    this.activeControllers.add(controller)

    // Combine the caller's signal (e.g. the UI Stop signal) with this call's
    // controller so a Stop actually aborts the underlying request/transport,
    // while internal timeouts abort only this call (not the caller's signal).
    const callerSignal = options.signal
    let detachCallerSignal: (() => void) | null = null
    if (callerSignal) {
      if (callerSignal.aborted) {
        controller.abort()
      } else {
        const onCallerAbort = () => controller.abort()
        callerSignal.addEventListener("abort", onCallerAbort, { once: true })
        detachCallerSignal = () =>
          callerSignal.removeEventListener("abort", onCallerAbort)
      }
    }

    try {
      await tldwClient.initialize()
      const cfg = (await tldwClient.getConfig().catch(() => null)) as
        | {
            chatRequestTimeoutMs?: number
            chatStartupTimeoutMs?: number
            chatStreamIdleTimeoutMs?: number
          }
        | null

      const request =
        options.preparedRequest ??
        prepareChatCompletionRequest(messages, options)
      captureChatRequestDebugSnapshot({
        endpoint: "/api/v1/chat/completions",
        method: "POST",
        mode: "stream",
        body: request,
        metadata: options.chatDebugMetadata
      })

      const startupTimeoutMs = coercePositiveTimeout(
        cfg?.chatStartupTimeoutMs,
        CHAT_STARTUP_TIMEOUT_DEFAULT_MS
      )
      const streamIdleTimeoutMs = coercePositiveTimeout(
        cfg?.chatStreamIdleTimeoutMs,
        30_000
      )
      // The timers below enforce the startup limit until the first visible token
      // and the idle limit between visible chunks. The transport (web fetch and
      // the extension background port alike) also runs a byte-level idle timer
      // from the value passed here. That timer already runs while the model is
      // starting, and it cannot tell metadata frames from tokens, so it must be
      // at least the startup budget or it cuts off a slow first token (#3107).
      const transportIdleTimeoutMs = Math.max(startupTimeoutMs, streamIdleTimeoutMs)
      const stream = tldwClient.streamChatCompletion(request, {
        onDispatch: options.onDispatch,
        signal: controller.signal,
        streamIdleTimeoutMs: transportIdleTimeoutMs,
        debugMetadata: options.chatDebugMetadata,
        requestScope: options.requestScope,
        scope: options.scope,
      });

      let idleTimer: ReturnType<typeof setTimeout> | null = null
      let startupTimer: ReturnType<typeof setTimeout> | null = null
      let sawVisibleProgress = false
      let timeoutReason: "startup" | "idle" | null = null

      const clearIdleTimer = () => {
        if (idleTimer) {
          clearTimeout(idleTimer)
          idleTimer = null
        }
      }

      const clearStartupTimer = () => {
        if (startupTimer) {
          clearTimeout(startupTimer)
          startupTimer = null
        }
      }

      const abortForTimeout = (reason: "startup" | "idle") => {
        timeoutReason = reason
        controller?.abort()
      }

      const armStartupTimer = () => {
        clearStartupTimer()
        startupTimer = setTimeout(() => {
          abortForTimeout("startup")
        }, startupTimeoutMs)
      }

      const resetIdleTimer = () => {
        clearIdleTimer()
        idleTimer = setTimeout(() => {
          abortForTimeout("idle")
        }, streamIdleTimeoutMs)
      }

      try {
        armStartupTimer()
        try {
          for await (const chunk of stream) {
            if (hasVisibleAssistantProgress(chunk) || hasToolCallProgress(chunk)) {
              sawVisibleProgress = true
              clearStartupTimer()
              resetIdleTimer()
            }

            // Check if stream was cancelled
            if (controller?.signal.aborted) {
              break
            }

            // Call the onChunk callback if provided
            if (onChunk) {
              await onChunk(chunk);
            }

            // Error frames have no assistant token. Preserve their public code
            // before text extraction can turn a refused reply into a success.
            if (chunk?.error) {
              const frame = extractStreamingChunkError(chunk)
              if (frame?.code && chatProviderFailureKind({ code: frame.code })) {
                throw Object.assign(new Error("Chat provider request failed."), { code: frame.code })
              }
            }

            if (includeReasoning && hasReasoningProgress(chunk)) {
              yield chunk
            } else {
              const token = extractTokenFromChunk(chunk)
              if (token) yield token
            }
          }
        } catch (error) {
          const timeoutError = resolveStreamTimeoutError(
            timeoutReason,
            sawVisibleProgress,
            startupTimeoutMs,
            streamIdleTimeoutMs
          )
          if (timeoutError) {
            throw timeoutError
          }
          if (controller?.signal.aborted && isAbortLikeError(error)) {
            throw createAbortError(readErrorMessage(error))
          }
          throw error
        }
        const timeoutError = resolveStreamTimeoutError(
          timeoutReason,
          sawVisibleProgress,
          startupTimeoutMs,
          streamIdleTimeoutMs
        )
        if (timeoutError) {
          throw timeoutError
        }
        if (controller?.signal.aborted) {
          throw createAbortError()
        }
      } finally {
        clearIdleTimer()
        clearStartupTimer()
      }
    } catch (error) {
      console.warn('Stream completion failed:', chatProviderFailureKind(error, options.apiProvider) || readErrorMessage(error))
      if (isRequestConfigScopeChangedError(error)) throw error
      if (error instanceof ChatStreamTimeoutError) throw error
      if (isAbortLikeError(error)) {
        throw createAbortError(readErrorMessage(error))
      }
      throw new Error('Stream completion failed', { cause: error })
    } finally {
      this.activeControllers.delete(controller)
      detachCallerSignal?.()
    }
  }

  /**
   * Cancel all in-flight streaming requests.
   *
   * This is a global "stop everything" used by external callers. New streams no
   * longer auto-invoke this, so starting a stream never cancels other in-flight
   * streams (Compare mode, double-send, regenerate-while-streaming).
   */
  cancelStream(): void {
    for (const controller of this.activeControllers) {
      controller.abort()
    }
    this.activeControllers.clear()
  }

  /**
   * Create a conversation with context
   */
  buildConversation(
    history: ChatMessage[],
    newMessage: string,
    systemPrompt?: string
  ): ChatMessage[] {
    const messages: ChatMessage[] = []

    // Add system prompt if provided
    if (systemPrompt) {
      messages.push({ role: 'system', content: systemPrompt })
    }

    // Add history
    messages.push(...history)

    // Add new user message
    messages.push({ role: 'user', content: newMessage })

    return messages
  }

  /**
   * Format a response for display
   */
  formatResponse(content: string): string {
    // Basic formatting - can be enhanced
    return content.trim()
  }

  /**
   * Check if the service is ready
   */
  async isReady(): Promise<boolean> {
    try {
      await tldwClient.initialize()
      return await tldwClient.healthCheck()
    } catch {
      return false
    }
  }

  /**
   * Get token estimate for messages
   * This is a rough estimate - actual tokens depend on the model
   */
  estimateTokens(messages: ChatMessage[]): number {
    let totalChars = 0
    for (const msg of messages) {
      const content = msg.content
      if (typeof content === "string") {
        totalChars += content.length
      } else if (Array.isArray(content)) {
        let partTokens = 0
        for (const part of content as any[]) {
          if (typeof part === "string") {
            partTokens += part.length
          } else if (part?.type === "text" && typeof part.text === "string") {
            partTokens += part.text.length
          } else if (part?.type === "image_url") {
            // Rough image token estimate: 85 tokens for low detail, 765 for high
            const detail = part.image_url?.detail
            const imageTokens = detail === "low" ? 85 : 765
            partTokens += imageTokens * 4 // convert to char-equivalents
          }
        }
        totalChars += partTokens
      } else if (content != null) {
        try {
          totalChars += JSON.stringify(content).length
        } catch {
          // Fallback if serialization fails
        }
      }
    }
    // Rough estimate: 1 token ≈ 4 characters
    return Math.ceil(totalChars / 4)
  }

  /**
   * Truncate messages to fit within token limit
   */
  truncateMessages(
    messages: ChatMessage[],
    maxTokens: number,
    keepSystemPrompt: boolean = true
  ): ChatMessage[] {
    const result: ChatMessage[] = []
    let currentTokens = 0

    // Keep system prompt if requested
    if (keepSystemPrompt && messages[0]?.role === 'system') {
      result.push(messages[0])
      currentTokens += this.estimateTokens([messages[0]])
    }

    // Add messages from the end (most recent first)
    for (let i = messages.length - 1; i >= 0; i--) {
      const msg = messages[i]

      // Skip system prompt if already added
      if (msg.role === 'system' && result.length > 0 && result[0].role === 'system') {
        continue
      }

      const msgTokens = this.estimateTokens([msg])
      if (currentTokens + msgTokens <= maxTokens) {
        result.splice(keepSystemPrompt ? 1 : 0, 0, msg)
        currentTokens += msgTokens
      } else {
        break
      }
    }

    return result
  }
}

// Singleton instance
export const tldwChat = new TldwChatService()
