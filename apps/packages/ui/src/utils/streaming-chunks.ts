import { extractTokenFromChunk } from "@/utils/extract-token-from-chunk"
import { encodeReasoningText } from "@/libs/reasoning"
import {
  PROVIDER_CONTINUATION_KEY,
  type ProviderContinuationV1,
  type RetainedThinkingBlock
} from "@/utils/retained-thinking"

export type StreamingChunk =
  | string
  | {
      id?: string
      content?: string
      error?: unknown
      errors?: unknown
      event?: string
      type?: string
      message?: string
      detail?: string
      response_id?: string
      previous_response_id?: string
      thread_id?: string
      state_token?: string
      provider_continuation_v1?: Record<string, unknown>
      choices?: Array<{
        delta?: {
          content?: string
          reasoning_content?: string
          reasoning?: string
          thinking?: string
          thinking_signature?: string
          signature?: string
          reasoning_details?: Array<Record<string, unknown>>
        }
      }>
      additional_kwargs?: {
        reasoning_content?: string
        reasoning?: string
        thinking?: string
        thinking_signature?: string
        signature?: string
        reasoning_details?: Array<Record<string, unknown>>
      }
    }

const STREAMING_ERROR_FALLBACK_MESSAGE = "Streaming request failed."

type StreamingChunkErrorInfo = {
  message: string
  code?: string
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === "object" && !Array.isArray(value)

const readFirstNonEmptyString = (
  value: unknown,
  depth = 0
): string | null => {
  if (depth > 4 || value == null) return null
  if (typeof value === "string") {
    const trimmed = value.trim()
    return trimmed.length > 0 ? trimmed : null
  }
  if (Array.isArray(value)) {
    for (const entry of value) {
      const nested = readFirstNonEmptyString(entry, depth + 1)
      if (nested) return nested
    }
    return null
  }
  if (!isRecord(value)) return null

  const directKeys = [
    "message",
    "detail",
    "description",
    "reason",
    "error_message",
    "error_description"
  ]
  for (const key of directKeys) {
    const text = readFirstNonEmptyString(value[key], depth + 1)
    if (text) return text
  }

  const nestedKeys = ["error", "errors", "details", "cause"]
  for (const key of nestedKeys) {
    const nested = readFirstNonEmptyString(value[key], depth + 1)
    if (nested) return nested
  }

  return null
}

const readFirstErrorCode = (value: unknown, depth = 0): string | undefined => {
  if (depth > 4 || value == null) return undefined
  if (typeof value === "string") {
    const trimmed = value.trim()
    return trimmed.length > 0 ? trimmed : undefined
  }
  if (Array.isArray(value)) {
    for (const entry of value) {
      const nested = readFirstErrorCode(entry, depth + 1)
      if (nested) return nested
    }
    return undefined
  }
  if (!isRecord(value)) return undefined

  const directKeys = ["code", "error_code", "type"]
  for (const key of directKeys) {
    const code = readFirstErrorCode(value[key], depth + 1)
    if (code) return code
  }

  const nestedKeys = ["error", "errors", "details", "cause"]
  for (const key of nestedKeys) {
    const nested = readFirstErrorCode(value[key], depth + 1)
    if (nested) return nested
  }

  return undefined
}

export const extractStreamingChunkError = (
  chunk: unknown
): StreamingChunkErrorInfo | null => {
  if (!isRecord(chunk)) return null

  const eventValue =
    typeof chunk.event === "string" ? chunk.event.toLowerCase() : ""
  const typeValue =
    typeof chunk.type === "string" ? chunk.type.toLowerCase() : ""

  const hasExplicitErrorContainer =
    Object.prototype.hasOwnProperty.call(chunk, "error") ||
    Object.prototype.hasOwnProperty.call(chunk, "errors")

  const hasExplicitErrorEvent =
    eventValue === "error" ||
    typeValue === "error" ||
    eventValue.endsWith("_error")

  if (!hasExplicitErrorContainer && !hasExplicitErrorEvent) {
    return null
  }

  const message =
    readFirstNonEmptyString(
      hasExplicitErrorContainer ? chunk.error ?? chunk.errors : chunk
    ) ??
    readFirstNonEmptyString(chunk) ??
    STREAMING_ERROR_FALLBACK_MESSAGE

  const code = readFirstErrorCode(
    hasExplicitErrorContainer ? chunk.error ?? chunk.errors : chunk
  )

  return { message, code }
}

type StreamingAccumulator = {
  fullText: string
  contentToSave: string
  apiReasoning: boolean
  thinkingBlocks?: RetainedThinkingBlock[]
  providerContinuation?: Partial<ProviderContinuationV1> | null
}

type StreamingChunkResult = StreamingAccumulator & {
  token: string
}

const appendThinkingBlock = (
  blocks: RetainedThinkingBlock[],
  next: RetainedThinkingBlock
): RetainedThinkingBlock[] => {
  const copy = blocks.map((entry) => ({ ...entry }))
  const last = copy[copy.length - 1]
  if (
    last &&
    last.type === next.type &&
    !last.signature &&
    typeof last.text === "string" &&
    typeof next.text === "string"
  ) {
    last.text += next.text
    if (typeof next.signature === "string" && next.signature.length > 0) {
      last.signature = next.signature
    }
    return copy
  }
  copy.push(next)
  return copy
}

const attachSignatureToLatestThinkingBlock = (
  blocks: RetainedThinkingBlock[] | undefined,
  signature: string
): RetainedThinkingBlock[] | undefined => {
  if (!blocks || blocks.length === 0 || !signature) return blocks
  const copy = blocks.map((entry) => ({ ...entry }))
  for (let i = copy.length - 1; i >= 0; i -= 1) {
    const candidate = copy[i]
    if (candidate.type === "redacted_thinking") continue
    if (!candidate.signature) {
      candidate.signature = signature
      return copy
    }
    break
  }
  return copy
}

export const consumeStreamingChunk = (
  state: StreamingAccumulator,
  chunk: StreamingChunk
): StreamingChunkResult => {
  let { fullText, contentToSave, apiReasoning } = state
  let thinkingBlocks = state.thinkingBlocks
    ? state.thinkingBlocks.map((entry) => ({ ...entry }))
    : undefined
  let providerContinuation = state.providerContinuation
    ? { ...state.providerContinuation }
    : state.providerContinuation
  const streamError = extractStreamingChunkError(chunk)
  if (streamError) {
    const error = new Error(streamError.message) as Error & { code?: string }
    if (streamError.code) {
      error.code = streamError.code
    }
    throw error
  }
  const token = extractTokenFromChunk(chunk)
  const delta = typeof chunk === "string" ? undefined : chunk?.choices?.[0]?.delta
  const reasoningDelta =
    typeof chunk === "string"
      ? undefined
      : delta?.reasoning_content ??
        delta?.thinking ??
        delta?.reasoning ??
        chunk?.additional_kwargs?.reasoning_content ??
        chunk?.additional_kwargs?.thinking ??
        chunk?.additional_kwargs?.reasoning

  const reasoningDetails =
    typeof chunk === "string"
      ? undefined
      : delta?.reasoning_details ?? chunk?.additional_kwargs?.reasoning_details

  if (Array.isArray(reasoningDetails) && reasoningDetails.length > 0) {
    thinkingBlocks = thinkingBlocks ?? []
    for (const detail of reasoningDetails) {
      if (!isRecord(detail)) continue
      const detailType = String(detail.type ?? "reasoning").trim().toLowerCase()
      if (
        detailType === "redacted_thinking" ||
        detailType === "reasoning.encrypted"
      ) {
        const data =
          typeof detail.data === "string"
            ? detail.data
            : typeof detail.encrypted === "string"
              ? detail.encrypted
              : undefined
        if (data) {
          thinkingBlocks = appendThinkingBlock(thinkingBlocks, {
            type: "redacted_thinking",
            data
          })
        }
      } else {
        const text =
          typeof detail.text === "string"
            ? detail.text
            : typeof detail.thinking === "string"
              ? detail.thinking
              : undefined
        const detailSig =
          typeof detail.signature === "string" && detail.signature
            ? detail.signature
            : typeof detail.thinking_signature === "string" &&
                detail.thinking_signature
              ? detail.thinking_signature
              : undefined
        if (text) {
          thinkingBlocks = appendThinkingBlock(thinkingBlocks, {
            type: detailType === "thinking" ? "thinking" : "reasoning",
            text,
            ...(detailSig ? { signature: detailSig } : {})
          })
        } else if (detailSig) {
          thinkingBlocks = attachSignatureToLatestThinkingBlock(
            thinkingBlocks,
            detailSig
          )
        }
      }
    }
  }

  const deltaSignature =
    typeof chunk === "string"
      ? undefined
      : typeof delta?.thinking_signature === "string" &&
          delta.thinking_signature.length > 0
        ? delta.thinking_signature
        : typeof delta?.signature === "string" && delta.signature.length > 0
          ? delta.signature
          : typeof chunk?.additional_kwargs?.thinking_signature === "string" &&
              chunk.additional_kwargs.thinking_signature.length > 0
            ? chunk.additional_kwargs.thinking_signature
            : typeof chunk?.additional_kwargs?.signature === "string" &&
                chunk.additional_kwargs.signature.length > 0
              ? chunk.additional_kwargs.signature
              : undefined

  if (reasoningDelta) {
    const reasoningText =
      typeof reasoningDelta === "string" ? encodeReasoningText(reasoningDelta) : ""
    const reasoningContent = `${apiReasoning ? "" : "<think>"}${reasoningText}`
    fullText += reasoningContent
    contentToSave += reasoningContent
    apiReasoning = true
    if (reasoningText && !Array.isArray(reasoningDetails)) {
      thinkingBlocks = appendThinkingBlock(thinkingBlocks ?? [], {
        type: delta?.thinking ? "thinking" : "reasoning",
        text: reasoningText,
        ...(deltaSignature ? { signature: deltaSignature } : {})
      })
    }
  } else if (deltaSignature && !Array.isArray(reasoningDetails)) {
    thinkingBlocks = attachSignatureToLatestThinkingBlock(
      thinkingBlocks,
      deltaSignature
    )
  }
  if (apiReasoning && token) {
    fullText += "</think>"
    contentToSave += "</think>"
    apiReasoning = false
  }

  if (typeof chunk !== "string" && isRecord(chunk)) {
    const explicitCont = chunk[PROVIDER_CONTINUATION_KEY]
    if (isRecord(explicitCont)) {
      providerContinuation = {
        ...(providerContinuation ?? {}),
        ...(explicitCont as Partial<ProviderContinuationV1>),
        run_scoped: true
      }
    } else {
      const updates: Partial<ProviderContinuationV1> = {}
      for (const key of [
        "response_id",
        "previous_response_id",
        "thread_id",
        "state_token"
      ] as const) {
        const val = chunk[key]
        if (typeof val === "string" && val.trim().length > 0) {
          updates[key] = val.trim()
        }
      }
      if (
        !updates.response_id &&
        typeof chunk.id === "string" &&
        chunk.id.startsWith("resp_")
      ) {
        updates.response_id = chunk.id
      }
      if (Object.keys(updates).length > 0) {
        providerContinuation = {
          ...(providerContinuation ?? {}),
          ...updates,
          run_scoped: true
        }
      }
    }
  }

  if (token) {
    fullText += token
    contentToSave += token
  }

  return {
    fullText,
    contentToSave,
    apiReasoning,
    token,
    ...(thinkingBlocks ? { thinkingBlocks } : {}),
    ...(providerContinuation ? { providerContinuation } : {})
  }
}
