/**
 * Per-model readiness for the chat model chip (CC-01, #3111).
 *
 * The chip used to show the tldw server connection as "Healthy", even when the
 * selected model's provider was not running. Readiness here describes the
 * selected model only, from the evidence that exists:
 *   - what happened the last time this session sent to the model, and
 *   - the server's provider health report (/api/v1/llm/providers `health`).
 * Without either, the model is "not checked" rather than presumed healthy.
 * Send outcomes belong to one account on one server and are forgotten when
 * either changes (#3343).
 */
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import {
  normalizeProviderAvailabilityKey,
  toProviderHealthSignal
} from "@/services/tldw/model-provider-availability"
import { splitChatModelId } from "@/utils/chat-model-id"

export type ChatModelSendOutcome = "working" | "unreachable"

export type ChatModelReadinessState = "not_checked" | "working" | "unreachable"

const outcomes = new Map<string, ChatModelSendOutcome>()
const listeners = new Set<() => void>()
let outcomesVersion = 0
let stopWatchingAccount: (() => void) | null = null

const toTrimmedString = (value: unknown): string => {
  if (typeof value !== "string" && typeof value !== "number") return ""
  return String(value).trim()
}

/**
 * A stable key for one provider's model. Accepts a bare model id with a
 * separate provider, or a provider-qualified id such as `ollama:llama3`. Ollama
 * ids such as `mistral:7b` and `qwen:7b` stay whole, so they get their own keys.
 */
export const chatModelReadinessKey = (
  provider: unknown,
  model: unknown
): string | null => {
  const parts = splitChatModelId(model, provider)
  const modelId = parts.modelId.toLowerCase()
  if (!modelId) return null
  const providerKey =
    normalizeProviderAvailabilityKey(parts.provider || toTrimmedString(provider)) ?? ""
  return `${providerKey}:${modelId}`
}

const notify = () => {
  outcomesVersion += 1
  for (const listener of listeners) listener()
}

/** Remember how the latest send to a model ended, for this page session. */
export const recordChatModelSendOutcome = (
  provider: unknown,
  model: unknown,
  outcome: ChatModelSendOutcome
) => {
  const key = chatModelReadinessKey(provider, model)
  if (!key || outcomes.get(key) === outcome) return
  outcomes.set(key, outcome)
  stopWatchingAccount ??= watchChatAccountChanges((invalidated) => {
    if (invalidated) resetChatModelSendOutcomes()
  })
  notify()
}

export const getChatModelSendOutcome = (
  provider: unknown,
  model: unknown
): ChatModelSendOutcome | null => {
  const key = chatModelReadinessKey(provider, model)
  return key ? outcomes.get(key) ?? null : null
}

export const subscribeChatModelSendOutcomes = (listener: () => void) => {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

export const getChatModelSendOutcomesVersion = () => outcomesVersion

/** Forget every recorded outcome: the account or server changed (and tests). */
export const resetChatModelSendOutcomes = () => {
  stopWatchingAccount?.()
  stopWatchingAccount = null
  if (outcomes.size === 0) return
  outcomes.clear()
  notify()
}

const readStatus = (value: Record<string, unknown>): number | null => {
  for (const candidate of [
    value.status,
    value.statusCode,
    (value.response as Record<string, unknown> | undefined)?.status
  ]) {
    if (typeof candidate === "number" && Number.isFinite(candidate)) {
      return Math.trunc(candidate)
    }
  }
  const message = typeof value.message === "string" ? value.message : ""
  const match = message.match(/\bhttp\s+(\d{3})\b/i)
  return match ? Number(match[1]) : null
}

const collectErrorCodes = (value: unknown, codes: string[], depth = 0) => {
  if (!value || typeof value !== "object" || depth > 3) return
  const record = value as Record<string, unknown>
  for (const key of ["code", "error_code", "errorCode", "type"]) {
    const code = record[key]
    if (typeof code === "string" && code.trim()) codes.push(code.trim().toLowerCase())
  }
  for (const key of ["detail", "details", "error", "data", "body"]) {
    collectErrorCodes(record[key], codes, depth + 1)
  }
}

/**
 * True when `test` holds for the error or one of its causes, given that
 * level's HTTP status and error codes.
 */
const someErrorLevel = (
  error: unknown,
  test: (status: number | null, codes: string[], message: unknown) => boolean
): boolean => {
  let current: unknown = typeof error === "string" ? { message: error } : error
  for (let depth = 0; depth < 5 && current; depth += 1) {
    if (typeof current !== "object") return false
    const record = current as Record<string, unknown>
    const codes: string[] = []
    collectErrorCodes(record, codes)
    if (test(readStatus(record), codes, record.message)) return true
    current = record.cause
  }
  return false
}

const PROVIDER_FAILURE_CODES = new Set([
  "provider_unavailable",
  "provider_error",
  "upstream_error",
  "upstream_unavailable",
  "bad_gateway",
  "gateway_timeout"
])

const isLegacyProviderKeyError = (message: unknown, status: number | null, provider?: string): boolean => {
  if (typeof message !== "string" || !/\binvalid x-api-key\b/i.test(message)) return false
  // An unqualified HTTP 401 may be the server rejecting the user's own key.
  return /\banthropic\b|\bauthentication_error\b/i.test(message) ||
    (status === null && provider?.toLowerCase() === "anthropic" && /^invalid x-api-key[.!]?$/i.test(message.trim()))
}

/**
 * Provider-owned refusals and connectivity failures used by the chat UI.
 * A bare 502/504 can also come from a gateway. A bare 401, 403, 429 or 503
 * can belong to the tldw server itself.
 */
export const chatProviderFailureKind = (
  error: unknown,
  provider?: string
): "credentials" | "rate-limit" | "provider" | "gateway" | null => {
  if (someErrorLevel(error, (status, codes, message) =>
    codes.includes("provider_authentication_failed") || codes.includes("invalid_provider_credentials") ||
    (codes.length === 0 && isLegacyProviderKeyError(message, status, provider))
  )) return "credentials"
  if (someErrorLevel(error, (_status, codes) => codes.includes("provider_rate_limited"))) return "rate-limit"
  if (someErrorLevel(error, (_status, codes) => codes.some((code) => PROVIDER_FAILURE_CODES.has(code))))
    return "provider"
  if (
    someErrorLevel(
      error,
      (status, codes) => codes.length === 0 && (status === 502 || status === 504)
    )
  )
    return "gateway"
  return null
}

/** True when the request failed because the model's provider didn't answer. */
export const isChatProviderFailureError = (error: unknown): boolean => {
  const kind = chatProviderFailureKind(error)
  return kind === "provider" || kind === "gateway"
}

type ReadinessModelDescriptor = Record<string, unknown> | null | undefined

/** Readiness of one model from this session's outcome and the provider report. */
export const resolveChatModelReadinessState = ({
  model,
  provider,
  modelId
}: {
  model?: ReadinessModelDescriptor
  provider: unknown
  modelId: unknown
}): ChatModelReadinessState => {
  const outcome = getChatModelSendOutcome(provider, modelId)
  if (outcome) return outcome
  const health = toProviderHealthSignal(model?.provider_health)
  if (health === "working") return "working"
  if (health === "unreachable") return "unreachable"
  return "not_checked"
}
