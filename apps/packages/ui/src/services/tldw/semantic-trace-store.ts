import { db } from "@/db/dexie/schema"
import type { ChatSemanticTraceRow } from "@/db/dexie/types"

export type SemanticTraceMode = "off" | "safe" | "full"

export type SemanticTraceTransitionKind =
  | "send"
  | "regenerate"
  | "edit_send"
  | "continue"
  | "tool_call"
  | "stream_request"
  | "other"

export interface RecordSemanticTraceInput {
  conversationKey?: string
  messageId?: string | null
  attemptId?: string | null
  transitionKind?: SemanticTraceTransitionKind
  endpoint: string
  method: string
  requestBody: unknown
  responseSummary?: Record<string, unknown> | null
}

const MAX_SEMANTIC_TRACES = 100

const SENSITIVE_KEY_PATTERN =
  /^(authorization|x-api-key|api[_-]?key|cookie|set-cookie|secret|password|passwd|access[_-]?token|refresh[_-]?token|bearer|private[_-]?key|client[_-]?secret)$/i

const SECRET_VALUE_PATTERNS: RegExp[] = [
  /\bBearer\s+[A-Za-z0-9\-._~+/]+=*/gi,
  /\bsk-[A-Za-z0-9_-]{8,}\b/g,
  /\bghp_[A-Za-z0-9]{16,}\b/g,
  /\bAIza[0-9A-Za-z_-]{20,}\b/g,
  /\b(?:x-api-key|api_key|authorization)\s*[:=]\s*[^\s,;]+/gi
]

const BODY_CONTENT_KEYS = new Set([
  "content",
  "prompt",
  "system_prompt",
  "text",
  "arguments",
  "message",
  "image_base64",
  "images_base64"
])

const EMAIL_PII_PATTERN = /\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b/gi
const PHONE_PII_PATTERN = /\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b/g

function scrubStringSecrets(value: string): string {
  let result = value
  for (const pattern of SECRET_VALUE_PATTERNS) {
    result = result.replace(pattern, "[REDACTED_CREDENTIAL]")
  }
  return result
}

function scrubStringPii(value: string): string {
  return value
    .replace(EMAIL_PII_PATTERN, "[REDACTED_PII]")
    .replace(PHONE_PII_PATTERN, "[REDACTED_PII]")
}

/**
 * Mandatory credential scrubber — ALWAYS runs in both `safe` and `full` modes (D05 / ADR-098).
 */
export function scrubCredentialsDeep(value: unknown, depth = 0): unknown {
  if (depth > 12 || value === null || value === undefined) return value
  if (typeof value === "string") {
    return scrubStringSecrets(value)
  }
  if (Array.isArray(value)) {
    return value.map((item) => scrubCredentialsDeep(item, depth + 1))
  }
  if (typeof value === "object") {
    const out: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      if (SENSITIVE_KEY_PATTERN.test(k)) {
        out[k] = "[REDACTED_CREDENTIAL]"
      } else {
        out[k] = scrubCredentialsDeep(v, depth + 1)
      }
    }
    return out
  }
  return value
}

/**
 * Safe-mode redaction: scrubs all credentials AND redacts free-text bodies & PII (D04).
 */
export function redactSafePayload(value: unknown, depth = 0): unknown {
  if (depth > 12 || value === null || value === undefined) return value
  if (typeof value === "string") {
    return scrubStringPii(scrubStringSecrets(value))
  }
  if (Array.isArray(value)) {
    return value.map((item) => redactSafePayload(item, depth + 1))
  }
  if (typeof value === "object") {
    const out: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      if (SENSITIVE_KEY_PATTERN.test(k)) {
        out[k] = "[REDACTED_CREDENTIAL]"
      } else if (BODY_CONTENT_KEYS.has(k.toLowerCase())) {
        const len =
          typeof v === "string"
            ? v.length
            : Array.isArray(v)
              ? v.length
              : 0
        out[k] = `[REDACTED_BODY:${len}]`
      } else {
        out[k] = redactSafePayload(v, depth + 1)
      }
    }
    return out
  }
  return value
}

let currentTraceMode: SemanticTraceMode = "off"
let traceEntries: ChatSemanticTraceRow[] = []
const listeners = new Set<() => void>()

const notify = () => {
  for (const listener of listeners) {
    try {
      listener()
    } catch {
      // Never disrupt caller on listener failure.
    }
  }
}

export const getSemanticTraceMode = (): SemanticTraceMode => currentTraceMode

export const setSemanticTraceMode = (mode: SemanticTraceMode): void => {
  currentTraceMode = mode
  notify()
}

export const getSemanticTraces = (): ChatSemanticTraceRow[] => [...traceEntries]

export const subscribeSemanticTraces = (listener: () => void): (() => void) => {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

export const recordSemanticTrace = (
  input: RecordSemanticTraceInput
): ChatSemanticTraceRow | null => {
  if (currentTraceMode === "off") return null
  const mode = currentTraceMode
  const processedRequest =
    mode === "safe"
      ? redactSafePayload(input.requestBody)
      : scrubCredentialsDeep(input.requestBody)
  const processedResponse = input.responseSummary
    ? ((mode === "safe"
        ? redactSafePayload(input.responseSummary)
        : scrubCredentialsDeep(input.responseSummary)) as Record<string, unknown>)
    : null

  const now = Date.now()
  const row: ChatSemanticTraceRow = {
    id: `trace-${now.toString(36)}-${Math.random().toString(36).slice(2, 7)}`,
    conversationKey: input.conversationKey || "active",
    mode,
    transitionKind: input.transitionKind || "stream_request",
    messageId: input.messageId ?? null,
    attemptId: input.attemptId ?? null,
    endpoint: input.endpoint,
    method: input.method,
    requestSummary:
      processedRequest && typeof processedRequest === "object"
        ? (processedRequest as Record<string, unknown>)
        : { value: processedRequest },
    responseSummary: processedResponse,
    createdAt: now
  }

  traceEntries = [row, ...traceEntries].slice(0, MAX_SEMANTIC_TRACES)
  try {
    void db.chatSemanticTraces?.put(row).catch(() => undefined)
  } catch {
    // Ignore IndexedDB unavailability.
  }
  notify()
  return row
}

export const exportSemanticTracesJson = (): string =>
  JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      mode: currentTraceMode,
      count: traceEntries.length,
      entries: traceEntries
    },
    null,
    2
  )

export const purgeSemanticTraces = async (): Promise<void> => {
  traceEntries = []
  try {
    await db.chatSemanticTraces?.clear()
  } catch {
    // Ignore IndexedDB unavailability.
  }
  notify()
}
