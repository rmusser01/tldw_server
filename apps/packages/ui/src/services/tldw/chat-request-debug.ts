import type { ChatCompletionRequest } from "./TldwApiClient"
import {
  getSemanticTraceMode,
  recordSemanticTrace
} from "./semantic-trace-store"
import type {
  ChatToolFilterCounts,
  EffectiveChatToolRequestChoice,
  ChatToolOmissionReason
} from "@/utils/chat-tools"

export type ChatRequestDebugMode = "stream" | "non-stream"

export type ChatRequestDebugSnapshot = {
  endpoint: string
  method: string
  mode: ChatRequestDebugMode
  sentAt: string
  body: unknown
  metadata?: ChatRequestDebugMetadata
}

export type ChatToolRequestDebugMetadata = {
  model?: string
  toolChoice?: EffectiveChatToolRequestChoice
  toolOmissionReason?: ChatToolOmissionReason
  toolCounts?: ChatToolFilterCounts
}

export type ChatRequestDebugMetadata = ChatToolRequestDebugMetadata & {
  toolRequests?: ChatToolRequestDebugMetadata[]
}

type CaptureChatRequestDebugSnapshotInput = {
  endpoint: string
  method: string
  mode: ChatRequestDebugMode
  body: unknown
  metadata?: ChatRequestDebugMetadata
}

type PendingChatRequestDebugSnapshot = {
  endpoint: string
  method: string
  mode: ChatRequestDebugMode
  sentAt: string
  // Raw references are cloned lazily on first read (TASK-13511): the capture
  // path used to JSON deep-clone the full conversation payload on every chat
  // request even though the raw preview is the only reader. Cloning at read
  // time removes that synchronous per-request cost entirely.
  rawBody: unknown
  rawMetadata?: ChatRequestDebugMetadata
  clonedBody?: unknown
  clonedMetadata?: ChatRequestDebugMetadata
  cloned: boolean
}

const MAX_CHAT_REQUEST_DEBUG_HISTORY = 25

let pendingSnapshot: PendingChatRequestDebugSnapshot | null = null
let snapshotHistory: PendingChatRequestDebugSnapshot[] = []
const historyListeners = new Set<() => void>()

const notifyHistoryListeners = () => {
  for (const listener of historyListeners) {
    try {
      listener()
    } catch {
      // Ignore subscriber errors so debug instrumentation never disrupts chat sends.
    }
  }
}

// WP-22: the debug pipeline is opt-in. Production consumers are the Playground
// raw-request preview and the Conversation Inspector's Exchange History view.
// While disabled, capture is a no-op — chat requests pay nothing (not even
// pending snapshot allocation or reference retention of the conversation payload).
let chatRequestDebugEnabled = false

export const setChatRequestDebugEnabled = (enabled: boolean): void => {
  chatRequestDebugEnabled = enabled
  if (!enabled) {
    pendingSnapshot = null
    snapshotHistory = []
    notifyHistoryListeners()
  }
}

export const isChatRequestDebugEnabled = (): boolean => chatRequestDebugEnabled

export const clearChatRequestDebugHistory = (): void => {
  pendingSnapshot = null
  snapshotHistory = []
  notifyHistoryListeners()
}

export const subscribeChatRequestDebugHistory = (
  listener: () => void
): (() => void) => {
  historyListeners.add(listener)
  return () => {
    historyListeners.delete(listener)
  }
}

const clonePayload = (body: unknown): unknown => {
  try {
    return JSON.parse(JSON.stringify(body))
  } catch {
    return body
  }
}

const resolvePendingSnapshot = (
  pending: PendingChatRequestDebugSnapshot | null
): ChatRequestDebugSnapshot | null => {
  if (!pending) return null
  if (!pending.cloned) {
    pending.clonedBody = clonePayload(pending.rawBody)
    pending.clonedMetadata = pending.rawMetadata
      ? (clonePayload(pending.rawMetadata) as ChatRequestDebugMetadata)
      : undefined
    pending.cloned = true
  }
  return {
    endpoint: pending.endpoint,
    method: pending.method,
    mode: pending.mode,
    sentAt: pending.sentAt,
    body: pending.clonedBody,
    metadata: pending.clonedMetadata
  }
}

export const captureChatRequestDebugSnapshot = ({
  endpoint,
  method,
  mode,
  body,
  metadata
}: CaptureChatRequestDebugSnapshotInput) => {
  if (getSemanticTraceMode() !== "off") {
    recordSemanticTrace({
      endpoint,
      method,
      transitionKind: mode === "stream" ? "stream_request" : "send",
      requestBody: body
    })
  }
  if (!chatRequestDebugEnabled) return
  const nextSnapshot: PendingChatRequestDebugSnapshot = {
    endpoint,
    method,
    mode,
    sentAt: new Date().toISOString(),
    rawBody: body,
    rawMetadata: metadata,
    cloned: false
  }
  pendingSnapshot = nextSnapshot
  snapshotHistory = [
    nextSnapshot,
    ...snapshotHistory.slice(0, MAX_CHAT_REQUEST_DEBUG_HISTORY - 1)
  ]
  notifyHistoryListeners()
}

export const getLastChatRequestDebugSnapshot = () =>
  resolvePendingSnapshot(pendingSnapshot)

export const getChatRequestDebugHistory = (): ChatRequestDebugSnapshot[] =>
  snapshotHistory
    .map((entry) => resolvePendingSnapshot(entry))
    .filter((entry): entry is ChatRequestDebugSnapshot => entry !== null)

// Backward-compatible helper for prior /chat/completions-only consumers.
export type ChatCompletionDebugSnapshot = {
  endpoint: "/api/v1/chat/completions"
  mode: ChatRequestDebugMode
  sentAt: string
  request: ChatCompletionRequest
  metadata?: ChatRequestDebugMetadata
}

export const getLastChatCompletionDebugSnapshot =
  (): ChatCompletionDebugSnapshot | null => {
    const snapshot = resolvePendingSnapshot(pendingSnapshot)
    if (!snapshot || snapshot.endpoint !== "/api/v1/chat/completions") {
      return null
    }
    return {
      endpoint: "/api/v1/chat/completions",
      mode: snapshot.mode,
      sentAt: snapshot.sentAt,
      request: (snapshot.body || {}) as ChatCompletionRequest,
      metadata: snapshot.metadata
    }
  }
