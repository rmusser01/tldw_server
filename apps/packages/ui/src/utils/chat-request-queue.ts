import { generateID } from "@/utils/generate-id"

export type QueueStatus = "queued" | "blocked" | "sending"

/** App-authored recovery for a queue preflight failure. */
export class QueuedRequestBlockedError extends Error {
  constructor(message: string) {
    super(message)
    this.name = "QueuedRequestBlockedError"
  }
}

const knownQueueBlockReasons = new Map<string, string>([
  ["chat_setup_changed", "chat_setup_changed"],
  ["chat_source_changed", "chat_setup_changed"],
  ["history_selection_changed", "chat_setup_changed"],
  ["stale_selection", "chat_setup_changed"],
  ["Conversation changed", "chat_setup_changed"],
  ["request_config_scope_changed", "request_config_scope_changed"],
  ["Request scope changed", "request_config_scope_changed"],
  ["actor_settings_scope_changed", "request_config_scope_changed"],
  ["connection_unavailable", "connection_unavailable"],
  ["restored_request", "restored_request"],
  ["unsupported_attachment", "unsupported_attachment"],
  ["missing_attachment", "unsupported_attachment"],
  ["dispatch_failed", "dispatch_failed"]
])

export const knownQueuedBlockReason = (reason: string | null): string | undefined =>
  reason ? knownQueueBlockReasons.get(reason) : undefined

export type QueuedRequestSnapshot = {
  selectedModel: string | null
  chatMode: "normal" | "rag" | "vision"
  webSearch: boolean
  compareMode: boolean
  compareSelectedModels: string[]
  selectedSystemPrompt: string | null
  selectedQuickPrompt: string | null
  toolChoice: string | null
  useOCR: boolean
}

export type QueuedRequestInput = {
  id?: string
  clientRequestId?: string
  conversationId?: string | null
  promptText?: string
  message?: string
  image?: string
  attachments?: unknown[]
  sourceContext?: Record<string, unknown> | null
  snapshot?: Partial<QueuedRequestSnapshot>
  status?: QueueStatus
  blockedReason?: string | null
  /** App-authored guidance for the retained request. */
  blockedRecovery?: string
  attemptCount?: number
  createdAt?: number
  updatedAt?: number
}

export type QueuedRequest = {
  id: string
  clientRequestId: string
  conversationId: string | null
  promptText: string
  // Transitional alias for existing chat surfaces that still read `message`.
  message: string
  image: string
  attachments: unknown[]
  sourceContext: Record<string, unknown> | null
  snapshot: QueuedRequestSnapshot
  status: QueueStatus
  blockedReason: string | null
  blockedRecovery?: string
  attemptCount: number
  createdAt: number
  updatedAt: number
}

const DEFAULT_SNAPSHOT: QueuedRequestSnapshot = {
  selectedModel: null,
  chatMode: "normal",
  webSearch: false,
  compareMode: false,
  compareSelectedModels: [],
  selectedSystemPrompt: null,
  selectedQuickPrompt: null,
  toolChoice: null,
  useOCR: false
}

export const buildQueuedRequest = (
  input: QueuedRequestInput & { promptText?: string; message?: string }
): QueuedRequest => {
  const now = Date.now()
  const promptText = input.promptText ?? input.message ?? ""

  return {
    id: input.id ?? generateID(),
    clientRequestId: input.clientRequestId ?? generateID(),
    conversationId: input.conversationId ?? null,
    promptText,
    message: promptText,
    image: input.image ?? "",
    attachments: input.attachments ?? [],
    sourceContext: input.sourceContext ?? null,
    snapshot: {
      ...DEFAULT_SNAPSHOT,
      ...(input.snapshot ?? {}),
      selectedQuickPrompt: null
    },
    status: input.status ?? "queued",
    blockedReason: input.blockedReason ?? null,
    ...(typeof input.blockedRecovery === "string" && input.blockedRecovery ? { blockedRecovery: input.blockedRecovery } : {}),
    attemptCount: input.attemptCount ?? 0,
    createdAt: input.createdAt ?? now,
    updatedAt: input.updatedAt ?? now
  }
}

export const normalizeQueuedRequests = (
  queue: QueuedRequestInput[]
): QueuedRequest[] => queue.map((item) => buildQueuedRequest(item))

export const restoreQueuedRequests = (
  queue: QueuedRequestInput[]
): QueuedRequest[] =>
  normalizeQueuedRequests(queue).map((item) =>
    item.status === "blocked"
      ? item
      : blockQueuedRequest(item, "restored_request")
  )

export const moveQueuedRequestToFront = (
  queue: QueuedRequest[],
  requestId: string
): QueuedRequest[] => {
  const target = queue.find((item) => item.id === requestId)
  if (!target) return queue
  return [target, ...queue.filter((item) => item.id !== requestId)]
}

export const blockQueuedRequest = (
  item: QueuedRequest,
  blockedReason: string,
  blockedRecovery?: string
): QueuedRequest => ({
  ...item,
  status: "blocked",
  blockedReason,
  blockedRecovery,
  updatedAt: Date.now()
})
