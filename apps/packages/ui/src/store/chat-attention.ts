import { create } from "zustand"

/**
 * Strictly client-local storage key for Manual Unread, Unseen Results, and
 * local Archive state. Explicitly excluded from Sync v2 and chrome.storage.sync
 * (Horizon 1.3 / H4).
 */
export const CHAT_ATTENTION_LOCAL_STORAGE_KEY = "tldw:chat-attention-local:v1"

export type ChatAttentionKind =
  | "needs_approval"
  | "ask_user"
  | "blocked_failed"
  | "running"
  | "unseen_result"
  | "manual_unread"

export type ChatAttentionTargetKind = "server" | "local" | "acp"

export interface ChatAttentionItem {
  id: string
  targetKind: ChatAttentionTargetKind
  kind: ChatAttentionKind
  priority: number
  title: string
  label: string
  updatedAt: number
  capturedRevision?: number
  conversationId?: string | null
  sessionId?: string | null
  isFleetChild?: boolean
  parentSessionId?: string | null
}

export interface ManualUnreadEntry {
  chatId: string
  source: "server" | "local"
  title: string
  markedAt: number
  capturedRevision: number
}

export interface UnseenResultEntry {
  chatId: string
  source: "server" | "local"
  title: string
  completedAt: number
}

export const ATTENTION_PRIORITY_BY_KIND: Record<ChatAttentionKind, number> = {
  needs_approval: 0,
  ask_user: 0,
  blocked_failed: 1,
  running: 2,
  unseen_result: 3,
  manual_unread: 4
}

export const ATTENTION_LABEL_BY_KIND: Record<ChatAttentionKind, string> = {
  needs_approval: "Needs approval",
  ask_user: "Needs input",
  blocked_failed: "Blocked / Failed",
  running: "Running",
  unseen_result: "Unseen result",
  manual_unread: "Unread"
}

export interface AttentionAgentRunInput {
  sessionId: string
  conversationId?: string | null
  title?: string | null
  state?: string | null
  pendingPermissionsCount?: number
  pendingAskUserCount?: number
  updatedAt?: string | number | Date | null
  isFleetChild?: boolean
  parentSessionId?: string | null
}

export interface AttentionProjectionInput {
  ownerKey?: string
  acpSessions?: Array<{
    sessionId: string
    conversationId?: string | null
    title?: string | null
    state?: string | null
    updatedAt?: string | number | Date | null
  }>
  agentRuns?: AttentionAgentRunInput[]
  failedServerChatIds?: Array<{
    chatId: string
    title?: string | null
    updatedAt?: number
  }>
  runningChats?: Array<{
    chatId: string
    source: "server" | "local"
    title?: string | null
    updatedAt?: number
  }>
  unseenResults?: UnseenResultEntry[]
  manualUnread?: ManualUnreadEntry[]
}

/**
 * Canonical navigation target for an attention row (H3.5):
 * Agent sessions route into `/chat?session=<acpId>` (or `/chat?chat=<convId>&session=<acpId>`).
 */
export function resolveAttentionRoute(item: ChatAttentionItem): string | null {
  if (item.targetKind === "acp") {
    const params = new URLSearchParams()
    if (item.conversationId) {
      params.set("chat", item.conversationId)
    }
    params.set("session", item.sessionId || item.id)
    return `/chat?${params.toString()}`
  }
  if (item.targetKind === "server") {
    return `/chat?chat=${encodeURIComponent(item.id)}`
  }
  return null
}

const toTimestamp = (value?: string | number | Date | null): number => {
  if (value instanceof Date) {
    const ms = value.getTime()
    return Number.isFinite(ms) ? ms : 0
  }
  if (typeof value === "number" && Number.isFinite(value)) return value
  if (typeof value === "string") {
    const parsed = Date.parse(value)
    if (Number.isFinite(parsed)) return parsed
  }
  return 0
}

/**
 * Pure priority projection:
 * Needs approval > Blocked / Failed > Running > Unseen result > Manual unread.
 * Deduplicates by conversation/session ID, keeping the highest-priority reason.
 */
export function projectAttentionQueue(
  input: AttentionProjectionInput
): ChatAttentionItem[] {
  const candidates: ChatAttentionItem[] = []

  for (const session of input.acpSessions || []) {
    const id = String(session.sessionId || "").trim()
    if (!id) continue
    const title = String(session.title || "").trim() || `Agent session ${id.slice(0, 8)}`
    const updatedAt = toTimestamp(session.updatedAt)
    if (session.state === "waiting_permission") {
      candidates.push({
        id,
        targetKind: "acp",
        kind: "needs_approval",
        priority: ATTENTION_PRIORITY_BY_KIND.needs_approval,
        title,
        label: ATTENTION_LABEL_BY_KIND.needs_approval,
        updatedAt,
        conversationId: session.conversationId ?? null,
        sessionId: id,
      })
    } else if (session.state === "waiting_ask_user") {
      candidates.push({
        id,
        targetKind: "acp",
        kind: "ask_user",
        priority: ATTENTION_PRIORITY_BY_KIND.ask_user,
        title,
        label: ATTENTION_LABEL_BY_KIND.ask_user,
        updatedAt,
        conversationId: session.conversationId ?? null,
        sessionId: id,
      })
    } else if (session.state === "error") {
      candidates.push({
        id,
        targetKind: "acp",
        kind: "blocked_failed",
        priority: ATTENTION_PRIORITY_BY_KIND.blocked_failed,
        title,
        label: ATTENTION_LABEL_BY_KIND.blocked_failed,
        updatedAt,
        conversationId: session.conversationId ?? null,
        sessionId: id,
      })
    } else if (session.state === "running" || session.state === "connecting" || session.state === "reconciling") {
      candidates.push({
        id,
        targetKind: "acp",
        kind: "running",
        priority: ATTENTION_PRIORITY_BY_KIND.running,
        title,
        label: ATTENTION_LABEL_BY_KIND.running,
        updatedAt,
        conversationId: session.conversationId ?? null,
        sessionId: id,
      })
    }
  }

  for (const run of input.agentRuns || []) {
    const id = String(run.sessionId || "").trim()
    if (!id) continue
    const baseTitle = String(run.title || "").trim() || `Agent ${id.slice(0, 8)}`
    const title = run.isFleetChild ? `${baseTitle} (subagent)` : baseTitle
    const updatedAt = toTimestamp(run.updatedAt)
    const common = {
      id,
      targetKind: "acp" as const,
      title,
      updatedAt,
      conversationId: run.conversationId ?? null,
      sessionId: id,
      isFleetChild: Boolean(run.isFleetChild),
      parentSessionId: run.parentSessionId ?? null,
    }
    if ((run.pendingPermissionsCount || 0) > 0 || run.state === "waiting_permission") {
      candidates.push({
        ...common,
        kind: "needs_approval",
        priority: ATTENTION_PRIORITY_BY_KIND.needs_approval,
        label: ATTENTION_LABEL_BY_KIND.needs_approval,
      })
    } else if ((run.pendingAskUserCount || 0) > 0 || run.state === "waiting_ask_user") {
      candidates.push({
        ...common,
        kind: "ask_user",
        priority: ATTENTION_PRIORITY_BY_KIND.ask_user,
        label: ATTENTION_LABEL_BY_KIND.ask_user,
      })
    } else if (run.state === "error" || run.state === "failed") {
      candidates.push({
        ...common,
        kind: "blocked_failed",
        priority: ATTENTION_PRIORITY_BY_KIND.blocked_failed,
        label: ATTENTION_LABEL_BY_KIND.blocked_failed,
      })
    } else if (run.state === "running" || run.state === "connecting" || run.state === "reconciling") {
      candidates.push({
        ...common,
        kind: "running",
        priority: ATTENTION_PRIORITY_BY_KIND.running,
        label: ATTENTION_LABEL_BY_KIND.running,
      })
    }
  }

  for (const failed of input.failedServerChatIds || []) {
    const id = String(failed.chatId || "").trim()
    if (!id) continue
    candidates.push({
      id,
      targetKind: "server",
      kind: "blocked_failed",
      priority: ATTENTION_PRIORITY_BY_KIND.blocked_failed,
      title: String(failed.title || "").trim() || `Chat ${id.slice(0, 8)}`,
      label: ATTENTION_LABEL_BY_KIND.blocked_failed,
      updatedAt: failed.updatedAt ?? 0
    })
  }

  for (const running of input.runningChats || []) {
    const id = String(running.chatId || "").trim()
    if (!id) continue
    candidates.push({
      id,
      targetKind: running.source,
      kind: "running",
      priority: ATTENTION_PRIORITY_BY_KIND.running,
      title: String(running.title || "").trim() || `Chat ${id.slice(0, 8)}`,
      label: ATTENTION_LABEL_BY_KIND.running,
      updatedAt: running.updatedAt ?? 0
    })
  }

  for (const unseen of input.unseenResults || []) {
    const id = String(unseen.chatId || "").trim()
    if (!id) continue
    candidates.push({
      id,
      targetKind: unseen.source,
      kind: "unseen_result",
      priority: ATTENTION_PRIORITY_BY_KIND.unseen_result,
      title: String(unseen.title || "").trim() || `Chat ${id.slice(0, 8)}`,
      label: ATTENTION_LABEL_BY_KIND.unseen_result,
      updatedAt: unseen.completedAt ?? 0
    })
  }

  for (const unread of input.manualUnread || []) {
    const id = String(unread.chatId || "").trim()
    if (!id) continue
    candidates.push({
      id,
      targetKind: unread.source,
      kind: "manual_unread",
      priority: ATTENTION_PRIORITY_BY_KIND.manual_unread,
      title: String(unread.title || "").trim() || `Chat ${id.slice(0, 8)}`,
      label: ATTENTION_LABEL_BY_KIND.manual_unread,
      updatedAt: unread.markedAt ?? 0,
      capturedRevision: unread.capturedRevision
    })
  }

  const byId = new Map<string, ChatAttentionItem>()
  for (const item of candidates) {
    const existing = byId.get(item.id)
    if (
      !existing ||
      item.priority < existing.priority ||
      (item.priority === existing.priority && item.updatedAt > existing.updatedAt)
    ) {
      byId.set(item.id, item)
    }
  }

  return Array.from(byId.values()).sort((a, b) => {
    if (a.priority !== b.priority) return a.priority - b.priority
    return b.updatedAt - a.updatedAt
  })
}

type PersistedAttentionPayload = {
  manualUnreadByOwner: Record<string, Record<string, ManualUnreadEntry>>
  archivedByOwner: Record<string, string[]>
}

const normalizeOwnerKey = (ownerKey?: string | null): string => {
  const trimmed = String(ownerKey || "").trim()
  return trimmed.length > 0 ? trimmed : "default"
}

const readLocalPayload = (): PersistedAttentionPayload => {
  if (typeof window === "undefined") {
    return { manualUnreadByOwner: {}, archivedByOwner: {} }
  }
  try {
    const raw = window.localStorage.getItem(CHAT_ATTENTION_LOCAL_STORAGE_KEY)
    if (!raw) return { manualUnreadByOwner: {}, archivedByOwner: {} }
    const parsed = JSON.parse(raw)
    return {
      manualUnreadByOwner:
        parsed && typeof parsed.manualUnreadByOwner === "object"
          ? parsed.manualUnreadByOwner
          : {},
      archivedByOwner:
        parsed && typeof parsed.archivedByOwner === "object"
          ? parsed.archivedByOwner
          : {}
    }
  } catch {
    return { manualUnreadByOwner: {}, archivedByOwner: {} }
  }
}

const writeLocalPayload = (payload: PersistedAttentionPayload): void => {
  if (typeof window === "undefined") return
  try {
    window.localStorage.setItem(
      CHAT_ATTENTION_LOCAL_STORAGE_KEY,
      JSON.stringify(payload)
    )
  } catch {
    // Ignore storage quota or private-mode failures.
  }
}

interface ChatAttentionStoreState {
  manualUnreadByOwner: Record<string, Record<string, ManualUnreadEntry>>
  unseenResultByOwner: Record<string, Record<string, UnseenResultEntry>>
  archivedByOwner: Record<string, string[]>

  markManualUnread: (
    ownerKey: string | null | undefined,
    entry: Omit<ManualUnreadEntry, "markedAt"> & { markedAt?: number }
  ) => void
  clearManualUnreadOnDeliberateVisit: (
    ownerKey: string | null | undefined,
    chatId: string,
    visitedRevision?: number
  ) => void
  toggleManualUnread: (
    ownerKey: string | null | undefined,
    entry: Omit<ManualUnreadEntry, "markedAt">
  ) => boolean
  isManualUnread: (
    ownerKey: string | null | undefined,
    chatId: string
  ) => boolean

  recordUnseenResult: (
    ownerKey: string | null | undefined,
    entry: Omit<UnseenResultEntry, "completedAt"> & { completedAt?: number }
  ) => void
  clearUnseenResult: (
    ownerKey: string | null | undefined,
    chatId: string
  ) => void

  archiveChat: (ownerKey: string | null | undefined, chatId: string) => void
  unarchiveChat: (ownerKey: string | null | undefined, chatId: string) => void
  isChatArchived: (
    ownerKey: string | null | undefined,
    chatId: string
  ) => boolean

  resetAllForTests: () => void
}

const initialLocal = readLocalPayload()

export const useChatAttentionStore = create<ChatAttentionStoreState>(
  (set, get) => ({
    manualUnreadByOwner: initialLocal.manualUnreadByOwner,
    unseenResultByOwner: {},
    archivedByOwner: initialLocal.archivedByOwner,

    markManualUnread: (ownerKey, entry) => {
      const owner = normalizeOwnerKey(ownerKey)
      const chatId = String(entry.chatId || "").trim()
      if (!chatId) return
      set((state) => {
        const nextOwnerEntries = {
          ...(state.manualUnreadByOwner[owner] || {}),
          [chatId]: {
            chatId,
            source: entry.source,
            title: entry.title,
            markedAt: entry.markedAt ?? Date.now(),
            capturedRevision: entry.capturedRevision
          }
        }
        const manualUnreadByOwner = {
          ...state.manualUnreadByOwner,
          [owner]: nextOwnerEntries
        }
        writeLocalPayload({
          manualUnreadByOwner,
          archivedByOwner: state.archivedByOwner
        })
        return { manualUnreadByOwner }
      })
    },

    clearManualUnreadOnDeliberateVisit: (ownerKey, chatId, visitedRevision) => {
      const owner = normalizeOwnerKey(ownerKey)
      const normalizedId = String(chatId || "").trim()
      if (!normalizedId) return
      const existing = get().manualUnreadByOwner[owner]?.[normalizedId]
      if (!existing) return
      // Clear ONLY the captured revision (or newer); never clear a fresher mark
      // when visiting an older revision.
      if (
        typeof visitedRevision === "number" &&
        Number.isFinite(visitedRevision) &&
        visitedRevision < existing.capturedRevision
      ) {
        return
      }
      set((state) => {
        const ownerMap = { ...(state.manualUnreadByOwner[owner] || {}) }
        delete ownerMap[normalizedId]
        const manualUnreadByOwner = {
          ...state.manualUnreadByOwner,
          [owner]: ownerMap
        }
        writeLocalPayload({
          manualUnreadByOwner,
          archivedByOwner: state.archivedByOwner
        })
        return { manualUnreadByOwner }
      })
    },

    toggleManualUnread: (ownerKey, entry) => {
      const currentlyUnread = get().isManualUnread(ownerKey, entry.chatId)
      if (currentlyUnread) {
        get().clearManualUnreadOnDeliberateVisit(ownerKey, entry.chatId)
        return false
      }
      get().markManualUnread(ownerKey, entry)
      return true
    },

    isManualUnread: (ownerKey, chatId) => {
      const owner = normalizeOwnerKey(ownerKey)
      return Boolean(get().manualUnreadByOwner[owner]?.[chatId])
    },

    recordUnseenResult: (ownerKey, entry) => {
      const owner = normalizeOwnerKey(ownerKey)
      const chatId = String(entry.chatId || "").trim()
      if (!chatId) return
      set((state) => ({
        unseenResultByOwner: {
          ...state.unseenResultByOwner,
          [owner]: {
            ...(state.unseenResultByOwner[owner] || {}),
            [chatId]: {
              chatId,
              source: entry.source,
              title: entry.title,
              completedAt: entry.completedAt ?? Date.now()
            }
          }
        }
      }))
    },

    clearUnseenResult: (ownerKey, chatId) => {
      const owner = normalizeOwnerKey(ownerKey)
      const normalizedId = String(chatId || "").trim()
      if (!normalizedId || !get().unseenResultByOwner[owner]?.[normalizedId]) {
        return
      }
      set((state) => {
        const ownerMap = { ...(state.unseenResultByOwner[owner] || {}) }
        delete ownerMap[normalizedId]
        return {
          unseenResultByOwner: {
            ...state.unseenResultByOwner,
            [owner]: ownerMap
          }
        }
      })
    },

    archiveChat: (ownerKey, chatId) => {
      const owner = normalizeOwnerKey(ownerKey)
      const normalizedId = String(chatId || "").trim()
      if (!normalizedId) return
      set((state) => {
        const existing = state.archivedByOwner[owner] || []
        if (existing.includes(normalizedId)) return state
        const archivedByOwner = {
          ...state.archivedByOwner,
          [owner]: [...existing, normalizedId]
        }
        writeLocalPayload({
          manualUnreadByOwner: state.manualUnreadByOwner,
          archivedByOwner
        })
        return { archivedByOwner }
      })
    },

    unarchiveChat: (ownerKey, chatId) => {
      const owner = normalizeOwnerKey(ownerKey)
      const normalizedId = String(chatId || "").trim()
      if (!normalizedId) return
      set((state) => {
        const existing = state.archivedByOwner[owner] || []
        if (!existing.includes(normalizedId)) return state
        const archivedByOwner = {
          ...state.archivedByOwner,
          [owner]: existing.filter((id) => id !== normalizedId)
        }
        writeLocalPayload({
          manualUnreadByOwner: state.manualUnreadByOwner,
          archivedByOwner
        })
        return { archivedByOwner }
      })
    },

    isChatArchived: (ownerKey, chatId) => {
      const owner = normalizeOwnerKey(ownerKey)
      return (get().archivedByOwner[owner] || []).includes(chatId)
    },

    resetAllForTests: () => {
      set({
        manualUnreadByOwner: {},
        unseenResultByOwner: {},
        archivedByOwner: {}
      })
    }
  })
)
