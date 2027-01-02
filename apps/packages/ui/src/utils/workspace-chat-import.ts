import type { WorkspaceBundleChatSession, WorkspaceExportBundle } from "@/store/workspace-bundle"
import type { Message } from "@/store/option"
import type { KnowledgeNoteProvenance } from "./knowledge-note-provenance"
import { canonicalHistoryJson } from "@/db/dexie/history-selection"
import { projectWorkspaceRagSources, readWorkspaceRagSourceProvenance, WORKSPACE_RAG_SOURCES_KEY } from "./workspace-rag-sources"
import { CLAIM_VERIFICATION_KEY, CLAIM_VERIFICATION_IMPORTED_KEY, readClaimVerification } from "./claim-verification"

const enrolledChats = new WeakMap<WorkspaceBundleChatSession, { scopeKey: string; workspaceId: string; snapshot: string }>()

/** A parsed archive cannot mint this runtime-only canonical enrollment proof. */
export const bindImportedWorkspaceChat = (session: WorkspaceBundleChatSession, scopeKey: string, workspaceId: string) => {
  enrolledChats.set(session, { scopeKey, workspaceId, snapshot: canonicalHistoryJson(session) })
  return session
}
export const hasImportedWorkspaceChat = (session: WorkspaceBundleChatSession, scopeKey: string, workspaceId: string): boolean => {
  const proof = enrolledChats.get(session)
  return Boolean(proof && proof.scopeKey === scopeKey && proof.workspaceId === workspaceId && proof.snapshot === canonicalHistoryJson(session))
}

const messageRole = (row: Message) => row.role || (row.isBot ? "assistant" : "user")

/** Deleting a message leaves the reply pointing at it. The shown messages are one path, so the reply follows the message before it. */
export const linkShownMessages = (messages: Message[]): Message[] => {
  const known = new Set(messages.flatMap(row => [row, ...(row.variants ?? [])].flatMap(item => [item.id, item.serverMessageId])))
  return messages.map((row, index) => row.parentMessageId == null || known.has(row.parentMessageId) ? row
    : { ...row, parentMessageId: messages[index - 1]?.id ?? messages[index - 1]?.serverMessageId ?? null })
}

/** Source IDs are graph aliases, never destination mutation authority. */
export const remapImportedWorkspaceChat = (
  session: WorkspaceBundleChatSession,
  makeId: () => string = () => crypto.randomUUID(),
): WorkspaceBundleChatSession => {
  const aliases = new Map<string, number>()
  const ids = session.messages.map(() => makeId())
  if (new Set(ids).size !== ids.length) throw new Error("The saved chat message identities are ambiguous.")
  session.messages.forEach((row, index) => {
    for (const alias of [row.id, row.serverMessageId].filter(Boolean) as string[]) {
      if (aliases.has(alias) && aliases.get(alias) !== index) throw new Error("The saved chat message aliases are ambiguous.")
      aliases.set(alias, index)
    }
  })
  // Only the shown version of a regenerated answer is kept. A reply to another version still follows this message.
  session.messages.forEach((row, index) => row.variants?.forEach(variant => {
    for (const alias of [variant.id, variant.serverMessageId])
      if (alias && !aliases.has(alias)) aliases.set(alias, index)
  }))
  const parents = session.messages.map(row => {
    if (row.parentMessageId == null) return null
    const parent = aliases.get(row.parentMessageId)
    if (parent === undefined) throw new Error("The saved chat has an unresolved message parent.")
    return parent
  })
  const checked = new Set<number>()
  for (let index = 0; index < parents.length; index++) {
    const path = new Set<number>()
    let current: number | null = index
    while (current !== null && !checked.has(current)) {
      if (path.has(current)) throw new Error("The saved chat message parents contain a cycle.")
      path.add(current)
      current = parents[current]
    }
    path.forEach(value => checked.add(value))
  }
  // An answer that stopped before its first word holds nothing to keep; replies to it move to its parent.
  const hasContent = session.messages.map(row => Boolean(row.message?.trim() || row.images?.some(Boolean)))
  const keptParent = (index: number): string | null => {
    let parent = parents[index]
    while (parent !== null && !hasContent[parent]) parent = parents[parent]
    return parent === null ? null : ids[parent]
  }
  const messages = session.messages.flatMap((row, index) => {
    if (!hasContent[index]) return []
    const copy = { ...row, id: ids[index], parentMessageId: keptParent(index) }
    if (row.metadataExtra?.[CLAIM_VERIFICATION_KEY] != null) copy.metadataExtra = { ...row.metadataExtra, [CLAIM_VERIFICATION_IMPORTED_KEY]: true }
    delete copy.serverMessageId
    delete copy.serverMessageVersion
    delete copy.variants
    delete copy.activeVariantIndex
    return [copy]
  })
  // History may omit failed turns and may hold another version of an answer. Text with no visible message is refused.
  let next = 0
  for (const entry of session.history) {
    const row = session.messages.slice(next).findIndex(row => messageRole(row) === entry.role &&
      (row.message === entry.content || row.variants?.some(variant => variant.message === entry.content)))
    if (row < 0) throw new Error("The saved chat request history differs from its visible messages.")
    next += row + 1
  }
  const history = messages.filter(row => row.message).map(row => ({ role: messageRole(row), content: row.message }))
  return { ...session, messages, history, historyId: null, serverChatId: null }
}

/** Records from older versions lack later optional fields. Every field a record has must match its citation. */
const recordedSourcesMatch = (stored: KnowledgeNoteProvenance, projected: KnowledgeNoteProvenance): boolean => {
  const shown = projected.sources ?? []
  return stored.sources?.length === shown.length && stored.sources.every((source, index) =>
    (Object.keys(source) as Array<keyof typeof source>).every(key =>
      canonicalHistoryJson(source[key] ?? null) === canonicalHistoryJson(shown[index][key] ?? null)))
}

export type WorkspaceChatImportMessage = {
  id: string; parent_message_id: string | null; role: "user" | "assistant" | "system"
  content: string; timestamp: string; images: string[]
  metadata_extra?: Record<string, unknown>
  metadata?: Record<string, unknown>
}
export type WorkspaceChatImport = {
  id: string; title: string; scope_type: "workspace"; workspace_id: string
  created_at: string; last_modified: string; messages: WorkspaceChatImportMessage[]
}

/** Stable receipt-derived identity makes an uncertain atomic import safe to replay. */
export const buildWorkspaceChatImport = async (
  bundle: WorkspaceExportBundle, workspaceId: string,
): Promise<WorkspaceChatImport | null> => {
  const session = bundle.workspace.chatSession
  if (!session?.messages.length) return null
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(`tldw:workspace-import-chat:v1:${workspaceId}`))
  const hex = [...new Uint8Array(digest)].map(byte => byte.toString(16).padStart(2, "0")).join("")
  const id = `${hex.slice(0, 8)}-${hex.slice(8, 12)}-4${hex.slice(13, 16)}-a${hex.slice(17, 20)}-${hex.slice(20, 32)}`
  const messages = session.messages.map((row): WorkspaceChatImportMessage => {
    const role = messageRole(row)
    if (!["user", "assistant", "system"].includes(role) || !row.id ||
        typeof row.createdAt !== "number" || !Number.isFinite(row.createdAt) || row.createdAt < 0)
      throw new Error("The saved chat requires supported roles and original message timestamps.")
    const images = (row.images || []).filter(Boolean)
    if (!row.message?.trim() && !images.length) throw new Error("The saved chat contains an empty message.")
    const projected = row.sources?.length ? projectWorkspaceRagSources(row.sources) : null
    const raw = row.metadataExtra?.[WORKSPACE_RAG_SOURCES_KEY]
    const stored = raw == null ? null : readWorkspaceRagSourceProvenance(raw)
    if ((row.sources?.length && !projected) || (raw != null && !stored) ||
        (stored && projected && !recordedSourcesMatch(stored, projected)))
      throw new Error("The saved chat citation evidence is incomplete or inconsistent.")
    const provenance = stored || projected
    if (provenance && role !== "assistant") throw new Error("The saved chat citations require an assistant message.")
    const rawVerification = row.metadataExtra?.[CLAIM_VERIFICATION_KEY]
    const verification = rawVerification == null ? null : readClaimVerification(rawVerification)
    if (rawVerification != null && (!verification || role !== "assistant")) throw new Error("The saved chat citation checks are malformed or attached to the wrong role.")
    const generation = role === "assistant" ? Object.fromEntries(
      ["generation_status", "model_id", "provider", "finish_reason", "usage"].flatMap(key =>
        row.metadataExtra?.[key] == null ? [] : [[key, row.metadataExtra[key]]])
    ) : {}
    if (role === "assistant" && generation.model_id == null && row.modelId) generation.model_id = row.modelId
    return { id: row.id, parent_message_id: row.parentMessageId ?? null, role: role as WorkspaceChatImportMessage["role"],
      content: row.message || "", timestamp: new Date(row.createdAt).toISOString(), images,
      ...(Object.keys(generation).length ? { metadata: generation } : {}),
      ...(provenance || verification ? { metadata_extra: {
        ...(provenance ? { [WORKSPACE_RAG_SOURCES_KEY]: provenance } : {}),
        ...(verification ? { [CLAIM_VERIFICATION_KEY]: verification, [CLAIM_VERIFICATION_IMPORTED_KEY]: true } : {})
      } } : {}) }
  })
  const dates = messages.map(row => row.timestamp).sort()
  return { id, title: bundle.workspace.name, scope_type: "workspace", workspace_id: workspaceId,
    created_at: dates[0], last_modified: dates[dates.length - 1], messages }
}
