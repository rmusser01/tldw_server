/**
 * Conversation Export Utilities (C13 / ADR-138)
 * Separates human-readable Transcript Export (utils/chat-transcript.ts)
 * from declared-fidelity Full Graph Backup.
 */

import { sha256 } from "@noble/hashes/sha2.js"
import { bytesToHex, utf8ToBytes } from "@noble/hashes/utils.js"
import { db } from "@/db/dexie/schema"
import type { Message } from "@/db/dexie/types"
import {
  downloadTranscript,
  type ChatTranscript,
  type TranscriptFormat,
  type TranscriptMessage
} from "@/utils/chat-transcript"
import { stripProviderContinuationForFork } from "@/utils/retained-thinking"

export type ExportKind = "transcript_export_v1" | "full_graph_backup_v1"

export interface ExportFidelityManifest {
  export_kind: ExportKind
  schema_version: 2
  included_domains: string[]
  stripped_domains: string[]
  omitted_domains: string[]
  lossy_fields: string[]
}

export type ExportedMessage = TranscriptMessage

export type ExportedConversation = ChatTranscript & {
  export_kind?: ExportKind
  fidelity_manifest?: ExportFidelityManifest
}

export interface FullGraphExportedMessage {
  id: string
  parent_message_id: string | null
  depth?: number
  role: string
  content: string
  timestamp: string
  name?: string
  modelId?: string
  modelName?: string
  images?: string[]
  sources?: unknown[]
  generationInfo?: unknown
  metadataExtra?: Record<string, unknown>
  messageType?: string
  clusterId?: string
  serverMessageId?: string | null
}

export interface FullGraphConversationBackup {
  export_kind: "full_graph_backup_v1"
  schema_version: 2
  id: string
  root_id: string
  parent_conversation_id: string | null
  forked_from_message_id: string | null
  server_chat_id: string | null
  title: string
  createdAt: string
  model?: string
  content_hash: string
  fidelity_manifest: ExportFidelityManifest
  messages: FullGraphExportedMessage[]
  sessionFiles: unknown[]
  compareState: unknown | null
  canvasDocuments: unknown[]
  canvasRevisions: unknown[]
  canvasAnnotations: unknown[]
}

const computeStableHashHex = async (payload: unknown): Promise<string> => {
  return bytesToHex(sha256(utf8ToBytes(JSON.stringify(payload))))
}

function downloadFile(content: string, filename: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType })
  const url = URL.createObjectURL(blob)
  const link = document.createElement("a")
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
  URL.revokeObjectURL(url)
}

function sanitizeFilename(name: string): string {
  return name
    .replace(/[/\\?%*:|"<>]/g, "-")
    .replace(/\s+/g, "_")
    .substring(0, 100)
}

async function getConversationData(
  historyId: string
): Promise<ExportedConversation | null> {
  try {
    const history = await db.chatHistories.get(historyId)
    if (!history) {
      console.warn(`Conversation not found: ${historyId}`)
      return null
    }

    const messages = await db.messages
      .where("history_id")
      .equals(historyId)
      .toArray()

    // Every saved message, alternatives included, in stable creation order;
    // ids and parents let the Markdown export follow the newest path.
    const exportedMessages: ExportedMessage[] = messages
      .map((msg: Message, index) => ({ msg, index }))
      .sort((left, right) =>
        (left.msg.createdAt ?? 0) - (right.msg.createdAt ?? 0) || left.index - right.index)
      .map(({ msg }) => {
        const role = msg.role as "user" | "assistant" | "system"
        const model = role === "assistant" ? msg.modelId || msg.modelName || msg.name : undefined
        return {
          id: msg.id,
          parentId: msg.parent_message_id ?? null,
          role,
          content: msg.content,
          timestamp: msg.createdAt ? new Date(msg.createdAt).toISOString() : undefined,
          ...(model ? { model } : {})
        }
      })

    return {
      id: historyId,
      title: history.title || "Untitled Conversation",
      createdAt: history.createdAt
        ? new Date(history.createdAt).toISOString()
        : new Date().toISOString(),
      model: history.model_id || undefined,
      export_kind: "transcript_export_v1",
      fidelity_manifest: {
        export_kind: "transcript_export_v1",
        schema_version: 2,
        included_domains: ["messages_linear_text", "title", "model"],
        stripped_domains: ["provider_continuation_v1"],
        omitted_domains: [
          "parent_graph",
          "fork_lineage",
          "attachments",
          "metadataExtra",
          "sessionFiles",
          "compareState",
          "canvas_revisions"
        ],
        lossy_fields: ["branch_tree", "images", "citations", "canvas"]
      },
      messages: exportedMessages
    }
  } catch (error) {
    console.error("Error getting conversation data:", error)
    return null
  }
}

/**
 * Build a complete declared-fidelity Full Graph Backup for one conversation (C13).
 */
export async function buildFullGraphConversationBackup(
  historyId: string
): Promise<FullGraphConversationBackup | null> {
  const history = await db.chatHistories?.get(historyId)
  if (!history) return null

  const rawMessages = await db.messages
    .where("history_id")
    .equals(historyId)
    .toArray()

  const strippedDomains = new Set<string>()
  const messages: FullGraphExportedMessage[] = rawMessages
    .slice()
    .sort(
      (a, b) =>
        (a.createdAt || 0) - (b.createdAt || 0) ||
        String(a.id ?? "").localeCompare(String(b.id ?? ""))
    )
    .map((msg: Message) => {
      const cleanedExtra = stripProviderContinuationForFork(msg.metadataExtra)
      if (
        msg.metadataExtra &&
        "provider_continuation_v1" in msg.metadataExtra
      ) {
        strippedDomains.add("provider_continuation_v1")
      }
      return {
        id: msg.id,
        parent_message_id: msg.parent_message_id ?? null,
        depth: msg.depth,
        role: msg.role,
        content: msg.content,
        timestamp: msg.createdAt
          ? new Date(msg.createdAt).toISOString()
          : new Date().toISOString(),
        name: msg.name,
        modelId: msg.modelId,
        modelName: msg.modelName,
        images: msg.images ?? (msg.image ? [msg.image] : undefined),
        sources: msg.sources,
        generationInfo: msg.generationInfo,
        metadataExtra: cleanedExtra,
        messageType: msg.messageType,
        clusterId: msg.clusterId,
        serverMessageId: msg.serverMessageId ?? null
      }
    })

  const sessionFiles =
    typeof db.sessionFiles?.where === "function"
      ? await db.sessionFiles.where("sessionId").equals(historyId).toArray()
      : []
  const compareState =
    typeof db.compareStates?.get === "function"
      ? (await db.compareStates.get(historyId)) ?? null
      : null
  const canvasDocuments =
    typeof db.chatCanvasDocuments?.where === "function"
      ? await db.chatCanvasDocuments
          .where("conversationKey")
          .equals(historyId)
          .toArray()
      : []
  const canvasDocIds = new Set(
    canvasDocuments
      .map((doc) => (doc as { id?: string }).id)
      .filter((id): id is string => typeof id === "string")
  )
  const canvasRevisions =
    canvasDocIds.size > 0 && typeof db.chatCanvasRevisions?.toArray === "function"
      ? (await db.chatCanvasRevisions.toArray()).filter((rev) =>
          canvasDocIds.has((rev as { documentId?: string }).documentId ?? "")
        )
      : []
  const messageIds = new Set(messages.map((m) => m.id))
  const canvasAnnotations =
    typeof db.chatReviewAnnotations?.toArray === "function"
      ? (await db.chatReviewAnnotations.toArray()).filter((row) => {
          if (!row || typeof row !== "object") return false
          const rec = row as Record<string, unknown>
          return (
            rec.targetKey === historyId ||
            rec.conversationKey === historyId ||
            (typeof rec.documentId === "string" &&
              canvasDocIds.has(rec.documentId)) ||
            (typeof rec.messageId === "string" && messageIds.has(rec.messageId))
          )
        })
      : []

  const title = history.title || "Untitled Conversation"
  const content_hash = await computeStableHashHex([
    title,
    messages.map((m) => [m.id, m.parent_message_id, m.role, m.content])
  ])

  const histRecord = history as unknown as Record<string, unknown>
  return {
    export_kind: "full_graph_backup_v1",
    schema_version: 2,
    id: historyId,
    root_id:
      typeof histRecord.root_id === "string" ? histRecord.root_id : historyId,
    parent_conversation_id:
      typeof histRecord.parent_conversation_id === "string"
        ? histRecord.parent_conversation_id
        : null,
    forked_from_message_id:
      typeof histRecord.forked_from_message_id === "string"
        ? histRecord.forked_from_message_id
        : null,
    server_chat_id:
      typeof histRecord.server_chat_id === "string"
        ? histRecord.server_chat_id
        : null,
    title,
    createdAt: history.createdAt
      ? new Date(history.createdAt).toISOString()
      : new Date().toISOString(),
    model: history.model_id || undefined,
    content_hash,
    fidelity_manifest: {
      export_kind: "full_graph_backup_v1",
      schema_version: 2,
      included_domains: [
        "messages",
        "parent_graph",
        "fork_lineage",
        "images",
        "sources",
        "metadataExtra",
        "sessionFiles",
        "compareState",
        "canvasDocuments",
        "canvasRevisions",
        "canvasAnnotations"
      ],
      stripped_domains: Array.from(strippedDomains),
      omitted_domains: ["ephemeral_live_streams", "local_credentials"],
      lossy_fields: []
    },
    messages,
    sessionFiles,
    compareState,
    canvasDocuments,
    canvasRevisions,
    canvasAnnotations
  }
}

/**
 * Export full conversation graph, lineage, attachments, and Canvas sidecars (Full Graph Backup).
 */
export async function exportFullGraphBackup(
  historyId: string
): Promise<boolean> {
  const backup = await buildFullGraphConversationBackup(historyId)
  if (!backup) return false
  const json = JSON.stringify(backup, null, 2)
  const filename = `${sanitizeFilename(backup.title)}_full_graph_${Date.now()}.json`
  downloadFile(json, filename, "application/json")
  return true
}

async function exportLocalChat(
  historyId: string,
  format: TranscriptFormat,
  isCurrent: () => boolean = () => true
): Promise<boolean> {
  if (!isCurrent()) return false
  const data = await getConversationData(historyId)
  if (!data || !isCurrent()) return false
  downloadTranscript(data, format)
  return true
}

export const exportToJSON = (historyId: string, isCurrent?: () => boolean): Promise<boolean> =>
  exportLocalChat(historyId, "json", isCurrent)

export const exportToMarkdown = (historyId: string, isCurrent?: () => boolean): Promise<boolean> =>
  exportLocalChat(historyId, "markdown", isCurrent)

export async function exportTabToJSON(
  historyId: string | null,
  isCurrent?: () => boolean
): Promise<boolean> {
  if (!historyId) {
    console.warn("No historyId provided for export")
    return false
  }
  return exportToJSON(historyId, isCurrent)
}

export async function exportTabToMarkdown(
  historyId: string | null,
  isCurrent?: () => boolean
): Promise<boolean> {
  if (!historyId) {
    console.warn("No historyId provided for export")
    return false
  }
  return exportToMarkdown(historyId, isCurrent)
}
