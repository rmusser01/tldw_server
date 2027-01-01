import { importChatHistory, importPrompts } from "@/db"
import {
  exportChatHistory,
  exportModels,
  exportNicknames,
  exportOAIConfigs,
  exportPrompts,
  importChatHistoryV2,
  importModelsV2,
  importNicknamesV2,
  importPromptsV2
} from "@/db/dexie/helpers"
import { db } from "@/db/dexie/schema"
import { pageAssistDatabase } from "@/db/dexie/chat"
import type { SessionFiles } from "@/db/dexie/types"
import { capturePromptOwnerScope } from "@/services/prompt-local-owner"
import { stripProviderContinuationForFork } from "@/utils/retained-thinking"

export type FullGraphConflictPolicy =
  | "duplicate_rename"
  | "skip"
  | "overwrite"
  | "reject"

export interface FullGraphBackupFidelityManifest {
  export_kind: "full_graph_backup_v1"
  schema_version: 2
  included_domains: string[]
  stripped_domains: string[]
  omitted_domains: string[]
  lossy_fields: string[]
}

export interface FullGraphImportReport {
  imported: boolean
  warnings: string[]
  divergentIds: string[]
  skippedIds: string[]
  renamedIds: Record<string, string>
}

const KNOWN_BACKUP_TOP_KEYS = new Set([
  "export_kind",
  "schema_version",
  "fidelity_manifest",
  "chat",
  "prompts",
  "oaiConfigs",
  "nicknames",
  "models",
  "sessionFiles",
  "compareStates",
  "chatToolStates",
  "canvasDocuments",
  "canvasRevisions",
  "canvasAnnotations"
])

const extractChatEntryMeta = (
  entry: Record<string, unknown>
): { id: string | null; title: string; isWrapped: boolean } => {
  const history =
    entry.history && typeof entry.history === "object"
      ? (entry.history as Record<string, unknown>)
      : null
  const rawId = history?.id ?? entry.id
  const rawTitle = history?.title ?? entry.title
  return {
    id: typeof rawId === "string" && rawId.trim() ? rawId : null,
    title: typeof rawTitle === "string" ? rawTitle : "",
    isWrapped: Boolean(history)
  }
}

const coerceNumericTimestamp = (value: unknown): number => {
  if (typeof value === "number" && Number.isFinite(value)) return value
  if (typeof value === "string" && value.trim().length > 0) {
    const parsed = Date.parse(value)
    if (Number.isFinite(parsed)) return parsed
  }
  return 0
}

const sortMessagesDeterministically = (msgs: unknown[]): Record<string, unknown>[] =>
  msgs
    .map((m) => (m && typeof m === "object" ? (m as Record<string, unknown>) : {}))
    .sort((left, right) => {
      const leftTs = coerceNumericTimestamp(left.createdAt ?? left.timestamp)
      const rightTs = coerceNumericTimestamp(right.createdAt ?? right.timestamp)
      if (leftTs !== rightTs) return leftTs - rightTs
      return String(left.id ?? "").localeCompare(String(right.id ?? ""))
    })

const hashChatEntry = (entry: Record<string, unknown>): string => {
  const { title } = extractChatEntryMeta(entry)
  const msgs = Array.isArray(entry.messages)
    ? sortMessagesDeterministically(entry.messages)
    : []
  const compact = msgs.map((row) => {
    const images = Array.isArray(row.images)
      ? row.images
      : typeof row.image === "string" && row.image
        ? [row.image]
        : []
    const extra =
      row.metadataExtra && typeof row.metadataExtra === "object"
        ? stripProviderContinuationForFork(
            row.metadataExtra as Record<string, unknown>
          )
        : undefined
    return JSON.stringify([
      String(row.id ?? ""),
      String(row.parent_message_id ?? ""),
      String(row.role ?? ""),
      String(row.content ?? ""),
      images,
      extra ?? null
    ])
  })
  return `${title}::${compact.join("\n")}`
}

const normalizeChatImportEntry = (
  entry: Record<string, unknown>
): Record<string, unknown> => {
  if (entry.history && typeof entry.history === "object") {
    return entry
  }
  const id = typeof entry.id === "string" ? entry.id : ""
  const title = typeof entry.title === "string" ? entry.title : "Untitled Conversation"
  const rawCreatedAt = entry.createdAt
  const createdAt =
    typeof rawCreatedAt === "number" && Number.isFinite(rawCreatedAt)
      ? rawCreatedAt
      : coerceNumericTimestamp(rawCreatedAt) || Date.now()
  const {
    messages,
    sessionFiles,
    export_kind: _exportKind,
    schema_version: _schemaVersion,
    fidelity_manifest: _manifest,
    content_hash: _contentHash,
    compareState: _compareState,
    canvasDocuments: _canvasDocuments,
    canvasRevisions: _canvasRevisions,
    canvasAnnotations: _canvasAnnotations,
    ...restHistoryFields
  } = entry
  const history: Record<string, unknown> = {
    ...restHistoryFields,
    id,
    title,
    is_rag: Boolean(entry.is_rag),
    is_wip: Boolean(entry.is_wip),
    createdAt
  }
  if (
    typeof history.model_id !== "string" &&
    typeof entry.model === "string" &&
    entry.model.trim().length > 0
  ) {
    history.model_id = entry.model
  }
  const normalizedMessages = Array.isArray(messages)
    ? messages.map((rawMsg) => {
        if (!rawMsg || typeof rawMsg !== "object") return rawMsg
        const m = { ...(rawMsg as Record<string, unknown>) }
        if (typeof m.history_id !== "string" || !m.history_id) {
          m.history_id = id
        }
        if (typeof m.createdAt !== "number" || !Number.isFinite(m.createdAt)) {
          m.createdAt = coerceNumericTimestamp(m.timestamp) || createdAt
        }
        return m
      })
    : []
  return {
    history,
    messages: normalizedMessages,
    ...(sessionFiles !== undefined ? { sessionFiles } : {})
  }
}

const safeToArray = async (table: unknown): Promise<unknown[]> => {
  if (
    table &&
    typeof (table as { toArray?: () => Promise<unknown[]> }).toArray ===
      "function"
  ) {
    return (table as { toArray: () => Promise<unknown[]> }).toArray()
  }
  return []
}

const sanitizeChatForBackup = (chat: unknown[]): {
  sanitized: unknown[]
  strippedContinuation: boolean
} => {
  let strippedContinuation = false
  const sanitized = chat.map((entry) => {
    if (!entry || typeof entry !== "object") return entry
    const rec = { ...(entry as Record<string, unknown>) }
    if (Array.isArray(rec.messages)) {
      rec.messages = rec.messages.map((rawMsg) => {
        if (!rawMsg || typeof rawMsg !== "object") return rawMsg
        const msg = { ...(rawMsg as Record<string, unknown>) }
        if (msg.metadataExtra && typeof msg.metadataExtra === "object") {
          const extra = msg.metadataExtra as Record<string, unknown>
          if ("provider_continuation_v1" in extra) {
            strippedContinuation = true
          }
          msg.metadataExtra = stripProviderContinuationForFork(extra)
        }
        return msg
      })
    }
    return rec
  })
  return { sanitized, strippedContinuation }
}

const matchesOwnerOrUnscoped = (
  record: Record<string, unknown>,
  ownerId: string
): boolean => {
  const rowOwner = record.ownerId ?? record.owner_id
  if (typeof rowOwner === "string" && rowOwner.trim().length > 0) {
    return rowOwner === ownerId
  }
  return true
}

export const buildFullGraphBackupBundle = async (ownerId: string) => {
  const rawChat = await exportChatHistory()
  const prompts = await exportPrompts(ownerId)
  const oaiConfigs = await exportOAIConfigs()
  const nicknames = await exportNicknames()
  const models = await exportModels()

  const { sanitized: chat, strippedContinuation } = sanitizeChatForBackup(
    Array.isArray(rawChat) ? rawChat : []
  )

  const exportedChatIds = new Set<string>()
  const exportedMessageIds = new Set<string>()
  for (const item of chat) {
    if (!item || typeof item !== "object") continue
    const rec = item as Record<string, unknown>
    const { id } = extractChatEntryMeta(rec)
    if (id) exportedChatIds.add(id)
    if (Array.isArray(rec.messages)) {
      for (const m of rec.messages) {
        if (m && typeof m === "object") {
          const mid = (m as Record<string, unknown>).id
          if (typeof mid === "string" && mid) exportedMessageIds.add(mid)
        }
      }
    }
  }

  // Scope sidecars strictly to the active owner and exported conversation graph
  // so records from prior accounts in a shared browser profile never leak into backups.
  const allSessionFiles = await safeToArray(db.sessionFiles)
  const sessionFiles = allSessionFiles.filter((row) => {
    if (!row || typeof row !== "object") return false
    const rec = row as Record<string, unknown>
    return (
      matchesOwnerOrUnscoped(rec, ownerId) &&
      typeof rec.sessionId === "string" &&
      exportedChatIds.has(rec.sessionId)
    )
  })

  const allCompareStates = await safeToArray(db.compareStates)
  const compareStates = allCompareStates.filter((row) => {
    if (!row || typeof row !== "object") return false
    const rec = row as Record<string, unknown>
    const cid = rec.history_id ?? rec.id
    return (
      matchesOwnerOrUnscoped(rec, ownerId) &&
      typeof cid === "string" &&
      exportedChatIds.has(cid)
    )
  })

  const allChatToolStates = await safeToArray(db.chatToolStates)
  const chatToolStates = allChatToolStates.filter((row) => {
    if (!row || typeof row !== "object") return false
    const rec = row as Record<string, unknown>
    return typeof rec.history_id === "string" && exportedChatIds.has(rec.history_id)
  })

  const allCanvasDocuments = await safeToArray(db.chatCanvasDocuments)
  const canvasDocuments = allCanvasDocuments.filter((row) => {
    if (!row || typeof row !== "object") return false
    const rec = row as Record<string, unknown>
    return (
      matchesOwnerOrUnscoped(rec, ownerId) &&
      typeof rec.conversationKey === "string" &&
      exportedChatIds.has(rec.conversationKey)
    )
  })
  const exportedDocIds = new Set(
    canvasDocuments
      .map((doc) => (doc as Record<string, unknown>).id)
      .filter((id): id is string => typeof id === "string")
  )

  const allCanvasRevisions = await safeToArray(db.chatCanvasRevisions)
  const canvasRevisions = allCanvasRevisions.filter((row) => {
    if (!row || typeof row !== "object") return false
    const rec = row as Record<string, unknown>
    return (
      matchesOwnerOrUnscoped(rec, ownerId) &&
      typeof rec.documentId === "string" &&
      exportedDocIds.has(rec.documentId)
    )
  })

  const allCanvasAnnotations = await safeToArray(db.chatReviewAnnotations)
  const canvasAnnotations = allCanvasAnnotations.filter((row) => {
    if (!row || typeof row !== "object") return false
    const rec = row as Record<string, unknown>
    if (!matchesOwnerOrUnscoped(rec, ownerId)) return false
    return (
      (typeof rec.targetKey === "string" && exportedChatIds.has(rec.targetKey)) ||
      (typeof rec.conversationKey === "string" &&
        exportedChatIds.has(rec.conversationKey)) ||
      (typeof rec.documentId === "string" &&
        exportedDocIds.has(rec.documentId)) ||
      (typeof rec.messageId === "string" &&
        exportedMessageIds.has(rec.messageId))
    )
  })

  const fidelity_manifest: FullGraphBackupFidelityManifest = {
    export_kind: "full_graph_backup_v1",
    schema_version: 2,
    included_domains: [
      "chat",
      "prompts",
      "nicknames",
      "models",
      "sessionFiles",
      "compareStates",
      "chatToolStates",
      "canvasDocuments",
      "canvasRevisions",
      "canvasAnnotations"
    ],
    stripped_domains: strippedContinuation ? ["provider_continuation_v1"] : [],
    omitted_domains: ["ephemeral_live_streams", "local_credentials"],
    lossy_fields: []
  }

  return {
    export_kind: "full_graph_backup_v1" as const,
    schema_version: 2 as const,
    fidelity_manifest,
    chat,
    prompts,
    oaiConfigs,
    nicknames,
    models,
    sessionFiles,
    compareStates,
    chatToolStates,
    canvasDocuments,
    canvasRevisions,
    canvasAnnotations
  }
}

export const exportPageAssistData = async () => {
  const ownerScope = await capturePromptOwnerScope()
  try {
    const data = await buildFullGraphBackupBundle(ownerScope.ownerId)
    ownerScope.assertCurrent()

    const dataStr = JSON.stringify(data, null, 2)

    const blob = new Blob([dataStr], { type: "application/json" })
    const url = URL.createObjectURL(blob)

    const a = document.createElement("a")
    a.href = url
    a.download = `page-assist-${new Date().toISOString()}.json`
    a.click()
    URL.revokeObjectURL(url)
  } finally {
    ownerScope.release()
  }
}

export const importFullGraphBackupBundle = async (
  data: Record<string, unknown>,
  options?: {
    conflictPolicy?: FullGraphConflictPolicy
    ownerScope?: Awaited<ReturnType<typeof capturePromptOwnerScope>>
  }
): Promise<FullGraphImportReport> => {
  const conflictPolicy: FullGraphConflictPolicy =
    options?.conflictPolicy ?? "duplicate_rename"
  const warnings: string[] = []
  const divergentIds: string[] = []
  const skippedIds: string[] = []
  const renamedIds: Record<string, string> = {}
  const renamedMsgIdsByConv = new Map<string, Map<string, string>>()

  const unknownTopKeys = Object.keys(data).filter(
    (k) => !KNOWN_BACKUP_TOP_KEYS.has(k)
  )
  if (unknownTopKeys.length > 0) {
    warnings.push(
      `Unsupported backup domains skipped: ${unknownTopKeys.join(", ")}`
    )
  }
  const fidelity = data.fidelity_manifest as
    | Partial<FullGraphBackupFidelityManifest>
    | undefined
  if (Array.isArray(fidelity?.lossy_fields) && fidelity.lossy_fields.length > 0) {
    warnings.push(
      `Backup declares lossy fields: ${fidelity.lossy_fields.join(", ")}`
    )
  }

  const tables = [
    db.chatHistories,
    db.messages,
    db.compareStates,
    db.chatToolStates,
    db.searchTokens,
    db.prompts,
    db.sessionFiles,
    db.modelNickname,
    db.customModels,
    db.chatCanvasDocuments,
    db.chatCanvasRevisions,
    db.chatReviewAnnotations
  ].filter(Boolean)

  await db.transaction("rw", tables, async () => {
    options?.ownerScope?.assertCurrent()

    const skippedSet = new Set<string>()

    if (data?.chat && Array.isArray(data.chat)) {
      const normalChat: unknown[] = []
      const overwriteChat: unknown[] = []
      const embeddedSessionFiles: SessionFiles[] = []
      const canInspectExisting =
        typeof db.chatHistories?.get === "function" &&
        typeof db.messages?.where === "function"

      for (const rawEntry of data.chat) {
        if (!rawEntry || typeof rawEntry !== "object") continue
        const entry = { ...(rawEntry as Record<string, unknown>) }
        const { id, title, isWrapped } = extractChatEntryMeta(entry)
        let isOverwriteEntry = false

        if (id && canInspectExisting) {
          const existingHist = await db.chatHistories.get(id)
          if (existingHist) {
            const existingMsgs = await db.messages
              .where("history_id")
              .equals(id)
              .toArray()
            const existingSig = hashChatEntry({
              title: existingHist.title,
              messages: existingMsgs
            })
            const incomingSig = hashChatEntry(entry)
            if (existingSig !== incomingSig) {
              divergentIds.push(id)
              if (conflictPolicy === "reject") {
                throw new Error(
                  `Divergent content for canonical conversation ID ${id}`
                )
              }
              if (conflictPolicy === "skip") {
                skippedIds.push(id)
                skippedSet.add(id)
                warnings.push(
                  `Skipped divergent canonical conversation ID ${id}.`
                )
                continue
              }
              if (conflictPolicy === "overwrite") {
                isOverwriteEntry = true
              } else if (conflictPolicy === "duplicate_rename") {
                const suffix = `imported_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`
                const newId = `${id}__${suffix}`
                renamedIds[id] = newId
                const newTitle = `${title || "Untitled"} (Imported Copy)`
                if (isWrapped && entry.history && typeof entry.history === "object") {
                  entry.history = {
                    ...(entry.history as Record<string, unknown>),
                    id: newId,
                    title: newTitle
                  }
                } else {
                  entry.id = newId
                  entry.title = newTitle
                }
                if (Array.isArray(entry.messages)) {
                  // Deterministically remap every message ID and parent_message_id so
                  // duplicated branches never collide with existing Dexie message keys.
                  const msgMap = new Map<string, string>()
                  for (const rawMsg of entry.messages) {
                    if (!rawMsg || typeof rawMsg !== "object") continue
                    const oldMsgId = (rawMsg as Record<string, unknown>).id
                    if (typeof oldMsgId === "string" && oldMsgId) {
                      msgMap.set(oldMsgId, `${oldMsgId}__${suffix}`)
                    }
                  }
                  renamedMsgIdsByConv.set(id, msgMap)
                  entry.messages = entry.messages.map((rawMsg) => {
                    if (!rawMsg || typeof rawMsg !== "object") return rawMsg
                    const m = { ...(rawMsg as Record<string, unknown>) }
                    if (typeof m.id === "string" && msgMap.has(m.id)) {
                      m.id = msgMap.get(m.id)
                    }
                    if (
                      typeof m.parent_message_id === "string" &&
                      msgMap.has(m.parent_message_id)
                    ) {
                      m.parent_message_id = msgMap.get(m.parent_message_id)
                    }
                    m.history_id = newId
                    return m
                  })
                }
                if (
                  entry.sessionFiles &&
                  typeof entry.sessionFiles === "object"
                ) {
                  entry.sessionFiles = {
                    ...(entry.sessionFiles as Record<string, unknown>),
                    sessionId: newId
                  }
                }
                warnings.push(
                  `Divergent canonical conversation ID ${id} preserved as duplicate ${newId}.`
                )
              }
            } else if (conflictPolicy === "skip") {
              skippedIds.push(id)
              skippedSet.add(id)
              continue
            }
          }
        }

        // Preserve origin/dev embedded item.sessionFiles validation & import
        const embeddedSf = entry.sessionFiles as SessionFiles | null | undefined
        if (embeddedSf != null) {
          const effectiveId = extractChatEntryMeta(entry).id
          if (
            typeof effectiveId !== "string" ||
            embeddedSf.sessionId !== effectiveId ||
            !Array.isArray(embeddedSf.files) ||
            typeof embeddedSf.retrievalEnabled !== "boolean"
          ) {
            throw new Error("Invalid attachment record for this conversation")
          }
          embeddedSessionFiles.push(embeddedSf)
        }

        const normalizedEntry = normalizeChatImportEntry(entry)
        if (isOverwriteEntry) {
          overwriteChat.push(normalizedEntry)
        } else {
          normalChat.push(normalizedEntry)
        }
      }

      if (normalChat.length > 0 || (overwriteChat.length === 0 && data.chat.length === 0)) {
        await importChatHistoryV2(normalChat as never, {})
      }
      if (overwriteChat.length > 0) {
        // Delete pre-existing local messages and search tokens for overwritten
        // conversations inside the same transaction so stale local messages are
        // never left orphaned alongside the incoming replacement messages.
        const overwriteIds = new Set<string>()
        for (const item of overwriteChat) {
          const cid = extractChatEntryMeta(item as Record<string, unknown>).id
          if (cid) overwriteIds.add(cid)
        }
        if (overwriteIds.size > 0 && typeof db.messages?.where === "function") {
          for (const cid of overwriteIds) {
            const query = db.messages.where("history_id").equals(cid)
            if (typeof query.delete === "function") {
              await query.delete()
            } else if (
              typeof query.toArray === "function" &&
              typeof db.messages.delete === "function"
            ) {
              const staleRows = await query.toArray()
              for (const stale of staleRows) {
                await db.messages.delete(stale.id)
              }
            }
          }
        }
        if (
          overwriteIds.size > 0 &&
          typeof db.searchTokens?.filter === "function"
        ) {
          await db.searchTokens
            .filter((row) => overwriteIds.has(row.history_id))
            .delete()
        }
        await importChatHistoryV2(overwriteChat as never, {
          replaceExisting: true
        })
      }
      if (
        embeddedSessionFiles.length > 0 &&
        typeof pageAssistDatabase?.importSessionFilesV2 === "function"
      ) {
        await pageAssistDatabase.importSessionFilesV2(embeddedSessionFiles)
      }
    }

    if (data?.prompts && Array.isArray(data.prompts)) {
      options?.ownerScope?.assertCurrent()
      await importPromptsV2(
        data.prompts as never,
        options?.ownerScope ? { ownerScope: options.ownerScope } : {}
      )
    }

    if (data?.nicknames && Array.isArray(data.nicknames)) {
      await importNicknamesV2(data.nicknames as never, {})
    }

    if (data?.models && Array.isArray(data.models)) {
      await importModelsV2(data.models as never, {})
    }

    // Apply conflict policy & ID remapping to all sidecar tables so skipped/rejected
    // conversations never overwrite local sidecars and duplicated conversations keep
    // their own remapped sidecar graphs.
    if (
      Array.isArray(data.sessionFiles) &&
      typeof db.sessionFiles?.bulkPut === "function"
    ) {
      const toPut: Record<string, unknown>[] = []
      for (const raw of data.sessionFiles) {
        if (!raw || typeof raw !== "object") continue
        const rec = { ...(raw as Record<string, unknown>) }
        const sid = typeof rec.sessionId === "string" ? rec.sessionId : null
        if (sid && skippedSet.has(sid)) continue
        if (sid && renamedIds[sid]) {
          rec.sessionId = renamedIds[sid]
        }
        toPut.push(rec)
      }
      if (toPut.length > 0) {
        await db.sessionFiles.bulkPut(toPut as never)
      }
    }

    if (
      Array.isArray(data.compareStates) &&
      typeof db.compareStates?.bulkPut === "function"
    ) {
      const toPut: Record<string, unknown>[] = []
      for (const raw of data.compareStates) {
        if (!raw || typeof raw !== "object") continue
        const rec = { ...(raw as Record<string, unknown>) }
        const hid = typeof rec.history_id === "string" ? rec.history_id : null
        if (hid && skippedSet.has(hid)) continue
        if (hid && renamedIds[hid]) {
          rec.history_id = renamedIds[hid]
        }
        toPut.push(rec)
      }
      if (toPut.length > 0) {
        await db.compareStates.bulkPut(toPut as never)
      }
    }

    if (
      Array.isArray(data.chatToolStates) &&
      typeof db.chatToolStates?.bulkPut === "function"
    ) {
      const toPut: Record<string, unknown>[] = []
      for (const raw of data.chatToolStates) {
        if (!raw || typeof raw !== "object") continue
        const rec = { ...(raw as Record<string, unknown>) }
        const hid = typeof rec.history_id === "string" ? rec.history_id : null
        if (!hid || skippedSet.has(hid)) continue
        if (renamedIds[hid]) rec.history_id = renamedIds[hid]
        toPut.push(rec)
      }
      if (toPut.length > 0) {
        await db.chatToolStates.bulkPut(toPut as never)
      }
    }

    const renamedDocIds = new Map<string, string>()
    const skippedDocIds = new Set<string>()
    if (
      Array.isArray(data.canvasDocuments) &&
      typeof db.chatCanvasDocuments?.bulkPut === "function"
    ) {
      const toPut: Record<string, unknown>[] = []
      for (const raw of data.canvasDocuments) {
        if (!raw || typeof raw !== "object") continue
        const rec = { ...(raw as Record<string, unknown>) }
        const ckey =
          typeof rec.conversationKey === "string" ? rec.conversationKey : null
        const docId = typeof rec.id === "string" ? rec.id : null
        if (ckey && skippedSet.has(ckey)) {
          if (docId) skippedDocIds.add(docId)
          continue
        }
        if (ckey && renamedIds[ckey]) {
          const newConvKey = renamedIds[ckey]
          const suffix = newConvKey.slice(ckey.length + 2)
          rec.conversationKey = newConvKey
          if (docId) {
            const newDocId = `${docId}__${suffix}`
            renamedDocIds.set(docId, newDocId)
            rec.id = newDocId
          }
          if (typeof rec.activeRevisionId === "string") {
            rec.activeRevisionId = `${rec.activeRevisionId}__${suffix}`
          }
          if (typeof rec.pinnedRevisionId === "string") {
            rec.pinnedRevisionId = `${rec.pinnedRevisionId}__${suffix}`
          }
        }
        toPut.push(rec)
      }
      if (toPut.length > 0) {
        await db.chatCanvasDocuments.bulkPut(toPut as never)
      }
    }

    if (
      Array.isArray(data.canvasRevisions) &&
      typeof db.chatCanvasRevisions?.bulkPut === "function"
    ) {
      const toPut: Record<string, unknown>[] = []
      for (const raw of data.canvasRevisions) {
        if (!raw || typeof raw !== "object") continue
        const rec = { ...(raw as Record<string, unknown>) }
        const docId = typeof rec.documentId === "string" ? rec.documentId : null
        if (docId && skippedDocIds.has(docId)) continue
        if (docId && renamedDocIds.has(docId)) {
          const newDocId = renamedDocIds.get(docId)!
          const suffix = newDocId.slice(docId.length + 2)
          rec.documentId = newDocId
          if (typeof rec.id === "string") {
            rec.id = `${rec.id}__${suffix}`
          }
          if (typeof rec.parentRevisionId === "string") {
            rec.parentRevisionId = `${rec.parentRevisionId}__${suffix}`
          }
        }
        toPut.push(rec)
      }
      if (toPut.length > 0) {
        await db.chatCanvasRevisions.bulkPut(toPut as never)
      }
    }

    if (
      Array.isArray(data.canvasAnnotations) &&
      typeof db.chatReviewAnnotations?.bulkPut === "function"
    ) {
      const toPut: Record<string, unknown>[] = []
      for (const raw of data.canvasAnnotations) {
        if (!raw || typeof raw !== "object") continue
        const rec = { ...(raw as Record<string, unknown>) }
        const ckey =
          typeof rec.targetKey === "string"
            ? rec.targetKey
            : typeof rec.conversationKey === "string"
              ? rec.conversationKey
              : null
        const docId = typeof rec.documentId === "string" ? rec.documentId : null
        if (ckey && skippedSet.has(ckey)) continue
        if (docId && skippedDocIds.has(docId)) continue
        if (ckey && renamedIds[ckey]) {
          const newConvKey = renamedIds[ckey]
          const suffix = newConvKey.slice(ckey.length + 2)
          if (typeof rec.targetKey === "string") {
            rec.targetKey = newConvKey
          }
          if (typeof rec.conversationKey === "string") {
            rec.conversationKey = newConvKey
          }
          if (typeof rec.id === "string") {
            rec.id = `${rec.id}__${suffix}`
          }
          if (docId && renamedDocIds.has(docId)) {
            rec.documentId = renamedDocIds.get(docId)
          }
          if (typeof rec.revisionId === "string") {
            rec.revisionId = `${rec.revisionId}__${suffix}`
          }
          const msgMap = renamedMsgIdsByConv.get(ckey)
          if (typeof rec.messageId === "string" && msgMap?.has(rec.messageId)) {
            rec.messageId = msgMap.get(rec.messageId)
          }
        } else if (docId && renamedDocIds.has(docId)) {
          const newDocId = renamedDocIds.get(docId)!
          const suffix = newDocId.slice(docId.length + 2)
          rec.documentId = newDocId
          if (typeof rec.id === "string") {
            rec.id = `${rec.id}__${suffix}`
          }
          if (typeof rec.revisionId === "string") {
            rec.revisionId = `${rec.revisionId}__${suffix}`
          }
        }
        toPut.push(rec)
      }
      if (toPut.length > 0) {
        await db.chatReviewAnnotations.bulkPut(toPut as never)
      }
    }

    options?.ownerScope?.assertCurrent()

    if (
      data?.oaiConfigs &&
      Array.isArray(data.oaiConfigs) &&
      data.oaiConfigs.length > 0
    ) {
      console.info(
        "[import] Skipping legacy oaiConfigs – extension now uses tldw_server"
      )
    }
  })

  return {
    imported: true,
    warnings,
    divergentIds,
    skippedIds,
    renamedIds
  }
}

export const importPageAssistData = async (
  file: File,
  options?: { conflictPolicy?: FullGraphConflictPolicy }
) => {
  const ownerScope = await capturePromptOwnerScope()
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = async () => {
      try {
        ownerScope.assertCurrent()
        const data = JSON.parse(reader.result as string)
        await importFullGraphBackupBundle(data, {
          conflictPolicy: options?.conflictPolicy,
          ownerScope
        })
        resolve(true)
      } catch (e) {
        console.error(e)
        reject(e)
      } finally {
        ownerScope.release()
      }
    }

    reader.onerror = () => {
      ownerScope.release()
      reject(reader.error)
    }
    reader.readAsText(file)
  })
}

// @deprecated don't use this
export const importPageAssistDataOld = async (file: File) => {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = async () => {
      try {
        const data = JSON.parse(reader.result as string)

        if (data?.chat) {
          await importChatHistory(data.chat)
        }

        if (data?.prompts) {
          await importPrompts(data.prompts)
        }

        resolve(true)
      } catch (e) {
        console.error(e)
        reject(e)
      }
    }

    reader.onerror = () => reject(reader.error)
    reader.readAsText(file)
  })
}
