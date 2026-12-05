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
  "canvasDocuments",
  "canvasRevisions",
  "canvasAnnotations"
])

const hashChatEntry = (entry: Record<string, unknown>): string => {
  const title = String(entry.title ?? "")
  const msgs = Array.isArray(entry.messages) ? entry.messages : []
  const compact = msgs.map((m) => {
    const row = m as Record<string, unknown>
    return `${String(row.id ?? "")}|${String(row.parent_message_id ?? "")}|${String(row.role ?? "")}|${String(row.content ?? "")}`
  })
  return `${title}::${compact.join("\n")}`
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

export const buildFullGraphBackupBundle = async (ownerId: string) => {
  const rawChat = await exportChatHistory()
  const prompts = await exportPrompts(ownerId)
  const oaiConfigs = await exportOAIConfigs()
  const nicknames = await exportNicknames()
  const models = await exportModels()
  const sessionFiles = await safeToArray(db.sessionFiles)
  const compareStates = await safeToArray(db.compareStates)
  const canvasDocuments = await safeToArray(db.chatCanvasDocuments)
  const canvasRevisions = await safeToArray(db.chatCanvasRevisions)
  const canvasAnnotations = await safeToArray(db.chatReviewAnnotations)

  const { sanitized: chat, strippedContinuation } = sanitizeChatForBackup(
    Array.isArray(rawChat) ? rawChat : []
  )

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

    if (data?.chat && Array.isArray(data.chat)) {
      const incomingChat: unknown[] = []
      const canInspectExisting =
        typeof db.chatHistories?.get === "function" &&
        typeof db.messages?.where === "function"

      for (const rawEntry of data.chat) {
        if (!rawEntry || typeof rawEntry !== "object") continue
        const entry = { ...(rawEntry as Record<string, unknown>) }
        const id = typeof entry.id === "string" ? entry.id : null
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
                warnings.push(
                  `Skipped divergent canonical conversation ID ${id}.`
                )
                continue
              }
              if (conflictPolicy === "duplicate_rename") {
                const newId = `${id}__imported_${Date.now()}`
                renamedIds[id] = newId
                entry.id = newId
                entry.title = `${String(entry.title || "Untitled")} (Imported Copy)`
                if (Array.isArray(entry.messages)) {
                  entry.messages = entry.messages.map((m) =>
                    m && typeof m === "object"
                      ? { ...(m as Record<string, unknown>), history_id: newId }
                      : m
                  )
                }
                warnings.push(
                  `Divergent canonical conversation ID ${id} preserved as duplicate ${newId}.`
                )
              }
            }
          }
        }
        incomingChat.push(entry)
      }

      if (incomingChat.length > 0 || data.chat.length === 0) {
        await importChatHistoryV2(incomingChat as never, {})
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

    if (
      Array.isArray(data.sessionFiles) &&
      typeof db.sessionFiles?.bulkPut === "function"
    ) {
      await db.sessionFiles.bulkPut(data.sessionFiles as never)
    }
    if (
      Array.isArray(data.compareStates) &&
      typeof db.compareStates?.bulkPut === "function"
    ) {
      await db.compareStates.bulkPut(data.compareStates as never)
    }
    if (
      Array.isArray(data.canvasDocuments) &&
      typeof db.chatCanvasDocuments?.bulkPut === "function"
    ) {
      await db.chatCanvasDocuments.bulkPut(data.canvasDocuments as never)
    }
    if (
      Array.isArray(data.canvasRevisions) &&
      typeof db.chatCanvasRevisions?.bulkPut === "function"
    ) {
      await db.chatCanvasRevisions.bulkPut(data.canvasRevisions as never)
    }
    if (
      Array.isArray(data.canvasAnnotations) &&
      typeof db.chatReviewAnnotations?.bulkPut === "function"
    ) {
      await db.chatReviewAnnotations.bulkPut(data.canvasAnnotations as never)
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
