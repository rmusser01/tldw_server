import { generateID } from "@/utils/generate-id"
import type { HistoryOperationOptions, LocalHistoryOwnerV1 } from "./history-selection"
import { isPromptOwnedBy, resolvePromptOwnerId } from "@/services/prompt-local-owner"
import type { CapturedPromptOwnerScope } from "@/services/prompt-local-owner"
import { ensureLocalProfileId } from "./history-selection"
import { historyResultV1ToMessageSources } from "@/utils/history-durable-sources"
import { excludeLocalRagDiagnostics } from "@/utils/local-rag-diagnostic"
import { isLocalHistoryOwnerKey } from "@/utils/history-selection"
import { WORKSPACE_RAG_SOURCES_KEY, restoreWorkspaceRagSources } from "@/utils/workspace-rag-sources"
import { DOCUMENT_CHAT_SOURCES, restoreDocumentChatSources } from "@/utils/document-chat-citations"
import {
  type ChatHistory as ChatHistoryType,
  type Message as MessageType,
  type MessageVariant
} from "~/store/option"
import { ChatDocuments } from "@/models/ChatTypes"
import { normalizeChatRole } from "@/utils/normalize-chat-role"
import { isDatabaseClosedError } from "@/utils/ff-error"
import {
  type HistoryInfo,
  type CompareState,
  type ChatToolStateRecord,
  type MessageHistory,
  type Message,
  type Prompts,
  type UploadedFile,
  type SessionFiles,
  type Webshare,
  Prompt,
  LastUsedModelType,
  ModelNicknames,
  Models
} from "./types"
import { PageAssistDatabase } from "./chat"
import type { ServicePromptSnapshot } from "@/services/service-prompts"
import { serverChatMirrorOwnerKey } from "./server-chat-mirror"
import { db as chatDB } from "./schema"
import { indexMessagesSearchTokens } from "./search-tokens"
import {
  deletePromptByIdFB,
  getAllPromptsFB,
  getPromptByIdFB,
  restorePromptSnapshotFB,
  savePromptFB,
  updatePromptFB
} from ".."
import { ModelNickname } from "./nickname"
import { ModelDb } from "./models"
import { clearRecipePersistenceScoped, resolveRecipePersistenceOwnerView } from "@/services/recipe-persistence-uncertainty"

export { generateID }

// Chat History Functions
export const saveHistory = async (
  title: string,
  is_rag?: boolean,
  message_source?: "copilot" | "web-ui" | "branch" | "server",
  doc_id?: string,
  server_chat_id?: string,
  requestScope?: ServicePromptSnapshot["requestScope"],
  documentMediaUuid?: string
) => {
  const id = generateID()
  const createdAt = Date.now()
  const history: HistoryInfo = {
    id,
    title: title?.trim()?.length > 0 ? title : "Untitled Chat",
    createdAt,
    is_rag: is_rag || false,
    message_source,
    doc_id,
    ...(documentMediaUuid ? { document_media_uuid: documentMediaUuid } : {}),
    server_chat_id,
    ...(requestScope ? { server_scope_key: serverChatMirrorOwnerKey({ requestScope }) } : {})
  }
  const db = new PageAssistDatabase()
  // Only this internally constructed row may retain its captured account stamp.
  if (requestScope) await chatDB.chatHistories.add(history)
  else await db.addChatHistory(history)
  return history
}

export const getHistoryByServerChatId = async (serverChatId: string) => {
  const db = new PageAssistDatabase()
  return await db.getHistoryByServerChatId(serverChatId)
}

export const getHistoryByDocId = async (docId: string, requestScope: ServicePromptSnapshot["requestScope"]) => {
  return (await getAllHistoriesByDocId(docId, requestScope))[0] ?? null
}

export const getAllHistoriesByDocId = async (docId: string, requestScope: ServicePromptSnapshot["requestScope"]) => {
  const db = new PageAssistDatabase()
  const ownerKey = serverChatMirrorOwnerKey({ requestScope })
  const histories = await db.getAllHistoriesByDocId(docId)
  return histories.filter(history => history.server_scope_key === ownerKey)
    .sort((a, b) => b.createdAt - a.createdAt)
}
export const updateChatHistoryCreatedAt = async (history_id: string) => {
  const createdAt = Date.now()
  const db = new PageAssistDatabase()
  await db.updateChatHistoryCreatedAt(history_id, createdAt)
}

export const setHistoryServerChatId = async (
  historyId: string,
  serverChatId: string
) => {
  const db = new PageAssistDatabase()
  await db.setHistoryServerChatId(historyId, serverChatId)
}

export const updateMessage = async (
  history_id: string,
  message_id: string,
  content: string
) => {
  const db = new PageAssistDatabase()
  await db.updateMessage(history_id, message_id, content)
}

/** Attach a server acknowledgement to an existing owned user row without replacing its draft fields. */
export const acknowledgeSavedUserMessage = async (
  historyId: string,
  messageId: string,
  serverMessageId: string,
  expectedContent: string
) => {
  await chatDB.messages.where("id").equals(messageId).modify((row) => {
    if (row.history_id !== historyId || row.role !== "user" || row.content !== expectedContent) return
    if (row.serverMessageId && row.serverMessageId !== serverMessageId) {
      throw new Error("The saved user message changed. Reload the conversation before retrying.")
    }
    row.serverMessageId = serverMessageId
  })
}

export const updateMessageMedia = async (
  message_id: string,
  updates: { images?: string[]; generationInfo?: any }
) => {
  const db = new PageAssistDatabase()
  await db.updateMessageMedia(message_id, updates)
}

export const updateMessageDiscoSkillComment = async (
  message_id: string,
  discoSkillComment: Message["discoSkillComment"] | null
) => {
  const db = new PageAssistDatabase()
  await db.updateMessageDiscoSkillComment(message_id, discoSkillComment)
}

export const saveMessage = async ({
  id,
  content,
  history_id,
  name,
  role,
  images,
  source,
  discoSkillComment,
  generationInfo,
  metadataExtra,
  message_type,
  clusterId,
  modelId,
  modelImage,
  modelName,
  parent_message_id,
  reasoning_time_taken,
  time,
  documents,
  serverMessageId,
  createdAt: createdAtOverride
}: {
  id?: string
  history_id: string
  name: string
  role: string
  content: string
  images: string[]
  source?: any[]
  time?: number
  message_type?: string
  discoSkillComment?: Message["discoSkillComment"]
  clusterId?: string
  modelId?: string
  generationInfo?: any
  metadataExtra?: Record<string, unknown>
  reasoning_time_taken?: number
  modelName?: string
  modelImage?: string
  parent_message_id?: string | null
  documents?: ChatDocuments
  serverMessageId?: string | null
  createdAt?: number
}) => {
  const messageId = id ?? generateID()
  let createdAt =
    typeof createdAtOverride === "number"
      ? createdAtOverride
      : Date.now()
  if (typeof createdAtOverride !== "number" && time) {
    createdAt += time
  }
  const message: Message = {
    id: messageId,
    history_id,
    name,
    role,
    content,
    images,
    createdAt,
    sources: source,
    messageType: message_type,
    clusterId,
    modelId,
    generationInfo: generationInfo,
    metadataExtra,
    reasoning_time_taken,
    modelName,
    modelImage,
    parent_message_id: parent_message_id ?? null,
    documents,
    discoSkillComment,
    serverMessageId: serverMessageId ?? undefined
  }
  const db = new PageAssistDatabase()
  await db.addMessage(message)
  return message
}

export const getCompareState = async (
  history_id: string
): Promise<CompareState | null> => {
  const db = new PageAssistDatabase()
  return await db.getCompareState(history_id)
}

export const saveCompareState = async (state: CompareState) => {
  const db = new PageAssistDatabase()
  await db.setCompareState(state)
  return state
}

export const getChatToolState = async (
  historyId: string
): Promise<ChatToolStateRecord | undefined> => {
  const db = new PageAssistDatabase()
  return await db.getChatToolState(historyId)
}

export const saveChatToolState = async (record: ChatToolStateRecord) => {
  const db = new PageAssistDatabase()
  await db.setChatToolState(record)
}

/** A branch or fork starts with its source chat's values; the source's record is left alone. */
export const copyChatToolState = async (fromHistoryId: string, toHistoryId: string) => {
  const source = await getChatToolState(fromHistoryId)
  if (!source) return
  await saveChatToolState({ ...structuredClone(source), history_id: toHistoryId, updatedAt: Date.now() })
}

export const deleteCompareState = async (history_id: string) => {
  const db = new PageAssistDatabase()
  await db.deleteCompareState(history_id)
}

const shouldGroupVariants = (message: Message): boolean => {
  if (normalizeChatRole(message.role) !== "assistant") return false
  if (!message.parent_message_id) return false
  const messageType = message.messageType || ""
  if (messageType.startsWith("compare:")) return false
  if (message.clusterId) return false
  return true
}

const buildVariantFromHistory = (message: Message): MessageVariant => ({
  id: message.id,
  message: message.content,
  sources: message.sources ?? [],
  images: message.images ?? [],
  generationInfo: message.generationInfo,
  metadataExtra: message.metadataExtra as MessageVariant["metadataExtra"],
  reasoning_time_taken: message.reasoning_time_taken,
  createdAt: message.createdAt,
  serverMessageId: message.serverMessageId,
  serverMessageVersion: message.serverMessageVersion
})

const collapseVariantMessages = (messages: MessageHistory) => {
  const sorted = [...messages].sort((a, b) => a.createdAt - b.createdAt)
  const variantsByParent = new Map<string, Message[]>()
  const lastIdByParent = new Map<string, string>()

  for (const message of sorted) {
    if (!shouldGroupVariants(message)) continue
    const parentId = message.parent_message_id || ""
    const existing = variantsByParent.get(parentId) || []
    existing.push(message)
    variantsByParent.set(parentId, existing)
    lastIdByParent.set(parentId, message.id)
  }

  const collapsed = sorted.filter((message) => {
    if (!shouldGroupVariants(message)) return true
    const parentId = message.parent_message_id || ""
    return lastIdByParent.get(parentId) === message.id
  })

  return { collapsed, variantsByParent }
}

/** Explicit selection is already owner-ordered; never collapse or sort it. */
const selectedHistoryRows = (messages: MessageHistory, ids: readonly string[]) => {
  if (new Set(ids).size !== ids.length) throw new Error("duplicate_message_id")
  const byId = new Map(messages.map(message => [message.id, message]))
  return ids.map(id => {
    const row = byId.get(id)
    if (!row) throw new Error("stale_selection")
    return row
  })
}

export const formatToChatHistory = (
  messages: MessageHistory,
  selectedIds?: readonly string[]
): ChatHistoryType => {
  const collapsed = selectedIds === undefined
    ? collapseVariantMessages(messages).collapsed
    : selectedHistoryRows(messages, selectedIds)
  const eligibleIds = new Set(excludeLocalRagDiagnostics(formatToMessage(messages, selectedIds)).map(message => message.id))
  return collapsed.filter(message => eligibleIds.has(message.id)).map((message) => {
    return {
      content: message.content,
      role: normalizeChatRole(message.role),
      images: message.images
    }
  })
}

export const formatToMessage = (messages: MessageHistory, selectedIds?: readonly string[]): MessageType[] => {
  const legacy = selectedIds === undefined ? collapseVariantMessages(messages) : null
  const collapsed = legacy ? legacy.collapsed : selectedHistoryRows(messages, selectedIds!)
  const variantsByParent = legacy?.variantsByParent || new Map<string, Message[]>()
  if (!legacy) for (const row of messages) {
    if (!shouldGroupVariants(row)) continue
    const group = variantsByParent.get(row.parent_message_id!) || []
    group.push(row)
    variantsByParent.set(row.parent_message_id!, group)
  }
  return collapsed.map((message) => {
    const normalizedRole = normalizeChatRole(message.role)
    const metadataExtra =
      message?.metadataExtra as MessageType["metadataExtra"] | undefined
    const moodLabel =
      typeof metadataExtra?.mood_label === "string"
        ? metadataExtra.mood_label
        : undefined
    const mapped: MessageType = {
      isBot: normalizedRole === "assistant",
      message: message.content,
      name: message.name,
      role: normalizedRole,
      sources: message?.sources || [],
      images: message.images || [],
      messageType: message?.messageType,
      clusterId: message?.clusterId,
      modelId: message?.modelId,
      parentMessageId: message?.parent_message_id ?? null,
      generationInfo: message?.generationInfo,
      metadataExtra,
      moodLabel,
      reasoning_time_taken: message?.reasoning_time_taken,
      modelName: message?.modelName,
      modelImage: message?.modelImage,
      createdAt: message?.createdAt,
      id: message.id,
      serverMessageId: message.serverMessageId ?? undefined,
      serverMessageVersion: message.serverMessageVersion ?? undefined,
      documents: message?.documents,
      discoSkillComment: message?.discoSkillComment
    }
    if (shouldGroupVariants(message)) {
      const parentId = message.parent_message_id || ""
      const grouped = variantsByParent.get(parentId) || []
      if (grouped.length > 1) {
        const variants = grouped.map(buildVariantFromHistory)
        mapped.variants = variants
        mapped.activeVariantIndex = selectedIds === undefined ? variants.length - 1 : variants.findIndex(variant => variant.id === message.id)
      }
    }
    return mapped
  })
}

/** Display projection only. The original capture retains canonical provider roles/content. */
export const formatSelectedHistory = (capture: import("@/types/history-selection").HistorySelectionCaptureV1) => {
  const content = new Map(capture.selected_content.map(row => [row.id, row]))
  // A server-owned capture's node ids are its server message ids, which the server-backed
  // message actions (Save to Notes/Flashcards, feedback, pin) need. node.revision is a
  // digest, not the message version, so serverMessageVersion stays unset; callers fetch it.
  const ownerKey = capture.snapshot.owner_key
  const serverOwned = Boolean(ownerKey) && !isLocalHistoryOwnerKey(ownerKey)
  // Display legacy sender names without changing the canonical provider history.
  const displayRoles = new Map(capture.snapshot.nodes.map(node => {
    const declared = content.get(node.id)?.extra_metadata?.sender_role
    const role = typeof declared === "string" && ["user", "assistant", "system", "tool", "function"].includes(declared) ? declared : node.role
    const sender = role.trim().toLowerCase()
    const fallback = serverOwned && sender && !sender.startsWith("tool") ? "assistant" : "user"
    return [node.id, sender === "tool" || sender === "function" ? sender : normalizeChatRole(role, fallback)]
  }))
  const rows: MessageHistory = capture.rows.map(node => {
    const selected = content.get(node.id)
    if (!selected) throw new Error("selected_content_mismatch")
    const metadata = selected.extra_metadata || {}
    const local = (
      typeof ownerKey === "string" && isLocalHistoryOwnerKey(ownerKey)
        ? metadata.local_history || {}
        : {}
    ) as Partial<Message>

    return {
      ...local,
      ...(serverOwned ? { serverMessageId: node.id } : {}),
      id: node.id, history_id: capture.view.conversation_id,
      role: node.role, name: typeof metadata.sender_name === "string" ? metadata.sender_name : displayRoles.get(node.id) === "user" ? "You" : "Assistant",
      content: selected.message, images: [...selected.images], createdAt: 0,
      parent_message_id: node.parent_id, metadataExtra: { ...metadata },
      // RAG sources saved with a reply are shown again after reload (CM-04). Rows carry
      // display source objects, as saveMessage's `source` does, despite Message's type.
      ...(displayRoles.get(node.id) === "assistant" && !local.sources?.length
        ? { sources: (restoreDocumentChatSources(metadata[DOCUMENT_CHAT_SOURCES]) ??
            restoreWorkspaceRagSources(metadata[WORKSPACE_RAG_SOURCES_KEY])) as unknown as Message["sources"] } : {}),
      // Canonical partial status must survive reload into either chat surface.
      generationInfo: serverOwned && displayRoles.get(node.id) === "assistant" &&
        (metadata.generation_status === "stopped" || metadata.generation_status === "interrupted")
        ? { ...local.generationInfo, interrupted: true, stopped: metadata.generation_status === "stopped" }
        : local.generationInfo
    }
  })
  const ids = capture.rows.map(row => row.id)
  const messages = formatToMessage(rows.map(row => ({ ...row, role: displayRoles.get(row.id)! })), ids)
  const nodesById = new Map(capture.rows.map(row => [row.id, row]))
  // Reviewed legacy rows are sequential, even when every parent is null.
  // Only replies appended to this projection have trustworthy sibling edges.
  const interpretation = capture.snapshot.interpretation_status
  const canHaveVariants = (node: (typeof capture.snapshot.nodes)[number]) =>
    interpretation?.kind !== "legacy_linear_v1" ||
    node.legacy_projection_id === interpretation.projection_id
  const alternativesByParentAndRole = new Map<
    string,
    (typeof capture.snapshot.nodes)[number][]
  >()
  for (const node of capture.snapshot.nodes) {
    if (!canHaveVariants(node)) continue
    const displayRole = displayRoles.get(node.id)
    if (displayRole !== "assistant" && displayRole !== "user") continue
    const groupKey = `${node.parent_id ?? "__root__"}::${displayRole}`
    const group = alternativesByParentAndRole.get(groupKey) || []
    group.push(node)
    alternativesByParentAndRole.set(groupKey, group)
  }
  for (const message of messages) {
    delete message.variants
    delete message.activeVariantIndex
    const node = nodesById.get(message.id!)!
    const resultMetadata = content.get(node.id)?.extra_metadata?.history_result_v1
    if (node.role === "assistant" && resultMetadata !== undefined)
      message.sources = [...historyResultV1ToMessageSources(resultMetadata)]
    if (!canHaveVariants(node)) continue
    const displayRole = displayRoles.get(node.id)
    if (displayRole !== "assistant" && displayRole !== "user") continue
    const groupKey = `${node.parent_id ?? "__root__"}::${displayRole}`
    const alternatives = alternativesByParentAndRole.get(groupKey) || []
    if (alternatives.length < 2) continue
    message.variants = alternatives.map(row => ({ id: row.id,
      message: content.get(row.id)?.message ?? row.preview ?? "",
      images: [...(content.get(row.id)?.images || [])] }))
    message.activeVariantIndex = alternatives.findIndex(row => row.id === node.id)
  }
  return { messages, history: formatToChatHistory(rows, ids) }
}

export const deleteByHistoryId = async (history_id: string) => {
  const db = new PageAssistDatabase()
  await db.deleteChatHistory(history_id)
  return history_id
}

/**
 * Get full chat data including history info and all messages.
 * Used for undo functionality - captures state before deletion.
 */
export const getFullChatData = async (history_id: string) => {
  const historyInfo = await chatDB.chatHistories.get(history_id)
  if (!historyInfo) return null

  const db = new PageAssistDatabase()
  const messages = await db.getChatHistory(history_id)

  return {
    historyInfo,
    messages
  }
}

/**
 * Restore a deleted chat with its messages.
 * Used by undo functionality to bring back deleted conversations.
 */
export const restoreChat = async (data: {
  historyInfo: HistoryInfo
  messages: Message[]
}) => {
  // Trusted same-owner undo only; imports use the sanitizing import API.
  const profile = await ensureLocalProfileId()
  if (data.messages.some(message => message.history_provenance && message.history_provenance.owner_key !== `local-history-v1:${profile}`)) {
    throw new Error("Undo history owner mismatch")
  }
  await chatDB.transaction('rw', [chatDB.chatHistories, chatDB.messages, chatDB.searchTokens], async () => {
    await chatDB.chatHistories.add(data.historyInfo)
    for (const message of data.messages) await chatDB.messages.add(message)
    // Same contract as every other message write path (WP-23): restored
    // messages must stay findable by content search.
    await indexMessagesSearchTokens(data.messages)
  })

  return data.historyInfo.id
}

export const updateHistory = (id: string, title: string) =>
  chatDB.chatHistories.update(id, { title })

export const pinHistory = async (id: string, is_pinned: boolean) => {
  await chatDB.chatHistories.update(id, { is_pinned })
}

export const removeMessageUsingHistoryId = async (history_id: string) => {
  const db = new PageAssistDatabase()
  const chatHistory = await db.getChatHistory(history_id)
  if (chatHistory.length > 0) {
    const firstMessage = chatHistory.sort(
      (a, b) => b.createdAt - a.createdAt
    )[0]
    await db.removeMessage(history_id, firstMessage.id)
  }
}

export const updateMessageByIndex = async (
  history_id: string,
  index: number,
  message: string
) => {
  try {
    const db = new PageAssistDatabase()
    const chatHistory = await db.getChatHistory(history_id)
    const sortedHistory = chatHistory.sort((a, b) => a.createdAt - b.createdAt)
    if (sortedHistory[index]) {
      await db.updateMessage(history_id, sortedHistory[index].id, message)
    }
  } catch (e) {
    // temp chat will break
  }
}

export const removeMessageByIndex = async (
  history_id: string,
  index: number
) => {
  try {
    const db = new PageAssistDatabase()
    const chatHistory = await db.getChatHistory(history_id)
    const sortedHistory = chatHistory.sort((a, b) => a.createdAt - b.createdAt)
    const target = sortedHistory[index]
    if (target) {
      await db.removeMessage(history_id, target.id)
    }
  } catch {
    // temp chat will break
  }
}

// Id-addressed variants (TASK-12104). Prefer these over the index-addressed
// helpers above: the UI message list can contain non-persisted seed rows (e.g.
// a character greeting at UI index 0) that are absent from Dexie, so an array
// index does not line up with the Dexie row order. Addressing by the stable
// message id avoids deleting/overwriting the wrong row. Missing and cross-history
// targets reject so the caller cannot falsely apply a successful display update.
export const updateMessageById = async (
  history_id: string,
  message_id: string,
  message: string,
  owner?: LocalHistoryOwnerV1
) => {
  await new PageAssistDatabase().updateMessage(
    history_id,
    message_id,
    message,
    owner
  )
}
export const removeMessageById = async (
  history_id: string,
  message_id: string,
  owner?: LocalHistoryOwnerV1,
  options?: HistoryOperationOptions
) => {
  return new PageAssistDatabase().removeMessage(
    history_id,
    message_id,
    owner,
    options
  )
}

// Delete every persisted message ordered after `message_id` (used by the edit +
// regenerate flow). Falls back to a no-op when the id is not found in Dexie.
export const deleteChatAfterMessageId = async (
  history_id: string,
  message_id: string
) => {
  const db = new PageAssistDatabase()
  const chatHistory = await db.getChatHistory(history_id)
  const sortedHistory = chatHistory.sort((a, b) => a.createdAt - b.createdAt)
  const startIndex = sortedHistory.findIndex((m) => m.id === message_id)
  if (startIndex < 0) return

  const messagesToDelete = sortedHistory.slice(startIndex + 1)
  for (const message of messagesToDelete) {
    await db.removeMessage(history_id, message.id)
  }
}

export const deleteChatForEdit = async (history_id: string, index: number) => {
  const db = new PageAssistDatabase()
  const chatHistory = await db.getChatHistory(history_id)
  const sortedHistory = chatHistory.sort((a, b) => a.createdAt - b.createdAt)

  // Delete messages after the specified index
  const messagesToDelete = sortedHistory.slice(index + 1)
  for (const message of messagesToDelete) {
    await db.removeMessage(history_id, message.id)
  }
}

// Prompt Functions
export const getSharedLocalPrompts = async (deleted = false) => {
  try {
    return await new PageAssistDatabase().getSharedLocalPrompts(deleted)
  } catch (error) {
    try {
      return (await getAllPromptsFB()).filter(prompt => prompt.ownerId == null && isPromptOwnedBy(prompt, null) && !!prompt.deletedAt === deleted)
    } catch {
      if (!isDatabaseClosedError(error)) console.error("Failed to load shared local prompts:", error)
      return []
    }
  }
}

export const getAllPrompts = async (expectedOwnerId?: string | null) => {
  const ownerId = await resolvePromptOwnerId(expectedOwnerId)
  try {
    const db = new PageAssistDatabase()
    return await db.getAllPrompts(ownerId)
  } catch (e) {
    try {
      return (await getAllPromptsFB()).filter(prompt => isPromptOwnedBy(prompt, ownerId))
    } catch {
      if (!isDatabaseClosedError(e)) {
        console.error("Failed to load prompts from Dexie and fallback storage:", e)
      }
      return []
    }
  }
}

export const savePrompt = async ({
  content,
  title,
  name,
  author,
  details,
  system_prompt,
  user_prompt,
  fewShotExamples,
  modulesConfig,
  promptFormat,
  promptSchemaVersion,
  structuredPromptDefinition,
  syncPayloadVersion,
  versionNumber,
  changeDescription,
  parentVersionId,
  serverParentVersionId,
  is_system = false,
  tags = [],
  keywords,
  favorite = false,
  serverLibraryId,
  serverLibraryUuid,
  expectedOwnerId
}: {
  title: string
  name?: string
  content?: string
  author?: string
  details?: string
  system_prompt?: string
  user_prompt?: string
  fewShotExamples?: Prompt["fewShotExamples"]
  modulesConfig?: Prompt["modulesConfig"]
  promptFormat?: Prompt["promptFormat"]
  promptSchemaVersion?: Prompt["promptSchemaVersion"]
  structuredPromptDefinition?: Prompt["structuredPromptDefinition"]
  syncPayloadVersion?: Prompt["syncPayloadVersion"]
  versionNumber?: Prompt["versionNumber"]
  changeDescription?: Prompt["changeDescription"]
  parentVersionId?: Prompt["parentVersionId"]
  serverParentVersionId?: Prompt["serverParentVersionId"]
  is_system?: boolean
  tags?: string[]
  keywords?: string[]
  favorite?: boolean
  serverLibraryId?: number
  serverLibraryUuid?: string
  expectedOwnerId?: string | null
}) => {
  const db = new PageAssistDatabase()
  const ownerId = await resolvePromptOwnerId(expectedOwnerId)
  const id = generateID()
  const createdAt = Date.now()
  const promptName = name || title
  const resolvedKeywords = keywords ?? tags
  const resolvedContent =
    content ??
    (is_system ? system_prompt : user_prompt) ??
    system_prompt ??
    user_prompt ??
    ""

  const prompt = {
    ownerId,
    id,
    title: promptName,
    name: promptName,
    content: resolvedContent,
    is_system: !!is_system,
    createdAt,
    updatedAt: createdAt,
    tags: resolvedKeywords,
    keywords: resolvedKeywords,
    favorite,
    usageCount: 0,
    lastUsedAt: null,
    author,
    details,
    system_prompt: system_prompt ?? (is_system ? resolvedContent : undefined),
    user_prompt: user_prompt ?? (!is_system ? resolvedContent : undefined),
    promptFormat: promptFormat ?? 'legacy',
    promptSchemaVersion: promptSchemaVersion ?? null,
    structuredPromptDefinition: structuredPromptDefinition ?? null,
    syncPayloadVersion: syncPayloadVersion ?? 1,
    fewShotExamples: fewShotExamples ?? null,
    modulesConfig: modulesConfig ?? null,
    versionNumber: versionNumber ?? null,
    changeDescription: changeDescription ?? null,
    parentVersionId: parentVersionId ?? null,
    serverParentVersionId: serverParentVersionId ?? null,
    // Default sync values for new prompts
    syncStatus: 'local' as const,
    sourceSystem: 'workspace' as const,
    ...(serverLibraryUuid
      ? { serverLibraryId: serverLibraryId ?? null, serverLibraryUuid }
      : {})
  }
  await db.addPrompt(prompt, ownerId)
  await savePromptFB(prompt)
  return prompt
}

export const deletePromptById = async (id: string) => {
  // Soft delete: moves prompt to trash
  const db = new PageAssistDatabase()
  await db.deletePrompt(id)
  // Note: Firefox storage doesn't support soft delete, so we keep it there until permanent delete
  return id
}

/** Do not overwrite a distinct fallback record that happens to share an ID. */
const hasMatchingPromptMirror = async (prompt: Prompt | undefined, ownerId: string | null) => {
  if (!prompt || !isPromptOwnedBy(prompt, ownerId)) return false
  const mirror = await getPromptByIdFB(prompt.id)
  return !!mirror && isPromptOwnedBy(mirror, ownerId) &&
    (mirror.ownerId ?? null) === (prompt.ownerId ?? null)
}

export const permanentlyDeletePrompt = async (
  id: string,
  persistenceScope?: string | null
) => {
  const scope = persistenceScope === undefined
    ? (await resolveRecipePersistenceOwnerView())?.ownerId ?? null
    : persistenceScope
  // Hard delete only matching ownership in each store.
  const ownerId = await resolvePromptOwnerId()
  const db = new PageAssistDatabase()
  const prompt = await db.getPromptById(id, ownerId)
  const mirrorMatches = await hasMatchingPromptMirror(prompt, ownerId)
  await db.permanentlyDeletePrompt(id, ownerId)
  if (mirrorMatches) await deletePromptByIdFB(id)
  if (scope) await clearRecipePersistenceScoped(id, scope)
  return id
}

export const restorePromptSnapshot = async (snapshot: Prompt) => {
  const restored = structuredClone(snapshot)
  const ownerId = await resolvePromptOwnerId()
  const db = new PageAssistDatabase()
  const prompt = await db.getPromptById(restored.id, ownerId)
  const mirrorMatches = await hasMatchingPromptMirror(prompt, ownerId)
  await db.restorePromptSnapshot(restored, ownerId)
  if (mirrorMatches) await restorePromptSnapshotFB(restored)
  return restored.id
}

export const markPromptSyncError = async (id: string) => {
  const ownerId = await resolvePromptOwnerId()
  const db = new PageAssistDatabase()
  const prompt = await db.getPromptById(id, ownerId)
  const mirrorMatches = await hasMatchingPromptMirror(prompt, ownerId)
  await db.updatePromptSyncStatus(id, { syncStatus: "error" }, ownerId)
  if (mirrorMatches) await updatePromptFB({ id, syncStatus: "error" })
  return id
}

export const restorePrompt = async (id: string) => {
  // Restore from trash
  const db = new PageAssistDatabase()
  await db.restorePrompt(id)
  return id
}

export const getDeletedPrompts = async (expectedOwnerId?: string | null) => {
  try {
    const db = new PageAssistDatabase()
    return await db.getDeletedPrompts(expectedOwnerId)
  } catch (e) {
    if (isDatabaseClosedError(e)) {
      // Firefox storage doesn't support soft delete tracking
      return []
    }
    return []
  }
}

export const emptyTrash = async () => {
  const ownerId = await resolvePromptOwnerId()
  const db = new PageAssistDatabase()
  const deletedPrompts = await db.getDeletedPrompts(ownerId)
  const mirrorIds: string[] = []
  for (const prompt of deletedPrompts) {
    if (await hasMatchingPromptMirror(prompt, ownerId)) mirrorIds.push(prompt.id)
  }
  // Revalidate the initiating owner before either store is changed.
  const count = await db.emptyTrash(ownerId)
  for (const id of mirrorIds) await deletePromptByIdFB(id)
  return count
}

export const autoCleanupTrash = async (maxAgeDays: number = 30) => {
  const ownerId = await resolvePromptOwnerId()
  const db = new PageAssistDatabase()
  const cutoff = Date.now() - (maxAgeDays * 24 * 60 * 60 * 1000)
  const deletedPrompts = await db.getDeletedPrompts(ownerId)
  const expiredPrompts = deletedPrompts.filter(p => p.deletedAt && p.deletedAt < cutoff)
  const mirrorIds: string[] = []
  for (const prompt of expiredPrompts) {
    if (await hasMatchingPromptMirror(prompt, ownerId)) mirrorIds.push(prompt.id)
  }
  const count = await db.autoCleanupTrash(maxAgeDays, ownerId)
  for (const id of mirrorIds) await deletePromptByIdFB(id)
  return count
}

export const updatePrompt = async ({
  content,
  id,
  title,
  name,
  author,
  details,
  system_prompt,
  user_prompt,
  fewShotExamples,
  modulesConfig,
  promptFormat,
  promptSchemaVersion,
  structuredPromptDefinition,
  syncPayloadVersion,
  versionNumber,
  changeDescription,
  parentVersionId,
  serverParentVersionId,
  is_system,
  tags = [],
  keywords,
  favorite,
  usageCount,
  lastUsedAt,
  expectedOwnerId
}: {
  id: string
  title?: string
  name?: string
  content?: string
  author?: string
  details?: string
  system_prompt?: string
  user_prompt?: string
  fewShotExamples?: Prompt["fewShotExamples"]
  modulesConfig?: Prompt["modulesConfig"]
  promptFormat?: Prompt["promptFormat"]
  promptSchemaVersion?: Prompt["promptSchemaVersion"]
  structuredPromptDefinition?: Prompt["structuredPromptDefinition"]
  syncPayloadVersion?: Prompt["syncPayloadVersion"]
  versionNumber?: Prompt["versionNumber"]
  changeDescription?: Prompt["changeDescription"]
  parentVersionId?: Prompt["parentVersionId"]
  serverParentVersionId?: Prompt["serverParentVersionId"]
  is_system?: boolean
  tags?: string[]
  keywords?: string[]
  favorite?: boolean
  usageCount?: number
  lastUsedAt?: number | null
  expectedOwnerId?: string | null
}) => {
  const ownerId = await resolvePromptOwnerId(expectedOwnerId)
  const db = new PageAssistDatabase()
  const resolvedKeywords = keywords ?? tags
  const resolvedContent =
    content ??
    (is_system ? system_prompt : user_prompt) ??
    system_prompt ??
    user_prompt

  const payload = {
    title: name || title,
    name: name || title,
    content: resolvedContent,
    is_system,
    tags: resolvedKeywords,
    keywords: resolvedKeywords,
    favorite,
    usageCount,
    lastUsedAt,
    author,
    details,
    system_prompt,
    user_prompt,
    promptFormat,
    promptSchemaVersion,
    structuredPromptDefinition,
    syncPayloadVersion,
    fewShotExamples,
    modulesConfig,
    versionNumber,
    changeDescription,
    parentVersionId,
    serverParentVersionId
  }

  const prompt = await db.getPromptById(id, ownerId)
  const mirrorMatches = await hasMatchingPromptMirror(prompt, ownerId)
  await db.updatePrompt(id, payload, ownerId)
  if (mirrorMatches) await updatePromptFB({ id, ...payload })
  return id
}

export const incrementPromptUsage = async (id: string) => {
  if (!id || id.trim().length === 0) return null
  const db = new PageAssistDatabase()
  return db.incrementPromptUsage(id)
}

export const getPromptById = async (id: string, expectedOwnerId?: string | null) => {
  if (!id || id.trim() === "") return null
  const ownerId = await resolvePromptOwnerId(expectedOwnerId)
  try {
    const db = new PageAssistDatabase()
    return await db.getPromptById(id, ownerId)
  } catch (e) {
    if (isDatabaseClosedError(e)) {
      const prompt = await getPromptByIdFB(id)
      return prompt && isPromptOwnedBy(prompt, ownerId) ? prompt : undefined
    }
    return null
  }
}

/** A prompt from the user's server library (GET /api/v1/prompts/{id}). */
export type ServerLibraryPromptCopySource = {
  id: number
  uuid: string
  name: string
  author?: string | null
  details?: string | null
  system_prompt?: string | null
  user_prompt?: string | null
  prompt_format?: "legacy" | "structured"
  prompt_schema_version?: number | null
  prompt_definition?: Record<string, unknown> | null
  keywords?: string[]
}

/**
 * Keep one local copy of a server library prompt, linked by its uuid, so chat
 * resolves it by local id exactly like any other saved prompt. A prompt with
 * system text becomes a system prompt, otherwise a quick prompt.
 */
export const upsertServerLibraryPromptCopy = async (
  source: ServerLibraryPromptCopySource,
  expectedOwnerId?: string | null
): Promise<Prompt> => {
  const ownerId = await resolvePromptOwnerId(expectedOwnerId)
  const systemPrompt = source.system_prompt?.trim()
    ? source.system_prompt
    : undefined
  const userPrompt = source.user_prompt?.trim() ? source.user_prompt : undefined
  const isSystem = Boolean(systemPrompt)
  const fields = {
    title: source.name,
    name: source.name,
    content: (isSystem ? systemPrompt : userPrompt) ?? "",
    is_system: isSystem,
    system_prompt: systemPrompt,
    user_prompt: userPrompt,
    promptFormat: source.prompt_format === "structured" ? ("structured" as const) : ("legacy" as const),
    promptSchemaVersion: source.prompt_schema_version ?? undefined,
    structuredPromptDefinition: (source.prompt_definition as any) ?? undefined,
    author: source.author ?? undefined,
    details: source.details ?? undefined,
    keywords: source.keywords ?? []
  }

  const existing = source.uuid
    ? (await getAllPrompts(ownerId)).find(
        (prompt) => prompt.serverLibraryUuid === source.uuid
      )
    : undefined
  if (existing) {
    await updatePrompt({ id: existing.id, ...fields, expectedOwnerId: ownerId })
    return (await getPromptById(existing.id, ownerId)) ?? { ...existing, ...fields }
  }

  return await savePrompt({
    expectedOwnerId: ownerId,
    ...fields,
    serverLibraryId: source.id,
    serverLibraryUuid: source.uuid
  })
}

// Webshare Functions
export const getAllWebshares = async () => {
  try {
    const db = new PageAssistDatabase()
    return await db.getAllWebshares()
  } catch (e) {
    return []
  }
}

export const deleteWebshare = async (id: string) => {
  const db = new PageAssistDatabase()
  await db.deleteWebshare(id)
  return id
}

export const saveWebshare = async ({
  title,
  url,
  api_url,
  share_id
}: {
  title: string
  url: string
  api_url: string
  share_id: string
}) => {
  const db = new PageAssistDatabase()
  const id = generateID()
  const createdAt = Date.now()
  const webshare: Webshare = { id, title, url, share_id, createdAt, api_url }
  await db.addWebshare(webshare)
  return webshare
}

// User Functions
export const getUserId = ensureLocalProfileId

// Export/Import Functions
export const exportChatHistory = async () => {
  const db = new PageAssistDatabase()
  return chatDB.transaction("r", [chatDB.chatHistories, chatDB.messages, chatDB.modelNickname, chatDB.sessionFiles], async () => {
    const histories = await db.getChatHistories()
    const attachments = await chatDB.sessionFiles.bulkGet(histories.map(history => history.id))
    return Promise.all(histories.map(async (history, index) => {
      const messages = await db.getChatHistory(history.id)
      const publicHistory = { ...history }
      delete publicHistory.tldw_history_legacy_source
      const sessionFiles = attachments[index]
      return { history: publicHistory, messages, ...(sessionFiles ? { sessionFiles } : {}) }
    }))
  })
}

export const importChatHistory = async (
  data: {
    history: HistoryInfo
    messages: MessageHistory
  }[]
) => {
  // Use bulk operations to reduce storage quota pressure (especially for Firefox fallback)
  const histories = data.map(d => d.history)
  const allMessages = data.flatMap(d => d.messages)

  // Dexie path: use bulk operations via importChatHistoryV2
  const db = new PageAssistDatabase()
  await db.importChatHistoryV2(data, { mergeData: true })
}

export const exportPrompts = async (expectedOwnerId?: string | null) => {
  const db = new PageAssistDatabase()
  return await db.getAllPrompts(expectedOwnerId)
}

export const exportOAIConfigs = async () => {
  // OpenAI-compatible provider configs are no longer used; keep the
  // export shape but always return an empty list.
  return []
}

export const exportNicknames = async () => {
  const modelNickname = new ModelNickname()
  const data = await modelNickname.getAllModelNicknames()
  return data
}

export const exportModels = async () => {
  const db = new ModelDb()
  return db.getAll()
}

export const importNicknamesV2 = async (
  nicknames: ModelNicknames,
  options: {
    replaceExisting?: boolean
    mergeData?: boolean
  } = {}
) => {
  const db = new ModelNickname()
  await db.importDataV2(nicknames, options)
}

export const importModelsV2 = async (
  models: Models,
  options: {
    replaceExisting?: boolean
    mergeData?: boolean
  } = {}
) => {
  const db = new ModelDb()
  await db.importDataV2(models, options)
}

export const importPrompts = async (prompts: Prompts) => {
  // Use bulk operations to reduce storage quota pressure
  const db = new PageAssistDatabase()
  await db.importPromptsV2(prompts, { mergeData: true })
}

export const importOAIConfigs = async (configs: any[]) => {
  // Legacy OpenAI provider configs are ignored now that the
  // extension is tldw_server-only.
  void configs
}

// Utility Functions
export const getRecentChatFromCopilot = async (snapshot: ServicePromptSnapshot) => {
  const db = new PageAssistDatabase()
  const chatHistories = await db.getChatHistories()
  if (chatHistories.length === 0) return null
  const history = chatHistories.find(
    (history) => history.message_source === "copilot" &&
      history.server_scope_key === serverChatMirrorOwnerKey(snapshot)
  )
  if (!history) return null

  const messages = await db.getChatHistory(history.id)

  return { history, messages }
}

export const getRecentChatFromWebUI = async (snapshot: ServicePromptSnapshot) => {
  const db = new PageAssistDatabase()
  const chatHistories = await db.getChatHistories()
  if (chatHistories.length === 0) return null
  const history = chatHistories.find(
    (history) => history.message_source === "web-ui" &&
      history.server_scope_key === serverChatMirrorOwnerKey(snapshot)
  )
  if (!history) return null

  const messages = await db.getChatHistory(history.id)

  return { history, messages }
}

export const getTitleById = async (id: string) => {
  const db = new PageAssistDatabase()
  const title = await db.getChatHistoryTitleById(id)
  return title
}

export const getLastChatHistory = async (history_id: string) => {
  const db = new PageAssistDatabase()
  const messages = await db.getChatHistory(history_id)
  messages.sort((a, b) => a.createdAt - b.createdAt)
  const lastMessage = messages[messages.length - 1]
  return normalizeChatRole(lastMessage?.role) === "assistant"
    ? lastMessage
    : messages.findLast((m) => normalizeChatRole(m.role) === "assistant")
}

export const deleteHistoriesByDateRange = async (
  rangeLabel: string
): Promise<string[]> => {
  const db = new PageAssistDatabase()
  const now = new Date()
  const today = new Date(now.setHours(0, 0, 0, 0))
  const yesterday = new Date(today)
  yesterday.setDate(yesterday.getDate() - 1)
  const lastWeek = new Date(today)
  lastWeek.setDate(lastWeek.getDate() - 7)
  return db.deleteMatchingChatHistories(history => {
    if (rangeLabel === "pinned") return Boolean(history.is_pinned)
    if (history.is_pinned) return false
    const created = new Date(history.createdAt)
    switch (rangeLabel) {
      case "today": return created >= today
      case "yesterday": return created >= yesterday && created < today
      case "last7Days": return created >= lastWeek && created < yesterday
      case "older": return created < lastWeek
      default: return false
    }
  })
}

// Session Files Helper Functions
export const getSessionFiles = async (
  sessionId: string
): Promise<UploadedFile[]> => {
  const db = new PageAssistDatabase()
  return await db.getSessionFiles(sessionId)
}

export const addFileToSession = async (
  sessionId: string,
  file: UploadedFile
) => {
  const db = new PageAssistDatabase()
  await db.addFileToSession(sessionId, file)
}

export const removeFileFromSession = async (
  sessionId: string,
  fileId: string
) => {
  const db = new PageAssistDatabase()
  await db.removeFileFromSession(sessionId, fileId)
}

export const updateFileInSession = async (
  sessionId: string,
  fileId: string,
  updates: Partial<UploadedFile>
) => {
  const db = new PageAssistDatabase()
  await db.updateFileInSession(sessionId, fileId, updates)
}

export const setRetrievalEnabled = async (
  sessionId: string,
  enabled: boolean
) => {
  const db = new PageAssistDatabase()
  await db.setRetrievalEnabled(sessionId, enabled)
}

export const getSessionFilesInfo = async (
  sessionId: string
): Promise<SessionFiles | null> => {
  const db = new PageAssistDatabase()
  return await db.getSessionFilesInfo(sessionId)
}

export const clearSessionFiles = async (sessionId: string) => {
  const db = new PageAssistDatabase()
  await db.clearSessionFiles(sessionId)
}
export const importChatHistoryV2 = async (
  data: any[],
  options: {
    replaceExisting?: boolean
    mergeData?: boolean
  } = {}
) => {
  const chatDb = new PageAssistDatabase()
  return chatDb.importChatHistoryV2(data, options)
}

export const importPromptsV2 = async (
  data: Prompt[],
  options: {
    replaceExisting?: boolean
    mergeData?: boolean
    expectedOwnerId?: string | null
    ownerScope?: CapturedPromptOwnerScope
  } = {}
) => {
  const chatDb = new PageAssistDatabase()
  return chatDb.importPromptsV2(data, options)
}

export const importOAIConfigsV2 = async (
  data: any[],
  options: {
    replaceExisting?: boolean
    mergeData?: boolean
  } = {}
) => {
  // Legacy OpenAI provider configs are ignored.
  void data
  void options
}

export const updateLastUsedModel = async (
  history_id: string,
  model_id: string
) => {
  const chatDb = new PageAssistDatabase()
  return chatDb.updateLastUsedModel(history_id, model_id)
}

export const updateLastUsedPrompt = async (
  history_id: string,
  usedPrompt: LastUsedModelType
) => {
  const chatDb = new PageAssistDatabase()
  return chatDb.updateLastUsedPrompt(history_id, usedPrompt)
}

export const getHistoriesWithMetadata = async (historyIds: string[]) => {
  const db = new PageAssistDatabase()
  return db.getHistoriesWithMetadata(historyIds)
}
