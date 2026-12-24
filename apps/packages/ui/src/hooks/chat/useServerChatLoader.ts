import { useSavedChatFileIndex } from "@/services/saved-chat-files"
import { WORKSPACE_RAG_SOURCES_KEY, restoreWorkspaceRagSources } from "@/utils/workspace-rag-sources"
import { serverChatActivePath } from "@/utils/newest-leaf-path"
import { readSavedRoleplayPresentation } from "@/services/tldw/roleplay-resume"
import { useHistorySelectionContext, type HistorySelectionController } from "./useHistorySelection"
import { usePlaygroundSessionStore } from "@/store/playground-session"
import { excludeLocalRagDiagnostics } from "@/utils/local-rag-diagnostic"
import { waitForChatPromotion } from "@/services/pending-chat-promotion"
import React from "react"
import { formatToMessage } from "@/db/dexie/helpers"
import { shallow } from "zustand/shallow"
import type { TFunction } from "i18next"
import { notifyServerChatLoadFailure } from "@/hooks/chat/server-chat-load-failure-notice"
import { useChatBaseState } from "@/hooks/chat/useChatBaseState"
import { useStoreMessageOption } from "@/store/option"
import type { Message } from "@/store/option"
import {
  tldwClient,
  type ServerChatMessage
} from "@/services/tldw/TldwApiClient"
import { reconcileServerChatMessages, reconcileServerChatMirror, serverChatMirrorOwnerKey } from "@/db/dexie/server-chat-mirror"
import { loadServicePromptSnapshot, type ServicePromptSnapshot } from "@/services/service-prompts"
import { isExplicitRequestCancellation } from "@/services/request-events"
import { watchServerChatLoadAuthority } from "@/services/server-chat-load-authority"
import { getSelectedAssistantOperationRevision, useSelectedAssistant } from "@/hooks/useSelectedAssistant"
import { syncChatSettingsForServerChat } from "@/services/chat-settings"
import { validateCachedServerChatId } from "@/store/workspace-sync-contract"
import type { ChatScope } from "@/types/chat-scope"
import { normalizeConversationState } from "@/utils/conversation-state"
import { normalizeChatRole } from "@/utils/normalize-chat-role"
import { updatePageTitle } from "@/utils/update-page-title"
import { describeChatHistoryLoadError } from "@/utils/server-error-message"
import {
  effectiveAssistantStateToSelection,
  resolveEffectiveAssistantState
} from "@/hooks/chat/effective-assistant-state"
import {
  IMAGE_GENERATION_ASSISTANT_MESSAGE_TYPE,
  parseImageGenerationEventMirrorContent
} from "@/utils/image-generation-chat"
import { normalizeMessageMetadataExtra } from "@/utils/dynamic-ui"
import {
  characterToAssistantSelection,
  personaToAssistantSelection
} from "@/types/assistant-selection"
import { isTrackedCharacterChatSource } from "@/utils/character-chat-session"

type NotificationApi = {
  error: (payload: { message: string; description?: string; key?: string }) => void
}

type UseServerChatLoaderOptions = {
  ensureServerChatHistoryId: (
    chatId: string,
    title?: string,
    scopeInvalidatedSignal?: AbortSignal,
    snapshot?: ServicePromptSnapshot
  ) => Promise<string | null>
  notification: NotificationApi
  t: TFunction
  scope?: ChatScope
  enabled?: boolean
}

type PreserveLocalMessagesArgs = {
  currentMessages: Message[]
  serverMessages: Message[]
  isStreaming: boolean
  isProcessing: boolean
}

type ShouldSkipLoadedServerChatReloadArgs = {
  activeServerChatId: string | null
  loadedChatId: string | null
  loaded: boolean
  currentMessages: Message[]
}

type FetchServerChatMessagesPageArgs = {
  limit: number
  offset: number
  signal?: AbortSignal
}

type FetchServerChatMessagesPage = (
  params: FetchServerChatMessagesPageArgs
) => Promise<ServerChatMessage[]>

const SERVER_CHAT_MESSAGES_FETCH_LIMIT = 200
const SERVER_CHAT_MESSAGES_FETCH_MAX_PAGES = 100
const SERVER_CHAT_IMAGES_MAX_ENCODED_CHARS = 64 * 1024 * 1024

const nativeHistoryUnavailableForChat = (
  selection: ReturnType<HistorySelectionController["getCurrent"]> | undefined,
  chatId: string
) => selection?.status === "unsupported_history_capability" && !selection.capture &&
  selection.owner?.kind === "native" && selection.owner.conversation_id === chatId

const toServerMessageId = (message: Message): string | null => {
  if (typeof message.serverMessageId !== "string") return null
  const trimmed = message.serverMessageId.trim()
  return trimmed.length > 0 ? trimmed : null
}

const toServerMessageCreatedAtMs = (message: ServerChatMessage): number | null => {
  if (typeof message?.created_at !== "string") return null
  const parsed = Date.parse(message.created_at)
  return Number.isNaN(parsed) ? null : parsed
}

const isSyntheticGreetingPlaceholder = (message: Message): boolean => {
  const messageType = message.messageType
  if (messageType !== "character:greeting" && messageType !== "greeting") {
    return false
  }
  return (
    !toServerMessageId(message) &&
    Boolean(message.isBot || message.role === "assistant") &&
    typeof message.message === "string" &&
    message.message.trim().length > 0
  )
}

export const shouldPreserveLocalMessagesForServerLoad = ({
  currentMessages,
  serverMessages,
  isStreaming,
  isProcessing
}: PreserveLocalMessagesArgs): boolean => {
  if (isStreaming || isProcessing) return true
  if (!Array.isArray(currentMessages) || currentMessages.length === 0) return false

  const serverMessageIds = new Set(
    serverMessages.map((message) => toServerMessageId(message)).filter(Boolean)
  )

  const hasUnsyncedMessages = currentMessages.some(
    (message) =>
      !toServerMessageId(message) &&
      !serverMessageIds.has(String(message.id || "")) &&
      !isSyntheticGreetingPlaceholder(message) &&
      typeof message.message === "string" &&
      message.message.trim().length > 0
  )
  if (hasUnsyncedMessages) return true

  return currentMessages.some((message) => {
    const serverMessageId = toServerMessageId(message)
    return Boolean(serverMessageId) && !serverMessageIds.has(serverMessageId)
  })
}

export const shouldSkipLoadedServerChatReload = ({
  activeServerChatId,
  loadedChatId,
  loaded,
  currentMessages
}: ShouldSkipLoadedServerChatReloadArgs): boolean => {
  if (!activeServerChatId || !loaded) return false
  if (loadedChatId !== activeServerChatId) return false
  return Array.isArray(currentMessages) && currentMessages.length > 0
}

export const shouldCommitServerChatLoadResult = ({
  requestedChatId,
  activeServerChatId,
  requestController,
  activeController
}: {
  requestedChatId: string | null
  activeServerChatId: string | null
  requestController: AbortController | null
  activeController: AbortController | null
}): boolean => {
  if (!requestedChatId || !activeServerChatId) return false
  if (requestedChatId !== activeServerChatId) return false
  if (requestController?.signal.aborted) return false
  return requestController != null && requestController === activeController
}

export const fetchAllServerChatMessages = async (
  fetchPage: FetchServerChatMessagesPage,
  options?: {
    limit?: number
    maxPages?: number
    signal?: AbortSignal
  }
): Promise<ServerChatMessage[]> => {
  const limit = Math.max(
    1,
    Math.min(200, options?.limit ?? SERVER_CHAT_MESSAGES_FETCH_LIMIT)
  )
  const maxPages = Math.max(
    1,
    options?.maxPages ?? SERVER_CHAT_MESSAGES_FETCH_MAX_PAGES
  )
  const messages: ServerChatMessage[] = []
  let offset = 0
  let imageCharacters = 0

  for (let page = 0; page < maxPages; page += 1) {
    options?.signal?.throwIfAborted()
    const batch = await fetchPage({
      limit,
      offset,
      signal: options?.signal
    })
    options?.signal?.throwIfAborted()
    if (!Array.isArray(batch)) throw new Error("The saved message page could not be verified.")
    if (batch.length === 0) break
    if (page === maxPages - 1 && batch.length >= limit)
      throw new Error("The saved conversation reached the pagination limit. Its complete history could not be verified.")
    imageCharacters += batch.reduce((total, message) => total + (message.images || []).reduce((size, image) => size + image.length, 0), 0)
    if (imageCharacters > SERVER_CHAT_IMAGES_MAX_ENCODED_CHARS) {
      throw new Error("Saved chat attachments exceed the image history limit. Local work has been retained.")
    }
    messages.push(...batch)
    offset += batch.length
    if (batch.length < limit) {
      break
    }
  }

  if (messages.length <= 1) {
    return messages
  }

  const deduped: ServerChatMessage[] = []
  const seenIds = new Set<string>()
  for (const message of messages) {
    const normalizedId = String(message?.id ?? "").trim()
    if (normalizedId.length > 0) {
      if (seenIds.has(normalizedId)) {
        continue
      }
      seenIds.add(normalizedId)
    }
    deduped.push(message)
  }

  return deduped
    .map((message, index) => ({
      index,
      message,
      createdAtMs: toServerMessageCreatedAtMs(message)
    }))
    .sort((left, right) => {
      const leftCreatedAt = left.createdAtMs
      const rightCreatedAt = right.createdAtMs
      if (leftCreatedAt != null && rightCreatedAt != null) {
        if (leftCreatedAt !== rightCreatedAt) {
          return leftCreatedAt - rightCreatedAt
        }
      } else if (leftCreatedAt != null) {
        return -1
      } else if (rightCreatedAt != null) {
        return 1
      }
      return left.index - right.index
    })
    .map((entry) => entry.message)
}

const resolveAssistantId = (value: unknown): string | null => {
  if (typeof value === "string") {
    const trimmed = value.trim()
    return trimmed.length > 0 ? trimmed : null
  }
  if (typeof value === "number" && Number.isFinite(value)) {
    return String(value)
  }
  return null
}

const isMissingServerChatReferenceError = (error: unknown): boolean => {
  const candidate = error as
    | {
        status?: unknown
        response?: { status?: unknown }
        message?: unknown
      }
    | null
    | undefined
  const rawStatus = candidate?.status ?? candidate?.response?.status
  const statusCode =
    typeof rawStatus === "number"
      ? rawStatus
      : typeof rawStatus === "string"
        ? Number.parseInt(rawStatus, 10)
        : Number.NaN

  if (statusCode === 404) return true

  const message = String(candidate?.message || "").toLowerCase()
  return message.includes("404") || message.includes("not found")
}

const isDeniedServerChatError = (error: unknown): boolean => {
  const candidate = error as { status?: unknown; response?: { status?: unknown } } | null
  const status = Number(candidate?.status ?? candidate?.response?.status)
  return status === 401 || status === 403
}

export const resolveServerChatAssistantIdentity = (
  chat: Record<string, unknown> | null | undefined
): {
  assistantKind: "character" | "persona" | null
  assistantId: string | null
  characterId: string | number | null
  personaMemoryMode: "read_only" | "read_write" | null
} => {
  const candidate = chat && typeof chat === "object" ? chat : null
  const assistantKind =
    candidate?.assistant_kind === "character" || candidate?.assistant_kind === "persona"
      ? candidate.assistant_kind
      : null
  const source =
    typeof candidate?.source === "string" ? candidate.source.trim() : null
  const assistantId = resolveAssistantId(candidate?.assistant_id)
  const rawCharacterId =
    candidate?.character_id ??
    candidate?.characterId ??
    null
  const characterId =
    typeof rawCharacterId === "number" && Number.isFinite(rawCharacterId)
      ? rawCharacterId
      : typeof rawCharacterId === "string" && rawCharacterId.trim().length > 0
        ? rawCharacterId
        : null
  const personaMemoryMode =
    candidate?.persona_memory_mode === "read_only" ||
    candidate?.persona_memory_mode === "read_write"
      ? candidate.persona_memory_mode
      : null

  if (assistantKind === "persona" && assistantId) {
    return {
      assistantKind,
      assistantId,
      characterId: null,
      personaMemoryMode
    }
  }

  if (assistantKind === "character" && assistantId) {
    return {
      assistantKind,
      assistantId,
      characterId: characterId ?? assistantId,
      personaMemoryMode
    }
  }

  if (characterId != null && isTrackedCharacterChatSource(source)) {
    return {
      assistantKind: "character",
      assistantId: String(characterId),
      characterId,
      personaMemoryMode: null
    }
  }

  return {
    assistantKind: null,
    assistantId: null,
    characterId: null,
    personaMemoryMode
  }
}

type MapServerMessagesArgs = {
  fileOwnerKey?: string
  serverMessages: ServerChatMessage[]
  assistantName: string
  characterId: string | number | null
}

export const mapServerChatMessagesToPlaygroundMessages = ({
  serverMessages,
  assistantName,
  characterId, fileOwnerKey
}: MapServerMessagesArgs): Message[] => {
  let encounteredUserMessage = false
  return serverMessages.map((m) => {
    const meta = m as unknown as Record<string, unknown>
    const createdAt = Date.parse(m.created_at)
    const metadataExtraCandidate =
      (m as unknown as { metadata_extra?: unknown }).metadata_extra ??
      (meta?.metadata_extra as unknown)
    const metadataExtra = normalizeMessageMetadataExtra(metadataExtraCandidate)
    const speakerCharacterIdRaw = metadataExtra?.speaker_character_id
    const speakerCharacterId =
      typeof speakerCharacterIdRaw === "number" &&
      Number.isFinite(speakerCharacterIdRaw)
        ? speakerCharacterIdRaw
        : typeof speakerCharacterIdRaw === "string" &&
            speakerCharacterIdRaw.trim().length > 0 &&
            Number.isFinite(Number(speakerCharacterIdRaw))
          ? Number(speakerCharacterIdRaw)
          : null
    const moodConfidenceRaw = metadataExtra?.mood_confidence
    const moodConfidence =
      typeof moodConfidenceRaw === "number" && Number.isFinite(moodConfidenceRaw)
        ? moodConfidenceRaw
        : typeof moodConfidenceRaw === "string" &&
            moodConfidenceRaw.trim().length > 0 &&
            Number.isFinite(Number(moodConfidenceRaw))
          ? Number(moodConfidenceRaw)
          : null
    const senderName =
      typeof (m as any).sender === "string" ? String((m as any).sender).trim() : ""
    const explicitMessageType =
      (meta?.message_type as string | undefined) ??
      (meta?.messageType as string | undefined)
    const inferredGreetingMessageType =
      !explicitMessageType &&
      characterId != null &&
      m.role === "assistant" &&
      !encounteredUserMessage
        ? "character:greeting"
        : undefined

    const mirroredImageEvent = parseImageGenerationEventMirrorContent(m.content)
    const normalizedMessageType = mirroredImageEvent
      ? IMAGE_GENERATION_ASSISTANT_MESSAGE_TYPE
      : explicitMessageType ?? inferredGreetingMessageType
    if (m.role === "user") {
      encounteredUserMessage = true
    }

    const mirroredImageDataUrl =
      typeof mirroredImageEvent?.imageDataUrl === "string" &&
      mirroredImageEvent.imageDataUrl.startsWith("data:image/")
        ? mirroredImageEvent.imageDataUrl
        : undefined
    const generationInfo = mirroredImageEvent
      ? {
          file_id: mirroredImageEvent.fileId,
          image_generation: {
            request: mirroredImageEvent.request,
            promptMode: mirroredImageEvent.promptMode,
            source: mirroredImageEvent.source,
            createdAt:
              mirroredImageEvent.createdAt ??
              (Number.isNaN(createdAt) ? Date.now() : createdAt),
            refine: mirroredImageEvent.refine,
            variant_count: mirroredImageEvent.variantCount,
            active_variant_index: mirroredImageEvent.activeVariantIndex,
            event_id: mirroredImageEvent.eventId,
            sync: {
              mode: "on",
              policy: "on",
              status: "synced",
              serverMessageId: String(m.id),
              mirroredAt: Number.isNaN(createdAt) ? Date.now() : createdAt,
              lastAttemptAt: Number.isNaN(createdAt) ? Date.now() : createdAt
            }
          }
        }
      : undefined

    return {
      createdAt: Number.isNaN(createdAt) ? undefined : createdAt,
      isBot: m.role === "assistant",
      role: normalizeChatRole(m.role),
      name:
        m.role === "assistant"
          ? senderName || assistantName
          : m.role === "system"
            ? "System"
            : "You",
      message: mirroredImageEvent || (m.role === "user" && m.version === 1 &&
        metadataExtra?.content_placeholder_reason === "image_attachment" && m.images?.length &&
        m.content === `<Image attachment x${m.images.length}>`) ? "" : m.content,
      sources: m.role === "assistant" ? restoreWorkspaceRagSources(metadataExtra?.[WORKSPACE_RAG_SOURCES_KEY]) : [],
      ...(m.attachments?.length && fileOwnerKey ? { savedChatFiles: { ownerKey: fileOwnerKey, files: m.attachments } } : {}),
      images: mirroredImageDataUrl ? [mirroredImageDataUrl] : m.images || [],
      generationInfo,
      id: String(m.id),
      serverMessageId: String(m.id),
      serverMessageVersion: m.version,
      parentMessageId:
        (meta?.parent_message_id as string | null | undefined) ??
        (meta?.parentMessageId as string | null | undefined) ??
        null,
      messageType: normalizedMessageType,
      clusterId:
        (meta?.cluster_id as string | undefined) ??
        (meta?.clusterId as string | undefined),
      modelId:
        (meta?.model_id as string | undefined) ??
        (meta?.modelId as string | undefined),
      modelName:
        (meta?.model_name as string | undefined) ??
        (meta?.modelName as string | undefined) ??
        assistantName,
      modelImage:
        (meta?.model_image as string | undefined) ??
        (meta?.modelImage as string | undefined),
      metadataExtra,
      speakerCharacterId,
      speakerCharacterName:
        typeof metadataExtra?.speaker_character_name === "string"
          ? metadataExtra.speaker_character_name
          : undefined,
      moodLabel:
        typeof metadataExtra?.mood_label === "string"
          ? metadataExtra.mood_label
          : undefined,
      moodConfidence,
      moodTopic:
        typeof metadataExtra?.mood_topic === "string"
          ? metadataExtra.mood_topic
          : null,
      visualActorKind:
        metadataExtra?.visual_actor_kind === "character" ||
        metadataExtra?.visual_actor_kind === "persona"
          ? metadataExtra.visual_actor_kind
          : null,
      visualActorId:
        typeof metadataExtra?.visual_actor_id === "string" ||
        typeof metadataExtra?.visual_actor_id === "number"
          ? metadataExtra.visual_actor_id
          : null,
      visualPackId:
        typeof metadataExtra?.visual_pack_id === "number"
          ? metadataExtra.visual_pack_id
          : null,
      visualPackVersionId:
        typeof metadataExtra?.visual_pack_version_id === "number"
          ? metadataExtra.visual_pack_version_id
          : null,
      visualExpressionKey:
        typeof metadataExtra?.visual_expression_key === "string"
          ? metadataExtra.visual_expression_key
          : null,
      visualAssetId:
        typeof metadataExtra?.visual_asset_id === "number"
          ? metadataExtra.visual_asset_id
          : null,
      visualAssetUrl:
        typeof metadataExtra?.visual_pack_id === "number" &&
        typeof metadataExtra?.visual_asset_id === "number"
          ? tldwClient.getVisualIdentityAssetContentPath(
              metadataExtra.visual_pack_id,
              metadataExtra.visual_asset_id
            )
          : null,
      visualPreviewUrl:
        typeof metadataExtra?.visual_preview_url === "string"
          ? metadataExtra.visual_preview_url
          : null,
      visualFallbackReason:
        typeof metadataExtra?.visual_fallback_reason === "string"
          ? metadataExtra.visual_fallback_reason
          : null,
      visualIsAnimated:
        typeof metadataExtra?.visual_is_animated === "boolean"
          ? metadataExtra.visual_is_animated
          : null,
      pinned: Boolean(
        (meta?.pinned as boolean | undefined) ??
          (metadataExtra?.pinned as boolean | undefined)
      )
    } satisfies Message
  })
}

type ApplyAssistantPresentationArgs = {
  messages: Message[]
  assistantName: string
  assistantAvatarUrl?: string | null
}

export const applyAssistantPresentationToMessages = ({
  messages,
  assistantName,
  assistantAvatarUrl
}: ApplyAssistantPresentationArgs): Message[] =>
  messages.map((message) => {
    if (!message.isBot || message.role !== "assistant") {
      return message
    }

    const hasExplicitName =
      typeof message.name === "string" &&
      message.name.trim().length > 0 &&
      message.name !== "Assistant"
    const hasExplicitModelName =
      typeof message.modelName === "string" &&
      message.modelName.trim().length > 0 &&
      message.modelName !== "Assistant"

    return {
      ...message,
      name: hasExplicitName ? message.name : assistantName,
      modelName: hasExplicitModelName ? message.modelName : assistantName,
      modelImage:
        message.modelImage ??
        (typeof assistantAvatarUrl === "string" &&
        assistantAvatarUrl.trim().length > 0
          ? assistantAvatarUrl
          : undefined)
    }
  })

export const reportDeferredAssistantPresentationError = ({
  stage,
  assistantKind,
  assistantId,
  characterId,
  error
}: {
  stage: "persona-profile" | "character-profile" | "presentation-apply"
  assistantKind: string | null
  assistantId: string | null
  characterId: number | null
  error: unknown
}): void => {
  console.warn("[useServerChatLoader] Deferred assistant presentation failed", {
    stage,
    assistantKind,
    assistantId,
    characterId,
    error
  })
}

const resolveDeferredCharacterId = (value: string | number | null): number | null => {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value
  }
  if (typeof value === "string" && value.trim().length > 0) {
    const parsed = Number(value)
    return Number.isFinite(parsed) ? parsed : null
  }
  return null
}

// Loading is shared across loader instances; history-selection fences are not.
let serverChatLoadingOwner: {
  controller: AbortController
  chatId: string | null
  selectionIntent: ReturnType<typeof usePlaygroundSessionStore.getState>["serverChatSelectionIntent"]
  deferredRelease?: true
  stopWaitingForIdle?: () => void
} | null = null

export const useServerChatLoader = ({
  ensureServerChatHistoryId,
  notification,
  t,
  scope,
  enabled = true
}: UseServerChatLoaderOptions) => {
  const selection = useHistorySelectionContext()
  const selectionRef = React.useRef(selection)
  selectionRef.current = selection
  const [selectedAssistant, setSelectedAssistant, assistantMeta] = useSelectedAssistant(null)
  const {
    messages,
    streaming,
    isProcessing,
    setHistory,
    setMessages,
    setIsLoading
  } = useChatBaseState(useStoreMessageOption)
  const clearOwnedLoading = React.useCallback((
    controller: AbortController | null,
    settledSelectionIntent?: ReturnType<typeof usePlaygroundSessionStore.getState>["serverChatSelectionIntent"]
  ) => {
    const owner = serverChatLoadingOwner
    if (!controller || owner?.controller !== controller) return
    const currentIntent = usePlaygroundSessionStore.getState().serverChatSelectionIntent
    const current = useStoreMessageOption.getState()
    const deferredTeardown = settledSelectionIntent === undefined && owner.deferredRelease
    const expectedIntent = deferredTeardown ? owner.selectionIntent : settledSelectionIntent
    // Keep cleanup ownership while a newer selection is still debounced.
    if (expectedIntent !== undefined && currentIntent && currentIntent !== expectedIntent) return
    if (deferredTeardown && current.serverChatId !== owner.chatId) return
    const finish = () => {
      owner.stopWaitingForIdle?.()
      serverChatLoadingOwner = null
      setIsLoading(false)
    }
    if (!current.streaming && !current.isProcessing) {
      finish()
    } else if (!owner.stopWaitingForIdle) {
      // Keep the loader's cleanup owned until the overlapping send settles.
      owner.deferredRelease = true
      const stopWaiting = useStoreMessageOption.subscribe((next, previous) => {
        if (next.streaming || next.isProcessing || (!previous.streaming && !previous.isProcessing)) return
        // Selection can reset activity before publishing its replacement intent.
        queueMicrotask(() => {
          if (serverChatLoadingOwner !== owner || owner.stopWaitingForIdle !== stopWaiting) return
          const idle = useStoreMessageOption.getState()
          if (idle.streaming || idle.isProcessing) return
          const intent = usePlaygroundSessionStore.getState().serverChatSelectionIntent
          if (idle.serverChatId === owner.chatId && (!intent || intent === owner.selectionIntent)) {
            finish()
          } else {
            stopWaiting()
            owner.stopWaitingForIdle = undefined
          }
        })
      })
      owner.stopWaitingForIdle = stopWaiting
    }
  }, [setIsLoading])
  const messagesRef = React.useRef(messages)
  const streamingRef = React.useRef(streaming)
  const processingRef = React.useRef(isProcessing)
  const selectedAssistantRef = React.useRef(selectedAssistant)
  const {
    serverChatId,
    serverChatTitle,
    serverChatCharacterId,
    serverChatAssistantKind,
    serverChatAssistantId,
    serverChatPersonaMemoryMode,
    serverChatMetaLoaded,
    temporaryChat,
    setServerChatId,
    setServerChatLoadState,
    setServerChatLoadError,
    setServerChatTitle,
    setServerChatCharacterId,
    setServerChatAssistantKind,
    setServerChatAssistantId,
    setServerChatPersonaMemoryMode,
    setServerChatState,
    setServerChatVersion,
    setServerChatTopic,
    setServerChatClusterId,
    setServerChatSource,
    setServerChatExternalRef,
    setServerChatMetaLoaded
  } = useStoreMessageOption(
    (state) => ({
      serverChatId: state.serverChatId,
      serverChatTitle: state.serverChatTitle,
      serverChatCharacterId: state.serverChatCharacterId,
      serverChatAssistantKind: state.serverChatAssistantKind,
      serverChatAssistantId: state.serverChatAssistantId,
      serverChatPersonaMemoryMode: state.serverChatPersonaMemoryMode,
      serverChatMetaLoaded: state.serverChatMetaLoaded,
      temporaryChat: state.temporaryChat,
      setServerChatId: state.setServerChatId,
      setServerChatLoadState: state.setServerChatLoadState,
      setServerChatLoadError: state.setServerChatLoadError,
      setServerChatTitle: state.setServerChatTitle,
      setServerChatCharacterId: state.setServerChatCharacterId,
      setServerChatAssistantKind: state.setServerChatAssistantKind,
      setServerChatAssistantId: state.setServerChatAssistantId,
      setServerChatPersonaMemoryMode: state.setServerChatPersonaMemoryMode,
      setServerChatState: state.setServerChatState,
      setServerChatVersion: state.setServerChatVersion,
      setServerChatTopic: state.setServerChatTopic,
      setServerChatClusterId: state.setServerChatClusterId,
      setServerChatSource: state.setServerChatSource,
      setServerChatExternalRef: state.setServerChatExternalRef,
      setServerChatMetaLoaded: state.setServerChatMetaLoaded
    }),
    shallow
  )

  const serverChatLoadRef = React.useRef<{
    chatId: string | null
    controller: AbortController | null
    inFlight: boolean
    loaded: boolean
  }>({ chatId: null, controller: null, inFlight: false, loaded: false })
  const ownedLoadingControllerRef = React.useRef<AbortController | null>(null)
  const serverChatDebounceRef = React.useRef<{
    chatId: string | null
    timer: ReturnType<typeof setTimeout> | null
  }>({ chatId: null, timer: null })

  messagesRef.current = messages
  const selectionIntent = usePlaygroundSessionStore(state => state.serverChatSelectionIntent)
  const handledSelectionIntent = React.useRef<typeof selectionIntent>(null)
  streamingRef.current = streaming
  processingRef.current = isProcessing
  selectedAssistantRef.current = selectedAssistant

  React.useEffect(() => {
    return () => {
      if (serverChatDebounceRef.current.timer) {
        clearTimeout(serverChatDebounceRef.current.timer)
      }
      if (serverChatLoadRef.current.controller) {
        serverChatLoadRef.current.controller.abort()
      }
      clearOwnedLoading(ownedLoadingControllerRef.current)
    }
  }, [clearOwnedLoading])

  React.useEffect(() => {
    if (!enabled || !serverChatId) {
      serverChatLoadRef.current.controller?.abort()
      clearOwnedLoading(ownedLoadingControllerRef.current)
      serverChatLoadRef.current = {
        chatId: null,
        controller: null,
        inFlight: false,
        loaded: false
      }
      return
    }
    if (assistantMeta?.isLoading) return
    const deliberateSelection = selectionIntent?.chatId === serverChatId &&
      selectionIntent !== handledSelectionIntent.current
    if (
      !deliberateSelection &&
      serverChatMetaLoaded &&
      shouldSkipLoadedServerChatReload({
        activeServerChatId: serverChatId,
        loadedChatId: serverChatLoadRef.current.chatId,
        loaded: serverChatLoadRef.current.loaded && serverChatMetaLoaded,
        currentMessages: messagesRef.current
      })
    ) {
      return
    }
    if (serverChatLoadRef.current.inFlight) {
      if (!deliberateSelection && serverChatLoadRef.current.chatId === serverChatId) {
        return
      }
      if (serverChatLoadRef.current.controller) {
        serverChatLoadRef.current.controller.abort()
      }
      serverChatLoadRef.current.inFlight = false
    }

    if (serverChatDebounceRef.current.timer) {
      clearTimeout(serverChatDebounceRef.current.timer)
    }

    serverChatDebounceRef.current.chatId = serverChatId
    serverChatDebounceRef.current.timer = setTimeout(() => {
      const controller = new AbortController()
      const previousLoadingController = ownedLoadingControllerRef.current
      let selectionCurrent = selectionRef.current?.fence() || (() => true)
      let ownedSelectionRevision = getSelectedAssistantOperationRevision()
      const canCommitCurrentLoad = () => {
        const currentIntent = usePlaygroundSessionStore.getState().serverChatSelectionIntent
        return (!currentIntent || currentIntent === selectionIntent) &&
          selectionCurrent() &&
          useStoreMessageOption.getState().serverChatId === serverChatId &&
          shouldCommitServerChatLoadResult({
            requestedChatId: serverChatId,
            activeServerChatId: serverChatLoadRef.current.chatId,
            requestController: controller,
            activeController: serverChatLoadRef.current.controller
          })
      }
      const applyOwnedAssistantSelection = async (selection: Parameters<typeof setSelectedAssistant>[0]) => {
        // setSelectedAssistant persists to extension storage; temporary reads make no
        // durable writes (H1), so they keep whatever assistant is already selected.
        if (temporaryChat) return canCommitCurrentLoad()
        const before = ownedSelectionRevision
        if (!canCommitCurrentLoad() || getSelectedAssistantOperationRevision() !== before) return false
        // Loaded metadata is presentation for this canonical conversation,
        // not a new tracked selection for other tabs sharing the preference.
        const mirroredSelection = selection
          ? { ...selection, metadata: { ...selection.metadata } }
          : null
        if (mirroredSelection) delete mirroredSelection.metadata.selectionMode
        await setSelectedAssistant(mirroredSelection, { isCurrent: () => {
          const revision = getSelectedAssistantOperationRevision()
          // This operation increments the existing revision synchronously. A
          // later picker operation must win even before React rerenders.
          return canCommitCurrentLoad() && (revision === before || revision === before + 1)
        } })
        ownedSelectionRevision = before + 1
        return canCommitCurrentLoad() && getSelectedAssistantOperationRevision() === ownedSelectionRevision
      }
      serverChatLoadRef.current = {
        chatId: serverChatId,
        controller,
        inFlight: true,
        loaded: false
      }

      const clearRejectedChat = () => {
        // This loader, rather than a new selection, is clearing the chat ID.
        if (serverChatLoadingOwner?.controller === controller) serverChatLoadingOwner.chatId = null
        clearOwnedLoading(controller, selectionIntent)
        setServerChatId(null)
      }

      const recordLoadFailure = (detail: string | null, error: unknown = detail) => {
        const feedback = describeChatHistoryLoadError(error, t)
        setServerChatLoadError(detail, feedback.description)
        setServerChatLoadState("failed")
        return feedback
      }

      const rejectCurrentOwner = async (code: string, error: unknown = code) => {
        if (!canCommitCurrentLoad()) return
        const control = selectionRef.current
        if (!control) {
          clearRejectedChat()
          return
        }
        const owner = control.getCurrent().owner
        if (temporaryChat && owner?.kind === "unavailable") {
          recordLoadFailure(code, error)
          return
        }
        if (owner?.kind !== "native" || owner.conversation_id !== serverChatId) return
        recordLoadFailure(code, error)
        await control.open({ kind: "unavailable", code })
      }

      const recordFailedNativeCapture = () => {
        const control = selectionRef.current
        const selected = control?.getCurrent()
        if (!selected?.error || control?.canAutomaticallyLoad?.() === false ||
            !nativeHistoryUnavailableForChat(selected, serverChatId) || !canCommitCurrentLoad()) return false
        recordLoadFailure(selected.error)
        return true
      }

      const loadServerChat = async () => {
        let didLoadSuccessfully = false
        let snapshot: ServicePromptSnapshot | undefined
        let stopWatchingAuthority: (() => void) | undefined
        let pendingAssistantPresentation: Promise<unknown> | undefined
        try {
          if (controller.signal.aborted || useStoreMessageOption.getState().serverChatId !== serverChatId) return
          if (deliberateSelection) {
            if (usePlaygroundSessionStore.getState().serverChatSelectionIntent !== selectionIntent) return
          } else {
            // Refusing an automatic load still has to release an aborted predecessor.
            const control = selectionRef.current
            if (control?.canAutomaticallyLoad?.() === false ||
                nativeHistoryUnavailableForChat(control?.getCurrent(), serverChatId)) return
          }
          serverChatLoadingOwner?.stopWaitingForIdle?.()
          serverChatLoadingOwner = { controller, chatId: serverChatId, selectionIntent }
          ownedLoadingControllerRef.current = controller
          setIsLoading(true)
          if (deliberateSelection) {
            handledSelectionIntent.current = selectionIntent
            const control = selectionRef.current
            let accepted = !selectionIntent?.onLoaded
            let selectionAccepted = false
            if (control && !await control.loadConversation({ serverChatId, scope, temporary: temporaryChat,
              isCurrent: () => selectionIntent?.isCurrent?.() !== false && !controller.signal.aborted &&
                (usePlaygroundSessionStore.getState().serverChatSelectionIntent === selectionIntent ||
                  (selectionAccepted && usePlaygroundSessionStore.getState().serverChatSelectionIntent === null)) &&
                useStoreMessageOption.getState().serverChatId === serverChatId
            }, null, receipt => { accepted = selectionIntent?.onLoaded?.(receipt) ?? true })) return
            selectionCurrent = control?.fence() || (() => true)
            if (recordFailedNativeCapture()) return
            const selected = control?.getCurrent()
            if (!accepted && selected?.owner?.kind === "native" && selected.owner.conversation_id === serverChatId && selected.view) {
              accepted = selectionIntent?.onLoaded?.({ owner: selected.owner, view: selected.view }) ?? false
            }
            // Temporary history is a display-only read; H1 supplies no owned receipt.
            if ((!accepted && !temporaryChat) || selectionIntent?.isCurrent?.() === false) return
            if (controller.signal.aborted || usePlaygroundSessionStore.getState().serverChatSelectionIntent !== selectionIntent) return
            // The qualified navigation has committed. Retire its single-use
            // callback while preserving this load's H1 lease until a new intent.
            selectionAccepted = true
            usePlaygroundSessionStore.getState().completeServerChatSelection(selectionIntent)
          }
          setServerChatLoadState("loading")
          setServerChatLoadError(null)
          snapshot = await loadServicePromptSnapshot([], { signal: controller.signal })
          snapshot.scopeInvalidatedSignal.addEventListener("abort", () => controller.abort(), { once: true })
          if (snapshot.scopeSignal.aborted || !canCommitCurrentLoad()) return
          stopWatchingAuthority = watchServerChatLoadAuthority(snapshot, controller)
          await waitForChatPromotion(setServerChatId, useStoreMessageOption.getState().historyId, snapshot, { waitUntilSaved: true })
          if (!canCommitCurrentLoad()) return
          const control = selectionRef.current
          if (temporaryChat && control) {
            // H1 Decision 24: temporary owners stay unsupported (zero profile/bookmark/
            // mirror writes) but keep read access; the canonical read below is display-only.
            if (!await control.loadConversation({serverChatId, scope, temporary: true})) return
            selectionCurrent = control.fence()
          } else {
            const selectionState = control?.getCurrent()
            if (selectionState?.error === "unbound_server_mirror" || selectionState?.owner?.kind === "unavailable") {
              recordLoadFailure(selectionState.error || "history_owner_unavailable")
              return
            }
            if (control?.settingsMode?.(serverChatId, scope) === "pending") {
              if (!await control.loadConversation({serverChatId, scope, temporary: temporaryChat})) return
              selectionCurrent = control.fence()
              if (recordFailedNativeCapture()) return
            }
            if (control?.settingsMode?.(serverChatId, scope) === "pending") return
          }
          const forkChild = control?.settingsMode?.(serverChatId, scope) === "fork"
          const forkOwner = forkChild ? control?.getCurrent().owner : null
          if (forkChild && (forkOwner?.kind !== "native" || !forkOwner.validate_lease())) return
          if (!forkChild) await tldwClient.initialize().catch(() => null)

          let savedRoleplay = useStoreMessageOption.getState().serverChatRoleplaySetup
          let assistantName = "Assistant"
          let chatTitle = serverChatTitle || ""
          let characterId = serverChatCharacterId ?? null
          let assistantKind = serverChatAssistantKind
          let assistantId = serverChatAssistantId
          let personaMemoryMode = serverChatPersonaMemoryMode
          let restoreAssistantSelection = true

          // Required identity errors use the loader failure path; profile enrichment stays optional.
          if (!serverChatMetaLoaded) {
            const chat = await tldwClient.getChat(
              serverChatId,
              forkOwner?.kind === "native"
                ? { scope: forkOwner.scope, requestScope: forkOwner.request_scope, signal: snapshot.scopeSignal }
                : { scope, signal: snapshot.scopeSignal, requestScope: snapshot.requestScope }
            )
            if (!canCommitCurrentLoad()) {
              return
            }
            const validatedServerChatId = validateCachedServerChatId({
              cachedId: serverChatId,
              serverScope: {
                scope_type: String((chat as any)?.scope_type || ""),
                workspace_id:
                  typeof (chat as any)?.workspace_id === "string"
                    ? (chat as any).workspace_id
                    : null
              },
              expectedScope: scope || { type: "global" }
            })
            if (!validatedServerChatId) {
              if (selectionRef.current) {
                await rejectCurrentOwner("server_chat_scope_mismatch")
              } else {
                setMessages([])
                setHistory([])
                setServerChatTitle(null)
                clearRejectedChat()
              }
              return
            }
            savedRoleplay = readSavedRoleplayPresentation(chat)
            useStoreMessageOption.getState().setServerChatRoleplaySetup(savedRoleplay)
            const meta = chat as unknown as Record<string, unknown>
            chatTitle = String(meta?.title || chatTitle || "")
            const resolvedAssistantIdentity =
              resolveServerChatAssistantIdentity(meta)
            assistantKind = resolvedAssistantIdentity.assistantKind
            assistantId = resolvedAssistantIdentity.assistantId
            characterId = resolvedAssistantIdentity.characterId
            personaMemoryMode = resolvedAssistantIdentity.personaMemoryMode
            restoreAssistantSelection = getSelectedAssistantOperationRevision() === ownedSelectionRevision
            setServerChatTitle(chatTitle || "")
            setServerChatCharacterId(characterId)
            setServerChatAssistantKind(assistantKind)
            setServerChatAssistantId(assistantId)
            setServerChatPersonaMemoryMode(personaMemoryMode)
            setServerChatState(
              normalizeConversationState(
                (meta?.state as string | null | undefined) ??
                  (meta?.conversation_state as string | null | undefined)
              )
            )
            setServerChatVersion(
              typeof meta?.version === "number" ? meta.version : null
            )
            setServerChatTopic(
              typeof meta?.topic_label === "string"
                ? meta.topic_label
                : null
            )
            setServerChatClusterId(
              typeof meta?.cluster_id === "string" ? meta.cluster_id : null
            )
            setServerChatSource(
              typeof meta?.source === "string" ? meta.source : null
            )
            setServerChatExternalRef(
              typeof meta?.external_ref === "string"
                ? meta.external_ref
                : null
            )
            setServerChatMetaLoaded(true)
          }

          const deferredAssistantPresentationPromise = (async () => {
            if (!restoreAssistantSelection) return null
            let syncedSettings = null
            if (assistantKind == null && characterId == null) {
              try {
                // The settings sync writes local and server settings; temporary reads skip it.
                syncedSettings = forkChild ? control?.getCurrent().forkSettings ?? null : temporaryChat ? null : await syncChatSettingsForServerChat({
                  historyId: null,
                  serverChatId,
                  scope,
                  requestScope: snapshot!.requestScope,
                  signal: snapshot!.scopeSignal,
                  validate_lease: canCommitCurrentLoad,
                  allowScratchFallback: false
                })
              } catch {
                syncedSettings = null
              }
            }

            if (savedRoleplay && assistantKind === "character") {
              if (!canCommitCurrentLoad()) return null
              const selection = characterToAssistantSelection(savedRoleplay)
              if (!(await applyOwnedAssistantSelection(selection))) return null
              return { assistantName: savedRoleplay.name, assistantAvatarUrl: null }
            }
            if (assistantKind === "persona" && assistantId) {
              try {
                const persona = await tldwClient.getPersonaProfile(assistantId, {
                  signal: snapshot!.scopeSignal, requestScope: snapshot!.requestScope
                })
                if (persona) {
                  if (!canCommitCurrentLoad()) {
                    return null
                  }
                  const nextAssistantName = persona.name || "Persona"
                  const selection = personaToAssistantSelection({
                    ...persona,
                    id: assistantId,
                    name: nextAssistantName
                  })
                  if (!await applyOwnedAssistantSelection(selection)) return null
                  return {
                    assistantName: nextAssistantName,
                    assistantAvatarUrl: selection?.avatar_url ?? null
                  }
                }
              } catch (error) {
                reportDeferredAssistantPresentationError({
                  stage: "persona-profile",
                  assistantKind,
                  assistantId,
                  characterId: resolveDeferredCharacterId(characterId),
                  error
                })
                if (!canCommitCurrentLoad()) {
                  return null
                }
                const selection = personaToAssistantSelection({
                  id: assistantId,
                  name: "Persona"
                })
                if (!await applyOwnedAssistantSelection(selection)) return null
                return {
                  assistantName: selection?.name || "Persona",
                  assistantAvatarUrl: selection?.avatar_url ?? null
                }
              }
            } else if (characterId != null) {
              try {
                const character = await tldwClient.getCharacter(characterId, {
                  signal: snapshot!.scopeSignal, requestScope: snapshot!.requestScope
                })
                if (character) {
                  if (!canCommitCurrentLoad()) {
                    return null
                  }
                  const selection = characterToAssistantSelection({
                    ...character,
                    id: String(character.id ?? characterId)
                  })
                  if (!await applyOwnedAssistantSelection(selection)) return null
                  return {
                    assistantName:
                      selection?.name ||
                      character.name ||
                      character.title ||
                      assistantName,
                    assistantAvatarUrl: selection?.avatar_url ?? null
                  }
                }
              } catch (error) {
                reportDeferredAssistantPresentationError({
                  stage: "character-profile",
                  assistantKind,
                  assistantId,
                  characterId: resolveDeferredCharacterId(characterId),
                  error
                })
              }
              if (!canCommitCurrentLoad()) {
                return null
              }
              const fallbackState = resolveEffectiveAssistantState({
                tracked: {
                  assistantKind,
                  assistantId,
                  characterId
                },
                draftSelection: selectedAssistantRef.current
              })
              const selection =
                effectiveAssistantStateToSelection(fallbackState)
              if (selection) {
                if (!await applyOwnedAssistantSelection(selection)) return null
                return {
                  assistantName: selection.name,
                  assistantAvatarUrl: selection.avatar_url ?? null
                }
              }
              if (!await applyOwnedAssistantSelection(null)) return null
              return null
            }

            if (!canCommitCurrentLoad()) {
              return null
            }
            const effectiveAssistantState = resolveEffectiveAssistantState({
              tracked: {
                assistantKind,
                assistantId,
                characterId
              },
              settings: syncedSettings
            })
            const selection =
              effectiveAssistantStateToSelection(effectiveAssistantState)
            if (selection) {
              if (!await applyOwnedAssistantSelection(selection)) return null
              return {
                assistantName: selection.name,
                assistantAvatarUrl: selection.avatar_url ?? null
              }
            }
            if (!await applyOwnedAssistantSelection(null)) return null
            return null
          })()

          pendingAssistantPresentation = deferredAssistantPresentationPromise

          const list = forkChild ? [] : await fetchAllServerChatMessages(
            ({ limit, offset, signal }) =>
              tldwClient.listChatMessages(
                serverChatId,
                {
                  include_deleted: "false",
                  include_metadata: "true",
                  include_images: "true",
                  render_placeholders: assistantKind === "character" || characterId != null ? "true" : "false",
                  limit,
                  offset
                },
                { signal, scope, requestScope: snapshot!.requestScope }
              ),
            {
              signal: controller.signal
            }
          )

          if (!canCommitCurrentLoad()) return
          const currentSelection = selectionRef.current?.getCurrent()
          if (selectionRef.current && !temporaryChat && !(currentSelection?.owner?.kind === "native" && currentSelection.owner.conversation_id === serverChatId && currentSelection.capture)) {
            if (!await selectionRef.current.loadConversation({ serverChatId, scope, temporary: temporaryChat })) return
            selectionCurrent = selectionRef.current.fence()
            if (!canCommitCurrentLoad()) return
          }
          const hasSelectedHistory = selectionRef.current?.getCurrent().capture?.status === "captured"
          // CM-N2: without a selected history, show the newest path, not every alternative reply.
          const fileOwnerKey = serverChatMirrorOwnerKey(snapshot!)
          useSavedChatFileIndex.setState({ ownerKey: fileOwnerKey, chatId: serverChatId,
            files: Object.fromEntries(list.filter(row => row.attachments?.length).map(row => [row.id, row.attachments!])) })
          const mappedMessages = mapServerChatMessagesToPlaygroundMessages({
            fileOwnerKey,
            serverMessages: serverChatActivePath(list).messages,
            assistantName,
            characterId
          })
          if (!canCommitCurrentLoad()) {
            return
          }
          const currentMessages = messagesRef.current
          const shouldPreserveLocal = shouldPreserveLocalMessagesForServerLoad({
            currentMessages, serverMessages: mappedMessages,
            isStreaming: streamingRef.current, isProcessing: processingRef.current
          })
          const shouldPreserveAtCommit = shouldPreserveLocalMessagesForServerLoad({
            currentMessages: messagesRef.current, serverMessages: mappedMessages,
            isStreaming: streamingRef.current, isProcessing: processingRef.current
          })
          const active = selectionRef.current
            ? shouldPreserveLocal || shouldPreserveAtCommit
            : streamingRef.current || processingRef.current
          if (!hasSelectedHistory && !active) {
            const merged = reconcileServerChatMessages(useStoreMessageOption.getState().messages, mappedMessages)
            setHistory(excludeLocalRagDiagnostics(merged).map(message => ({ role: message.role ?? (message.isBot ? "assistant" : "user"), content: message.message, image: message.images?.[0], images: message.images, messageType: message.messageType })))
            setMessages(merged)
          }
          const shouldApplyDeferredAssistantPresentation = !hasSelectedHistory && !active
          if (shouldApplyDeferredAssistantPresentation) {
            void deferredAssistantPresentationPromise
              .then((presentation) => {
                if (!presentation || !canCommitCurrentLoad()) {
                  return
                }
                setMessages((currentMessages) =>
                  applyAssistantPresentationToMessages({
                    messages: currentMessages,
                    assistantName: presentation.assistantName,
                    assistantAvatarUrl: presentation.assistantAvatarUrl
                  })
                )
              })
              .catch((error) => {
                reportDeferredAssistantPresentationError({
                  stage: "presentation-apply",
                  assistantKind,
                  assistantId,
                  characterId: resolveDeferredCharacterId(characterId),
                  error
                })
              })
          }
          if (!selectionRef.current && !temporaryChat && !active) {
            if (!canCommitCurrentLoad()) {
              return
            }
            const beforeMirror = useStoreMessageOption.getState().messages
            try {
              const localHistoryId = await ensureServerChatHistoryId(
                serverChatId,
                chatTitle || undefined,
                snapshot.scopeSignal,
                snapshot
              )
              if (!canCommitCurrentLoad()) {
                return
              }
              if (localHistoryId) {
                try {
                  await syncChatSettingsForServerChat({
                    historyId: localHistoryId,
                    serverChatId,
                    scope,
                    requestScope: snapshot.requestScope,
                    signal: snapshot.scopeSignal,
                    validate_lease: canCommitCurrentLoad,
                    allowScratchFallback: false
                  })
                } catch {
                  // Best-effort settings sync.
                }
                if (!canCommitCurrentLoad() || streamingRef.current || processingRef.current) return
                const mirror = await reconcileServerChatMirror({
                  historyId: localHistoryId, chatId: serverChatId,
                  ownerKey: serverChatMirrorOwnerKey(snapshot), messages: mappedMessages,
                  localMessages: useStoreMessageOption.getState().messages,
                  signal: snapshot.scopeSignal
                })
                if (!canCommitCurrentLoad() || streamingRef.current || processingRef.current ||
                  useStoreMessageOption.getState().historyId !== localHistoryId) return
                const shown = useStoreMessageOption.getState().messages
                const shownIds = new Set(shown.map(message => message.id))
                const merged = reconcileServerChatMessages(
                  shown,
                  // Stored rows are sorted by time, so an unsaved turn keeps its place on screen instead.
                  formatToMessage(mirror.rows.filter(row => row.serverMessageId || !shownIds.has(row.id))),
                  beforeMirror
                ).map(message => {
                  const id = message.serverMessageId ? mirror.localIds.get(message.serverMessageId) : undefined
                  return id && message.id !== id ? { ...message, id } : message
                })
                setHistory(excludeLocalRagDiagnostics(merged).map(message => ({ role: message.role ?? (message.isBot ? "assistant" : "user"), content: message.message, image: message.images?.[0], images: message.images, messageType: message.messageType })))
                setMessages(merged)
              }
            } catch {
              if (!canCommitCurrentLoad()) {
                return
              }
              // Local mirror is best-effort for server chats.
            }
          }
          if (!canCommitCurrentLoad()) {
            return
          }
          if (chatTitle) {
            updatePageTitle(chatTitle)
          }
          didLoadSuccessfully = true
          setServerChatLoadError(null)
          setServerChatLoadState("loaded")
        } catch (error: unknown) {
          if (isExplicitRequestCancellation(error) || !canCommitCurrentLoad()) return
          if (isMissingServerChatReferenceError(error) || isDeniedServerChatError(error)) {
            if (selectionRef.current) {
              await rejectCurrentOwner(
                isMissingServerChatReferenceError(error) ? "server_chat_not_found" : "server_chat_access_denied",
                error
              )
            } else {
              setMessages([])
              setHistory([])
              setServerChatTitle(null)
              updatePageTitle()
              clearRejectedChat()
            }
            return
          }
          const detail = error instanceof Error ? error.message : typeof error === "string" ? error : null
          const feedback = recordLoadFailure(detail, error)
          notifyServerChatLoadFailure({
            notification, feedback, messagesShown: useStoreMessageOption.getState().messages.length
          })
        } finally {
          clearOwnedLoading(controller, selectionIntent)
          // An unqualified replacement must release the aborted predecessor,
          // but the controller check still protects any successor that claimed it.
          if (previousLoadingController?.signal.aborted) {
            clearOwnedLoading(previousLoadingController, selectionIntent)
          }
          // Messages are ready independently of optional profile enrichment.
          // Keep this load's authority alive until that guarded work settles.
          await pendingAssistantPresentation?.catch(() => undefined)
          stopWatchingAuthority?.()
          snapshot?.release()
          if (serverChatLoadRef.current.controller === controller) {
            serverChatLoadRef.current = {
              chatId: serverChatId,
              controller: null,
              inFlight: false,
              loaded: didLoadSuccessfully
            }
          }
        }
      }

      void loadServerChat()
    }, 200)

    return () => {
      if (serverChatDebounceRef.current.timer) {
        clearTimeout(serverChatDebounceRef.current.timer)
        serverChatDebounceRef.current.timer = null
      }
    }
  }, [
    clearOwnedLoading,
    enabled,
    selectionIntent,
    assistantMeta?.isLoading,
    ensureServerChatHistoryId,
    notification,
    serverChatAssistantId,
    serverChatAssistantKind,
    serverChatCharacterId,
    serverChatId,
    serverChatMetaLoaded,
    serverChatPersonaMemoryMode,
    serverChatTitle,
    setHistory,
    setIsLoading,
    setMessages,
    setSelectedAssistant,
    setServerChatAssistantId,
    setServerChatAssistantKind,
    setServerChatCharacterId,
    setServerChatClusterId,
    setServerChatExternalRef,
    setServerChatId,
    setServerChatLoadError,
    setServerChatLoadState,
    setServerChatMetaLoaded,
    setServerChatPersonaMemoryMode,
    setServerChatSource,
    setServerChatState,
    setServerChatTitle,
    setServerChatTopic,
    setServerChatVersion,
    scope,
    t,
    temporaryChat
  ])
}
