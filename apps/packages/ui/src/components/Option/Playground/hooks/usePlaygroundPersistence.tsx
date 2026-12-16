import { temporaryChatCopy } from "@/utils/chat-persistence-status"
import { excludeLocalRagDiagnostics } from "@/utils/local-rag-diagnostic"
import React from "react"
import { useHistorySelectionContext } from "@/hooks/chat/useHistorySelection"
import { useStoreMessageOption, type Message } from "@/store/option"
import { usePlaygroundSessionStore } from "@/store/playground-session"
import { acknowledgePromotedChatMessage, serverChatMirrorOwnerKey } from "@/db/dexie/server-chat-mirror"
import { getChatPromotionBlocker } from "@/db/dexie/chat-promotion"
import { Modal } from "antd"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { usePersistenceMode } from "@/hooks/playground"
import { getPersistenceModeLabel } from "@/hooks/playground/usePersistenceMode"
import {
  beginServerChatWrite,
  type ServerChatWriteOutcome
} from "@/store/server-chat-save-status"
import type { Character } from "@/types/character"
import { type AssistantSelectionMode } from "@/types/assistant-selection"
import { WEBUI_CHAT_SOURCE } from "@/utils/character-chat-session"
import {
  loadServicePromptSnapshot,
  type ServicePromptSnapshot
} from "@/services/service-prompts"
import { isRequestConfigScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import { isExplicitRequestCancellation } from "@/services/request-events"
import { describeChatSaveError } from "@/utils/server-error-message"
import {
  clearChatPromotion,
  isChatPromotionIncompleteError,
  retryChatPromotion,
  trackChatPromotion
} from "@/services/pending-chat-promotion"

const chatSavePreconditionCopy = {
  offline: {
    key: "common:requestError.chatSaveReconnect",
    text: "Reconnect to the server, then retry saving this chat."
  },
  historyChanged: {
    key: "common:requestError.chatSaveHistoryChanged",
    text: "The saved chat history changed. Keep this chat and check the history on the server before trying again."
  }
} as const

class ChatSavePreconditionError extends Error {
  constructor(readonly reason: keyof typeof chatSavePreconditionCopy) {
    super(reason)
  }
}

// ---------------------------------------------------------------------------
// Deps interface
// ---------------------------------------------------------------------------

export interface UsePlaygroundPersistenceDeps {
  isFireFoxPrivateMode: boolean
  isConnectionReady: boolean
  temporaryChat: boolean
  setTemporaryChat: (value: boolean) => void
  serverChatId: string | null
  setServerChatId: (id: string) => void
  historyId: string | null
  serverChatState: string | null
  setServerChatState: (state: string) => void
  serverChatSource: string | null
  setServerChatSource: (source: string | null) => void
  setServerChatVersion: (version: number | null) => void
  setServerChatMetaLoaded: (loaded: boolean) => void
  setServerChatCharacterId: (id: string | number | null) => void
  setServerChatAssistantKind: (kind: "character" | "persona" | null) => void
  setServerChatAssistantId: (id: string | number | null) => void
  setServerChatPersonaMemoryMode: (
    mode: "read_only" | "read_write" | null
  ) => void
  messages?: Message[]
  setMessages?: (updater: (messages: Message[]) => Message[]) => void
  history: Array<{ role: string; content?: string; image?: string }>
  clearChat: () => boolean | void
  selectedCharacter: Character | null
  selectedAssistantMode: AssistantSelectionMode | null
  characterWorkflowActive?: boolean
  assistantOverlayActive: boolean
  serverPersistenceHintSeen: boolean
  setServerPersistenceHintSeen: (value: boolean) => void
  invalidateServerChatHistory: () => void
  navigate: (path: string) => void
  notificationApi: {
    destroy?: (key?: string) => void
    error: (opts: Record<string, any>) => void
    warning: (opts: Record<string, any>) => void
    info: (opts: Record<string, any>) => void
    success: (opts: Record<string, any>) => void
  }
  t: (key: string, defaultValueOrOptions?: any, options?: any) => string
}

// ---------------------------------------------------------------------------
// Hook
// ---------------------------------------------------------------------------

export function usePlaygroundPersistence(deps: UsePlaygroundPersistenceDeps) {
  const selection = useHistorySelectionContext()
  const {
    isFireFoxPrivateMode,
    isConnectionReady,
    temporaryChat,
    setTemporaryChat,
    serverChatId,
    setServerChatId,
    serverChatState,
    setServerChatState,
    serverChatSource,
    setServerChatSource,
    setServerChatVersion,
    history,
    clearChat,
    selectedAssistantMode,
    characterWorkflowActive = false,
    assistantOverlayActive,
    serverPersistenceHintSeen,
    setServerPersistenceHintSeen,
    invalidateServerChatHistory,
    notificationApi,
    t
  } = deps

  const [showServerPersistenceHint, setShowServerPersistenceHint] =
    React.useState(false)
  const serverSaveInFlightRef = React.useRef(false)
  const retiredAutoSaveHistoriesRef = React.useRef(new WeakSet<UsePlaygroundPersistenceDeps["history"]>())
  const activeSaveControllerRef = React.useRef<AbortController | null>(null)
  const latestDepsRef = React.useRef(deps)
  latestDepsRef.current = deps
  React.useEffect(() => () => activeSaveControllerRef.current?.abort(), [])
  React.useEffect(
    () => () => clearChatPromotion(setServerChatId, deps.historyId),
    [setServerChatId, deps.historyId, temporaryChat]
  )
  const historyRef = React.useRef(history)
  const selectedAssistantModeRef = React.useRef(selectedAssistantMode)
  const characterWorkflowActiveRef = React.useRef(characterWorkflowActive)
  const assistantOverlayActiveRef = React.useRef(assistantOverlayActive)
  const serverChatStateRef = React.useRef(serverChatState)
  const serverChatSourceRef = React.useRef(serverChatSource)
  const serverPersistenceHintSeenRef = React.useRef(serverPersistenceHintSeen)

  React.useEffect(() => {
    historyRef.current = history
  }, [history])

  React.useEffect(() => {
    selectedAssistantModeRef.current = selectedAssistantMode
  }, [selectedAssistantMode])

  React.useEffect(() => {
    characterWorkflowActiveRef.current = characterWorkflowActive
  }, [characterWorkflowActive])

  React.useEffect(() => {
    assistantOverlayActiveRef.current = assistantOverlayActive
  }, [assistantOverlayActive])

  React.useEffect(() => {
    serverChatStateRef.current = serverChatState
  }, [serverChatState])

  React.useEffect(() => {
    serverChatSourceRef.current = serverChatSource
  }, [serverChatSource])

  React.useEffect(() => {
    serverPersistenceHintSeenRef.current = serverPersistenceHintSeen
  }, [serverPersistenceHintSeen])

  const { persistenceKind, persistenceTooltip, focusConnectionCard } =
    usePersistenceMode({
      temporaryChat,
      serverChatId
    })



  const privateChatLocked = temporaryChat && history.length > 0

  const handleToggleTemporaryChat = React.useCallback(
    (next: boolean) => {
      if (isFireFoxPrivateMode) {
        notificationApi.error({
          message: t(
            "common:privateModeSaveErrorTitle",
            "tldw can't save data"
          ),
          description: t(
            "playground:errors.privateModeDescription",
            "Firefox Private Mode does not support saving chat. Temporary chat is enabled by default. More fixes coming soon."
          )
        })
        return
      }

      const hasExistingHistory = history.length > 0

      if (!next && temporaryChat && hasExistingHistory) {
        notificationApi.warning({
          message: t(
            "playground:composer.privateChatLockedTitle",
            temporaryChatCopy.lockedTitle
          ),
          description: t(
            "playground:composer.privateChatLockedBody",
            temporaryChatCopy.lockedBody
          )
        })
        return
      }

      if (next && hasExistingHistory) {
        Modal.confirm({
          title: t(
            "playground:composer.tempChatConfirmTitle",
            temporaryChatCopy.startTitle
          ),
          content: t(
            "playground:composer.tempChatConfirmContent",
            temporaryChatCopy.startBody
          ),
          okText: t("common:confirm", "Confirm"),
          cancelText: t("common:cancel", "Cancel"),
          onOk: () => {
            if (clearChat() === false) return
            setTemporaryChat(next)
            const modeLabel = getPersistenceModeLabel(t, next)
            notificationApi.info({
              message: modeLabel,
              placement: "bottomRight",
              duration: 2.5
            })
          }
        })
        return
      }

      if (hasExistingHistory && clearChat() === false) return
      setTemporaryChat(next)

      const modeLabel = getPersistenceModeLabel(t, next)

      notificationApi.info({
        message: modeLabel,
        placement: "bottomRight",
        duration: 2.5
      })
    },
    [
      clearChat,
      history.length,
      notificationApi,
      setTemporaryChat,
      t,
      temporaryChat
    ]
  )

  const handleSaveChatToServer = React.useCallback(async (options?: { promoteTemporary?: boolean }) => {
    const promotingTemporary = Boolean(options?.promoteTemporary)
    if (promotingTemporary && isFireFoxPrivateMode) {
      notificationApi.error({
        message: t(
          "common:privateModeSaveErrorTitle",
          "tldw Assistant can't save data"
        ),
        description: t(
          "playground:errors.privateModeDescription",
          "Firefox Private Mode does not support saving chat. Temporary chat is enabled by default. More fixes coming soon."
        )
      })
      return
    }
    if (promotingTemporary && !isConnectionReady) {
      notificationApi.warning({
        message: t("playground:temporary.saveOfflineTitle", "Server unavailable"),
        description: t(
          "playground:temporary.saveOfflineDescription",
          "Connect to your server before saving this temporary chat to history."
        )
      })
      return
    }
    const isUnownedDraft = () => {
      const current = selection?.getCurrent()
      return !current || (current.status === "idle" && !current.owner && !current.view)
    }
    if (serverSaveInFlightRef.current || !isUnownedDraft()) return
    const selectionCurrent = selection?.fence() || (() => true)
    const canContinue = () => selectionCurrent() && isUnownedDraft()
    serverSaveInFlightRef.current = true
    const controller = new AbortController()
    activeSaveControllerRef.current = controller
    const capturedHistoryId = latestDepsRef.current.historyId
    const capturedHistory = latestDepsRef.current.history
    const capturedSource = useStoreMessageOption.getState()
    const capturedSession = usePlaygroundSessionStore.getState()
    let createdChatId: string | null = null
    let confirmedNormalCreate = false
    const acknowledgedIds: string[] = []
    let requestSnapshot: ServicePromptSnapshot | undefined
    const translateRequestCopy = (key: string, { defaultValue }: { defaultValue: string }) =>
      t(key, defaultValue)
    const isCurrentSave = () => {
      const current = latestDepsRef.current
      const source = useStoreMessageOption.getState()
      const session = usePlaygroundSessionStore.getState()
      const currentSave = (
        !controller.signal.aborted &&
        canContinue() &&
        !requestSnapshot?.scopeSignal.aborted &&
        (promotingTemporary || (!current.temporaryChat && !source.temporaryChat)) &&
        current.historyId === capturedHistoryId && source.historyId === capturedHistoryId &&
        source.chatDraftAddress === capturedSource.chatDraftAddress &&
        source.chatDraftRevision === capturedSource.chatDraftRevision &&
        session.restoreRevision === capturedSession.restoreRevision &&
        session.sourceSelectionRevision === capturedSession.sourceSelectionRevision &&
        (source.serverChatId === capturedSource.serverChatId ||
          (createdChatId !== null && source.serverChatId === createdChatId)) &&
        current.history.length > 0 &&
        (!current.serverChatId || current.serverChatId === createdChatId)
      )
      if (!currentSave) {
        // History reconstruction can publish a canonical array before the
        // original render updates. Both belong to this retired transcript.
        retiredAutoSaveHistoriesRef.current.add(capturedHistory)
        retiredAutoSaveHistoriesRef.current.add(capturedSource.history)
      }
      return currentSave
    }
    const requireConnectionReady = () => {
      if (!latestDepsRef.current.isConnectionReady) {
        throw new ChatSavePreconditionError("offline")
      }
    }
    const reportSaveStartFailure = (error: unknown) => {
      if (
        isExplicitRequestCancellation(error) ||
        isRequestConfigScopeChangedError(error) ||
        isChatPromotionIncompleteError(error) ||
        !isCurrentSave()
      ) return
      notificationApi.error({
        message: t("common:error.label", "Error"),
        description: describeChatSaveError(error, translateRequestCopy, "preflight")
      })
    }
    try {
      const retry = retryChatPromotion(setServerChatId, capturedHistoryId)
      if (retry) {
        await retry
        return
      }
      const capturedMessages = (latestDepsRef.current.messages || []).map(message => ({ ...message, images: [...(message.images || [])] }))
      const snapshot = historyRef.current
        .map((msg) => ({
          role: ["system", "assistant", "user"].includes(msg.role)
            ? msg.role
            : "user",
          content: (msg.content || "").trim()
        }))
        .filter((msg) => msg.content)
      // Pair the immutable, ordered transcript once. Never search equal text in
      // a changing array or assign one receipt to several identical messages.
      const visible = excludeLocalRagDiagnostics(capturedMessages).filter(message => (message.role || (message.isBot ? "assistant" : "user")) !== "system" && message.message.trim())
      const transcript = snapshot.filter(message => message.role !== "system")
      const aligned = new Set(visible.map(message => message.id)).size === visible.length &&
        visible.length === transcript.length && visible.every((message, index) =>
        Boolean(message.id) && (message.role || (message.isBot ? "assistant" : "user")) === transcript[index].role &&
        message.message.trim() === transcript[index].content && !message.images?.some(Boolean))
      let visibleIndex = 0
      const sources = snapshot.map(message => message.role === "system" ? undefined : aligned ? visible[visibleIndex++] : undefined)
      if (
        !isConnectionReady ||
        (!promotingTemporary && temporaryChat) ||
        serverChatId ||
        snapshot.length === 0
      ) {
        return
      }
      const isOverlaySelection =
        assistantOverlayActiveRef.current ||
        selectedAssistantModeRef.current === "overlay"
      const selectedAssistantMode = selectedAssistantModeRef.current
      if (!isOverlaySelection && selectedAssistantMode === "tracked") {
        return
      }
      const characterWorkflowNeedsTrackedCharacter =
        characterWorkflowActiveRef.current && !isOverlaySelection
      if (characterWorkflowNeedsTrackedCharacter) {
        return
      }
      await trackChatPromotion(
        setServerChatId,
        capturedHistoryId,
        loadServicePromptSnapshot([], { signal: controller.signal }).catch(error => {
          // The tracker aborts this attempt when it releases a failed preflight.
          reportSaveStartFailure(error)
          throw error
        }),
        async (scopeSnapshot, acknowledgePublication) => {
          requestSnapshot = scopeSnapshot
          if (!isCurrentSave()) return
          requireConnectionReady()
          // Never copy a chat the history selection owns (it writes its own
          // turns) or one already on the server: on return to /chat the
          // transcript here can be stale, which left empty server chats
          // (CS-N3, #3104).
          if (!createdChatId) {
            const blocker = await getChatPromotionBlocker(capturedHistoryId)
            if (blocker || !isCurrentSave()) return
          }
          const firstUser = snapshot.find((m) => m.role === "user")
          const explicitSource =
            serverChatSourceRef.current &&
            serverChatSourceRef.current.trim().length > 0
              ? serverChatSourceRef.current.trim()
              : null
          const fallbackTitle =
            explicitSource === "extension"
              ? t(
                  "playground:composer.persistence.serverDefaultTitle",
                  "Extension chat"
                )
              : t(
                  "playground:composer.persistence.serverWebUiDefaultTitle",
                  "WebUI chat"
                )
          const titleSource =
            typeof firstUser?.content === "string" &&
            firstUser.content.trim().length > 0
              ? firstUser.content.trim()
              : fallbackTitle
          const title =
            titleSource.length > 80
              ? `${titleSource.slice(0, 77)}…`
              : titleSource

          const createPayload = {
            title,
            state: serverChatStateRef.current || "in-progress",
            source: explicitSource || WEBUI_CHAT_SOURCE
          }
          const requestOptions = {
            signal: requestSnapshot.scopeSignal,
            requestScope: requestSnapshot.requestScope
          }
          // Every resumed conversation needs a fresh prefix check, including
          // readiness pauses after an acknowledged create or message write.
          const reconcileExistingChat = createdChatId !== null
          // The server chat id is published before its messages are written, so
          // the whole promotion is one tracked write: labels say "saving" until
          // every message is acknowledged, and "failed" if promotion stops early
          // (CS-03, #3104).
          let endPromotionWrite = createdChatId
            ? beginServerChatWrite(createdChatId)
            : null
          let promotionOutcome: ServerChatWriteOutcome = "failed"
          try {
            if (!createdChatId) {
              const created = await tldwClient.createChat(
                createPayload,
                requestOptions
              )
              const rawId =
                (created as any)?.id ?? (created as any)?.chat_id ?? created
              const cid = rawId != null ? String(rawId) : ""
              if (!isCurrentSave()) {
                // The save was abandoned while the chat was being created.
                // Nothing refers to the new chat yet, so delete it rather
                // than leave an empty server chat behind (CS-N3, #3104).
                if (cid) {
                  try {
                    await tldwClient.deleteChat(cid, {
                      hardDelete: true,
                      requestScope: scopeSnapshot.requestScope
                    })
                  } catch {
                    // Best effort: the chat is unreferenced either way.
                  }
                }
                return
              }
              if (!cid) {
                throw new Error("Failed to create server chat")
              }
              createdChatId = cid
              confirmedNormalCreate = Boolean(created && typeof created === "object" &&
                created.character_id == null && created.assistant_kind == null && created.assistant_id == null)
              endPromotionWrite = beginServerChatWrite(cid)
              setServerChatId(cid)
              if (!isCurrentSave() || useStoreMessageOption.getState().serverChatId !== cid) return
              acknowledgePublication(cid)
              if (!isCurrentSave()) return
              setServerChatState(
                (created as any)?.state ??
                  (created as any)?.conversation_state ??
                  serverChatStateRef.current ??
                  "in-progress"
              )
              if (!isCurrentSave()) return
              setServerChatSource(
                (created as any)?.source ?? serverChatSourceRef.current ?? null
              )
              if (!isCurrentSave()) return
              setServerChatVersion((created as any)?.version ?? null)
              if (!isCurrentSave()) return
              invalidateServerChatHistory()
              if (!isCurrentSave()) return
            }

            const cid = createdChatId
            const acknowledge = async (index: number, saved: { id: string; version?: number }) => {
              const source = sources[index]
              if (!source?.id || !isCurrentSave()) return
              await acknowledgePromotedChatMessage({
                historyId: capturedHistoryId, chatId: cid,
                ownerKey: serverChatMirrorOwnerKey(scopeSnapshot), source,
                serverMessageId: String(saved.id), version: saved.version,
                signal: scopeSnapshot.scopeSignal, isCurrent: isCurrentSave
              })
              if (!isCurrentSave()) return
              latestDepsRef.current.setMessages?.(current => current.map(message => {
                if (message.id !== source.id) return message
                if (message.serverMessageId && message.serverMessageId !== String(saved.id))
                  throw new ChatSavePreconditionError("historyChanged")
                return { ...message, serverMessageId: String(saved.id),
                  serverMessageVersion: message.serverMessageVersion ?? (message.message === source.message ? saved.version : undefined) }
              }))
            }
            if (reconcileExistingChat) {
              const stored = []
              for (let offset = 0; ; offset += 200) {
                requireConnectionReady()
                const batch = await tldwClient.listChatMessages(
                  cid,
                  { limit: 200, offset, render_placeholders: false },
                  { ...requestOptions, fresh: true }
                )
                if (!isCurrentSave()) return
                stored.push(...batch)
                if (stored.length > snapshot.length || batch.length < 200) break
              }
              const prefixMatches =
                stored.length >= acknowledgedIds.length &&
                stored.length <= snapshot.length &&
                stored.every(
                  (row, index) =>
                    Boolean(row.id) &&
                    (row.role || row.sender) === snapshot[index]?.role &&
                    row.content === snapshot[index]?.content &&
                    (!acknowledgedIds[index] ||
                      String(row.id) === acknowledgedIds[index])
                )
              if (!prefixMatches)
                throw new ChatSavePreconditionError("historyChanged")
              for (let index = 0; index < stored.length; index++) {
                await acknowledge(index, stored[index])
                if (!isCurrentSave()) return
              }
              acknowledgedIds.splice(
                0,
                acknowledgedIds.length,
                ...stored.map((row) => String(row.id))
              )
            }
            for (const msg of snapshot.slice(acknowledgedIds.length)) {
              if (!isCurrentSave()) return
              requireConnectionReady()
              const saved = await tldwClient.addChatMessage(
                cid,
                msg,
                requestOptions
              )
              if (!isCurrentSave()) return
              if (!saved?.id)
                throw new Error(
                  "The server did not confirm the saved message identity."
                )
              const index = acknowledgedIds.length
              acknowledgedIds.push(String(saved.id))
              await acknowledge(index, saved)
            }
            promotionOutcome = "saved"
          } finally {
            endPromotionWrite?.(promotionOutcome)
          }

          if (!isCurrentSave()) return
          if (confirmedNormalCreate) {
            const current = latestDepsRef.current
            current.setServerChatCharacterId(null)
            current.setServerChatAssistantKind(null)
            current.setServerChatAssistantId(null)
            current.setServerChatPersonaMemoryMode(null)
            current.setServerChatMetaLoaded(true)
          }
          if (!serverPersistenceHintSeenRef.current) {
            serverPersistenceHintSeenRef.current = true
            setServerPersistenceHintSeen(true)
            if (!isCurrentSave()) return
            setShowServerPersistenceHint(true)
          }
        },
        {
          abort: () => {
            controller.abort()
            isCurrentSave()
          },
          isSourceCurrent: isCurrentSave,
          onComplete: () => {
            notificationApi.destroy?.(`chat-promotion-${capturedHistoryId}`)
            if (promotingTemporary && isCurrentSave()) {
              useStoreMessageOption.getState().setTemporaryChat(false)
              notificationApi.success?.({
                message: t("playground:temporary.savedTitle", "Chat saved"),
                description: t(
                  "playground:temporary.savedDescription",
                  "This conversation is now saved in your server history."
                )
              })
            }
          },
          onFailure: (error, retrying) => {
            if (!isCurrentSave()) return
            const precondition = error instanceof ChatSavePreconditionError
              ? chatSavePreconditionCopy[error.reason]
              : null
            notificationApi.error({
              key: `chat-promotion-${capturedHistoryId}`,
              duration: 0,
              title: t(
                "playground:composer.persistence.incompleteTitle",
                "Chat saving is incomplete"
              ),
              description: precondition
                ? t(precondition.key, precondition.text)
                : describeChatSaveError(error, translateRequestCopy, createdChatId ? "incomplete" : "unconfirmed"),
              actions: (
                <button
                  type="button"
                  disabled={retrying}
                  onClick={() => {
                    if (isCurrentSave()) {
                      void handleSaveChatToServer({
                        promoteTemporary: promotingTemporary
                      })
                    }
                  }}
                >
                  {t(
                    "playground:composer.persistence.retrySave",
                    "Retry saving chat"
                  )}
                </button>
              )
            })
          }
        }
      )
    } catch (error) {
      reportSaveStartFailure(error)
    } finally {
      if (activeSaveControllerRef.current === controller) {
        activeSaveControllerRef.current = null
      }
      serverSaveInFlightRef.current = false
    }
  }, [
    selection,
    invalidateServerChatHistory,
    isConnectionReady,
    notificationApi,
    temporaryChat,
    serverChatId,
    setServerChatId,
    setServerPersistenceHintSeen,
    t,
    setServerChatState,
    setServerChatSource,
    setServerChatVersion
  ])

  // Explicit Temporary -> Durable promotion CTA listener (Horizon 1.3 / C05)
  React.useEffect(() => {
    if (typeof window === "undefined") return
    const handlePromoteTemporaryEvent = () => {
      if (!temporaryChat || serverChatId || history.length === 0) return
      void handleSaveChatToServer({ promoteTemporary: true })
    }
    window.addEventListener(
      "tldw:save-temporary-chat",
      handlePromoteTemporaryEvent
    )
    return () => {
      window.removeEventListener(
        "tldw:save-temporary-chat",
        handlePromoteTemporaryEvent
      )
    }
  }, [handleSaveChatToServer, history.length, serverChatId, temporaryChat])

  // Auto-save to server
  React.useEffect(() => {
    if (
      !isConnectionReady ||
      temporaryChat ||
      serverChatId ||
      history.length === 0 ||
      retiredAutoSaveHistoriesRef.current.has(history)
    ) {
      return
    }
    void handleSaveChatToServer()
  }, [
    handleSaveChatToServer,
    history,
    isConnectionReady,
    characterWorkflowActive,
    serverChatId,
    temporaryChat
  ])

  const handleDismissServerPersistenceHint = React.useCallback(() => {
    setShowServerPersistenceHint(false)
  }, [setShowServerPersistenceHint])

  return {
    persistenceKind,
    persistenceTooltip,
    focusConnectionCard,
    privateChatLocked,
    // The "saved on your server" hint is only true while the server copy is
    // acknowledged (CS-03, #3104).
    showServerPersistenceHint:
      showServerPersistenceHint && persistenceKind === "server",
    handleToggleTemporaryChat,
    handleSaveChatToServer,
    handleDismissServerPersistenceHint
  }
}

export type UsePlaygroundPersistenceReturn = ReturnType<
  typeof usePlaygroundPersistence
>
