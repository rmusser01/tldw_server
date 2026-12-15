import React from "react"
import { useStoreMessageOption, type Message } from "@/store/option"
import { generateID } from "@/db/dexie/helpers"
import { createSaveMessageOnSuccess } from "@/hooks/utils/messageHelpers"
import { updateActiveVariant } from "@/utils/message-variants"
import { useVoiceChatSettings } from "@/hooks/useVoiceChatSettings"
import { useSelectedModel } from "@/hooks/chat/useSelectedModel"

export interface VoiceTurnState {
  turnKey: string
  userId: string
  assistantId: string
  userText: string
  assistantText: string
  modelName: string
  ownerDraftRevision: number
  ownerHistoryId: string | null
  ownerServerChatId: string | null
  settled: boolean
}

const getStoreSnapshot = () => {
  try {
    const state =
      typeof useStoreMessageOption.getState === "function"
        ? useStoreMessageOption.getState()
        : null
    return {
      chatDraftRevision:
        typeof state?.chatDraftRevision === "number"
          ? state.chatDraftRevision
          : 0,
      historyId: state?.historyId ?? null,
      serverChatId: state?.serverChatId ?? null
    }
  } catch {
    return { chatDraftRevision: 0, historyId: null, serverChatId: null }
  }
}

export const useVoiceChatMessages = () => {
  const {
    messages,
    setMessages,
    history,
    setHistory,
    historyId,
    setHistoryId,
    temporaryChat
  } = useStoreMessageOption()
  const { voiceChatModel } = useVoiceChatSettings()
  const { selectedModel } = useSelectedModel()

  const saveMessageOnSuccess = React.useMemo(
    () => createSaveMessageOnSuccess(temporaryChat, setHistoryId),
    [temporaryChat, setHistoryId]
  )

  const turnsRef = React.useRef<Map<string, VoiceTurnState>>(new Map())
  const latestTurnKeyRef = React.useRef<string | null>(null)
  const settledTurnKeysRef = React.useRef<Set<string>>(new Set())
  const localTurnCounterRef = React.useRef(0)
  const [activeAssistantId, setActiveAssistantId] = React.useState<string | null>(null)

  const isTurnOwnerCurrent = React.useCallback((turn: VoiceTurnState): boolean => {
    const current = getStoreSnapshot()
    if (current.chatDraftRevision !== turn.ownerDraftRevision) return false
    if (
      turn.ownerServerChatId !== null &&
      current.serverChatId !== turn.ownerServerChatId
    ) {
      return false
    }
    return true
  }, [])

  const resolveTurn = React.useCallback(
    (turnId?: string): VoiceTurnState | null => {
      if (turnId) {
        return turnsRef.current.get(turnId) ?? null
      }
      const key = latestTurnKeyRef.current
      return key ? turnsRef.current.get(key) ?? null : null
    },
    []
  )

  const resetTurn = React.useCallback((turnId?: string) => {
    if (turnId) {
      turnsRef.current.delete(turnId)
      if (latestTurnKeyRef.current === turnId) {
        const remaining = Array.from(turnsRef.current.values()).filter(
          (entry) => !entry.settled
        )
        const last = remaining[remaining.length - 1] ?? null
        latestTurnKeyRef.current = last ? last.turnKey : null
        setActiveAssistantId(last ? last.assistantId : null)
      }
      return
    }
    turnsRef.current.clear()
    latestTurnKeyRef.current = null
    setActiveAssistantId(null)
  }, [])

  const beginTurn = React.useCallback(
    (text: string, turnId?: string): string | null => {
      const trimmed = text.trim()
      if (!trimmed) return null
      const turnKey =
        turnId && turnId.trim().length > 0
          ? turnId.trim()
          : `local-turn-${++localTurnCounterRef.current}`

      // Deduplicate if the same correlated turn_id arrives twice.
      if (
        turnsRef.current.has(turnKey) ||
        settledTurnKeysRef.current.has(turnKey)
      ) {
        return turnKey
      }

      const userId = generateID()
      const assistantId = generateID()
      const createdAt = Date.now()
      const modelName = String(voiceChatModel || selectedModel || "Assistant")
      const owner = getStoreSnapshot()

      const userMessage: Message = {
        isBot: false,
        name: "You",
        role: "user",
        message: trimmed,
        sources: [],
        createdAt,
        id: userId
      }

      const assistantMessage: Message = {
        isBot: true,
        name: modelName,
        role: "assistant",
        message: "▋",
        sources: [],
        createdAt: createdAt + 1,
        id: assistantId,
        modelName
      }

      const turnState: VoiceTurnState = {
        turnKey,
        userId,
        assistantId,
        userText: trimmed,
        assistantText: "",
        modelName,
        ownerDraftRevision: owner.chatDraftRevision,
        ownerHistoryId: owner.historyId ?? historyId ?? null,
        ownerServerChatId: owner.serverChatId,
        settled: false
      }

      turnsRef.current.set(turnKey, turnState)
      latestTurnKeyRef.current = turnKey
      setActiveAssistantId(assistantId)

      setMessages((prev) => [...prev, userMessage, assistantMessage])
      setHistory((prev) => [...prev, { role: "user", content: trimmed }])
      return turnKey
    },
    [historyId, selectedModel, setHistory, setMessages, voiceChatModel]
  )

  const appendAssistantDelta = React.useCallback(
    (delta: string, turnId?: string) => {
      const turn = resolveTurn(turnId)
      if (!turn || turn.settled || !isTurnOwnerCurrent(turn)) return
      const nextText = `${turn.assistantText}${delta}`
      turn.assistantText = nextText

      setMessages((prev) =>
        prev.map((message) =>
          message.id === turn.assistantId
            ? updateActiveVariant(message, { message: `${nextText}▋` })
            : message
        )
      )
    },
    [isTurnOwnerCurrent, resolveTurn, setMessages]
  )

  const finalizeAssistant = React.useCallback(
    async (text: string, turnId?: string) => {
      const turn = resolveTurn(turnId)
      if (!turn || turn.settled || settledTurnKeysRef.current.has(turn.turnKey)) {
        return
      }
      // Mark settled synchronously before async persistence to drop duplicate finals.
      turn.settled = true
      settledTurnKeysRef.current.add(turn.turnKey)

      if (!isTurnOwnerCurrent(turn)) {
        turnsRef.current.delete(turn.turnKey)
        return
      }

      const finalText = text || turn.assistantText

      setMessages((prev) =>
        prev.map((message) =>
          message.id === turn.assistantId
            ? updateActiveVariant(message, { message: finalText })
            : message
        )
      )

      setHistory((prev) => [...prev, { role: "assistant", content: finalText }])

      await saveMessageOnSuccess({
        historyId: turn.ownerHistoryId ?? historyId,
        setHistoryId,
        isRegenerate: false,
        selectedModel: turn.modelName,
        message: turn.userText,
        image: "",
        fullText: finalText,
        source: [],
        message_source: "server",
        userMessageId: turn.userId,
        assistantMessageId: turn.assistantId
      })

      resetTurn(turn.turnKey)
    },
    [
      historyId,
      isTurnOwnerCurrent,
      resetTurn,
      resolveTurn,
      saveMessageOnSuccess,
      setHistory,
      setHistoryId,
      setMessages
    ]
  )

  const interruptTurn = React.useCallback(
    async (turnId?: string, reason = "barge_in", partialTextOverride?: string) => {
      const turn = resolveTurn(turnId)
      if (!turn || turn.settled || settledTurnKeysRef.current.has(turn.turnKey)) {
        return
      }
      turn.settled = true
      settledTurnKeysRef.current.add(turn.turnKey)

      if (!isTurnOwnerCurrent(turn)) {
        turnsRef.current.delete(turn.turnKey)
        return
      }

      const finalText = (partialTextOverride ?? turn.assistantText).trim()
      const interruptedAt = Date.now()
      if (!finalText) {
        setMessages((prev) =>
          prev.filter((message) => message.id !== turn.assistantId)
        )
        resetTurn(turn.turnKey)
        return
      }

      setMessages((prev) =>
        prev.map((message) =>
          message.id === turn.assistantId
            ? updateActiveVariant(message, {
                message: finalText,
                generationInfo: {
                  ...(message.generationInfo || {}),
                  interrupted: true,
                  interruptionReason: reason,
                  interruptedAt
                }
              })
            : message
        )
      )

      setHistory((prev) => {
        const last = prev[prev.length - 1]
        if (last?.role === "assistant" && last.content === finalText) {
          return prev
        }
        return [...prev, { role: "assistant", content: finalText }]
      })

      await saveMessageOnSuccess({
        historyId: turn.ownerHistoryId ?? historyId,
        setHistoryId,
        isRegenerate: false,
        selectedModel: turn.modelName,
        message: turn.userText,
        image: "",
        fullText: finalText,
        source: [],
        message_source: "server",
        generationInfo: {
          interrupted: true,
          interruptionReason: reason,
          interruptedAt
        },
        userMessageId: turn.userId,
        assistantMessageId: turn.assistantId
      })

      resetTurn(turn.turnKey)
    },
    [
      historyId,
      isTurnOwnerCurrent,
      resetTurn,
      resolveTurn,
      saveMessageOnSuccess,
      setHistory,
      setHistoryId,
      setMessages
    ]
  )

  const failTurn = React.useCallback(
    async (reason: string, turnId?: string) => {
      await interruptTurn(turnId, reason)
    },
    [interruptTurn]
  )

  const abandonTurn = React.useCallback(
    (options?: { includeInHistory?: boolean }, turnId?: string) => {
      const turn = resolveTurn(turnId)
      if (!turn || turn.settled) return
      turn.settled = true
      settledTurnKeysRef.current.add(turn.turnKey)

      if (!isTurnOwnerCurrent(turn)) {
        turnsRef.current.delete(turn.turnKey)
        return
      }

      const finalText = turn.assistantText.trim()
      if (!finalText) {
        setMessages((prev) =>
          prev.filter((message) => message.id !== turn.assistantId)
        )
      } else {
        setMessages((prev) =>
          prev.map((message) =>
            message.id === turn.assistantId
              ? updateActiveVariant(message, { message: finalText })
              : message
          )
        )
        if (options?.includeInHistory ?? true) {
          setHistory((prev) => {
            const last = prev[prev.length - 1]
            if (last?.role === "assistant" && last.content === finalText) {
              return prev
            }
            return [...prev, { role: "assistant", content: finalText }]
          })
        }
      }
      resetTurn(turn.turnKey)
    },
    [isTurnOwnerCurrent, resetTurn, resolveTurn, setHistory, setMessages]
  )

  return {
    beginTurn,
    appendAssistantDelta,
    finalizeAssistant,
    interruptTurn,
    failTurn,
    abandonTurn,
    resetTurn,
    activeAssistantId,
    messages,
    history
  }
}
