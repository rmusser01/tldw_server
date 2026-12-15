import React from "react"
import { pageAssistDatabase } from "@/db/dexie/chat"
import { getChatToolState, getPromptById, saveChatToolState } from "@/db/dexie/helpers"
import { useStoreChatModelSettings } from "@/store/model"
import { useStoreMessageOption } from "@/store/option"
import {
  applyChatToolValues,
  captureChatToolValues,
  CHAT_TOOL_MODEL_KEYS,
  chatToolValuesFrom,
  legacyChatToolValues,
  newChatArrival
} from "@/utils/chat-tool-state"

const isSavedChat = (historyId: string | null): historyId is string =>
  Boolean(historyId) && historyId !== "temp"

const reportSaveFailure = (error: unknown) =>
  console.warn("Chat tool state could not be saved", error)

const saveLiveValues = (historyId: string) =>
  saveChatToolState({ history_id: historyId, ...captureChatToolValues(), updatedAt: Date.now() })

const readLegacyValues = async (historyId: string) => {
  const info = await pageAssistDatabase.getHistoryInfo(historyId)
  const lastUsed = info?.last_used_prompt ?? null
  let libraryContent: string | null = null
  if (lastUsed?.prompt_id && !lastUsed.prompt_content) {
    libraryContent = (await getPromptById(lastUsed.prompt_id))?.content ?? null
  }
  return legacyChatToolValues(lastUsed, libraryContent)
}

const READ_ATTEMPTS = 3

/** Retries a failed read (100 ms, then 200 ms) while the chat is still open; `onFailure` runs before each wait. */
const readWithRetry = async <T>(read: () => Promise<T>, stillHere: () => boolean, onFailure: () => void): Promise<T> => {
  for (let attempt = 1; ; attempt++) {
    try {
      return await read()
    } catch (error) {
      if (attempt === READ_ATTEMPTS || !stillHere()) throw error
      onFailure()
      await new Promise((resolve) => setTimeout(resolve, 100 * attempt))
    }
  }
}

/**
 * The one owner of each chat's web search, model tools, instructions and style in /chat.
 * Mount once (Playground). It loads a chat's record when the chat opens and saves every change.
 */
export function useChatToolState(): void {
  const historyId = useStoreMessageOption((state) => state.historyId)
  // The chat whose record finished loading; saves go only there.
  const loadedRef = React.useRef<string | null>(null)

  React.useEffect(() => {
    loadedRef.current = null
    if (!isSavedChat(historyId)) return
    // Decided now: the draft system's record says how this chat arrived.
    const arrival = newChatArrival(useStoreMessageOption.getState(), historyId)
    let cancelled = false
    const stillHere = () => !cancelled && useStoreMessageOption.getState().historyId === historyId
    // Do not persist a fabricated migration or show another chat's instructions.
    const showNothingYet = () => {
      if (stillHere() && arrival === "opened") applyChatToolValues(legacyChatToolValues(null))
    }
    void (async () => {
      try {
        const saved = await readWithRetry(() => getChatToolState(historyId), stillHere, showNothingYet)
        if (!stillHere()) return
        if (saved) {
          applyChatToolValues(chatToolValuesFrom(saved))
        } else if (arrival === "created") {
          // A chat just made from the draft keeps the draft's values.
          await saveLiveValues(historyId).catch(reportSaveFailure)
        } else {
          const legacy = await readWithRetry(() => readLegacyValues(historyId), stillHere, showNothingYet)
          if (!stillHere()) return
          applyChatToolValues(legacy)
          // A failed cache write must not discard the values we just read.
          await saveChatToolState({ history_id: historyId, ...legacy, updatedAt: Date.now() })
            .catch(reportSaveFailure)
        }
        if (stillHere()) loadedRef.current = historyId
      } catch (error) {
        // Saves stay off: writing what is shown now could overwrite the chat's real values.
        showNothingYet()
        console.warn("Chat tool state could not be loaded", error)
      }
    })()
    return () => {
      cancelled = true
    }
  }, [historyId])

  React.useEffect(() => {
    const save = () => {
      const id = loadedRef.current
      if (!id || useStoreMessageOption.getState().historyId !== id) return
      void saveLiveValues(id).catch(reportSaveFailure)
    }
    const stopOption = useStoreMessageOption.subscribe((state, previous) => {
      if (
        state.webSearch !== previous.webSearch ||
        state.toolChoice !== previous.toolChoice ||
        state.selectedSystemPrompt !== previous.selectedSystemPrompt
      )
        save()
    })
    const stopModel = useStoreChatModelSettings.subscribe((state, previous) => {
      // /chat taking or releasing its keys changes the live values without anyone editing them.
      if (state.chatLevelKeys !== previous.chatLevelKeys) return
      if (CHAT_TOOL_MODEL_KEYS.some((key) => state[key] !== previous[key])) save()
    })
    return () => {
      stopOption()
      stopModel()
    }
  }, [])
}
