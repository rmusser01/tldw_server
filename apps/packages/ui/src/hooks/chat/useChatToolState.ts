import React from "react"
import { pageAssistDatabase } from "@/db/dexie/chat"
import { getChatToolState, getPromptById, saveChatToolState } from "@/db/dexie/helpers"
import { useStoreChatModelSettings } from "@/store/model"
import { useStoreMessageOption } from "@/store/option"
import {
  applyChatToolValues,
  captureChatToolValues,
  CHAT_STYLE_KEYS,
  CHAT_TOOL_MODEL_KEYS,
  type ChatToolValues,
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

/** Keep edits made while the record was loading, leaving untouched fields to the stored chat. */
const mergePendingEdits = (stored: ChatToolValues, initial: ChatToolValues): ChatToolValues => {
  const live = captureChatToolValues()
  const changes: Partial<ChatToolValues> = {}
  if (live.webSearch !== initial.webSearch) changes.webSearch = live.webSearch
  if (live.toolChoice !== initial.toolChoice) changes.toolChoice = live.toolChoice
  // The prompt text and its selection belong together.
  if (
    live.instructions.systemPrompt !== initial.instructions.systemPrompt ||
    live.instructions.templateId !== initial.instructions.templateId ||
    live.instructions.selectedSystemPrompt !== initial.instructions.selectedSystemPrompt
  ) changes.instructions = live.instructions
  for (const key of CHAT_STYLE_KEYS) {
    if (live.style[key] === initial.style[key]) continue
    changes.style ??= { ...stored.style }
    changes.style[key] = live.style[key]
  }
  return Object.keys(changes).length ? { ...stored, ...changes } : stored
}

const READ_ATTEMPTS = 3

/** Retries a failed read (100 ms, then 200 ms) while the chat is still open. */
const readWithRetry = async <T>(read: () => Promise<T>, stillHere: () => boolean): Promise<T> => {
  for (let attempt = 1; ; attempt++) {
    try {
      return await read()
    } catch (error) {
      if (attempt === READ_ATTEMPTS || !stillHere()) throw error
      await new Promise((resolve) => setTimeout(resolve, 100 * attempt))
      if (!stillHere()) throw error
    }
  }
}

/**
 * The one owner of each chat's web search, model tools, instructions and style in /chat.
 * Mount once (Playground). It loads a chat's record when the chat opens and saves every change.
 */
export function useChatToolState(): boolean {
  const [failedChat, setFailedChat] = React.useState<string | null>(null)
  const historyId = useStoreMessageOption((state) => state.historyId)
  // The chat whose record finished loading; saves go only there.
  const loadedRef = React.useRef<string | null>(null)

  React.useLayoutEffect(() => {
    loadedRef.current = null
    setFailedChat(null)
    if (!isSavedChat(historyId)) return
    // Decided now: the draft system's record says how this chat arrived.
    const arrival = newChatArrival(useStoreMessageOption.getState(), historyId)
    let cancelled = false
    const stillHere = () => !cancelled && useStoreMessageOption.getState().historyId === historyId
    // Isolate the opening chat before paint. Never clear it again during retries.
    if (arrival === "opened") applyChatToolValues(legacyChatToolValues(null))
    const initial = captureChatToolValues()
    const restore = (stored: ChatToolValues) => {
      const values = mergePendingEdits(stored, initial)
      applyChatToolValues(values)
      return values
    }
    void (async () => {
      try {
        const saved = await readWithRetry(() => getChatToolState(historyId), stillHere)
        if (!stillHere()) return
        let needsSave = !saved
        if (saved) {
          const stored = chatToolValuesFrom(saved)
          needsSave = restore(stored) !== stored
        } else if (arrival === "opened") {
          const legacy = await readWithRetry(() => readLegacyValues(historyId), stillHere)
          if (!stillHere()) return
          restore(legacy)
        }
        // A newly created chat keeps the draft's live values. Once the read
        // succeeds, accept edits even while the first write is outstanding.
        if (!stillHere()) return
        loadedRef.current = historyId
        if (needsSave) void saveLiveValues(historyId).catch(reportSaveFailure)
      } catch (error) {
        if (!stillHere()) return
        // Saves stay off: writing what is shown now could overwrite the chat's real values.
        setFailedChat(historyId)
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

  return failedChat !== null && failedChat === historyId
}
