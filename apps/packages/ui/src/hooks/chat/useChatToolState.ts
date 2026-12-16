import React from "react"
import { pageAssistDatabase } from "@/db/dexie/chat"
import { getChatToolState, getPromptById, saveChatToolState } from "@/db/dexie/helpers"
import { useStoreChatModelSettings } from "@/store/model"
import { useStoreMessageOption } from "@/store/option"
import {
  applyChatToolValues,
  captureChatToolValues,
  CHAT_TOOL_MODEL_KEYS,
  CHAT_STYLE_KEYS,
  type ChatToolValues,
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

/**
 * The one owner of each chat's web search, model tools, instructions and style in /chat.
 * Mount once (Playground). It loads a chat's record when the chat opens and saves every change.
 */
export function useChatToolState(): void {
  const historyId = useStoreMessageOption((state) => state.historyId)
  // The chat whose record finished loading; saves go only there.
  const loadedRef = React.useRef<string | null>(null)

  React.useLayoutEffect(() => {
    loadedRef.current = null
    if (!isSavedChat(historyId)) return
    // Decided now: the draft system's record says how this chat arrived.
    const arrival = newChatArrival(useStoreMessageOption.getState(), historyId)
    // Never expose the previous chat's instructions while reading a new one.
    if (arrival === "opened") applyChatToolValues(legacyChatToolValues(null))
    const initial = captureChatToolValues()
    let cancelled = false
    const stillHere = () => !cancelled && useStoreMessageOption.getState().historyId === historyId
    void (async () => {
      try {
        const saved = await getChatToolState(historyId)
        if (!stillHere()) return
        const values: ChatToolValues = saved ?? (arrival === "created" ? initial : await readLegacyValues(historyId))
        if (!stillHere()) return

        // Overlay edits made during the read, without replacing untouched fields.
        const live = captureChatToolValues()
        const merged = { ...values, style: { ...values.style } }
        if (live.webSearch !== initial.webSearch) merged.webSearch = live.webSearch
        if (live.toolChoice !== initial.toolChoice) merged.toolChoice = live.toolChoice
        const prompt = live.instructions
        if (prompt.systemPrompt !== initial.instructions.systemPrompt ||
          prompt.templateId !== initial.instructions.templateId ||
          prompt.selectedSystemPrompt !== initial.instructions.selectedSystemPrompt) {
          merged.instructions = prompt
        }
        for (const key of CHAT_STYLE_KEYS) {
          if (live.style[key] !== initial.style[key]) merged.style[key] = live.style[key]
        }
        if (saved || arrival === "opened") applyChatToolValues(merged)
        if (!stillHere()) return
        loadedRef.current = historyId
        if (!saved || JSON.stringify(merged) !== JSON.stringify(values)) {
          await saveLiveValues(historyId).catch(reportSaveFailure)
        }
      } catch (error) {
        // Keep the isolated values and any local edits; never cache a failed read.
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
      if (CHAT_TOOL_MODEL_KEYS.some((key) => state[key] !== previous[key])) save()
    })
    return () => {
      stopOption()
      stopModel()
    }
  }, [])
}
