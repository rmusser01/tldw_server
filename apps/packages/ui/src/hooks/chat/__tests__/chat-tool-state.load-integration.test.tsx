import { act, renderHook, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import type { MemoryDexie } from "@/components/Option/Playground/__tests__/harness/memory-dexie"

const memory = vi.hoisted(() => ({ db: null as unknown, selection: null as unknown }))

vi.mock("@/db/dexie/schema", async () => {
  const { createMemoryDexie } = await import(
    "@/components/Option/Playground/__tests__/harness/memory-dexie"
  )
  memory.db = memory.db ?? createMemoryDexie()
  return { db: memory.db }
})
// The history-selection controller is the one stand-in: it hands back a local receipt, as a real open does.
vi.mock("@/hooks/chat/useHistorySelection", () => ({ useHistorySelectionContext: () => memory.selection }))
vi.mock("@/services/model-settings", () => ({ lastUsedChatModelEnabled: async () => false }))
vi.mock("@/utils/update-page-title", () => ({ updatePageTitle: vi.fn() }))

import { getChatToolState } from "@/db/dexie/helpers"
import { CHAT_LEVEL_SETTING_KEYS, useStoreChatModelSettings } from "@/store/model"
import { useStoreMessageOption } from "@/store/option"
import { useLoadLocalConversation } from "@/hooks/useLoadLocalConversation"
import { useChatToolState } from "../useChatToolState"

const db = () => memory.db as MemoryDexie
const option = () => useStoreMessageOption.getState()
const model = () => useStoreChatModelSettings.getState()

const selectionOpening = (conversationId: string) => {
  const owner = { kind: "local" as const, profile_id: "profile-1", owner_key: "browser-profile", conversation_id: conversationId }
  const view = {
    view_session_id: `${conversationId}-view`, owner_key: owner.owner_key, conversation_id: conversationId,
    selection_revision: 1, interpretation: { kind: "parent_graph_v1" }, cursor: { kind: "after_message", message_id: "m1" }
  }
  return {
    beginLoad: vi.fn(),
    fence: () => () => true,
    loadConversation: vi.fn(async (_value: unknown, _reference: unknown, opened?: (receipt: unknown) => void) => {
      opened?.({ owner, view })
      return true
    }),
    getCurrent: () => ({ owner, view, capture: { status: "captured" } })
  }
}

const deps = {
  setServerChatId: (id: string | null) => option().setServerChatId(id),
  setHistoryId: (id: string) => option().setHistoryId(id),
  setHistory: vi.fn(),
  setMessages: vi.fn(),
  setSelectedModel: vi.fn(),
  setSelectedSystemPrompt: (id: string | null) => option().setSelectedSystemPrompt(id),
  setSystemPrompt: (prompt: string) => model().updateSetting("systemPrompt", prompt),
  setContextFiles: vi.fn()
}

describe("opening a saved chat through the real loader and per-chat state", () => {
  beforeEach(async () => {
    await db().chatHistories.clear()
    await db().chatToolStates.clear()
    useStoreMessageOption.setState({
      historyId: null, serverChatId: null, webSearch: false, toolChoice: "none",
      selectedSystemPrompt: null, chatDraftAddress: null, chatDraftTransition: null
    })
    option().startNewChatDraft(false)
    model().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    model().reset()
  })

  it("opening a legacy chat from a draft with values shows the legacy chat's instructions and keeps the draft's out of it", async () => {
    await db().chatHistories.put({
      id: "old", title: "Old chat", is_rag: false, createdAt: 1, local_owner_key: "browser-profile",
      last_used_prompt: { prompt_content: "Old text" }
    } as never)
    memory.selection = selectionOpening("old")
    const { result } = renderHook(() => {
      useChatToolState()
      return useLoadLocalConversation(deps, { t: (key) => key, errorLogPrefix: "load", errorDefaultMessage: "failed" })
    })
    act(() => {
      option().setWebSearch(true)
      model().updateSettings({ systemPrompt: "Draft text", temperature: 1.4 })
    })

    await act(async () => {
      expect(await result.current("old")).toBe(true)
    })

    await waitFor(async () => expect(await getChatToolState("old")).toBeDefined())
    const record = await getChatToolState("old")
    expect(record?.instructions.systemPrompt).toBe("Old text")
    expect(record?.webSearch).toBe(false)
    expect(record?.style).toEqual({})
    expect(model().systemPrompt).toBe("Old text")
    expect(model().temperature).toBeUndefined()
    expect(option().webSearch).toBe(false)
  })
})
