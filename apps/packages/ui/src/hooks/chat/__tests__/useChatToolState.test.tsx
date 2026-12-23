import { act, renderHook, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import type { MemoryDexie } from "@/components/Option/Playground/__tests__/harness/memory-dexie"

import { usePromptPersistence } from "../usePromptPersistence"

const globalPrompt = vi.hoisted(() => ({ value: null as string | null, write: vi.fn() }))
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: () => [globalPrompt.value, globalPrompt.write]
}))

const memory = vi.hoisted(() => ({ db: null as unknown }))

vi.mock("@/db/dexie/schema", async () => {
  const { createMemoryDexie } = await import(
    "@/components/Option/Playground/__tests__/harness/memory-dexie"
  )
  memory.db = memory.db ?? createMemoryDexie()
  return { db: memory.db }
})

import { getChatToolState, saveChatToolState } from "@/db/dexie/helpers"
import { CHAT_LEVEL_SETTING_KEYS, useStoreChatModelSettings } from "@/store/model"
import { useStoreMessageOption } from "@/store/option"
import type { ChatDraftAddress } from "@/utils/chat-draft-address"
import { useChatToolState } from "../useChatToolState"

const db = () => memory.db as MemoryDexie
const option = () => useStoreMessageOption.getState()
const model = () => useStoreChatModelSettings.getState()
const local = (id: string): ChatDraftAddress => ({ kind: "local", id, profileId: "profile-1" })
const native = (id: string): ChatDraftAddress => ({ kind: "native", id, ownerKey: "owner-1", scope: { type: "global" } })

const open = (id: string, address: ChatDraftAddress = local(id)) =>
  act(async () => {
    option().setChatDraftAddress(address, { kind: "switch" })
    if (address.kind === "native") {
      option().setServerChatId(address.id)
      option().setHistoryId(id, { preserveServerChatId: true })
    } else {
      option().setHistoryId(id)
    }
  })

const loaded = (id: string) =>
  waitFor(async () => expect(await getChatToolState(id)).toBeDefined())

const typeDraft = (values: { webSearch?: boolean; toolChoice?: "none" | "auto" | "required"; systemPrompt?: string; temperature?: number }) =>
  act(async () => {
    if (values.webSearch !== undefined) option().setWebSearch(values.webSearch)
    if (values.toolChoice) option().setToolChoice(values.toolChoice)
    if (values.systemPrompt !== undefined) model().updateSettings({ systemPrompt: values.systemPrompt })
    if (values.temperature !== undefined) model().updateSettings({ temperature: values.temperature })
  })

describe("useChatToolState", () => {
  beforeEach(async () => {
    await db().chatHistories.clear()
    await db().chatToolStates.clear()
    useStoreMessageOption.setState({
      historyId: null,
      serverChatId: null,
      webSearch: false,
      toolChoice: "none",
      selectedSystemPrompt: null,
      chatDraftAddress: null,
      chatDraftTransition: null
    })
    option().startNewChatDraft(false)
    model().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    model().reset()
  })

  it("keeps a late global prompt out of the open chat and its saved instructions", async () => {
    globalPrompt.value = null
    globalPrompt.write.mockClear()
    const view = renderHook(() => {
      useChatToolState()
      usePromptPersistence({
        selectedSystemPrompt: useStoreMessageOption(state => state.selectedSystemPrompt),
        setSelectedSystemPrompt: option().setSelectedSystemPrompt
      })
    })
    await open("h2")
    await loaded("h2")
    await act(async () => { option().setSelectedSystemPrompt("prompt-b") })
    await waitFor(async () => expect((await getChatToolState("h2"))?.instructions.selectedSystemPrompt).toBe("prompt-b"))
    globalPrompt.value = "prompt-a"
    view.rerender()
    expect(option().selectedSystemPrompt).toBe("prompt-b")
    expect((await getChatToolState("h2"))?.instructions.selectedSystemPrompt).toBe("prompt-b")
    expect(globalPrompt.write).not.toHaveBeenCalled()
  })

  it("isolates an opening chat and keeps instruction edits made during its read", async () => {
    const saved = {
      history_id: "delayed", webSearch: true, toolChoice: "none" as const, updatedAt: 1,
      instructions: { systemPrompt: "Saved", templateId: null, selectedSystemPrompt: null }, style: {}
    }
    await saveChatToolState(saved)
    let release!: () => void
    const pending = new Promise<void>(resolve => { release = resolve })
    const read = vi.spyOn(db().chatToolStates, "get").mockImplementationOnce(async () => {
      await pending
      return saved
    })
    try {
      renderHook(() => useChatToolState())
      await typeDraft({ systemPrompt: "Previous" })
      await open("delayed")
      expect(read).toHaveBeenCalled()
      expect(model().systemPrompt ?? "").toBe("")
      await typeDraft({ systemPrompt: "Edited" })
      await act(async () => { release() })
      await waitFor(() => expect(option().webSearch).toBe(true))
      expect(model().systemPrompt).toBe("Edited")
      await waitFor(async () => expect((await getChatToolState("delayed"))?.instructions.systemPrompt).toBe("Edited"))
    } finally {
      release()
      read.mockRestore()
    }
  })

  it("restores a chat's web search, model tools, instructions and style when it opens", async () => {
    await saveChatToolState({
      history_id: "h1",
      webSearch: true,
      toolChoice: "required",
      instructions: { systemPrompt: "Be brief", templateId: null, selectedSystemPrompt: null },
      style: { temperature: 0.2, topP: 0.8 },
      updatedAt: 1
    })
    renderHook(() => useChatToolState())
    await open("h1")
    await waitFor(() => expect(option().webSearch).toBe(true))
    expect(option().toolChoice).toBe("required")
    expect(model().systemPrompt).toBe("Be brief")
    expect(model().temperature).toBe(0.2)
    expect(model().topP).toBe(0.8)
  })

  it("keeps each chat's values apart when switching chats", async () => {
    const base = { toolChoice: "none" as const, instructions: { systemPrompt: "", templateId: null, selectedSystemPrompt: null }, style: {}, updatedAt: 1 }
    await saveChatToolState({ history_id: "A", webSearch: true, ...base })
    await saveChatToolState({ history_id: "B", webSearch: false, ...base })
    renderHook(() => useChatToolState())
    await open("A")
    await waitFor(() => expect(option().webSearch).toBe(true))
    await open("B")
    await waitFor(() => expect(option().webSearch).toBe(false))
    await open("A")
    await waitFor(() => expect(option().webSearch).toBe(true))
    expect((await getChatToolState("B"))?.webSearch).toBe(false)
  })

  it("saves a change to the open chat", async () => {
    await db().chatHistories.put({ id: "h1", title: "h1", is_rag: false, createdAt: 1 } as never)
    renderHook(() => useChatToolState())
    await open("h1")
    await loaded("h1")
    await typeDraft({ webSearch: true, temperature: 0.3 })
    await waitFor(async () => expect((await getChatToolState("h1"))?.webSearch).toBe(true))
    expect((await getChatToolState("h1"))?.style).toEqual({ temperature: 0.3 })
  })

  it("carries a new chat's values into its first save", async () => {
    renderHook(() => useChatToolState())
    await typeDraft({ webSearch: true, toolChoice: "required", systemPrompt: "Be brief", temperature: 0.2 })
    await act(async () => {
      option().setChatDraftAddress(local("h9"), { kind: "bind", sourceAddress: option().chatDraftAddress })
      option().setHistoryId("h9")
    })
    await loaded("h9")
    expect(await getChatToolState("h9")).toMatchObject({
      webSearch: true,
      toolChoice: "required",
      instructions: { systemPrompt: "Be brief" },
      style: { temperature: 0.2 }
    })
    expect(option().webSearch).toBe(true)
    expect(option().toolChoice).toBe("required")
    expect(model().systemPrompt).toBe("Be brief")
    expect(model().temperature).toBe(0.2)
  })

  it("carries a new chat's values when it is saved without an address change", async () => {
    renderHook(() => useChatToolState())
    await typeDraft({ webSearch: true, systemPrompt: "Persona rules" })
    await act(async () => {
      option().setHistoryId("h9")
    })
    await loaded("h9")
    expect(await getChatToolState("h9")).toMatchObject({ webSearch: true, instructions: { systemPrompt: "Persona rules" } })
    expect(option().webSearch).toBe(true)
  })

  it("opens a chat saved before this change with its last used prompt and default values", async () => {
    await db().chatHistories.put({
      id: "h5", title: "Old chat", is_rag: false, createdAt: 1,
      last_used_prompt: { prompt_content: "Old" }
    } as never)
    renderHook(() => useChatToolState())
    await typeDraft({ webSearch: true, toolChoice: "auto", temperature: 0.4 })
    await open("h5")
    await loaded("h5")
    expect(option().webSearch).toBe(false)
    expect(option().toolChoice).toBe("none")
    expect(model().systemPrompt).toBe("Old")
    expect(model().temperature).toBeUndefined()
    expect(await getChatToolState("h5")).toMatchObject({
      webSearch: false,
      toolChoice: "none",
      instructions: { systemPrompt: "Old" },
      style: {}
    })
  })

  it("opens a legacy chat from a fresh draft without adopting the draft's values", async () => {
    await db().chatHistories.put({ id: "h5", title: "Old chat", is_rag: false, createdAt: 1 } as never)
    renderHook(() => useChatToolState())
    await typeDraft({ webSearch: true, systemPrompt: "Leak" })
    await open("h5")
    await loaded("h5")
    expect(option().webSearch).toBe(false)
    expect(model().systemPrompt ?? "").toBe("")
  })

  it("opens a server chat without adopting the draft's values", async () => {
    await db().chatHistories.put({ id: "h6", title: "Server chat", is_rag: false, createdAt: 1, server_chat_id: "c1" } as never)
    renderHook(() => useChatToolState())
    await typeDraft({ webSearch: true, systemPrompt: "Leak" })
    await open("h6", native("c1"))
    await loaded("h6")
    expect(option().webSearch).toBe(false)
    expect(model().systemPrompt ?? "").toBe("")
  })

  it("never stores a temporary chat's values", async () => {
    renderHook(() => useChatToolState())
    await act(async () => {
      option().setHistoryId("temp")
    })
    await typeDraft({ webSearch: true })
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(await db().chatToolStates.toArray()).toEqual([])
  })

  it("keeps the recovered instructions when caching them fails and saves later edits", async () => {
    await db().chatHistories.put({
      id: "legacy", title: "Old chat", is_rag: false, createdAt: 1,
      last_used_prompt: { prompt_content: "Keep me" }
    } as never)
    const write = vi.spyOn(db().chatToolStates, "put").mockRejectedValueOnce(new Error("temporary"))
    try {
      renderHook(() => useChatToolState())
      await open("legacy")
      await waitFor(() => expect(write).toHaveBeenCalled())
      expect(model().systemPrompt).toBe("Keep me")
      await typeDraft({ systemPrompt: "Revised" })
      await waitFor(async () => expect((await getChatToolState("legacy"))?.instructions.systemPrompt).toBe("Revised"))
    } finally {
      write.mockRestore()
    }
  })

  it("retries a transient history read instead of permanently preferring empty instructions", async () => {
    const { pageAssistDatabase } = await import("@/db/dexie/chat")
    await db().chatHistories.put({
      id: "legacy", title: "Old chat", is_rag: false, createdAt: 1,
      last_used_prompt: { prompt_content: "Keep these instructions" }
    } as never)
    const read = vi.spyOn(pageAssistDatabase, "getHistoryInfo").mockRejectedValueOnce(new Error("temporary"))
    renderHook(() => useChatToolState())
    await open("legacy")
    await waitFor(() => expect(read).toHaveBeenCalledWith("legacy"))
    await open("other")
    await loaded("other")
    expect((await pageAssistDatabase.getHistoryInfo("legacy"))?.last_used_prompt?.prompt_content).toBe("Keep these instructions")
    await open("legacy")
    await loaded("legacy")
    expect((await getChatToolState("legacy"))?.instructions.systemPrompt).toBe("Keep these instructions")
    expect(model().systemPrompt).toBe("Keep these instructions")
    read.mockRestore()
  })

  it("opens a chat whose record is malformed and saves later changes", async () => {
    await db().chatToolStates.put({ history_id: "bad", webSearch: true, updatedAt: 1 } as never)
    renderHook(() => useChatToolState())
    await open("bad")
    await waitFor(() => expect(option().webSearch).toBe(true))
    await typeDraft({ toolChoice: "auto" })
    await waitFor(async () => expect((await getChatToolState("bad"))?.toolChoice).toBe("auto"))
    expect((await getChatToolState("bad"))?.instructions).toEqual({ systemPrompt: "", templateId: null, selectedSystemPrompt: null })
  })

  it("retries a failed record read and keeps saving", async () => {
    await saveChatToolState({
      history_id: "c1", webSearch: false, toolChoice: "none",
      instructions: { systemPrompt: "Keep", templateId: null, selectedSystemPrompt: null }, style: {}, updatedAt: 1
    })
    const read = vi.spyOn(db().chatToolStates, "get").mockRejectedValueOnce(new Error("temporary"))
    try {
      renderHook(() => useChatToolState())
      await open("c1")
      await waitFor(() => expect(model().systemPrompt).toBe("Keep"))
      await typeDraft({ systemPrompt: "Revised" })
      await waitFor(async () => expect((await getChatToolState("c1"))?.instructions.systemPrompt).toBe("Revised"))
    } finally {
      read.mockRestore()
    }
  })

  it("keeps an instruction edit made during a transient record read", async () => {
    await saveChatToolState({
      history_id: "c1", webSearch: true, toolChoice: "auto",
      instructions: { systemPrompt: "Old", templateId: null, selectedSystemPrompt: null }, style: {}, updatedAt: 1
    })
    const read = vi.spyOn(db().chatToolStates, "get").mockRejectedValueOnce(new Error("temporary"))
    try {
      renderHook(() => useChatToolState())
      await open("c1")
      await typeDraft({ systemPrompt: "Typed during retry" })
      await waitFor(() => expect(option().webSearch).toBe(true))
      expect(model().systemPrompt).toBe("Typed during retry")
      expect((await getChatToolState("c1"))?.instructions.systemPrompt).toBe("Typed during retry")
    } finally {
      read.mockRestore()
    }
  })

  it("stops retrying a chat once another has opened", async () => {
    const read = vi.spyOn(db().chatToolStates, "get").mockRejectedValueOnce(new Error("temporary"))
    try {
      vi.useFakeTimers()
      const view = renderHook(() => useChatToolState())
      await open("c1")
      await open("c2")
      await act(async () => { await vi.advanceTimersByTimeAsync(300) })
      expect(view.result.current).toBe(false)
      expect(read.mock.calls.filter(([id]) => id === "c1")).toHaveLength(1)
    } finally {
      vi.useRealTimers()
      read.mockRestore()
    }
  })

  it("merges changes across two legacy retries without losing the original prompt", async () => {
    const { pageAssistDatabase } = await import("@/db/dexie/chat")
    await db().chatHistories.put({
      id: "legacy", title: "Old chat", is_rag: false, createdAt: 1,
      last_used_prompt: { prompt_content: "Original" }
    } as never)
    const read = vi.spyOn(pageAssistDatabase, "getHistoryInfo")
      .mockRejectedValueOnce(new Error("first"))
      .mockRejectedValueOnce(new Error("second"))
    try {
      renderHook(() => useChatToolState())
      await open("legacy")
      await typeDraft({ webSearch: true, temperature: 0.4 })
      await loaded("legacy")
      expect(await getChatToolState("legacy")).toMatchObject({
        instructions: { systemPrompt: "Original" }, webSearch: true, style: { temperature: 0.4 }
      })
    } finally {
      read.mockRestore()
    }
  })

  it("leaves unread data intact and keeps local edits visible after exhausting retries", async () => {
    await saveChatToolState({
      history_id: "c1", webSearch: true, toolChoice: "auto",
      instructions: { systemPrompt: "Old", templateId: null, selectedSystemPrompt: null }, style: {}, updatedAt: 1
    })
    const read = vi.spyOn(db().chatToolStates, "get").mockRejectedValue(new Error("unavailable"))
    try {
      vi.useFakeTimers()
      const view = renderHook(() => useChatToolState())
      await open("c1")
      await typeDraft({ systemPrompt: "Unsaved" })
      await act(async () => { await vi.advanceTimersByTimeAsync(300) })
      expect(read).toHaveBeenCalledTimes(3)
      expect(view.result.current).toBe(true)
      expect(model().systemPrompt).toBe("Unsaved")
    } finally {
      vi.useRealTimers()
      read.mockRestore()
    }
    await typeDraft({ webSearch: true })
    expect((await getChatToolState("c1"))?.instructions.systemPrompt).toBe("Old")
  })

  it("saves a second edit while the first recovered edit is being persisted", async () => {
    await saveChatToolState({
      history_id: "c1", webSearch: true, toolChoice: "auto",
      instructions: { systemPrompt: "Old", templateId: null, selectedSystemPrompt: null }, style: {}, updatedAt: 1
    })
    const read = vi.spyOn(db().chatToolStates, "get").mockRejectedValueOnce(new Error("temporary"))
    const table = db().chatToolStates
    const put = table.put.bind(table)
    let finish!: () => void
    const pending = new Promise<void>((resolve) => { finish = resolve })
    const write = vi.spyOn(table, "put").mockImplementationOnce(async (record) => {
      const result = await put(record)
      await pending
      return result
    })
    try {
      renderHook(() => useChatToolState())
      await open("c1")
      await typeDraft({ systemPrompt: "First edit" })
      await waitFor(() => expect(write).toHaveBeenCalledTimes(1))
      await typeDraft({ systemPrompt: "Second edit" })
      finish()
      expect((await getChatToolState("c1"))?.instructions.systemPrompt).toBe("Second edit")
    } finally {
      finish()
      read.mockRestore()
      write.mockRestore()
    }
  })

  it("leaves a chat's record alone when /chat lets go of its values", async () => {
    await saveChatToolState({
      history_id: "c1", webSearch: false, toolChoice: "none",
      instructions: { systemPrompt: "Keep", templateId: null, selectedSystemPrompt: null }, style: { temperature: 0.3 }, updatedAt: 1
    })
    const view = renderHook(() => useChatToolState())
    await open("c1")
    await waitFor(() => expect(model().systemPrompt).toBe("Keep"))
    // Playground's cleanup runs before useChatToolState's, so the save subscription still listens.
    act(() => model().setChatLevelKeys([]))
    view.unmount()
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(await getChatToolState("c1")).toMatchObject({
      instructions: { systemPrompt: "Keep" }, style: { temperature: 0.3 }, updatedAt: 1
    })
  })
})
