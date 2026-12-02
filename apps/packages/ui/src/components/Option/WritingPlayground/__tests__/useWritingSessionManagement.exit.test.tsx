import React from "react"
import { act, cleanup, renderHook } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import {
  getWritingSession,
  listWritingSessions,
  updateWritingSession,
  type WritingSessionResponse,
  type WritingSessionUpdate
} from "@/services/writing-playground"
import {
  useWritingSessionManagement,
  type UseWritingSessionManagementDeps
} from "../hooks/useWritingSessionManagement"

vi.mock("@/services/writing-playground", () => ({
  cloneWritingSession: vi.fn(),
  createWritingSession: vi.fn(),
  deleteWritingSession: vi.fn(),
  getWritingSession: vi.fn(),
  listWritingSessions: vi.fn(),
  updateWritingSession: vi.fn()
}))

const stamp = "2026-11-29T08:00:00Z"
const makeSession = (id: string): WritingSessionResponse => ({
  id,
  name: id,
  payload: {
    prompt: id + " original",
    revisions: { items: [{ id: "review-1" }] },
    custom: { keep: id }
  },
  schema_version: 3,
  version: 7,
  version_parent_id: null,
  created_at: stamp,
  last_modified: stamp,
  deleted: false,
  client_id: "test"
})

function deferred() {
  let release!: () => void
  const promise = new Promise<void>((resolve) => {
    release = resolve
  })
  return { promise, release }
}

describe("Writing session draft ownership", () => {
  let client: QueryClient
  let server: Record<string, WritingSessionResponse>
  const update = vi.mocked(updateWritingSession)
  const deps = {
    isOnline: true,
    hasWriting: true,
    setActiveSessionId: vi.fn(),
    setActiveSessionName: vi.fn(),
    sessionUsageMap: {},
    setSessionUsageMap: vi.fn(),
    selectedModel: undefined,
    setSelectedModel: vi.fn(),
    apiProviderOverride: undefined,
    setApiProvider: vi.fn(),
    isGenerating: false,
    t: ((key: string) => key) as UseWritingSessionManagementDeps["t"]
  }
  function persist(id: string, patch: WritingSessionUpdate, expected: number) {
    if (server[id].version !== expected)
      throw Object.assign(new Error("Version mismatch"), { status: 409 })
    const saved = { ...server[id], ...patch, version: expected + 1 }
    server[id] = saved
    return saved
  }
  const tick = (ms = 0) =>
    act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })
  function mount(id = "A") {
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )
    return renderHook(
      ({ id }) =>
        useWritingSessionManagement({ ...deps, activeSessionId: id, activeSessionName: id }),
      { wrapper, initialProps: { id } }
    )
  }

  beforeEach(() => {
    vi.useFakeTimers()
    vi.resetAllMocks()
    server = { A: makeSession("A"), B: makeSession("B") }
    client = new QueryClient({
      defaultOptions: { queries: { retry: false }, mutations: { retry: false } }
    })
    for (const row of Object.values(server)) client.setQueryData(["writing-session", row.id], row)
    client.setQueryData(["writing-sessions"], { sessions: Object.values(server), total: 2 })
    vi.mocked(getWritingSession).mockImplementation(async (id) => server[id])
    vi.mocked(listWritingSessions).mockImplementation(async () => ({
      sessions: Object.values(server),
      total: 2
    }))
    update.mockImplementation(async (id, patch, expected) => persist(id, patch, expected))
  })
  afterEach(() => {
    cleanup()
    client.clear()
    vi.useRealTimers()
  })

  it("flushes the final edit on exit at 799 ms with its revision history and schema", async () => {
    const first = mount()
    const rich = {
      type: "doc",
      content: [{ type: "paragraph", content: [{ type: "text", text: "latest A" }] }]
    }
    act(() => {
      first.result.current.applyPromptValue("latest A", { promptRich: rich })
      first.result.current.applySessionPayloadPatch((payload) => ({
        ...payload,
        revision_preset_id: "make_concise"
      }))
    })
    await tick(799)
    expect(update).not.toHaveBeenCalled()
    first.unmount()
    await tick()
    expect(update).toHaveBeenCalledExactlyOnceWith(
      "A",
      expect.objectContaining({
        schema_version: 3,
        payload: expect.objectContaining({
          prompt: "latest A",
          prompt_rich: rich,
          revisions: { items: [{ id: "review-1" }] },
          revision_preset_id: "make_concise",
          custom: { keep: "A" }
        })
      }),
      7,
      expect.any(AbortSignal)
    )
    expect(mount().result.current.editorText).toBe("latest A")
  })

  it("writes the correct session after selecting another and leaving before its debounce", async () => {
    const first = mount()
    act(() => first.result.current.applyPromptValue("only A"))
    first.rerender({ id: "B" })
    expect(first.result.current.editorText).toBe("B original")
    act(() => first.result.current.applyPromptValue("only B"))
    first.unmount()
    await tick()
    expect([server.A.payload.prompt, server.B.payload.prompt]).toEqual(["only A", "only B"])
    expect(update.mock.calls.map(([id, patch]) => [id, patch.payload?.prompt])).toEqual([
      ["A", "only A"],
      ["B", "only B"]
    ])
  })

  it("keeps B's rich edit when A's save finishes after switching sessions", async () => {
    const a = deferred()
    const b = deferred()
    for (const gate of [a, b]) {
      update.mockImplementationOnce(async (id, patch, version) => {
        await gate.promise
        return persist(id, patch, version)
      })
    }
    const view = mount()
    const richA = { type: "doc", content: [{ type: "paragraph", attrs: { id: "A" } }] }
    const richB = { type: "doc", content: [{ type: "paragraph", attrs: { id: "B" } }] }
    act(() => view.result.current.applyPromptValue("A", { promptRich: richA }))
    await tick(800)
    view.rerender({ id: "B" })
    act(() => view.result.current.applyPromptValue("B", { promptRich: richB }))
    a.release()
    await tick(5)
    expect(view.result.current.isDirty).toBe(true)
    act(() => view.result.current.applyPromptValue("B latest"))
    b.release()
    await tick(800)
    expect(server.B.payload).toMatchObject({
      prompt: "B latest",
      prompt_rich: richB,
      custom: { keep: "B" }
    })
  })

  it("keeps a newer draft through an in-flight write and immediate reopening", async () => {
    const firstWrite = deferred()
    update.mockImplementationOnce(async (id, patch, expected) => {
      await firstWrite.promise
      return persist(id, patch, expected)
    })
    const first = mount()
    act(() => first.result.current.applyPromptValue("submitted"))
    await tick(800)
    expect(update).toHaveBeenCalledTimes(1)
    act(() => first.result.current.applyPromptValue("edited before exit"))
    first.unmount()
    const reopened = mount()
    expect(reopened.result.current.editorText).toBe("edited before exit")
    expect(reopened.result.current.isDirty).toBe(true)
    act(() => reopened.result.current.applyPromptValue("edited after reopening"))
    await tick(800)
    expect(update).toHaveBeenCalledTimes(1)
    firstWrite.release()
    await tick()
    await tick()
    expect(
      update.mock.calls.map(([id, patch, version]) => [id, patch.payload?.prompt, version])
    ).toEqual([
      ["A", "submitted", 7],
      ["A", "edited after reopening", 8]
    ])
    expect(server.A.payload.prompt).toBe("edited after reopening")
    expect(reopened.result.current.isDirty).toBe(false)
  })

  it("retains a failed exit draft for retry without marking it saved", async () => {
    update.mockRejectedValueOnce(new Error("temporarily unavailable"))
    const first = mount()
    act(() => first.result.current.applyPromptValue("recover this"))
    first.unmount()
    await tick()
    expect(server.A.payload.prompt).toBe("A original")
    const reopened = mount()
    expect(reopened.result.current.editorText).toBe("recover this")
    expect(reopened.result.current.isDirty).toBe(true)
    expect(reopened.result.current.sessionSaveError).toBeTruthy()
    await act(async () => {
      await reopened.result.current.retrySessionSave()
    })
    await tick()
    expect(update).toHaveBeenCalledTimes(2)
    expect(server.A.payload.prompt).toBe("recover this")
    expect(reopened.result.current.isDirty).toBe(false)
    expect(reopened.result.current.sessionSaveError).toBeFalsy()
  })

  it("waits for explicit retry on conflict and preserves the latest remote metadata", async () => {
    const view = mount()
    act(() => {
      view.result.current.applyPromptValue("my revision")
      view.result.current.updateSetting({ temperature: 0.45 })
    })
    server.A = {
      ...server.A,
      version: 8,
      schema_version: 4,
      payload: {
        ...server.A.payload,
        settings: { max_tokens: 1500 },
        theme_name: "Remote theme",
        custom: { remote: true }
      }
    }
    await tick(800)
    await tick(10)
    expect(update).toHaveBeenCalledTimes(1)
    expect(view.result.current.editorText).toBe("my revision")
    expect(view.result.current.sessionSaveError?.conflict).toBe(true)
    expect(await view.result.current.flushNextSave()).toBe(false)
    await tick(2000)
    expect(update).toHaveBeenCalledTimes(1)

    await act(async () => {
      await view.result.current.retrySessionSave()
    })
    await tick()
    expect(update.mock.calls.map((call) => call[2])).toEqual([7, 8])
    expect(server.A.payload).toMatchObject({
      prompt: "my revision",
      settings: { temperature: 0.45, max_tokens: 1500 },
      theme_name: "Remote theme",
      custom: { remote: true }
    })
    expect(server.A.schema_version).toBe(4)
  })

  it("can retry a failed background session while viewing B", async () => {
    update.mockRejectedValueOnce(new Error("temporarily unavailable"))
    const view = mount()
    act(() => view.result.current.applyPromptValue("edited A"))
    view.rerender({ id: "B" })
    await tick(810)
    expect(view.result.current.editorText).toBe("B original")
    expect(view.result.current.sessionSaveError?.sessionId).toBe("A")
    await act(async () => {
      await view.result.current.retrySessionSave()
    })
    expect(server.A.payload.prompt).toBe("edited A")
    expect(server.B.payload.prompt).toBe("B original")
    expect(view.result.current.editorText).toBe("B original")
  })

  it("persists a revert typed while a previous edit is already being saved", async () => {
    const firstWrite = deferred()
    update.mockImplementationOnce(async (id, patch, expected) => {
      await firstWrite.promise
      return persist(id, patch, expected)
    })
    const view = mount()
    act(() => view.result.current.applyPromptValue("in flight"))
    await tick(800)
    act(() => view.result.current.applyPromptValue("A original"))
    view.unmount()
    firstWrite.release()
    await tick()
    expect(
      update.mock.calls.map(([_, patch, version]) => [patch.payload?.prompt, version])
    ).toEqual([
      ["in flight", 7],
      ["A original", 8]
    ])
    expect(server.A.payload.prompt).toBe("A original")
  })

  it("drops the queued autosave after the user deletes its session", async () => {
    const view = mount()
    act(() => view.result.current.applyPromptValue("about to be deleted"))
    await act(async () => {
      await view.result.current.deleteSessionMutation.mutateAsync({ session: server.A })
    })
    view.unmount()
    await tick(800)
    expect(update).not.toHaveBeenCalled()
  })

  it("ignores the old account's conflict refresh when another account opens the same session ID", async () => {
    const view = mount()
    act(() => view.result.current.applyPromptValue("old user edit"))
    const old = { ...server.A, version: 8, payload: { prompt: "old user remote" } }
    server.A = old
    await tick(810)
    expect(view.result.current.sessionSaveError?.conflict).toBe(true)
    const gate = deferred()
    vi.mocked(getWritingSession).mockImplementationOnce(async () => {
      await gate.promise
      return old
    })
    const retry = view.result.current.retrySessionSave()
    view.unmount()
    window.dispatchEvent(new Event("tldw:auth-principal-changed"))
    server.A = { ...makeSession("A"), payload: { prompt: "new user remote" } }
    client.setQueryData(["writing-session", "A"], server.A)
    gate.release()
    expect(await retry).toBe(false)
    expect(mount().result.current.editorText).toBe("new user remote")
    expect(update).toHaveBeenCalledTimes(1)
  })

  it("retires an old account's pending draft and ignores its late reply after leaving", async () => {
    const inFlight = deferred()
    const old = server.A
    update.mockImplementationOnce(async () => {
      await inFlight.promise
      return { ...old, version: 8, payload: { prompt: "old user's submitted work" } }
    })
    const view = mount()
    act(() => view.result.current.applyPromptValue("old user's submitted work"))
    await tick(800)
    act(() => view.result.current.applyPromptValue("old user's later draft"))
    view.unmount()
    window.dispatchEvent(new Event("tldw:auth-principal-changed"))
    server.A = { ...makeSession("A"), payload: { prompt: "new user's document" } }
    client.setQueryData(["writing-session", "A"], server.A)
    inFlight.release()
    await tick()
    expect(update).toHaveBeenCalledTimes(1)
    expect(mount().result.current.editorText).toBe("new user's document")
  })

  it("coalesces rapid typing into one save 800 ms after the final change", async () => {
    const view = mount()
    act(() => view.result.current.applyPromptValue("one"))
    await tick(400)
    act(() => view.result.current.applyPromptValue("one two"))
    await tick(799)
    expect(update).not.toHaveBeenCalled()
    await tick(1)
    expect(update).toHaveBeenCalledTimes(1)
    expect(server.A.payload.prompt).toBe("one two")
  })
})
