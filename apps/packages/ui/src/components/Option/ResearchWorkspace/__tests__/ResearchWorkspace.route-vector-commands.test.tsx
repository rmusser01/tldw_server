import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useWorkspaceStore } from "@/store/workspace"
import { serverWorkspacePayload } from "@/store/__tests__/workspace-activation.fixtures"
import { ResearchWorkspaceRouteGate } from "../ResearchWorkspaceRouteGate"

// The route gate, store, command wiring, Sources pane and dialog are real.
// Only the network, the live account scope and unrelated panes are doubled.
const api = vi.hoisted(() => ({
  getWorkspace: vi.fn(), getWorkspaceSources: vi.fn(), getWorkspaceArtifacts: vi.fn(), getWorkspaceNotes: vi.fn(),
  upsertWorkspace: vi.fn(), addWorkspaceSource: vi.fn(), getMediaDetails: vi.fn(),
  getWorkspaceContext: vi.fn(), submitWorkspaceVectorCommand: vi.fn(), cancelWorkspaceVectorJob: vi.fn()
}))
const account = vi.hoisted(() => ({
  open: vi.fn(), bind: vi.fn(), release: vi.fn(), invalidated: new AbortController()
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: api }))
vi.mock("@/services/background-proxy", () => ({ bgRequest: async () => ({ notes: [] }) }))
vi.mock("@/services/service-prompts", () => ({
  resolveServicePromptScope: account.open,
  loadServicePromptSnapshot: async (...args: [unknown, { signal: AbortSignal }]) => {
    const { scopeKey, ...requestScope } = await account.bind(...args)
    return {
      scopeKey, requestScope, scopeSignal: args[1].signal,
      scopeInvalidatedSignal: account.invalidated.signal, release: account.release
    }
  }
}))
vi.mock("@/utils/research-workspace-prefill", async original => ({
  ...await original<typeof import("@/utils/research-workspace-prefill")>(),
  readResearchWebCaptures: async () => []
}))
vi.mock("@/utils/use-research-workspace-prefill", () => ({
  useResearchWorkspacePrefill: () => ({
    attached: 0, pending: 0, failed: 0, importing: false, error: null, retry: vi.fn()
  })
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | { defaultValue?: string }) =>
      typeof fallback === "string" ? fallback : fallback?.defaultValue ?? key
  })
}))
// Saved views look up their own scope; keep that out of the binding counts below.
vi.mock("../SourcesPane/use-source-saved-views", async original => {
  const { useSourceSavedViews } = await original<typeof import("../SourcesPane/use-source-saved-views")>()
  return {
    useSourceSavedViews: (...[, , ...rest]: Parameters<typeof useSourceSavedViews>) =>
      useSourceSavedViews(null, false, ...rest)
  }
})
vi.mock("../WorkspaceHeader", () => ({ WorkspaceHeader: () => null }))
vi.mock("../ChatPane", () => ({ ChatPane: () => null }))
vi.mock("../StudioPane", () => ({ StudioPane: () => null }))
const statusBar = vi.hoisted(() => vi.fn((_props: { vectorSearch?: object }) => null))
vi.mock("../WorkspaceStatusBar", () => ({ WorkspaceStatusBar: statusBar }))

const WORKSPACE = "server-research"
const command = { action: "initial", offer_revision: "a".repeat(64) }
const owner = {
  scopeKey: "owner-a", userId: 42 as number | null,
  config: { serverUrl: "https://owner.test", authMode: "multi-user" }
}
const row = (vector_index: object, workspace_id = WORKSPACE) => ({
  id: "server-source", workspace_id, media_id: 101, title: "Server Source", source_type: "document",
  selected: false, state: "queryable", status_reason: "source_queryable", readiness: {}, job: null, vector_index
})
const offered = {
  ...command, availability: "needs_indexing", activity: "idle",
  provider: "Provider", model: "Model", destination: "remote"
}
const ready = { availability: "ready", activity: "idle" }
const queued = { availability: "needs_indexing", activity: "queued", reason: "vector_worker_unavailable" }
const busy = () => {
  const value = context(queued)
  return { ...value, sources: { ...value.sources, items: value.sources.items.map(item => ({
    ...item, job: { id: 31, uuid: "job", status: "queued", job_type: "workspace_source_reindex" }
  })) } }
}
const context = (index: object = offered, id = WORKSPACE) => ({
  workspace_id: id,
  workspace: { id, source_selection_explicit: false },
  sources: { items: [row(index, id)], summary: { total: 1, selected: 0 } },
  capabilities: { workspace_id: id }
})
const pinned = ({ config, userId } = owner) => expect.objectContaining({
  requestScope: { config, userId }, signal: expect.any(AbortSignal)
})
const deferred = <T,>() => {
  let resolve!: (value: T) => void
  let reject!: (reason: unknown) => void
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no })
  return { promise, resolve, reject }
}
const wait = { timeout: 15_000 }
const indexStatus = () => useWorkspaceStore.getState().sources[0]?.statusDetails?.vectorIndex
const indexButton = () => screen.queryByRole("button", { name: "Index for vector search" })

const mount = (search = `?workspace=${WORKSPACE}`) => render(
  <MemoryRouter initialEntries={[`/research-workspace${search}`]}><ResearchWorkspaceRouteGate /></MemoryRouter>
)
// Details open only after the server's status reaches the store.
const open = async (search?: string) => {
  mount(search)
  fireEvent.click(await screen.findByTestId(/^source-status-details-/, {}, wait))
}
const confirm = async () => {
  fireEvent.click(await screen.findByRole("button", { name: "Index for vector search" }, wait))
  const dialogs = await screen.findAllByRole("dialog")
  return within(dialogs.at(-1)!).getByRole("button", { name: "Index for vector search" })
}
// A real reply arrives after the click, so React may commit the store before the page's status.
// jsdom keeps reporting the finished click as window.event, which would hide that.
const sendAndAwaitReply = (button: HTMLElement) => {
  vi.stubGlobal("event", undefined)
  fireEvent.click(button)
}
const later = <T,>(value: T) => () => new Promise<T>(resolve => setTimeout(() => resolve(value), 0))
const laterFail = (error: unknown) => () => new Promise((_, reject) => setTimeout(() => reject(error), 0))
const flush = () => act(async () => { await new Promise(resolve => setTimeout(resolve, 20)) })

describe("vector commands on a workspace opened by the route", { timeout: 60_000 }, () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} })
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query.includes("min-width"), media: query, onchange: null, addListener() {}, removeListener() {},
      addEventListener() {}, removeEventListener() {}, dispatchEvent: () => false
    }))
    localStorage.clear()
    useWorkspaceStore.getState().reset()
    useWorkspaceStore.setState({ storeHydrated: true, savedWorkspaces: [], workspaceSnapshots: {} })
    useWorkspaceStore.getState().initializeWorkspace("Outgoing")
    account.invalidated = new AbortController()
    account.open.mockReset().mockResolvedValue(owner)
    account.bind.mockReset().mockResolvedValue(owner)
    const payload = serverWorkspacePayload()
    api.getWorkspace.mockResolvedValue(payload.metadata)
    api.getWorkspaceSources.mockResolvedValue(payload.sources)
    api.getWorkspaceArtifacts.mockResolvedValue(payload.artifacts)
    api.getWorkspaceNotes.mockResolvedValue(payload.notes)
    api.getMediaDetails.mockResolvedValue({})
    api.getWorkspaceContext.mockReset().mockResolvedValue(context())
    api.submitWorkspaceVectorCommand.mockReset().mockResolvedValue({ outcome: "accepted", source: row(ready) })
  })
  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
  })

  it("offers indexing and submits it for the verified owner through one bound scope", async () => {
    await open()
    const submit = await confirm()
    expect(useWorkspaceStore.getState()).toMatchObject({
      workspaceId: WORKSPACE, activeWorkspaceOrigin: { kind: "legacy-local" }, serverWorkspace: { scopeKey: "owner-a" }
    })
    api.getWorkspaceContext.mockResolvedValue(context(ready))
    fireEvent.click(submit)
    await waitFor(() => expect(indexStatus()?.availability).toBe("ready"), wait)
    expect(api.submitWorkspaceVectorCommand).toHaveBeenCalledExactlyOnceWith(
      WORKSPACE, "server-source", command, "42", pinned())
    const reads = api.getWorkspaceContext.mock.calls.length
    act(() => { window.dispatchEvent(new Event("online")) })
    await waitFor(() => expect(api.getWorkspaceContext.mock.calls.length).toBeGreaterThan(reads), wait)
    for (const call of api.getWorkspaceContext.mock.calls) expect(call).toEqual([WORKSPACE, pinned()])
    expect(account.bind).toHaveBeenCalledOnce()
  })

  it("keeps an embedded source plainly ready while the server has indexing disabled", async () => {
    const value = context()
    api.getWorkspaceContext.mockResolvedValue({ ...value, sources: {
      items: value.sources.items.map(item => ({ ...item, vector_index: null })),
      summary: { ...value.sources.summary, vector_search: null }
    } })
    await open()
    await waitFor(() => expect(useWorkspaceStore.getState().sources[0]?.statusDetails?.lifecycleState).toBe("queryable"), wait)
    await flush()
    expect(screen.queryByText("Text searchable")).toBeNull()
    expect(screen.queryByText("Vector search")).toBeNull()
    expect(statusBar.mock.lastCall?.[0].vectorSearch).toBeUndefined()
  })

  it.each(["confirmed", "lost"])("cancels stranded work once through the bound scope after a %s reply", async reply => {
    api.getWorkspaceContext.mockResolvedValue(busy())
    api.cancelWorkspaceVectorJob.mockReset().mockImplementation(async () => {
      api.getWorkspaceContext.mockResolvedValue(context({ ...queued, activity: "cancelled", reason: "vector_index_cancelled" }))
      if (reply === "lost") throw new Error("lost")
    })
    await open()
    fireEvent.click(await screen.findByRole("button", { name: "Cancel indexing" }, wait))
    await waitFor(() => expect(indexStatus()?.activity).toBe("cancelled"), wait)
    await flush()
    expect(api.cancelWorkspaceVectorJob).toHaveBeenCalledExactlyOnceWith(31, pinned())
    expect(screen.queryByText(/Could not cancel/)).toBeNull()
    expect(screen.queryByRole("button", { name: "Cancel indexing" })).toBeNull()
  })

  it("keeps the action when the server refuses to cancel", async () => {
    api.getWorkspaceContext.mockResolvedValue(busy())
    api.cancelWorkspaceVectorJob.mockReset().mockRejectedValue(new Error("refused"))
    await open()
    fireEvent.click(await screen.findByRole("button", { name: "Cancel indexing" }, wait))
    expect(await screen.findByText(/Could not cancel/, {}, wait)).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Cancel indexing" })).toBeEnabled()
  })

  it("keeps plain status without commands when the installed scope key is out of date", async () => {
    account.bind.mockResolvedValue({ ...owner, scopeKey: "owner-b" })
    await open()
    expect(indexStatus()?.availability).toBe("needs_indexing")
    expect(indexButton()).toBeNull()
    api.getWorkspaceContext.mockResolvedValue(context({ ...offered, offer_revision: "b".repeat(64) }))
    act(() => { window.dispatchEvent(new Event("online")) })
    await waitFor(() => expect(indexStatus()?.offer_revision).toBe("b".repeat(64)), wait)
    await flush()
    expect(api.getWorkspaceContext.mock.calls).toEqual([[WORKSPACE], [WORKSPACE]])
    expect(indexButton()).toBeNull()
    expect(api.submitWorkspaceVectorCommand).not.toHaveBeenCalled()
    expect(account.bind).toHaveBeenCalledOnce()
    expect(account.release).toHaveBeenCalledOnce()
  })

  it("retires instead of reading status when the scope is already invalidated", async () => {
    account.invalidated.abort()
    account.bind.mockResolvedValue({ ...owner, scopeKey: "owner-b" })
    mount()
    await waitFor(() => expect(account.release).toHaveBeenCalledOnce(), wait)
    act(() => { window.dispatchEvent(new Event("online")) })
    await flush()
    expect(api.getWorkspaceContext).not.toHaveBeenCalled()
    expect(account.bind).toHaveBeenCalledOnce()
  })

  it.each(["scope", "account", "server"])("retires the view on a later %s change without replay", async kind => {
    await open()
    const submit = await confirm()
    const reply = deferred<object>()
    api.submitWorkspaceVectorCommand.mockReturnValue(reply.promise)
    fireEvent.click(submit)
    expect(api.submitWorkspaceVectorCommand).toHaveBeenCalledOnce()
    const reads = api.getWorkspaceContext.mock.calls.length
    act(() => {
      if (kind === "scope") account.invalidated.abort()
      else window.dispatchEvent(kind === "account"
        ? new Event("tldw:auth-principal-changed")
        : new CustomEvent("tldw:config-updated", { detail: { authorityChanged: true } }))
    })
    await act(async () => { reply.resolve({ outcome: "accepted", source: row(ready) }) })
    act(() => { window.dispatchEvent(new Event("online")) })
    await flush()
    expect(indexButton()).toBeNull()
    expect(indexStatus()?.availability).toBe("needs_indexing")
    expect(api.getWorkspaceContext).toHaveBeenCalledTimes(reads)
    expect(api.submitWorkspaceVectorCommand).toHaveBeenCalledOnce()
    expect(account.bind).toHaveBeenCalledOnce()
  })

  it("does not send a confirmed command once the installed owner has changed", async () => {
    await open()
    const submit = await confirm()
    act(() => {
      useWorkspaceStore.setState(state => ({ serverWorkspace: { ...state.serverWorkspace!, scopeKey: "owner-b" } }))
      submit.click()
    })
    await flush()
    expect(api.submitWorkspaceVectorCommand).not.toHaveBeenCalled()
    expect(indexButton()).toBeNull()
  })

  it("withdraws the offer when a lost reply cannot be checked", async () => {
    await open()
    const submit = await confirm()
    api.submitWorkspaceVectorCommand.mockRejectedValue(new Error("lost"))
    api.getWorkspaceContext.mockRejectedValue(new Error("offline"))
    fireEvent.click(submit)
    expect(await screen.findByText(/Reload the workspace before trying again/, {}, wait)).toBeInTheDocument()
    expect(indexButton()).toBeNull()
    expect(api.submitWorkspaceVectorCommand).toHaveBeenCalledOnce()
  })

  it("shows that an accepted request was confirmed although its status changed", async () => {
    await open()
    const submit = await confirm()
    api.submitWorkspaceVectorCommand.mockImplementation(later({ outcome: "accepted", source: row(queued) }))
    api.getWorkspaceContext.mockImplementation(later(context(queued)))
    sendAndAwaitReply(submit)
    expect(await screen.findByText(/Indexing request confirmed/, {}, wait)).toBeInTheDocument()
    await flush()
    expect(screen.getByText(/Indexing request confirmed/)).toBeInTheDocument()
    expect(indexStatus()?.activity).toBe("queued")
    expect(screen.queryByText(/could not verify your account/)).toBeNull()
  })

  it("says the details changed when the server refuses a stale offer", async () => {
    await open()
    const submit = await confirm()
    api.submitWorkspaceVectorCommand.mockImplementation(laterFail({
      status: 409, details: { detail: { code: "vector_refresh_required" } }
    }))
    api.getWorkspaceContext.mockImplementation(later(context({ ...offered, offer_revision: "b".repeat(64) })))
    sendAndAwaitReply(submit)
    expect(await screen.findByText(/Indexing details changed/, {}, wait)).toBeInTheDocument()
    expect(indexButton()).toBeEnabled()
    expect(api.submitWorkspaceVectorCommand).toHaveBeenCalledOnce()
  })

  it("asks for a new sign-in when the session ended, although status cannot be read either", async () => {
    await open()
    const submit = await confirm()
    const ended = { status: 401, details: { detail: { code: "authentication_required" } } }
    api.submitWorkspaceVectorCommand.mockImplementation(laterFail(ended))
    api.getWorkspaceContext.mockImplementation(laterFail(ended))
    sendAndAwaitReply(submit)
    expect(await screen.findByText(/Sign in again/, {}, wait)).toBeInTheDocument()
    expect(api.submitWorkspaceVectorCommand).toHaveBeenCalledOnce()
    // Nothing was admitted, so signing in elsewhere and confirming again is a fresh, allowed request.
    fireEvent.click(await confirm())
    await waitFor(() => expect(api.submitWorkspaceVectorCommand).toHaveBeenCalledTimes(2), wait)
    expect(api.submitWorkspaceVectorCommand.mock.calls[1]).toEqual(api.submitWorkspaceVectorCommand.mock.calls[0])
  })

  it("shows status but no command without a verified user", async () => {
    const singleUser = { ...owner, userId: null, config: { ...owner.config, authMode: "single-user" } }
    account.open.mockResolvedValue(singleUser)
    account.bind.mockResolvedValue(singleUser)
    await open()
    await waitFor(() => expect(indexStatus()?.availability).toBe("needs_indexing"), wait)
    await flush()
    expect(api.getWorkspaceContext).toHaveBeenCalledWith(WORKSPACE, pinned(singleUser))
    expect(indexButton()).toBeNull()
    expect(screen.getByText(/could not verify your account/)).toBeInTheDocument()
  })

  it("leaves a local workspace unscoped and without commands", async () => {
    const store = useWorkspaceStore.getState()
    const local = store.workspaceId
    store.addSource({ mediaId: 101, title: "Server Source", type: "document" })
    const id = useWorkspaceStore.getState().sources[0].id
    api.getWorkspaceContext.mockResolvedValue({
      ...context(offered, local), sources: { items: [{ ...row(offered, local), id }], summary: { total: 1, selected: 0 } }
    })
    api.upsertWorkspace.mockResolvedValue({ id: local, name: "Outgoing", version: 1 })
    api.getWorkspaceSources.mockResolvedValue([{ id, media_id: 101, selected: false }])
    await open("")
    await waitFor(() => expect(indexStatus()?.availability).toBe("needs_indexing"), wait)
    await flush()
    for (const call of api.getWorkspaceContext.mock.calls) expect(call).toEqual([local])
    expect(account.bind).not.toHaveBeenCalled()
    expect(indexButton()).toBeNull()
  })
})
