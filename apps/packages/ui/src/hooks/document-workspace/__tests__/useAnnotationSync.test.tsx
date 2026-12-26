import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, cleanup, renderHook } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { QuickIngestOperation } from "@/services/tldw/quick-ingest-authority"
import type { TldwConfig } from "@/services/tldw/TldwApiClient"
import { useAnnotationSyncOnClose } from "@/hooks/document-workspace/useAnnotationSync"
import { deriveSingleUserApiKeyCredentialScope } from "@/services/chat-surface-scope"
import { tldwClient } from "@/services/tldw"
import { useConnectionStore } from "@/store/connection"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"

vi.mock("@/services/tldw", () => ({
  tldwClient: {
    syncAnnotations: vi.fn(),
    getConfig: vi.fn(),
  },
  tldwModels: {
    subscribeInvalidation: vi.fn(),
  },
}))

const authority = vi.hoisted(() => ({ owner: null as QuickIngestOperation | null }))
vi.mock("@/hooks/document-workspace/useDocumentOperation", () => ({
  useDocumentOperation: () => authority.owner
}))
const tokenFor = (id: number, version = "initial") =>
  `test.${btoa(JSON.stringify({ sub: String(id) }))}.${version}`

const makeOwner = (config: TldwConfig, userId = 1, authorityRevision = 1) => {
  vi.mocked(tldwClient.getConfig).mockResolvedValue(config)
  const { serverUrl, authMode, authSource, orgId } = config
  const expectedSingleUserApiKeyScope = deriveSingleUserApiKeyCredentialScope(authMode, config.apiKey)
  const controller = new AbortController()
  const owner: QuickIngestOperation = {
    authorityKey: `verified-owner-${userId}`, authorityRevision,
    requestScope: {
      config: Object.freeze({
        serverUrl, authMode, authSource, orgId,
        ...(expectedSingleUserApiKeyScope ? { expectedSingleUserApiKeyScope } : {})
      }),
      userId
    }, signal: controller.signal,
    isCurrent: () => authority.owner === owner && !controller.signal.aborted,
    assertCurrent: () => { if (!owner.isCurrent()) throw new Error("Retired owner") }
  }
  return owner
}

const SERVER_URL = "http://127.0.0.1:8000"
const SYNC_URL = "/api/v1/media/42/annotations/sync"

const buildWrapper = () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
    },
  })
  return ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  )
}

const pendingAnnotation = (text = "Important") => ({
  id: "ann-1",
  documentId: 42,
  location: "1",
  text,
  color: "yellow" as const,
  annotationType: "highlight" as const,
  createdAt: new Date("2026-05-25T00:00:00Z"),
  updatedAt: new Date("2026-05-25T00:00:00Z"),
})

const storedValues = () =>
  Array.from({ length: localStorage.length }, (_, i) =>
    localStorage.getItem(localStorage.key(i) as string)
  ).join("\n")

const renderOnClose = (forceSync = vi.fn()) => {
  const rendered = renderHook(() => useAnnotationSyncOnClose(42, forceSync), {
    wrapper: buildWrapper(),
  })
  return { ...rendered, forceSync }
}

// The unload headers are prepared asynchronously after render; let that settle.
const settle = () =>
  act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0))
  })

const closePage = () =>
  act(() => {
    window.dispatchEvent(new Event("beforeunload"))
  })

describe("useAnnotationSyncOnClose", () => {
  const originalDeploymentMode = process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
  const originalNavigator = globalThis.navigator
  let initialConnectionStore: ReturnType<typeof useConnectionStore.getState>
  let initialWorkspaceStore: ReturnType<typeof useDocumentWorkspaceStore.getState>
  let fetchMock: ReturnType<typeof vi.fn>

  beforeEach(() => {
    initialConnectionStore = useConnectionStore.getState()
    initialWorkspaceStore = useDocumentWorkspaceStore.getState()
    process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = "quickstart"
    localStorage.clear()
    fetchMock = vi.fn().mockResolvedValue(new Response(null, { status: 200 }))
    vi.stubGlobal("fetch", fetchMock)
    vi.mocked(tldwClient.getConfig).mockResolvedValue({
      serverUrl: SERVER_URL,
      authMode: "single-user",
      apiKey: "unload-test-key",
    })
    authority.owner = makeOwner({
      serverUrl: SERVER_URL, authMode: "single-user", apiKey: "unload-test-key"
    })
    vi.mocked(tldwClient.syncAnnotations).mockResolvedValue({
      media_id: 42, synced_count: 1,
      annotations: [{
        id: "saved-ann-1", media_id: 42, location: "1", text: "Important",
        color: "yellow", annotation_type: "highlight",
        created_at: "2026-05-25T00:00:00Z", updated_at: "2026-05-25T00:00:00Z"
      }],
      id_mapping: { "ann-1": "saved-ann-1" }
    })

    useConnectionStore.setState({
      state: {
        ...initialConnectionStore.state,
        serverUrl: SERVER_URL,
      },
    })
    useDocumentWorkspaceStore.setState({
      ...initialWorkspaceStore,
      annotationSyncStatus: "pending",
      pendingAnnotations: [pendingAnnotation()],
    })
  })

  afterEach(() => {
    cleanup()
    if (originalDeploymentMode === undefined) {
      delete process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
    } else {
      process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = originalDeploymentMode
    }
    Object.defineProperty(globalThis, "navigator", {
      value: originalNavigator,
      configurable: true,
    })
    document.cookie = "csrf_token=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/"
    localStorage.clear()
    useConnectionStore.setState(initialConnectionStore, true)
    useDocumentWorkspaceStore.setState(initialWorkspaceStore, true)
    vi.unstubAllGlobals()
    vi.clearAllMocks()
    vi.restoreAllMocks()
  })

  it("sends quickstart unload syncs to the webui origin with fetch keepalive, not sendBeacon", async () => {
    const sendBeacon = vi.fn().mockReturnValue(true)
    Object.defineProperty(globalThis, "navigator", {
      value: { ...originalNavigator, sendBeacon },
      configurable: true,
    })

    const { forceSync } = renderOnClose()
    await settle()
    closePage()

    expect(sendBeacon).not.toHaveBeenCalled()
    expect(fetchMock).toHaveBeenCalledWith(
      SYNC_URL,
      expect.objectContaining({ method: "POST", keepalive: true })
    )
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({
      annotations: [
        {
          location: "1",
          text: "Important",
          color: "yellow",
          annotation_type: "highlight",
        },
      ],
      client_ids: ["ann-1"],
    })
    expect(forceSync).not.toHaveBeenCalled()
  })

  it("persists on pagehide even before async transport preparation finishes", async () => {
    renderOnClose()
    act(() => window.dispatchEvent(new Event("pagehide")))
    expect(storedValues()).toContain('"ann-1"')
    await settle()
  })

  it("preserves pending annotations on route unmount and after a keepalive rejection", async () => {
    fetchMock.mockResolvedValue(new Response(null, { status: 405 }))
    const reader = renderOnClose()
    await settle()
    act(() => window.dispatchEvent(new Event("pagehide")))
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(storedValues()).toContain('"ann-1"')
    localStorage.clear()
    reader.unmount()
    expect(storedValues()).toContain('"ann-1"')
  })

  it.each([
    [
      "single-user API key",
      { serverUrl: SERVER_URL, authMode: "single-user", apiKey: "unload-test-key" },
      "X-API-KEY",
      "unload-test-key",
    ],
    [
      "multi-user bearer",
      { serverUrl: SERVER_URL, authMode: "multi-user", accessToken: tokenFor(1) },
      "Authorization",
      `Bearer ${tokenFor(1)}`,
    ],
    [
      "cookie session",
      { serverUrl: SERVER_URL, authMode: "single-user", authSource: "cookie-session" },
      "X-CSRF-Token",
      "csrf-from-cookie",
    ],
  ])("authenticates the unload request in %s mode", async (_mode, config, header, value) => {
    document.cookie = "csrf_token=csrf-from-cookie; path=/"
    authority.owner = makeOwner(config as TldwConfig)

    renderOnClose()
    await settle()
    closePage()

    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock.mock.calls[0][1].headers).toMatchObject({ [header]: value, "X-TLDW-Expected-User-ID": "1" })
  })

  it.each([
    { serverUrl: "https://other.example", authMode: "single-user", apiKey: "unload-test-key" },
    { serverUrl: SERVER_URL, authMode: "single-user", apiKey: "replacement-key" },
    { serverUrl: SERVER_URL, authMode: "multi-user", accessToken: tokenFor(2) },
  ] as TldwConfig[])("never prepares a changed server, key or account", async (next) => {
    if (next.authMode === "multi-user") {
      authority.owner = makeOwner({ serverUrl: SERVER_URL, authMode: "multi-user", accessToken: tokenFor(1) })
    }
    vi.mocked(tldwClient.getConfig).mockResolvedValue(next)
    renderOnClose()
    await settle()
    closePage()
    expect(fetchMock).not.toHaveBeenCalled()
    expect(storedValues()).toContain('"ann-1"')
  })

  it("persists pending annotations locally before sending", async () => {
    let storedAtSend = ""
    fetchMock.mockImplementation(() => {
      storedAtSend = storedValues()
      return Promise.resolve(new Response(null, { status: 200 }))
    })

    renderOnClose()
    await settle()
    closePage()

    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(storedAtSend).toContain('"ann-1"')
  })

  it("defers payloads over 60KB: persists them and makes no request", async () => {
    useDocumentWorkspaceStore.setState({
      pendingAnnotations: [pendingAnnotation("x".repeat(61_000))],
    })

    const { forceSync } = renderOnClose()
    await settle()
    closePage()

    expect(fetchMock).not.toHaveBeenCalled()
    expect(storedValues()).toContain('"ann-1"')
    expect(forceSync).toHaveBeenCalled()
  })

  it("sends via fetch keepalive when sendBeacon is unavailable", async () => {
    Object.defineProperty(globalThis, "navigator", {
      value: { ...originalNavigator, sendBeacon: undefined },
      configurable: true,
    })

    renderOnClose()
    await settle()
    closePage()

    expect(fetchMock).toHaveBeenCalledWith(
      SYNC_URL,
      expect.objectContaining({ method: "POST", keepalive: true })
    )
  })

  it("does not persist or dispatch through a retired owner", async () => {
    renderOnClose()
    await settle()
    authority.owner = null
    closePage()
    expect(fetchMock).not.toHaveBeenCalled()
    expect(storedValues()).not.toContain('"ann-1"')
  })

  it("keeps persisted writes when the replay acknowledgement is incomplete", async () => {
    const firstPage = renderOnClose()
    await settle()
    closePage()
    firstPage.unmount()
    vi.mocked(tldwClient.syncAnnotations).mockResolvedValue({
      media_id: 42, synced_count: 0, annotations: []
    })
    renderOnClose()
    await settle()
    expect(storedValues()).toContain('"ann-1"')
  })

  it("keeps document queues separate when unloading multiple documents", async () => {
    useDocumentWorkspaceStore.setState({
      pendingAnnotations: [
        pendingAnnotation(),
        { ...pendingAnnotation("Other document"), id: "ann-99", documentId: 99 }
      ]
    })
    renderOnClose()
    await settle()
    closePage()
    expect(fetchMock.mock.calls.map(([url, request]) => [
      url, JSON.parse(request.body).client_ids
    ])).toEqual([
      ["/api/v1/media/42/annotations/sync", ["ann-1"]],
      ["/api/v1/media/99/annotations/sync", ["ann-99"]]
    ])
    expect(storedValues()).toContain('"ann-99"')
  })

  it("does not publish headers prepared after owner retirement", async () => {
    renderOnClose()
    authority.owner = null
    await settle()
    closePage()
    expect(fetchMock).not.toHaveBeenCalled()
    expect(storedValues()).not.toContain('"ann-1"')
  })

  it("retains a persisted queue whose document identity disagrees with its key", async () => {
    const firstPage = renderOnClose()
    await settle()
    closePage()
    firstPage.unmount()
    const key = Array.from({ length: localStorage.length }, (_, i) => localStorage.key(i)!)
      .find(key => key.startsWith("tldw:document-workspace:pending-annotations:"))!
    const stored = JSON.parse(localStorage.getItem(key)!)
    stored[0].documentId = 99
    localStorage.setItem(key, JSON.stringify(stored))
    renderOnClose()
    await settle()
    expect(tldwClient.syncAnnotations).not.toHaveBeenCalled()
    closePage()
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(localStorage.getItem(key)).toContain('"documentId":99')
  })

  it("replays persisted annotations on the next load and clears them once synced", async () => {
    const firstPage = renderOnClose()
    await settle()
    closePage()
    firstPage.unmount()

    // Next load: the in-memory store starts empty.
    useDocumentWorkspaceStore.setState({
      annotationSyncStatus: "synced",
      pendingAnnotations: [],
    })
    renderOnClose()
    await settle()

    expect(tldwClient.syncAnnotations).toHaveBeenCalledWith(
      42,
      [{ location: "1", text: "Important", color: "yellow", annotation_type: "highlight" }],
      ["ann-1"],
      authority.owner
    )
    expect(storedValues()).not.toContain('"ann-1"')
  })

  it("does not checkpoint an acknowledged replay again after an in-app remount", async () => {
    const first = renderOnClose()
    await settle()
    first.unmount()
    const next = renderOnClose()
    await settle()
    expect(tldwClient.syncAnnotations).toHaveBeenCalledTimes(1)
    expect(useDocumentWorkspaceStore.getState().pendingAnnotations).toEqual([])
    next.unmount()
    expect(storedValues()).not.toContain('"ann-1"')
  })

  it("sets Content-Type: application/json on the unload keepalive request", async () => {
    renderOnClose()
    await settle()
    closePage()

    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock.mock.calls[0][1].headers).toMatchObject({
      "Content-Type": "application/json",
      "X-API-KEY": "unload-test-key",
    })
  })

  it("resets prepared unload context across a same-tab user switch before new headers resolve", async () => {
    authority.owner = makeOwner(
      {
        serverUrl: SERVER_URL,
        authMode: "multi-user",
        accessToken: tokenFor(1),
      },
      1,
      1
    )
    const view = renderOnClose()
    await settle()

    // Switch to User 2 in the same tab and unload immediately before User 2's
    // async header preparation finishes.
    authority.owner = makeOwner(
      {
        serverUrl: SERVER_URL,
        authMode: "multi-user",
        accessToken: tokenFor(2),
      },
      2,
      2
    )
    view.rerender()
    closePage()

    // Must never send User 1's headers for User 2; persists locally and defers.
    expect(fetchMock).not.toHaveBeenCalled()
    expect(storedValues()).toContain('"ann-1"')

    // Preparation replayed and acknowledged the checkpoint. Only a new edit needs sending.
    await settle()
    expect(useDocumentWorkspaceStore.getState().pendingAnnotations).toEqual([])
    useDocumentWorkspaceStore.setState({
      pendingAnnotations: [{ ...pendingAnnotation("User 2 edit"), id: "ann-2" }]
    })
    closePage()
    expect(JSON.parse(fetchMock.mock.calls[0][1].body).client_ids).toEqual(["ann-2"])
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock.mock.calls[0][1].headers).toMatchObject({
      Authorization: `Bearer ${tokenFor(2)}`,
      "X-TLDW-Expected-User-ID": "2",
      "Content-Type": "application/json",
    })
  })

  it("recomputes headers on token refresh and reads rotated CSRF cookie at send time", async () => {
    const config: TldwConfig = {
      serverUrl: SERVER_URL,
      authMode: "multi-user",
      accessToken: tokenFor(1),
    }
    authority.owner = makeOwner(config)
    renderOnClose()
    await settle()

    // Simulate token refresh updating config + emitting tldw:config-updated
    config.accessToken = tokenFor(1, "refreshed")
    act(() => {
      window.dispatchEvent(new CustomEvent("tldw:config-updated", { detail: { authorityChanged: false } }))
    })
    await settle()
    closePage()

    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock.mock.calls[0][1].headers).toMatchObject({
      Authorization: `Bearer ${tokenFor(1, "refreshed")}`,
      "Content-Type": "application/json",
    })

    // Cookie-session mode: CSRF cookie rotates after preparation and is read at send time
    fetchMock.mockClear()
    document.cookie = "csrf_token=csrf-initial; path=/"
    authority.owner = makeOwner({
      serverUrl: SERVER_URL,
      authMode: "single-user",
      authSource: "cookie-session",
    })
    const cookieView = renderOnClose()
    await settle()
    expect(useDocumentWorkspaceStore.getState().pendingAnnotations).toEqual([])
    useDocumentWorkspaceStore.setState({
      pendingAnnotations: [{ ...pendingAnnotation("Cookie edit"), id: "ann-cookie" }]
    })
    document.cookie = "csrf_token=csrf-rotated; path=/"
    closePage()
    cookieView.unmount()

    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock.mock.calls[0][1].headers).toMatchObject({
      "X-CSRF-Token": "csrf-rotated",
      "Content-Type": "application/json",
    })
  })

  it.each([404, 422])(
    "drops persisted replay batch and records a visible notice on permanent %d rejection",
    async (status) => {
      const firstPage = renderOnClose()
      await settle()
      closePage()
      firstPage.unmount()
      expect(storedValues()).toContain('"ann-1"')

      vi.mocked(tldwClient.syncAnnotations).mockRejectedValueOnce(
        Object.assign(new Error(`HTTP ${status}`), { status })
      )

      renderOnClose()
      await settle()

      expect(storedValues()).not.toContain('"ann-1"')
      expect(useDocumentWorkspaceStore.getState().pendingAnnotations).toHaveLength(0)
      expect(useDocumentWorkspaceStore.getState().annotationSyncStatus).toBe("error")
      expect(useDocumentWorkspaceStore.getState().annotationSyncNotice).toContain(String(status))
    }
  )

  it("retains persisted replay batch when replay fails with a transient 500 error", async () => {
    const firstPage = renderOnClose()
    await settle()
    closePage()
    firstPage.unmount()
    expect(storedValues()).toContain('"ann-1"')

    vi.mocked(tldwClient.syncAnnotations).mockRejectedValueOnce(
      Object.assign(new Error("Internal Server Error"), { status: 500 })
    )

    renderOnClose()
    await settle()

    expect(storedValues()).toContain('"ann-1"')
    expect(useDocumentWorkspaceStore.getState().annotationSyncNotice).toBeNull()
  })

  it.each([404, 422])("preserves newer edits and other documents on a late %d", async (status) => {
    const firstPage = renderOnClose()
    await settle()
    firstPage.unmount()
    let reject!: (error: Error) => void
    vi.mocked(tldwClient.syncAnnotations).mockReturnValueOnce(
      new Promise((_, fail) => { reject = fail })
    )
    renderOnClose()
    await settle()
    const edits = [pendingAnnotation("Updated"), { ...pendingAnnotation(), documentId: 99 }]
    useDocumentWorkspaceStore.setState({ pendingAnnotations: edits })
    if (status === 422) closePage()
    reject(Object.assign(new Error("Rejected"), { status }))
    await settle()

    expect(useDocumentWorkspaceStore.getState().pendingAnnotations).toEqual(edits)
    expect(useDocumentWorkspaceStore.getState().annotationSyncStatus).toBe("pending")
    if (status === 422) expect(storedValues()).toContain("Updated")
  })

  it("retains an edit already newer than the replay when the request starts", async () => {
    const firstPage = renderOnClose()
    await settle()
    firstPage.unmount()
    const edits = [pendingAnnotation("Already changed")]
    useDocumentWorkspaceStore.setState({ pendingAnnotations: edits })
    vi.mocked(tldwClient.syncAnnotations).mockRejectedValueOnce(
      Object.assign(new Error("Rejected"), { status: 422 })
    )
    renderOnClose()
    await settle()
    expect(useDocumentWorkspaceStore.getState().pendingAnnotations).toEqual(edits)
  })

  it("does not erase drafts on a logout event without verified identity", async () => {
    renderOnClose()
    await settle()
    closePage()
    authority.owner = null
    act(() => {
      window.dispatchEvent(
        new CustomEvent("tldw:auth-principal-changed", { detail: { kind: "logout" } })
      )
    })
    expect(storedValues()).toContain('"ann-1"')
  })
})
