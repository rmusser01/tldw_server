import React from "react"
import { act, render as renderUI } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { WorkspaceSourceStatusApiResponse, WorkspaceSourceStatusSummary } from "@/services/tldw/domains/workspace-api"
import { ResearchWorkspace } from "../index"

type PaneProps = React.ComponentProps<typeof import("../SourcesPane").SourcesPane>

// WP-42: the workspace's two 5 s pollers (server status projection and
// per-source readiness checks) collapse into one scheduler that only ticks
// while sources are processing and the page is visible.

const render = (ui: Parameters<typeof renderUI>[0]) =>
  renderUI(ui, {
    wrapper: ({ children }) => <MemoryRouter>{children}</MemoryRouter>
  })

const {
  mockGetMediaDetails,
  mockUpsertWorkspace,
  mockGetWorkspaceSources,
  mockAddWorkspaceSource,
  mockUpdateWorkspaceSourceSelection,
  mockGetWorkspaceSourcesStatus,
  mockGetWorkspaceCapabilities,
  mockCreateWorkspaceMigration,
  mockPutWorkspaceMigrationChunk,
  mockFinalizeWorkspaceMigration,
  mockGetWorkspaceMigration,
  mockAckWorkspaceMigrationClientDelete,
  mockRunResearchWorkspaceMigration,
  mockChatPaneProps,
  mockStatusBarProps,
  mockSourcesProps,
  mockSubmitVector,
  mockStatusScope,
  mockBgRequest,
  mockReadResearchWebCaptures
} = vi.hoisted(() => ({
  mockGetMediaDetails: vi.fn(),
  mockUpsertWorkspace: vi.fn(),
  mockGetWorkspaceSources: vi.fn(),
  mockAddWorkspaceSource: vi.fn(),
  mockUpdateWorkspaceSourceSelection: vi.fn(),
  mockGetWorkspaceSourcesStatus: vi.fn(),
  mockGetWorkspaceCapabilities: vi.fn(),
  mockCreateWorkspaceMigration: vi.fn(),
  mockPutWorkspaceMigrationChunk: vi.fn(),
  mockFinalizeWorkspaceMigration: vi.fn(),
  mockGetWorkspaceMigration: vi.fn(),
  mockAckWorkspaceMigrationClientDelete: vi.fn(),
  mockRunResearchWorkspaceMigration: vi.fn(),
  mockChatPaneProps: [] as any[],
  mockStatusBarProps: [] as any[],
  mockSourcesProps: [] as PaneProps[],
  mockSubmitVector: vi.fn(),
  mockStatusScope: vi.fn(),
  mockBgRequest: vi.fn(),
  mockReadResearchWebCaptures: vi.fn()
}))

const { mockScheduleWorkspaceUndoAction, mockUndoWorkspaceAction } = vi.hoisted(
  () => ({
    mockScheduleWorkspaceUndoAction: vi.fn(),
    mockUndoWorkspaceAction: vi.fn()
  })
)

const testState = {
  isMobile: false,
  storeHydrated: true,
  leftPaneCollapsed: false,
  rightPaneCollapsed: false,
  workspaceId: "workspace-1",
  activeWorkspaceOrigin: undefined as { kind: string; scope: { serverBase: string; principalId: string } } | undefined,
  ownedWorkspaceBundle: undefined as { workspace: { id: string }; notes: never[] } | undefined,
  workspaceName: "New Research",
  workspaceTag: "workspace:test",
  initializeWorkspace: vi.fn(),
  restoreServerWorkspace: vi.fn(),
  workspaceSnapshots: {},
  createNewWorkspace: vi.fn(),
  addSources: vi.fn(),
  setSelectedSourceIds: vi.fn(),
  captureToCurrentNote: vi.fn(),
  clearCurrentNote: vi.fn(),
  setCurrentNote: vi.fn(),
  loadNote: vi.fn(),
  selectedSourceIds: [] as string[],
  generatedArtifacts: [] as Array<{ id: string }>,
  isGeneratingOutput: false,
  generatingOutputType: null as string | null,
  setLeftPaneCollapsed: vi.fn(),
  setRightPaneCollapsed: vi.fn(),
  focusSourceById: vi.fn(() => true),
  focusChatMessageById: vi.fn(() => true),
  focusWorkspaceNote: vi.fn(),
  setSourceStatusByMediaId: vi.fn(),
  setSourceStatusById: vi.fn(),
  sources: [] as Array<{
    id: string
    mediaId: number
    title: string
    type: "pdf" | "video" | "audio" | "website" | "document" | "text"
    addedAt: Date
    status?: "processing" | "ready" | "error"
    url?: string
  }>,
  workspaceChatSessions: {} as Record<string, { messages: any[] }>,
  currentNote: {
    id: 7 as number | undefined,
    title: "",
    content: "",
    keywords: [] as string[],
    isDirty: false
  }
}

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?: string | { defaultValue?: string }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
      return key
    }
  })
}))

vi.mock("@/hooks/useMediaQuery", () => ({
  useMobile: () => testState.isMobile
}))

vi.mock("@/store/workspace", async original => ({
  ...await original<typeof import("@/store/workspace")>(),
  useWorkspaceStore: Object.assign(
    (selector: (state: typeof testState) => unknown) => selector(testState),
    { getState: () => testState, subscribe: vi.fn(() => () => {}) }
  ),
  createWorkspaceStorage: () => ({
    getItem: vi.fn(() => null),
    setItem: vi.fn(),
    removeItem: vi.fn()
  })
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getMediaDetails: mockGetMediaDetails,
    upsertWorkspace: mockUpsertWorkspace,
    getWorkspaceSources: mockGetWorkspaceSources,
    addWorkspaceSource: mockAddWorkspaceSource,
    updateWorkspaceSourceSelection: mockUpdateWorkspaceSourceSelection,
    getWorkspaceContext: undefined,
    submitWorkspaceVectorCommand: mockSubmitVector,
    getWorkspaceSourcesStatus: mockGetWorkspaceSourcesStatus,
    getWorkspaceCapabilities: mockGetWorkspaceCapabilities,
    createWorkspaceMigration: mockCreateWorkspaceMigration,
    putWorkspaceMigrationChunk: mockPutWorkspaceMigrationChunk,
    finalizeWorkspaceMigration: mockFinalizeWorkspaceMigration,
    getWorkspaceMigration: mockGetWorkspaceMigration,
    ackWorkspaceMigrationClientDelete: mockAckWorkspaceMigrationClientDelete
  }
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: mockBgRequest
}))

vi.mock("@/store/workspace-migration", async original => ({
  ...await original<typeof import("@/store/workspace-migration")>(),
  runResearchWorkspaceMigration: mockRunResearchWorkspaceMigration
}))

vi.mock("@/services/service-prompts", () => ({
  loadServicePromptSnapshot: async (_ids: unknown, options: { signal: AbortSignal }) => ({
    scopeKey: "workspace-alice",
    requestScope: mockStatusScope(),
    scopeSignal: options.signal,
    scopeInvalidatedSignal: options.signal,
    release: vi.fn()
  })
}))

vi.mock("@/utils/research-workspace-prefill", async original => ({
  ...await original<typeof import("@/utils/research-workspace-prefill")>(),
  readResearchWebCaptures: mockReadResearchWebCaptures
}))

vi.mock("@/utils/use-research-workspace-prefill", () => ({
  useResearchWorkspacePrefill: () => ({
    attached: 0,
    pending: 0,
    failed: 0,
    importing: false,
    error: null,
    retry: vi.fn(),
  }),
}))

vi.mock("../undo-manager", () => ({
  WORKSPACE_UNDO_WINDOW_MS: 10000,
  scheduleWorkspaceUndoAction: mockScheduleWorkspaceUndoAction,
  undoWorkspaceAction: mockUndoWorkspaceAction
}))

vi.mock("../WorkspaceHeader", () => ({
  WorkspaceHeader: () => <div data-testid="workspace-header" />
}))

vi.mock("../SourcesPane", () => ({
  SourcesPane: (props: PaneProps) => {
    mockSourcesProps.push(props)
    return <div data-testid="workspace-sources-pane">Sources</div>
  }
}))

vi.mock("../ChatPane", () => ({
  ChatPane: (props: any) => {
    mockChatPaneProps.push(props)
    return <div data-testid="workspace-chat-pane">Chat</div>
  }
}))

vi.mock("../StudioPane", () => ({
  StudioPane: () => <div data-testid="workspace-studio-pane">Studio</div>
}))

vi.mock("../WorkspaceStatusBar", () => ({
  WorkspaceStatusBar: (props: any) => {
    mockStatusBarProps.push(props)
    return <div data-testid="workspace-status-bar" />
  }
}))

if (!(globalThis as any).ResizeObserver) {
  ;(globalThis as any).ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

const ensureLocalStorage = () => {
  if (window.localStorage && typeof window.localStorage.clear === "function") {
    window.localStorage.clear()
    return
  }
  const storage = new Map<string, string>()
  Object.defineProperty(window, "localStorage", {
    configurable: true,
    value: {
      clear: () => storage.clear(),
      getItem: (key: string) => storage.get(key) ?? null,
      key: (index: number) => Array.from(storage.keys())[index] ?? null,
      removeItem: (key: string) => {
        storage.delete(key)
      },
      setItem: (key: string, value: string) => {
        storage.set(key, String(value))
      },
      get length() {
        return storage.size
      }
    }
  })
}

const sourceStatusSummary = {
  total: 1,
  selected: 1,
  queryable: 1,
  partially_queryable: 0,
  processing: 0,
  failed: 0,
  missing: 0
}

const makeStatusSource = (overrides: Record<string, unknown> = {}) => ({
  id: "source-1",
  workspace_id: "workspace-1",
  media_id: 808,
  title: "Source",
  source_type: "pdf",
  selected: true,
  state: "queryable",
  status_reason: "source_queryable",
  readiness: {},
  progress_percent: 100,
  progress_message: "Ready.",
  job: null,
  updated_at: "2026-05-23T12:00:00Z",
  ...overrides
})

const makeStatusPayload = (overrides: Record<string, unknown> = {}) => ({
  workspace_id: "workspace-1",
  sources: [makeStatusSource()],
  summary: sourceStatusSummary,
  ...overrides
})

const makeCapabilitiesPayload = () => ({
  workspace_id: "workspace-1",
  workspace_kind: "research_workspace",
  access_level: "owner",
  source_summary: sourceStatusSummary,
  workspace_services: {},
  allowed_actions: {}
})

const setVisibility = (state: DocumentVisibilityState) => {
  vi.spyOn(document, "visibilityState", "get").mockReturnValue(state)
  document.dispatchEvent(new Event("visibilitychange"))
}

const settle = async () => {
  await act(async () => {
    await Promise.resolve()
    await vi.advanceTimersByTimeAsync(1)
  })
}

const waitForProjection = async () => {
  for (let i = 0; i < 20 && mockGetWorkspaceSourcesStatus.mock.calls.length === 0; i += 1) {
    await settle()
  }
  expect(mockGetWorkspaceSourcesStatus.mock.calls.length).toBeGreaterThan(0)
}

const originalMatchMedia = window.matchMedia

describe("ResearchWorkspace source status polling (WP-42)", () => {
  beforeAll(() => {
    Object.defineProperty(window, "matchMedia", {
      writable: true,
      value: vi.fn().mockImplementation((query: string) => ({
        matches: query.includes("min-width: 1024px"),
        media: query,
        onchange: null,
        addListener: vi.fn(),
        removeListener: vi.fn(),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        dispatchEvent: vi.fn()
      }))
    })
  })

  afterAll(() => {
    Object.defineProperty(window, "matchMedia", {
      writable: true,
      value: originalMatchMedia
    })
  })

  beforeEach(() => {
    vi.useFakeTimers({
      toFake: ["setInterval", "clearInterval", "setTimeout", "clearTimeout"]
    })
    vi.clearAllMocks()
    mockReadResearchWebCaptures.mockReset().mockResolvedValue([])
    ensureLocalStorage()
    delete (window as Window & {
      __tldwResearchWorkspaceFreshInitialization?: Set<string>
    }).__tldwResearchWorkspaceFreshInitialization
    ;(tldwClient as unknown as { getWorkspaceContext?: unknown }).getWorkspaceContext =
      undefined
    mockRunResearchWorkspaceMigration.mockResolvedValue({
      status: "not_needed",
      migrationId: null,
      manifestHash: "a".repeat(64),
      serverMigration: null,
      localDeletionEligibility: null,
      deletedSurfaceIds: [],
      message: "No legacy Research Workspace content was discovered."
    })
    mockUndoWorkspaceAction.mockReturnValue(true)
    mockScheduleWorkspaceUndoAction.mockImplementation(
      (config: { apply?: () => void }) => {
        config.apply?.()
        return { id: "workspace-undo-1", expiresAt: Date.now() + 10000 }
      }
    )
    testState.storeHydrated = true
    testState.workspaceId = "workspace-1"
    testState.activeWorkspaceOrigin = undefined
    testState.ownedWorkspaceBundle = undefined
    mockSourcesProps.length = 0
    mockSubmitVector.mockReset()
    mockStatusScope.mockReset().mockReturnValue({
      config: { serverUrl: "https://workspace.test", authMode: "multi-user" }, userId: 7
    })
    testState.workspaceName = "New Research"
    testState.selectedSourceIds = []
    testState.isGeneratingOutput = false
    testState.generatingOutputType = null
    testState.sources = []
    testState.setSourceStatusByMediaId = vi.fn()
    testState.setSourceStatusById = vi.fn()
    testState.workspaceChatSessions = {}
    mockChatPaneProps.length = 0
    mockStatusBarProps.length = 0
    mockGetMediaDetails.mockReset().mockResolvedValue({})
    mockUpsertWorkspace.mockReset().mockResolvedValue({
      id: "workspace-1",
      name: "New Research",
      archived: false,
      study_materials_policy: "workspace",
      deleted: false,
      banner_title: null,
      banner_subtitle: null,
      banner_color: null,
      audio_provider: null,
      audio_model: null,
      audio_voice: null,
      audio_speed: null,
      created_at: "2026-05-23T12:00:00Z",
      last_modified: "2026-05-23T12:00:00Z",
      version: 1
    })
    mockGetWorkspaceSources.mockReset().mockResolvedValue({ items: [] })
    mockGetWorkspaceSourcesStatus.mockReset().mockResolvedValue(makeStatusPayload())
    mockGetWorkspaceCapabilities.mockReset().mockResolvedValue(makeCapabilitiesPayload())
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it.each(["legacy", "idle", "unknown", "failed", "cancelled"])(
    "keeps partial text usable without synthetic progress or polling (%s)",
    async (activity) => {
      const readiness = {
        text_extracted: true, fts_ready: true, citation_ready: true,
        tool_accessible: true, vector_ready: false
      }
      const vectorIndex = activity === "legacy" ? undefined : {
        availability: "not_configured", activity, reason: "not_configured"
      }
      const vectorSearch = vectorIndex && { availability: "not_configured", selected: 1, verified: 0 }
      const source = {
        id: "source-1", mediaId: 808, title: "Source", type: "pdf" as const,
        addedAt: new Date(), status: "processing" as const, readiness,
        statusDetails: { lifecycleState: "partially_queryable", vectorIndex, statusReason: "vector_index_pending" }
      }
      testState.sources = [source]
      testState.selectedSourceIds = [source.id]
      mockGetWorkspaceSourcesStatus.mockResolvedValue(makeStatusPayload({
        sources: [makeStatusSource({
          state: "partially_queryable", status_reason: "vector_index_pending",
          progress_percent: 75, progress_message: "Text search is available while vector indexing continues.",
          readiness, vector_index: vectorIndex
        })],
        summary: { ...sourceStatusSummary, vector_search: vectorSearch }
      }))
      render(<ResearchWorkspace />)
      await waitForProjection()
      await settle()
      expect(testState.setSourceStatusById).toHaveBeenCalledWith(
        "source-1", "ready", undefined, readiness,
        expect.objectContaining({ progressPercent: null, progressMessage: null })
      )
      const footer = mockStatusBarProps.at(-1)
      expect(footer.activeOperations).toEqual([])
      expect(footer.vectorSearch).toEqual(vectorSearch)
      await act(async () => { await vi.advanceTimersByTimeAsync(15_000) })
      expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(1)
      expect(mockGetMediaDetails).not.toHaveBeenCalled()
    }
  )

  it.each(["legacy", "idle", "unknown"])("does not poll extraction_pending without a job (%s)", async activity => {
    const source = {
      id: "source-1", mediaId: 808, title: "Source", type: "pdf" as const,
      addedAt: new Date(), status: "processing" as const,
      statusDetails: {
        lifecycleState: "extracting", statusReason: "extraction_pending",
        job: null, vectorIndex: activity === "legacy" ? undefined :
          { availability: "unknown", activity, reason: "extraction_pending" }
      }
    }
    testState.sources = [source]
    render(<ResearchWorkspace />)
    await waitForProjection()
    expect(mockStatusBarProps.at(-1).activeOperations).toEqual([])
    await act(async () => { await vi.advanceTimersByTimeAsync(5_000) })
    expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(1)
  })

  it.each([false, true])("isolates shared Media activity and coverage in the store (reverse=%s)", async reverse => {
    const { useWorkspaceStore } = await vi.importActual<typeof import("@/store/workspace")>("@/store/workspace")
    const original = useWorkspaceStore.getState()
    testState.sources = ["active", "idle"].map(id => ({
      id, mediaId: 808, title: "Shared", type: "pdf", addedAt: new Date()
    }))
    testState.selectedSourceIds = ["idle"]
    useWorkspaceStore.setState({ sources: testState.sources, selectedSourceIds: ["idle"] })
    testState.setSourceStatusById.mockImplementation(original.setSourceStatusById)
    testState.setSourceStatusByMediaId.mockImplementation(original.setSourceStatusByMediaId)
    const rows = testState.sources.map(({ id }) => makeStatusSource({
      id, state: "partially_queryable", selected: false, stale: false,
      readiness: { fts_ready: true, text_extracted: true, tool_accessible: true },
      vector_index: { availability: id === "idle" ? "not_configured" : "unsupported", activity: "idle", reason: "test" },
      job: id === "active" ? { id: 42, status: "processing", job_type: "workspace_source_ingest" } : null
    }))
    mockGetWorkspaceSourcesStatus.mockResolvedValue(makeStatusPayload({
      sources: reverse ? rows.reverse() : rows,
      summary: { ...sourceStatusSummary, vector_search: { selected: 0, verified: 0, availability: "unknown" } }
    }))
    const view = render(<ResearchWorkspace />)
    try {
      await waitForProjection()
      await settle()
      const state = useWorkspaceStore.getState()
      expect(state.sources).toMatchObject([
        { id: "active", statusDetails: { job: { id: 42 } } },
        { id: "idle", statusDetails: { job: null } }
      ])
      expect(state.getSelectedSources().map(source => source.id)).toEqual(["idle"])
      testState.sources = state.sources
      view.rerender(<ResearchWorkspace />)
      await settle()
      expect(mockStatusBarProps.at(-1)).toMatchObject({
        activeOperations: ["Processing 1 source"],
        vectorSearch: { availability: "not_configured", selected: 1, verified: 0 }
      })
    } finally {
      view.unmount()
      useWorkspaceStore.setState(original)
    }
  })

  it.each([
    { name: "unique legacy alias", local: ["local"], remote: ["native"], expected: ["local"] },
    { name: "ambiguous local aliases", local: ["a", "b"], remote: ["native"], expected: [] },
    { name: "ambiguous native references", local: ["local"], remote: ["a", "b"], expected: [] },
    { name: "reused ID", local: ["local"], remote: ["local"], media: 999, expected: [] }
  ])("matches only unambiguous source identity: $name", async ({ local, remote, media, expected }) => {
    testState.sources = local.map(id => ({ id, mediaId: 808, title: "Paper", type: "pdf", addedAt: new Date() }))
    const nullable: Pick<WorkspaceSourceStatusApiResponse, "vector_index"> = { vector_index: null }
    const summary: WorkspaceSourceStatusSummary = { ...sourceStatusSummary, vector_search: null }
    mockGetWorkspaceSourcesStatus.mockResolvedValue(makeStatusPayload({
      sources: remote.map(id => makeStatusSource({ id, media_id: media ?? 808, ...nullable })), summary
    }))
    render(<ResearchWorkspace />)
    await waitForProjection()
    await settle()
    expect(testState.setSourceStatusById.mock.calls.map(([id]) => id)).toEqual(expected)
    expect(testState.setSourceStatusByMediaId).not.toHaveBeenCalled()
    expect(mockStatusBarProps.at(-1).vectorSearch).toBeUndefined()
  })

  it.each(["queued", "processing", "verifying", "ingest"])(
    "polls confirmed work on a text-ready source (%s)", async (activity) => {
      const source = {
        id: "source-1", mediaId: 808, title: "Source", type: "pdf" as const,
        addedAt: new Date(), status: "ready" as const,
        statusDetails: {
          lifecycleState: "partially_queryable",
          vectorIndex: { activity: activity === "ingest" ? "idle" : activity },
          job: activity === "ingest" ? { status: "processing", jobType: "ingest" } : null
        }
      }
      testState.sources = [source]
      render(<ResearchWorkspace />)
      await waitForProjection()
      expect(mockStatusBarProps.at(-1).activeOperations).toEqual(["Processing 1 source"])
      await act(async () => { await vi.advanceTimersByTimeAsync(5_000) })
      expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(2)
    }
  )

  it.each([false, true])("recomputes idle coverage against stale context (explicit=%s)", async explicit => {
    testState.sources = [808, 809, 810, 811].map(mediaId => ({
      id: String(mediaId), mediaId, title: "Same title", type: "pdf", status: "ready", addedAt: new Date()
    }))
    const items = testState.sources.map(({ mediaId, id, title }, index) => makeStatusSource({
      media_id: mediaId, id, title, selected: true,
      vector_index: {
        availability: ["ready", "unsupported", "not_configured", "unknown"][index],
        activity: "idle", reason: "test"
      }
    }))
    const all = { availability: "unsupported", selected: 4, verified: 1 }
    const getContext = vi.fn().mockResolvedValue({
      workspace_id: "workspace-1", workspace: { id: "workspace-1", source_selection_explicit: explicit },
      sources: { items, summary: { ...sourceStatusSummary, vector_search: all } },
      capabilities: makeCapabilitiesPayload()
    })
    ;(tldwClient as unknown as { getWorkspaceContext: typeof getContext }).getWorkspaceContext = getContext
    const view = render(<ResearchWorkspace />)
    await settle()
    const coverage = () => mockStatusBarProps.at(-1).vectorSearch
    const none = { availability: "unknown", selected: 0, verified: 0 }
    expect(coverage()).toEqual(explicit ? none : all)
    testState.selectedSourceIds = ["808"]
    view.rerender(<ResearchWorkspace />)
    await settle()
    expect(coverage()).toEqual({ availability: "unknown", selected: 1, verified: 1 })
    testState.selectedSourceIds = ["810", "811"]
    view.rerender(<ResearchWorkspace />)
    await settle()
    expect(coverage()).toEqual({ availability: "unknown", selected: 2, verified: 0 })
    testState.selectedSourceIds = ["809", "810", "811"]
    view.rerender(<ResearchWorkspace />)
    await settle()
    expect(coverage()).toEqual({ availability: "unsupported", selected: 3, verified: 0 })
    testState.selectedSourceIds = []
    view.rerender(<ResearchWorkspace />)
    await settle()
    expect(coverage()).toEqual(none)
    const calls = getContext.mock.calls.length
    await act(async () => { await vi.advanceTimersByTimeAsync(10_000) })
    expect(getContext).toHaveBeenCalledTimes(calls)
  })

  it.each(["queryable", "partially_queryable"])(
    "recognizes historical jobs when legacy context omitted stale (%s)", async state => {
      testState.sources = [{ id: "source-1", mediaId: 808, title: "Source", type: "pdf", addedAt: new Date() }]
      const getContext = vi.fn().mockResolvedValue({
        workspace_id: "workspace-1",
        sources: {
          items: [makeStatusSource({
            state, status_reason: state === "queryable" ? "source_queryable" : "vector_index_pending",
            job: { job_type: "workspace_source_ingest", status: "processing" }
          })],
          summary: sourceStatusSummary
        },
        capabilities: makeCapabilitiesPayload()
      })
      ;(tldwClient as unknown as { getWorkspaceContext: typeof getContext }).getWorkspaceContext = getContext
      render(<ResearchWorkspace />)
      await settle()
      expect(testState.setSourceStatusById.mock.calls[0]?.[4]).toMatchObject({ stale: true })
    }
  )

  it("backs off while queued work does not move and speeds up when it does", async () => {
    const waiting = (progressPercent: number) => ({
      id: "source-1", mediaId: 808, title: "Source", type: "pdf" as const,
      addedAt: new Date(), status: "ready" as const,
      statusDetails: {
        lifecycleState: "partially_queryable", progressPercent, updatedAt: new Date(),
        vectorIndex: { activity: "queued", availability: "needs_indexing", reason: "vector_worker_unavailable" }
      }
    })
    testState.sources = [waiting(0)]
    const view = render(<ResearchWorkspace />)
    await waitForProjection()
    const during = async (ms: number) => {
      mockGetWorkspaceSourcesStatus.mockClear()
      await act(async () => { await vi.advanceTimersByTimeAsync(ms) })
      return mockGetWorkspaceSourcesStatus.mock.calls.length
    }
    expect(await during(60_000)).toBe(12)
    // A poll rebuilds the source without changing what it says.
    testState.sources = [waiting(0)]
    view.rerender(<ResearchWorkspace />)
    expect(await during(60_000)).toBe(2)
    testState.sources = [waiting(10)]
    view.rerender(<ResearchWorkspace />)
    mockGetMediaDetails.mockClear()
    expect(await during(30_000)).toBe(6)
    expect(mockGetMediaDetails).not.toHaveBeenCalled()
  })

  const running = { activity: "processing", reason: "vector_processing" }
  const stalled = { activity: "queued", reason: "vector_queued" }
  it.each([
    ["running index job", [running], "processing", 24],
    ["index being verified", [{ ...running, activity: "verifying" }], "processing", 24],
    ["running job beside a queued one", [stalled, running], undefined, 24],
    ["ordinary ingest without an indexing worker",
      [{ activity: "idle", reason: "vector_worker_unavailable" }], "processing", 24],
    ["queued job nobody picks up", [stalled], "queued", 14],
    ["job whose worker is gone", [{ ...running, reason: "vector_worker_unavailable" }], "processing", 14],
    ["job on a paused queue", [{ ...running, reason: "vector_queue_paused" }], "processing", 14],
    ["job without a route", [{ ...running, reason: "vector_route_unavailable" }], "processing", 14]
  ] as const)("polls a %s at the right pace for two minutes", async (_, indexes, status, polls) => {
    testState.sources = indexes.map((vectorIndex, index) => ({
      id: `source-${index}`, mediaId: 808 + index, title: "Source", type: "pdf" as const,
      addedAt: new Date(), status: "ready" as const,
      statusDetails: {
        lifecycleState: "partially_queryable", vectorIndex, job: status ? { id: 31, status } : null
      }
    }))
    render(<ResearchWorkspace />)
    await waitForProjection()
    mockGetWorkspaceSourcesStatus.mockClear()
    await act(async () => { await vi.advanceTimersByTimeAsync(120_000) })
    expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(polls)
  })

  it("reports an unverified account only once status has loaded", async () => {
    testState.sources = [{ id: "source-1", mediaId: 808, title: "Source", type: "pdf", addedAt: new Date() }]
    let resolve!: (payload: ReturnType<typeof makeStatusPayload>) => void
    mockGetWorkspaceSourcesStatus.mockReturnValueOnce(new Promise(done => { resolve = done }))
    render(<ResearchWorkspace />)
    await waitForProjection()
    expect(mockSourcesProps.at(-1).vectorAccountUnverified).toBe(false)
    await act(async () => { resolve(makeStatusPayload()) })
    expect(mockSourcesProps.at(-1).vectorAccountUnverified).toBe(true)
  })

  it("ignores a stale job on an old server", async () => {
    const source = {
      id: "source-1", mediaId: 808, title: "Source", type: "pdf" as const,
      addedAt: new Date(), status: "processing" as const,
      statusDetails: { lifecycleState: "ingesting", stale: true, job: { status: "processing" } }
    }
    testState.sources = [source]
    render(<ResearchWorkspace />)
    await waitForProjection()
    expect(mockStatusBarProps.at(-1).activeOperations).toEqual([])
    expect(mockGetMediaDetails).not.toHaveBeenCalled()
  })

  it.each(["account", "workspace"])("ignores overdue activity after switching %s", async (kind) => {
    testState.sources = [{ id: "source-1", mediaId: 909, title: "Source", type: "pdf", addedAt: new Date() }]
    let resolve!: (payload: ReturnType<typeof makeStatusPayload>) => void
    mockGetWorkspaceSourcesStatus.mockReturnValueOnce(new Promise(done => { resolve = done }))
    const view = render(<ResearchWorkspace />)
    await waitForProjection()
    if (kind === "workspace") {
      testState.workspaceId = "workspace-2"
      view.rerender(<ResearchWorkspace />)
    } else {
      act(() => { window.dispatchEvent(new Event("tldw:auth-principal-changed")) })
    }
    await act(async () => {
      resolve(makeStatusPayload({
        sources: [makeStatusSource({
          media_id: 909, state: "partially_queryable",
          vector_index: { availability: "needs_indexing", activity: "processing", reason: "in_progress" }
        })],
        summary: { ...sourceStatusSummary, vector_search: { selected: 1, verified: 0, availability: "needs_indexing" } }
      }))
      await vi.advanceTimersByTimeAsync(10_000)
    })
    expect(testState.setSourceStatusById).not.toHaveBeenCalled()
    expect(mockStatusBarProps.at(-1).vectorSearch).toBeUndefined()
  })

  describe("owned vector commands", () => {
    const command = { action: "initial", offer_revision: "a".repeat(64) } as const
    const offered = makeStatusSource({
      vector_index: { ...command, availability: "needs_indexing", activity: "idle",
        provider: "Provider", model: "Model", destination: "remote" }
    })
    const ready = makeStatusSource({ vector_index: { availability: "ready", activity: "idle" } })
    const context = (row = offered, verified = 0) => ({
      workspace_id: "workspace-1",
      workspace: { id: "workspace-1", source_selection_explicit: false },
      sources: {
        items: [row],
        summary: { ...sourceStatusSummary, vector_search: {
          selected: 1, verified, availability: verified ? "ready" : "needs_indexing"
        } }
      },
      capabilities: makeCapabilitiesPayload()
    })
    const commands = () => mockSourcesProps.at(-1)?.vectorCommands
    const coverage = () => mockStatusBarProps.at(-1).vectorSearch
    const mount = async (legacy = false) => {
      testState.activeWorkspaceOrigin = {
        kind: "server-owned", scope: { serverBase: "https://workspace.test", principalId: "7" }
      }
      testState.ownedWorkspaceBundle = { workspace: { id: "workspace-1" }, notes: [] }
      testState.sources = [{ id: "source-1", mediaId: 808, title: "Source", type: "pdf", addedAt: new Date() }]
      const read = vi.fn().mockResolvedValue(context())
      if (legacy) {
        mockGetWorkspaceSourcesStatus.mockResolvedValue(makeStatusPayload({
          sources: [offered], summary: context().sources.summary
        }))
      } else {
        Object.assign(tldwClient, { getWorkspaceContext: read })
      }
      const view = render(<ResearchWorkspace />)
      await settle()
      expect(commands()?.scopeKey).toContain("https://workspace.test")
      expect(commands().scopeKey).toContain("workspace-1")
      expect(commands().scopeKey).toContain("7")
      const projected = { ...testState.sources[0], statusDetails: testState.setSourceStatusById.mock.lastCall?.[4] }
      expect(commands().isCurrent(projected)).toBe(true)
      expect(commands().isCurrent({ ...projected, mediaId: 809 })).toBe(false)
      expect(commands().isCurrent(testState.sources[0])).toBe(false)
      expect(mockSourcesProps.at(-1).vectorAccountUnverified).toBe(false)
      return { read, view }
    }

    const changed = { status: 412, details: { detail: { code: "request_config_scope_changed" } } }

    it("retires on expected-user rejection before recovering same IDs from another account", async () => {
      const { read } = await mount()
      read.mockResolvedValue(context(ready, 1))
      mockSubmitVector.mockRejectedValue(changed)
      await act(async () => {
        await expect(commands().submit(testState.sources[0], command)).rejects.toThrow("refresh_failed")
      })
      act(() => { window.dispatchEvent(new Event("online")) })
      expect(read).toHaveBeenCalledTimes(1)
      expect(testState.setSourceStatusById).toHaveBeenCalledTimes(1)
      expect(commands()).toBeUndefined()
      expect(coverage()).toBeUndefined()
    })

    it.each(["account", "server"])("refuses an initial %s mismatch despite identical IDs", async kind => {
      testState.activeWorkspaceOrigin = {
        kind: "server-owned", scope: { serverBase: "https://workspace.test", principalId: "7" }
      }
      testState.ownedWorkspaceBundle = { workspace: { id: "workspace-1" }, notes: [] }
      testState.sources = [{ id: "source-1", mediaId: 808, title: "Source", type: "pdf", addedAt: new Date() }]
      mockStatusScope.mockReturnValue({
        config: { serverUrl: kind === "server" ? "https://elsewhere.test" : "https://workspace.test", authMode: "multi-user" },
        userId: kind === "account" ? 8 : 7
      })
      const read = vi.fn().mockResolvedValue(context(ready, 1))
      Object.assign(tldwClient, { getWorkspaceContext: read })
      render(<ResearchWorkspace />)
      await settle()
      expect(read).not.toHaveBeenCalled()
      expect(testState.setSourceStatusById).not.toHaveBeenCalled()
      expect(commands()).toBeUndefined()
    })

    it.each([false, true])("pins recovery to the original scope and rejects foreign rows (legacy=%s)", async legacy => {
      const { read } = await mount(legacy)
      const scope = { config: { serverUrl: "https://workspace.test", authMode: "multi-user" }, userId: 7 }
      const options = expect.objectContaining({ requestScope: scope, signal: expect.any(AbortSignal) })
      mockStatusScope.mockReturnValue({ config: { ...scope.config, serverUrl: "https://elsewhere.test" }, userId: 7 })
      mockSubmitVector.mockRejectedValue(new Error("lost"))
      read.mockRejectedValueOnce(changed)
      mockGetWorkspaceSourcesStatus.mockResolvedValueOnce(makeStatusPayload({
        sources: [ready], summary: context(ready, 1).sources.summary
      }))
      mockGetWorkspaceCapabilities.mockRejectedValueOnce(changed)
      await act(async () => {
        await expect(commands().submit(testState.sources[0], command)).rejects.toThrow("refresh_failed")
      })
      expect(mockSubmitVector).toHaveBeenCalledWith("workspace-1", "source-1", command, "7", options)
      for (const fetch of legacy ? [mockGetWorkspaceSourcesStatus, mockGetWorkspaceCapabilities] : [read]) {
        expect(fetch).toHaveBeenNthCalledWith(1, "workspace-1", options)
        expect(fetch).toHaveBeenNthCalledWith(2, "workspace-1", options)
      }
      expect(testState.setSourceStatusById).toHaveBeenCalledTimes(1)
      expect(commands()).toBeUndefined()
      expect(coverage()).toBeUndefined()
    })

    it("projects immediately, supersedes earlier reads and keeps implicit coverage on refresh failure", async () => {
      const { read } = await mount()
      let stale!: () => void
      let fail!: () => void
      read.mockImplementationOnce(() => new Promise(resolve => { stale = () => resolve(context()) }))
        .mockImplementationOnce(() => new Promise((_, reject) => { fail = () => reject(new Error("offline")) }))
      act(() => { window.dispatchEvent(new Event("online")) })
      mockSubmitVector.mockResolvedValue({ outcome: "replayed", source: ready })
      await act(async () => { await commands().submit(testState.sources[0], command) })
      expect(mockSubmitVector).toHaveBeenCalledWith("workspace-1", "source-1", command, "7", read.mock.calls[0][1])
      expect(read).toHaveBeenCalledTimes(3)
      expect(coverage()).toMatchObject({ selected: 1, verified: 1 })
      await act(async () => { stale(); fail() })
      expect(coverage()).toMatchObject({ selected: 1, verified: 1 })
      expect(testState.setSourceStatusById.mock.lastCall?.[4].vectorIndex.availability).toBe("ready")
      read.mockResolvedValue(context(ready, 1))
      await act(async () => { setVisibility("hidden"); setVisibility("visible") })
      expect(coverage()).toEqual({ selected: 1, verified: 1, availability: "ready" })
      await act(async () => { await vi.advanceTimersByTimeAsync(10000) })
      expect(read).toHaveBeenCalledTimes(4)
    })

    it.each([true, false])("waits for recovery after loss (refresh succeeds: %s)", async success => {
      const { read, view } = await mount()
      testState.selectedSourceIds = ["source-1"]
      view.rerender(<ResearchWorkspace />)
      await settle()
      mockSubmitVector.mockRejectedValue(new Error("lost"))
      let finish!: () => void
      read.mockImplementationOnce(() => new Promise((resolve, reject) => {
        finish = () => success ? resolve(context(ready, 1)) : reject(new Error("offline"))
      }))
      const rejected = vi.fn()
      await act(async () => { void commands().submit(testState.sources[0], command).catch(rejected) })
      expect(rejected).not.toHaveBeenCalled()
      await act(async () => { finish() })
      expect(rejected.mock.calls[0][0].message).toBe(success ? "lost" : "refresh_failed")
      expect(coverage()).toMatchObject({ selected: 1, verified: success ? 1 : 0 })
      if (!success) {
        expect(mockSourcesProps.at(-1).statusProjectionError).not.toContain("offline")
        await expect(commands().submit(testState.sources[0], command)).rejects.toThrow("refresh_failed")
      }
      testState.selectedSourceIds = []
      view.rerender(<ResearchWorkspace />)
      await settle()
      expect(coverage()).toMatchObject({ selected: 0, verified: 0 })
      expect(mockSubmitVector).toHaveBeenCalledTimes(1)
    })

    it("counts missing explicit IDs as blockers without restoring implicit-all", async () => {
      const { view } = await mount()
      testState.selectedSourceIds = ["missing", "source-1", "missing"]
      view.rerender(<ResearchWorkspace />)
      await settle()
      expect(coverage()).toEqual({ selected: 2, verified: 0, availability: "unsupported" })
      testState.selectedSourceIds = ["missing"]
      view.rerender(<ResearchWorkspace />)
      expect(coverage()).toEqual({ selected: 1, verified: 0, availability: "unsupported" })
    })

    it.each(["account", "server", "workspace"])("discards commands after switching %s", async kind => {
      const { view, read } = await mount()
      let finish!: () => void
      mockSubmitVector.mockImplementation(() => new Promise(resolve => {
        finish = () => resolve({ outcome: "accepted", source: ready })
      }))
      const submit = commands().submit
      const pending = submit(testState.sources[0], command).catch(() => {})
      if (kind === "workspace") {
        testState.workspaceId = "workspace-2"
        view.rerender(<ResearchWorkspace />)
      } else {
        act(() => { window.dispatchEvent(kind === "account"
          ? new Event("tldw:auth-principal-changed")
          : new CustomEvent("tldw:config-updated", { detail: { authorityChanged: true } })) })
      }
      await act(async () => { finish(); await pending })
      expect(commands()).toBeUndefined()
      expect(coverage()).toBeUndefined()
      expect(testState.setSourceStatusById).toHaveBeenCalledTimes(1)
      expect(read).toHaveBeenCalledTimes(1)
      await expect(submit(testState.sources[0], command)).rejects.toThrow()
      expect(mockSubmitVector).toHaveBeenCalledTimes(1)
    })
  })

  it("polls during migration even with no active sources", async () => {
    localStorage.setItem("tldw-workspace", JSON.stringify({ workspaceId: "workspace-1" }))
    mockRunResearchWorkspaceMigration.mockReturnValueOnce(new Promise(() => {}))
    try {
      render(<ResearchWorkspace />)
      await waitForProjection()
      await settle()
      expect(mockRunResearchWorkspaceMigration).toHaveBeenCalledOnce()
      await act(async () => { await vi.advanceTimersByTimeAsync(5_000) })
      expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(2)
      await act(async () => { await vi.advanceTimersByTimeAsync(115_000) })
      expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(25)
      expect(mockGetMediaDetails).not.toHaveBeenCalled()
    } finally {
      localStorage.removeItem("tldw-workspace")
    }
  })

  it("issues no periodic status requests when no source is processing", async () => {
    testState.sources = [
      {
        id: "source-1",
        mediaId: 808,
        title: "Ready source",
        type: "pdf",
        status: "ready",
        addedAt: new Date("2026-02-18T12:00:00.000Z")
      }
    ]

    render(<ResearchWorkspace />)
    await waitForProjection()
    const projectionCalls = mockGetWorkspaceSourcesStatus.mock.calls.length
    expect(projectionCalls).toBe(1)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000)
    })
    expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(projectionCalls)
    expect(mockGetMediaDetails).not.toHaveBeenCalled()
  })

  it("allows fallback for replacement Media while its projection is pending", async () => {
    const source = { id: "source-1", mediaId: 808, title: "Source", type: "pdf" as const, addedAt: new Date() }
    testState.sources = [source]
    const view = render(<ResearchWorkspace />)
    await waitForProjection()
    await settle()
    expect(testState.setSourceStatusById).toHaveBeenCalledOnce()
    testState.setSourceStatusById.mockClear()

    mockGetWorkspaceSourcesStatus.mockReturnValue(new Promise(() => {}))
    mockGetMediaDetails.mockResolvedValue({ vector_processing_status: "completed" })
    testState.sources = [{ ...source, mediaId: 909, status: "processing" }]
    view.rerender(<ResearchWorkspace />)
    await settle()
    expect(mockGetMediaDetails).toHaveBeenCalledWith(909, expect.anything())
    expect(testState.setSourceStatusById).toHaveBeenCalledWith(source.id, "ready")
  })

  it.each(["before", "after"])("discards a late ready answer %s the page shows the server's status", async when => {
    const source = { id: "source-1", mediaId: 808, title: "Source", type: "pdf" as const, addedAt: new Date() }
    testState.sources = [source]
    const view = render(<ResearchWorkspace />)
    await waitForProjection()
    await settle()

    let cover!: () => void
    let finish!: () => void
    mockGetWorkspaceSourcesStatus.mockReturnValue(new Promise(resolve => {
      cover = () => resolve(makeStatusPayload({
        sources: [makeStatusSource({ media_id: 909, state: "indexing", status_reason: "vector_index_pending" })]
      }))
    }))
    mockGetMediaDetails.mockReturnValue(new Promise(resolve => {
      finish = () => resolve({ vector_processing_status: "completed" })
    }))
    testState.sources = [{ ...source, mediaId: 909, status: "processing" }]
    view.rerender(<ResearchWorkspace />)
    await settle()
    expect(mockGetMediaDetails).toHaveBeenCalledExactlyOnceWith(909, expect.anything())
    testState.setSourceStatusById.mockClear()

    // Within one act the page has stored the server's answer but not rendered it yet.
    await act(async () => {
      cover()
      for (let i = 0; i < 20; i++) await Promise.resolve()
      expect(testState.setSourceStatusById).toHaveBeenCalledOnce()
      if (when === "before") {
        finish()
        for (let i = 0; i < 20; i++) await Promise.resolve()
      }
    })
    if (when === "after") await act(async () => { finish() })
    await settle()
    expect(testState.setSourceStatusById).not.toHaveBeenCalledWith(source.id, "ready")
  })

  it("counts only replacement Media failures toward its terminal error", async () => {
    const source = { id: "source-1", mediaId: 808, title: "Source", type: "pdf" as const, addedAt: new Date() }
    testState.sources = [source]
    mockGetWorkspaceSourcesStatus.mockResolvedValue(makeStatusPayload({ sources: [] }))
    const view = render(<ResearchWorkspace />)
    await waitForProjection()
    await settle()

    mockGetWorkspaceSourcesStatus.mockReturnValue(new Promise(() => {}))
    mockGetMediaDetails.mockRejectedValue(Object.assign(new Error("Malformed metadata"), { status: 400 }))
    for (const mediaId of [808, 909]) {
      testState.sources = [{ ...source, mediaId, status: "processing" }]
      view.rerender(<ResearchWorkspace />)
      await settle()
      expect(mockGetMediaDetails).toHaveBeenLastCalledWith(mediaId, expect.anything())
      expect(testState.setSourceStatusById).not.toHaveBeenCalled()
    }
    await act(async () => { await vi.advanceTimersByTimeAsync(5_000) })
    expect(mockGetMediaDetails.mock.calls.map(([id]) => id)).toEqual([808, 909, 909])
    expect(testState.setSourceStatusById).toHaveBeenCalledExactlyOnceWith(source.id, "error", "Malformed metadata")
  })

  it("keeps the 5 s projection and readiness cadence while a source is processing", async () => {
    // Only a source the projection does not cover needs the per-source readiness check.
    mockGetWorkspaceSourcesStatus.mockResolvedValue(makeStatusPayload({ sources: [] }))
    testState.sources = [
      {
        id: "source-1",
        mediaId: 808,
        title: "Processing source",
        type: "pdf",
        status: "processing",
        addedAt: new Date("2026-02-18T12:00:00.000Z")
      }
    ]

    render(<ResearchWorkspace />)
    await waitForProjection()
    expect(mockGetMediaDetails).toHaveBeenCalledWith(
      808,
      expect.objectContaining({ include_content: true })
    )
    expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(1)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000)
    })
    expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(4)
    expect(mockGetMediaDetails.mock.calls.length).toBeGreaterThanOrEqual(4)
  })

  it("issues no polls while the document is hidden and catches up once when visible", async () => {
    testState.sources = [
      {
        id: "source-1",
        mediaId: 808,
        title: "Processing source",
        type: "pdf",
        status: "processing",
        addedAt: new Date("2026-02-18T12:00:00.000Z")
      }
    ]

    render(<ResearchWorkspace />)
    await waitForProjection()
    expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(1)

    setVisibility("hidden")
    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000)
    })
    expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(1)

    setVisibility("visible")
    await settle()
    expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(2)
  })
})
