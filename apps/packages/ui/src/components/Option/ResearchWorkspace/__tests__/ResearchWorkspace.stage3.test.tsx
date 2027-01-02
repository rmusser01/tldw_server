import {
  act,
  fireEvent,
  render as renderUI,
  screen,
  waitFor,
  within
} from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import React from "react"
import userEvent from "@testing-library/user-event"
import { Modal } from "antd"
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import axe from "axe-core"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { OwnedWorkspaceBundle } from "@/store/workspace-api"
import type { OwnedWorkspaceState } from "@/store/workspace-slices/owned-workspace-slice"
import { ResearchWorkspace } from "../index"
import type { ServerWorkspaceCache } from "@/store/workspace-api"
import type { WorkspaceState } from "@/store/workspace"
import { buildResearchWorkspaceServerSourceSignature } from "../workspace-server-reconcile"
import { serverWorkspaceMetadata } from "@/store/__tests__/workspace-activation.fixtures"
import type { ResearchWorkspaceMigrationRunResult } from "@/store/workspace-migration"

// Match the router context provided by both deployed shells.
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
  mockGetWorkspaceContext,
  mockGetWorkspaceSourcesStatus,
  mockGetWorkspaceCapabilities,
  mockCreateWorkspaceMigration,
  mockPutWorkspaceMigrationChunk,
  mockFinalizeWorkspaceMigration,
  mockGetWorkspaceMigration,
  mockAckWorkspaceMigrationClientDelete,
  mockRunResearchWorkspaceMigration,
  mockFlushWorkspacePersistence,
  mockChatPaneProps,
  mockStatusBarProps,
  mockConsumePrefill,
  mockBgRequest,
  mockReadResearchWebCaptures
} = vi.hoisted(() => ({
  mockGetMediaDetails: vi.fn(),
  mockUpsertWorkspace: vi.fn(),
  mockGetWorkspaceSources: vi.fn(),
  mockAddWorkspaceSource: vi.fn(),
  mockUpdateWorkspaceSourceSelection: vi.fn(),
  mockGetWorkspaceContext: vi.fn(),
  mockGetWorkspaceSourcesStatus: vi.fn(),
  mockGetWorkspaceCapabilities: vi.fn(),
  mockCreateWorkspaceMigration: vi.fn(),
  mockPutWorkspaceMigrationChunk: vi.fn(),
  mockFinalizeWorkspaceMigration: vi.fn(),
  mockGetWorkspaceMigration: vi.fn(),
  mockAckWorkspaceMigrationClientDelete: vi.fn(),
  mockRunResearchWorkspaceMigration: vi.fn(),
  mockFlushWorkspacePersistence: vi.fn(),
  mockChatPaneProps: [] as any[],
  mockStatusBarProps: [] as Array<{
    activeOperations?: string[]
    statusMessages?: string[]
    statusAction?: {
      label: string
      ariaLabel?: string
      onClick: () => void
    }
    workspaceContextStatus?: unknown
  }>,
  mockBgRequest: vi.fn(),
  mockConsumePrefill: vi.fn(),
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
  workspaceName: "New Research",
  studyMaterialsPolicy: null as "general" | "workspace" | null,
  serverWorkspace: null as ServerWorkspaceCache | null,
  workspaceTag: "workspace:test",
  activeWorkspaceOrigin: { kind: "legacy-local" } as OwnedWorkspaceState["activeWorkspaceOrigin"],
  ownedWorkspaceBundle: null as OwnedWorkspaceBundle | null,
  ownedWorkspaceAttempt: null as OwnedWorkspaceState["ownedWorkspaceAttempt"],
  workspaceChatReferenceId: "",
  notes: "",
  workspaceBanner: { title: "", subtitle: "", image: null },
  initializeWorkspace: vi.fn(),
  installServerWorkspace: vi.fn(() => true),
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

type WorkspaceListener = (next: typeof testState, previous: typeof testState) => void
const workspaceChangeListeners = new Set<WorkspaceListener>()
const switchTestWorkspace = (workspaceId: string) => {
  const previous = { ...testState }
  testState.workspaceId = workspaceId
  workspaceChangeListeners.forEach(listener => listener(testState, previous))
}
const realWorkspace = vi.hoisted(() => ({ enabled: false, invalidated: new AbortController() }))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string
          }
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

vi.mock("@/store/workspace", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/store/workspace")>()
  return {
  ...actual,
  useWorkspaceStore: Object.assign(
    (selector: (state: WorkspaceState | typeof testState) => unknown) => realWorkspace.enabled
      ? actual.useWorkspaceStore(selector) : selector(testState),
    {
      getState: () => realWorkspace.enabled ? actual.useWorkspaceStore.getState() : testState,
      subscribe: (listener: WorkspaceListener & Parameters<typeof actual.useWorkspaceStore.subscribe>[0]) => {
        if (realWorkspace.enabled) return actual.useWorkspaceStore.subscribe(listener)
        workspaceChangeListeners.add(listener)
        return () => workspaceChangeListeners.delete(listener)
      }
    }
  ),
  flushWorkspacePersistence: mockFlushWorkspacePersistence,
  createWorkspaceStorage: () => ({
    getItem: vi.fn(() => null),
    setItem: vi.fn(),
    removeItem: vi.fn()
  })
  }
})

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getConfig: async () => ({
      serverUrl: "https://workspace.test",
      authMode: "single-user"
    }),
    getMediaDetails: mockGetMediaDetails,
    upsertWorkspace: mockUpsertWorkspace,
    getWorkspaceSources: mockGetWorkspaceSources,
    addWorkspaceSource: mockAddWorkspaceSource,
    updateWorkspaceSourceSelection: mockUpdateWorkspaceSourceSelection,
    getWorkspaceContext: undefined,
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

vi.mock("@/store/workspace-migration", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/store/workspace-migration")>(),
  runResearchWorkspaceMigration: mockRunResearchWorkspaceMigration
}))

vi.mock("@/services/service-prompts", () => ({
  loadServicePromptSnapshot: async (_ids: unknown, options: { signal: AbortSignal } = { signal: new AbortController().signal }) => ({
    scopeKey: "workspace-alice",
    requestScope: testState.activeWorkspaceOrigin.kind === "server-owned"
      ? { config: { serverUrl: "https://research.example", authMode: "multi-user" }, userId: 3 }
      : { config: { serverUrl: "https://workspace.test", authMode: "multi-user" }, userId: "alice" },
    scopeSignal: options.signal,
    scopeInvalidatedSignal: realWorkspace.enabled ? realWorkspace.invalidated.signal : options.signal,
    release: vi.fn()
  })
}))

// Stage 3 has no captured-article checkpoints; retain the real owner and restore logic.
vi.mock("@/utils/research-workspace-prefill", async original => ({
  ...await original<typeof import("@/utils/research-workspace-prefill")>(),
  consumeResearchWorkspacePrefill: mockConsumePrefill,
  readResearchWebCaptures: mockReadResearchWebCaptures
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
  SourcesPane: () => <div data-testid="workspace-sources-pane">Sources</div>
}))

vi.mock("../ChatPane", () => ({
  ChatPane: (props: any) => {
    mockChatPaneProps.push(props)
    return (
      <div data-testid="workspace-chat-pane">
        Chat
        <textarea aria-label="Workspace composer" />
      </div>
    )
  }
}))

vi.mock("../StudioPane", () => ({
  StudioPane: () => <div data-testid="workspace-studio-pane">Studio</div>
}))

vi.mock("../WorkspaceStatusBar", () => ({
  WorkspaceStatusBar: (props: {
    activeOperations?: string[]
    statusMessages?: string[]
    statusAction?: {
      label: string
      ariaLabel?: string
      onClick: () => void
    }
    workspaceContextStatus?: unknown
  }) => {
    const {
      activeOperations,
      statusMessages,
      statusAction,
      workspaceContextStatus
    } = props
    mockStatusBarProps.push(props)
    return (
      <div data-testid="workspace-status-bar">
        {workspaceContextStatus ? (
          <div data-testid="workspace-statusbar-context">
            {JSON.stringify(workspaceContextStatus)}
          </div>
        ) : null}
        {statusMessages && statusMessages.length > 0 && (
          <div data-testid="workspace-statusbar-notice">
            {statusMessages.join(" ")}
          </div>
        )}
        {statusAction && (
          <button
            type="button"
            aria-label={statusAction.ariaLabel || statusAction.label}
            onClick={statusAction.onClick}
          >
            {statusAction.label}
          </button>
        )}
        {activeOperations && activeOperations.length > 0 && (
          <div data-testid="workspace-statusbar-activity">
            {activeOperations.join(" \u2022 ")}
          </div>
        )}
      </div>
    )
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

const readiness = {
  metadata_ready: true,
  text_extracted: true,
  fts_ready: true,
  vector_ready: true,
  citation_ready: true,
  summary_ready: false,
  tool_accessible: true
}

const makeStatusSource = (overrides: Record<string, unknown> = {}) => ({
  id: "source-ready",
  workspace_id: "workspace-1",
  media_id: 101,
  title: "Ready Source",
  source_type: "pdf",
  selected: true,
  state: "queryable",
  status_reason: "source_queryable",
  readiness,
  progress_percent: 100,
  progress_message: "Ready for grounded questions.",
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

const makeCapabilitiesPayload = (overrides: Record<string, unknown> = {}) => ({
  workspace_id: "workspace-1",
  workspace_kind: "research_workspace",
  access_level: "owner",
  source_summary: sourceStatusSummary,
  workspace_services: {},
  allowed_actions: {},
  ...overrides
})

const makeContextPayload = (overrides: Record<string, unknown> = {}) => ({
  workspace_id: "workspace-1",
  workspace_kind: "research_workspace",
  schema_version: 1,
  generated_at: "2026-05-25T00:00:00Z",
  workspace: {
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
  },
  sources: {
    items: [makeStatusSource()],
    summary: sourceStatusSummary
  },
  capabilities: makeCapabilitiesPayload(),
  services: {},
  allowed_actions: {},
  active_jobs: [],
  partial_errors: [],
  ...overrides
})

const createDeferred = <T,>() => {
  let resolve!: (value: T | PromiseLike<T>) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((nextResolve, nextReject) => {
    resolve = nextResolve
    reject = nextReject
  })
  return { promise, resolve, reject }
}

describe("ResearchWorkspace stage 3 global navigation", () => {
  const migrationReceipt = () => {
    testState.workspaceId = ""
    testState.currentNote.id = undefined
    localStorage.setItem("tldw:research-workspace:migration:tombstone:workspace-original", JSON.stringify({
      legacyWorkspaceId: "workspace-original", serverWorkspaceId: "workspace-original",
      migrationId: "migration-original", contentRetained: false, deletedAt: "2026-10-03T00:00:00Z",
      serverScopeKey: "workspace-alice"
    }))
  }

  it("restores migrated server identity and sources before creating a workspace on reload", async () => {
    migrationReceipt()
    mockBgRequest.mockImplementation(async ({ path }: { path: string }) => path.endsWith("/context") ? {
      workspace_id: "workspace-original",
      workspace: { id: "workspace-original", name: "Saved Research", created_at: "2026-10-01T00:00:00Z", version: 1, workspace_profile: "research", study_materials_policy: "workspace" },
      sources: { items: [{ id: "source-original", workspace_id: "workspace-original", media_id: 7, title: "Larch", source_type: "text", selected: true, added_at: "2026-10-01T00:00:00Z" }] },
      partial_errors: []
    } : path.includes("/api/v1/notes/search/") ? { notes: [] } : [])
    render(<ResearchWorkspace />)
    await waitFor(() => expect(testState.installServerWorkspace).toHaveBeenCalledWith(expect.objectContaining({
      id: "workspace-original", name: "Saved Research",
      sources: [expect.objectContaining({ id: "source-original", mediaId: 7 })], selectedSourceIds: ["source-original"]
    }), { scopeKey: "workspace-alice", expectedWorkspaceId: "" }))
    expect(testState.restoreServerWorkspace).not.toHaveBeenCalled()
    expect(mockReadResearchWebCaptures).toHaveBeenCalledWith(
      expect.stringContaining(":auth:multi-user:org:none:user:alice"), "workspace-original"
    )
    expect(mockBgRequest).toHaveBeenCalledWith(expect.objectContaining({
      path: "/api/v1/notes/search/?tokens=workspace%3Aworkspace-original&limit=100&include_keywords=true",
      method: "GET",
      servicePromptConfig: {
        serverUrl: "https://workspace.test", authMode: "multi-user", expectedUserId: "alice"
      },
      headers: { "X-TLDW-Expected-User-ID": "alice" }
    }))
    expect(testState.initializeWorkspace).not.toHaveBeenCalled()
  })

  it("shows recovery after a migrated server read fails without creating a replacement", async () => {
    migrationReceipt()
    mockBgRequest.mockRejectedValue(new Error("Workspace unavailable"))
    render(<ResearchWorkspace />)
    expect(await screen.findByRole("alert")).toHaveTextContent("Unable to restore your Research Workspace")
    expect(testState.initializeWorkspace).not.toHaveBeenCalled()
    expect(testState.installServerWorkspace).not.toHaveBeenCalled()
  })

  it("keeps the initial body unavailable while migrated notes are pending", async () => {
    migrationReceipt()
    const notes = createDeferred<unknown[]>()
    mockBgRequest.mockImplementation(async ({ path }: { path: string }) => {
      if (path.endsWith("/notes")) return notes.promise
      if (path.endsWith("/context")) return {
        workspace_id: "workspace-original",
        workspace: { id: "workspace-original", name: "Saved Research", created_at: "2026-10-01T00:00:00Z", version: 1, workspace_profile: "research", study_materials_policy: "workspace" },
        sources: { items: [] }, partial_errors: []
      }
      return []
    })
    const view = render(<ResearchWorkspace />)
    await waitFor(() => expect(mockBgRequest).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/workspaces/workspace-original/notes" })))
    expect(screen.queryByTestId("workspace-chat-pane")).not.toBeInTheDocument()
    expect(screen.queryByTestId("workspace-studio-pane")).not.toBeInTheDocument()
    view.unmount()
    await act(async () => notes.resolve([]))
  })

  it("starts a separate workspace only on explicit recovery action and retains the saved receipt", async () => {
    migrationReceipt()
    const key = "tldw:research-workspace:migration:tombstone:workspace-original"
    const savedReceipt = localStorage.getItem(key)
    mockBgRequest.mockRejectedValue(new Error("Temporary outage"))
    render(<ResearchWorkspace />)
    await screen.findByRole("alert")
    expect(testState.createNewWorkspace).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: "Start new workspace" }))
    expect(testState.createNewWorkspace).toHaveBeenCalledOnce()
    expect(localStorage.getItem(key)).toBe(savedReceipt)
  })

  it("initializes normally when an unbound receipt is absent from the current account's server list", async () => {
    migrationReceipt()
    const key = "tldw:research-workspace:migration:tombstone:workspace-original"
    const receipt = JSON.parse(localStorage.getItem(key)!)
    delete receipt.serverScopeKey
    localStorage.setItem(key, JSON.stringify(receipt))
    mockBgRequest.mockResolvedValue({ items: [] })
    render(<ResearchWorkspace />)
    await waitFor(() => expect(testState.initializeWorkspace).toHaveBeenCalledOnce())
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
    expect(testState.installServerWorkspace).not.toHaveBeenCalled()
  })

  it.each(["absent", "foreign"])("retains an empty-ID note when the migration receipt is %s", async receipt => {
    testState.workspaceId = ""
    testState.currentNote = { id: undefined, title: "Retained title", content: "Retained draft", keywords: [], isDirty: false }
    if (receipt === "foreign") localStorage.setItem("tldw:research-workspace:migration:tombstone:foreign", JSON.stringify({
      serverWorkspaceId: "foreign", migrationId: "foreign", contentRetained: false,
      serverScopeKey: "other-account", deletedAt: "2026-10-03T00:00:00Z",
    }))
    render(<ResearchWorkspace />)
    await screen.findByRole("alert")
    expect(testState.initializeWorkspace).not.toHaveBeenCalled()
    expect(testState.currentNote.content).toBe("Retained draft")
  })

  it("requires explicit discard before starting a separate workspace over retained content", async () => {
    testState.workspaceId = ""
    testState.currentNote = { id: undefined, title: "Retained title", content: "Retained draft", keywords: [], isDirty: false }
    const confirm = vi.spyOn(Modal, "confirm").mockReturnValue({ destroy: vi.fn(), update: vi.fn() })
    render(<ResearchWorkspace />)
    await screen.findByRole("alert")
    fireEvent.click(screen.getByRole("button", { name: "Start new workspace" }))
    expect(testState.createNewWorkspace).not.toHaveBeenCalled()
    expect(confirm).toHaveBeenCalledWith(expect.objectContaining({
      okText: "Discard and start new", onOk: expect.any(Function),
    }))
    confirm.mock.calls[0][0].onOk?.()
    expect(testState.createNewWorkspace).toHaveBeenCalledOnce()
    confirm.mockRestore()
  })

  it.each(["switch", "unmount", "account", "success"])("fences a mounted real-store deferred restore through %s", async transition => {
    const { useWorkspaceStore: store } = await vi.importActual<typeof import("@/store/workspace")>("@/store/workspace")
    realWorkspace.enabled = true
    store.getState().reset()
    store.setState({ storeHydrated: true, savedWorkspaces: [], workspaceSnapshots: {} })
    migrationReceipt()
    const notes = createDeferred<unknown[]>()
    mockBgRequest.mockImplementation(async ({ path }: { path: string }) => {
      if (path.endsWith("/notes")) return notes.promise
      if (path.endsWith("/context")) return {
        workspace_id: "workspace-original",
        workspace: { id: "workspace-original", name: "Saved Research", created_at: "2026-10-01T00:00:00Z", version: 1, workspace_profile: "research", study_materials_policy: "workspace" },
        sources: { items: [] }, partial_errors: []
      }
      return []
    })
    const view = render(<React.StrictMode><ResearchWorkspace /></React.StrictMode>)
    await waitFor(() => expect(mockBgRequest).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/workspaces/workspace-original/notes" })))
    expect(store.getState().workspaceId).toBe("")
    expect(screen.queryByTestId("workspace-studio-pane")).not.toBeInTheDocument()
    let outgoing = ""
    act(() => {
      if (transition === "switch") {
        outgoing = store.getState().initializeWorkspace("Selected while restoring")
        store.getState().updateNoteContent("New selected draft")
      }
      if (transition === "unmount") view.unmount()
      if (transition === "account") realWorkspace.invalidated.abort()
    })
    await act(async () => notes.resolve([]))
    if (transition === "success") {
      await waitFor(() => expect(store.getState().workspaceId).toBe("workspace-original"))
      expect(store.getState().serverWorkspace).toMatchObject({ scopeKey: "workspace-alice", metadata: { id: "workspace-original" } })
      expect(mockUpsertWorkspace).not.toHaveBeenCalled()
    } else {
      expect(store.getState().workspaceSnapshots["workspace-original"]).toBeUndefined()
      expect(store.getState().workspaceId).toBe(transition === "switch" ? outgoing : "")
      if (transition === "switch") expect(store.getState().currentNote.content).toBe("New selected draft")
    }
    view.unmount()
    realWorkspace.enabled = false
  })

  const originalMatchMedia = window.matchMedia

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
    realWorkspace.enabled = false
    realWorkspace.invalidated = new AbortController()
    vi.clearAllMocks()
    workspaceChangeListeners.clear()
    mockReadResearchWebCaptures.mockReset().mockResolvedValue([])
    ensureLocalStorage()
    delete (window as Window & {
      __tldwResearchWorkspaceFreshInitialization?: Set<string>
    }).__tldwResearchWorkspaceFreshInitialization
    ;(tldwClient as unknown as { getWorkspaceContext?: unknown }).getWorkspaceContext =
      undefined
    mockFlushWorkspacePersistence.mockReset().mockResolvedValue(undefined)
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
    testState.isMobile = false
    testState.storeHydrated = true
    testState.leftPaneCollapsed = false
    testState.rightPaneCollapsed = false
    testState.workspaceId = "workspace-1"
    testState.workspaceName = "New Research"
    testState.studyMaterialsPolicy = null
    testState.serverWorkspace = null
    testState.workspaceTag = "workspace:test"
    testState.activeWorkspaceOrigin = { kind: "legacy-local" }
    testState.ownedWorkspaceBundle = null
    testState.ownedWorkspaceAttempt = null
    mockConsumePrefill.mockReset().mockResolvedValue(null)
    testState.selectedSourceIds = []
    testState.generatedArtifacts = []
    testState.isGeneratingOutput = false
    testState.generatingOutputType = null
    testState.sources = []
    testState.setSourceStatusById = vi.fn()
    testState.workspaceChatSessions = {}
    mockChatPaneProps.length = 0
    mockStatusBarProps.length = 0
    testState.currentNote = {
      id: 7,
      title: "",
      content: "",
      keywords: [],
      isDirty: false
    }
    testState.loadNote = vi.fn()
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
    mockGetWorkspaceSources.mockReset().mockResolvedValue([])
    mockAddWorkspaceSource
      .mockReset()
      .mockImplementation(
        async (_workspaceId: string, source: Record<string, unknown>) => ({
          ...source,
          workspace_id: "workspace-1",
          added_at: "2026-05-23T12:00:00Z",
          version: 1
        })
      )
    mockUpdateWorkspaceSourceSelection.mockReset().mockResolvedValue(undefined)
    mockGetWorkspaceSourcesStatus.mockReset().mockResolvedValue({
      workspace_id: "workspace-1",
      sources: [],
      summary: {
        total: 0,
        selected: 0,
        queryable: 0,
        partially_queryable: 0,
        processing: 0,
        failed: 0,
        missing: 0
      }
    })
    mockGetWorkspaceCapabilities.mockReset().mockResolvedValue({
      workspace_id: "workspace-1",
      workspace_kind: "research_workspace",
      access_level: "owner",
      source_summary: {
        total: 0,
        selected: 0,
        queryable: 0,
        partially_queryable: 0,
        processing: 0,
        failed: 0,
        missing: 0
      },
      workspace_services: {},
      allowed_actions: {}
    })
    mockBgRequest.mockImplementation(async (request: { path: string }) => {
      const path = String(request.path)
      if (path.includes("/api/v1/notes/search/")) {
        return []
      }
      return { notes: [] }
    })
  })

  const activateOwnedFixture = () => {
    testState.activeWorkspaceOrigin = {
      kind: "server-owned",
      scope: {
        serverBase: "https://research.example",
        principalId: "3",
        organizationId: null
      }
    }
    testState.ownedWorkspaceBundle = {
      workspace: {
        id: "workspace-1",
        name: "New Research",
        version: 2,
        archived: false,
        deleted: false,
        workspace_profile: "research",
        study_materials_policy: "general",
        banner_title: null,
        banner_subtitle: null,
        banner_color: null,
        audio_provider: null,
        audio_model: null,
        audio_voice: null,
        audio_speed: null,
        created_at: "2026-09-13T12:00:00Z",
        last_modified: "2026-09-13T12:00:00Z"
      },
      sources: [],
      artifacts: [],
      notes: [
        {
          id: 88,
          workspace_id: "workspace-1",
          title: "Canonical association note",
          content: "Evidence without a workspace tag",
          keywords_json: '["evidence"]',
          version: 3,
          created_at: "2026-09-13T12:00:00Z",
          last_modified: "2026-09-13T12:00:00Z"
        }
      ]
    }
  }

  it.each([false, true])(
    "owned opening skips legacy writes and enables status reads (StrictMode=%s)",
    async (strict) => {
      activateOwnedFixture()
      window.localStorage.setItem(
        "tldw-workspace",
        JSON.stringify({ state: { workspaceId: "workspace-1" } })
      )
      const page = <ResearchWorkspace />
      render(strict ? <React.StrictMode>{page}</React.StrictMode> : page)
      await waitFor(() =>
        expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledWith("workspace-1", expect.objectContaining({
          requestScope: { config: { serverUrl: "https://research.example", authMode: "multi-user" }, userId: 3 }
        }))
      )
      expect(mockUpsertWorkspace).not.toHaveBeenCalled()
      expect(mockAddWorkspaceSource).not.toHaveBeenCalled()
      expect(mockUpdateWorkspaceSourceSelection).not.toHaveBeenCalled()
      expect(mockRunResearchWorkspaceMigration).not.toHaveBeenCalled()
      expect(mockConsumePrefill).not.toHaveBeenCalled()
      expect(testState.initializeWorkspace).not.toHaveBeenCalled()
    }
  )

  it("does not treat an owned target without a matching validated bundle as ready", async () => {
    activateOwnedFixture()
    testState.ownedWorkspaceBundle = null
    render(<ResearchWorkspace />)
    await act(async () => {})
    expect(mockUpsertWorkspace).not.toHaveBeenCalled()
    expect(mockGetWorkspaceSourcesStatus).not.toHaveBeenCalled()
    expect(mockConsumePrefill).not.toHaveBeenCalled()
  })

  it("owned global search only loads associated notes without generic note requests", async () => {
    activateOwnedFixture()
    mockBgRequest.mockResolvedValue([
      {
        id: 99,
        title: "Unrelated tag note",
        content: "Unrelated",
        keywords: ["workspace:test"]
      }
    ])
    render(<ResearchWorkspace />)
    fireEvent.keyDown(window, { key: "k", altKey: true })
    const search = await screen.findByPlaceholderText(
      "Search sources, chat, and notes..."
    )
    fireEvent.change(search, { target: { value: "Canonical association note" } })
    fireEvent.click(
      await screen.findByRole("option", { name: /Canonical association note/ })
    )
    await waitFor(() =>
      expect(testState.loadNote).toHaveBeenCalledWith(
        expect.objectContaining({
          id: 88,
          content: "Evidence without a workspace tag",
          keywords: ["evidence"],
          version: 3
        })
      )
    )
    expect(
      mockBgRequest.mock.calls.filter(([request]) =>
        String(request.path).includes("/notes")
      )
    ).toEqual([])
    fireEvent.keyDown(window, { key: "k", altKey: true })
    fireEvent.change(
      await screen.findByPlaceholderText("Search sources, chat, and notes..."),
      { target: { value: "Unrelated tag note" } }
    )
    expect(
      screen.queryByRole("option", { name: /Unrelated tag note/ })
    ).not.toBeInTheDocument()
  })

  it("does not load a selected owned note after its page unmounts", async () => {
    activateOwnedFixture()
    const view = render(<ResearchWorkspace />)
    fireEvent.keyDown(window, { key: "k", altKey: true })
    fireEvent.change(
      await screen.findByPlaceholderText("Search sources, chat, and notes..."),
      { target: { value: "Canonical association note" } }
    )
    fireEvent.click(await screen.findByRole("option", {
      name: /Canonical association note/
    }))
    view.unmount()
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 10)) })
    expect(testState.loadNote).not.toHaveBeenCalled()
    expect(testState.focusWorkspaceNote).not.toHaveBeenCalled()
  })

  it("stops pending legacy reconciliation when the same ID becomes server-owned", async () => {
    const upsert = createDeferred<Record<string, unknown>>()
    mockUpsertWorkspace.mockReturnValueOnce(upsert.promise)
    const { rerender } = render(<ResearchWorkspace />)
    await waitFor(() => expect(mockUpsertWorkspace).toHaveBeenCalledTimes(1))
    activateOwnedFixture()
    rerender(<ResearchWorkspace />)
    await act(async () => {
      upsert.resolve({ id: "workspace-1" })
    })
    expect(mockGetWorkspaceSources).not.toHaveBeenCalled()
    expect(mockAddWorkspaceSource).not.toHaveBeenCalled()
    expect(mockUpdateWorkspaceSourceSelection).not.toHaveBeenCalled()
  })

  it("rejects migration callbacks after leaving their legacy view", async () => {
    window.localStorage.setItem("tldw-workspace", "legacy data")
    const { rerender } = render(<ResearchWorkspace />)
    await waitFor(() =>
      expect(mockRunResearchWorkspaceMigration).toHaveBeenCalledTimes(1)
    )
    const migration = mockRunResearchWorkspaceMigration.mock.calls[0][0]
    expect(migration.isCurrent()).toBe(true)
    activateOwnedFixture()
    rerender(<ResearchWorkspace />)
    // The migration runner checks this before every request and local cleanup.
    expect(migration.isCurrent()).toBe(false)
    expect(window.localStorage.getItem("tldw-workspace")).toBe("legacy data")
    testState.activeWorkspaceOrigin = { kind: "legacy-local" }
    testState.ownedWorkspaceBundle = null
    rerender(<ResearchWorkspace />)
    expect(migration.isCurrent()).toBe(false)
  })

  it("discards source status from another principal with the same workspace ID", async () => {
    activateOwnedFixture()
    testState.sources = [{ id: "source-ready", mediaId: 987, title: "Source", type: "pdf", addedAt: new Date() }]
    const status = createDeferred<ReturnType<typeof makeStatusPayload>>()
    mockGetWorkspaceSourcesStatus.mockReturnValueOnce(status.promise)
    const { rerender } = render(<ResearchWorkspace />)
    await waitFor(() =>
      expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(1)
    )
    testState.activeWorkspaceOrigin = {
      kind: "server-owned",
      scope: {
        serverBase: "https://research.example",
        principalId: "4",
        organizationId: null
      }
    }
    rerender(<ResearchWorkspace />)
    await act(async () => {
      status.resolve(
        makeStatusPayload({ sources: [makeStatusSource({ media_id: 987 })] })
      )
    })
    expect(
      testState.setSourceStatusById.mock.calls.some(([id]) => id === "source-ready")
    ).toBe(false)
    expect(mockUpsertWorkspace).not.toHaveBeenCalled()
  })

  it("does not apply a late legacy prefill to an owned workspace", async () => {
    const prefill = createDeferred<Record<string, unknown>>()
    mockConsumePrefill.mockReturnValueOnce(prefill.promise)
    const { rerender } = render(<ResearchWorkspace />)
    await waitFor(() => expect(mockConsumePrefill).toHaveBeenCalledTimes(1))
    activateOwnedFixture()
    rerender(<ResearchWorkspace />)
    await act(async () => {
      prefill.resolve({
        kind: "knowledge_qa_thread",
        query: "old account",
        sources: [{ mediaId: 9, title: "Old source", type: "pdf" }]
      })
    })
    expect(testState.addSources).not.toHaveBeenCalled()
    expect(testState.captureToCurrentNote).not.toHaveBeenCalled()
  })

  it("does not replace failed owned status reads with generic media readiness", async () => {
    activateOwnedFixture()
    testState.sources = [
      {
        id: "processing",
        mediaId: 101,
        title: "Processing",
        type: "pdf",
        addedAt: new Date(),
        status: "processing"
      }
    ]
    mockGetWorkspaceSourcesStatus.mockRejectedValue(
      new Error("Status unavailable")
    )
    render(<ResearchWorkspace />)
    await waitFor(() => expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalled())
    await act(async () => {})
    expect(mockGetMediaDetails).not.toHaveBeenCalled()
    expect(testState.setSourceStatusById).not.toHaveBeenCalled()
  })

  it("does not show a migration details action when there is no migration notice", async () => {
    render(<ResearchWorkspace />)

    await screen.findByTestId("workspace-status-bar")

    expect(screen.queryByTestId("workspace-statusbar-notice")).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", {
        name: "Review migration recovery details"
      })
    ).not.toBeInTheDocument()
  })

  it("does not migrate current persistence created by first-run initialization", async () => {
    testState.workspaceId = ""
    testState.currentNote.id = undefined
    testState.workspaceName = ""
    testState.initializeWorkspace.mockReturnValueOnce("workspace-1")

    const { unmount } = render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(testState.initializeWorkspace).toHaveBeenCalledTimes(1)
    })
    unmount()

    window.localStorage.setItem(
      "tldw-workspace",
      JSON.stringify({
        schema: "workspace_split_v1",
        state: { workspaceId: "workspace-1", workspaceIds: ["workspace-1"] }
      })
    )
    testState.workspaceId = "workspace-1"
    testState.workspaceName = "New Research"
    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(screen.getByTestId("workspace-status-bar")).toBeInTheDocument()
    })
    expect(mockRunResearchWorkspaceMigration).not.toHaveBeenCalled()
    expect(
      screen.queryByText("Migration failed before local deletion")
    ).not.toBeInTheDocument()
  })

  it("does not migrate an edited canonical workspace after remount or provenance installation", async () => {
    const payload = JSON.stringify({
      schema: "workspace_split_v1",
      state: { workspaceId: "workspace-1", workspaceIds: ["workspace-1"] }
    })
    window.localStorage.setItem("tldw-workspace", payload)
    testState.storeHydrated = false
    const first = render(<ResearchWorkspace />)
    testState.serverWorkspace = {
      scopeKey: "owner-a", notes: [],
      metadata: { ...serverWorkspaceMetadata, id: testState.workspaceId },
      sourceSignature: "different-before-edit", selectedSourceSignature: "different"
    }
    testState.currentNote.content = "Edited canonical draft"
    testState.currentNote.isDirty = true
    testState.storeHydrated = true
    first.rerender(<ResearchWorkspace />)
    await act(async () => {})
    first.unmount()
    render(<ResearchWorkspace />)
    await act(async () => {})

    expect(mockRunResearchWorkspaceMigration).not.toHaveBeenCalled()
    expect(window.localStorage.getItem("tldw-workspace")).toBe(payload)
    expect(screen.queryByTestId("workspace-statusbar-notice")).not.toBeInTheDocument()
  })

  it("still migrates a different workspace discovered after fresh initialization", async () => {
    testState.workspaceId = ""
    testState.currentNote.id = undefined
    testState.workspaceName = ""
    testState.initializeWorkspace.mockReturnValueOnce("workspace-fresh")

    const { unmount } = render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(testState.initializeWorkspace).toHaveBeenCalledTimes(1)
    })
    unmount()

    window.localStorage.setItem(
      "tldw-workspace",
      JSON.stringify({
        schema: "workspace_split_v1",
        state: {
          workspaceId: "workspace-imported",
          workspaceIds: ["workspace-imported"]
        }
      })
    )
    testState.workspaceId = "workspace-imported"
    testState.workspaceName = "Imported Research"
    mockGetWorkspaceSourcesStatus.mockResolvedValue({
      ...await mockGetWorkspaceSourcesStatus(), workspace_id: "workspace-imported"
    })
    mockGetWorkspaceCapabilities.mockResolvedValue({
      ...await mockGetWorkspaceCapabilities(), workspace_id: "workspace-imported"
    })
    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(mockRunResearchWorkspaceMigration).toHaveBeenCalledTimes(1)
    })
  })

  it("initializes a missing workspace once when StrictMode replays effects", async () => {
    testState.workspaceId = ""
    testState.currentNote.id = undefined
    testState.workspaceName = ""

    render(
      <React.StrictMode>
        <ResearchWorkspace />
      </React.StrictMode>
    )

    await waitFor(() => {
      expect(testState.initializeWorkspace).toHaveBeenCalled()
    })
    expect(testState.initializeWorkspace).toHaveBeenCalledTimes(1)
  })

  it("waits for current source hydration and pending persistence before capturing migration", async () => {
    localStorage.setItem(
      "tldw-workspace",
      JSON.stringify({ workspaceId: "workspace-1" }),
    );
    const status =
      createDeferred<
        Awaited<ReturnType<typeof tldwClient.getWorkspaceSourcesStatus>>
      >();
    const statusValue = {
      workspace_id: "workspace-1",
      sources: [],
      summary: {
        total: 0,
        selected: 0,
        queryable: 0,
        partially_queryable: 0,
        processing: 0,
        failed: 0,
        missing: 0,
      },
    };
    const flush = createDeferred<void>();
    mockGetWorkspaceSourcesStatus.mockReturnValue(status.promise);
    mockFlushWorkspacePersistence.mockReturnValue(flush.promise);
    const view = render(<ResearchWorkspace />);
    try {
      await waitFor(() =>
        expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalled(),
      );
      expect(mockRunResearchWorkspaceMigration).not.toHaveBeenCalled();
      await act(async () => status.resolve(statusValue));
      await waitFor(() =>
        expect(mockFlushWorkspacePersistence).toHaveBeenCalled(),
      );
      expect(mockRunResearchWorkspaceMigration).not.toHaveBeenCalled();
      await act(async () => flush.resolve());
      await waitFor(() =>
        expect(mockRunResearchWorkspaceMigration).toHaveBeenCalledOnce(),
      );
    } finally {
      view.unmount();
      await act(async () => {
        status.resolve(statusValue);
        flush.resolve();
      });
    }
  });

  it.each(["unmount", "workspace", "workspace-round-trip", "account"])(
    "does not start migration after %s retires its pending persistence drain",
    async (kind) => {
      localStorage.setItem(
        "tldw-workspace",
        JSON.stringify({ workspaceId: "workspace-1" }),
      );
      const flush = createDeferred<void>();
      mockFlushWorkspacePersistence.mockReturnValue(flush.promise);
      const view = render(<ResearchWorkspace />);
      try {
        await waitFor(() =>
          expect(mockFlushWorkspacePersistence).toHaveBeenCalled(),
        );
        if (kind === "unmount") view.unmount();
        else if (kind === "workspace")
          testState.workspaceId = "workspace-other";
        else if (kind === "workspace-round-trip") {
          await act(async () => {
            switchTestWorkspace("workspace-other");
            switchTestWorkspace("workspace-1");
          });
        } else
          await act(async () =>
            window.dispatchEvent(new Event("tldw:auth-principal-changed")),
          );
        await act(async () => flush.resolve());
        expect(mockRunResearchWorkspaceMigration).not.toHaveBeenCalled();
      } finally {
        view.unmount();
        await act(async () => flush.resolve());
      }
    },
  );

  it("does not use another workspace's source projection to start migration", async () => {
    localStorage.setItem(
      "tldw-workspace",
      JSON.stringify({ workspaceId: "workspace-1" }),
    );
    mockGetWorkspaceSourcesStatus.mockResolvedValue({
      ...(await mockGetWorkspaceSourcesStatus()),
      workspace_id: "workspace-other",
    });
    render(<ResearchWorkspace />);
    await waitFor(() =>
      expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(2),
    );
    expect(mockFlushWorkspacePersistence).not.toHaveBeenCalled();
    expect(mockRunResearchWorkspaceMigration).not.toHaveBeenCalled();
  });

  it("keeps an admitted migration current through normal status polling", async () => {
    localStorage.setItem(
      "tldw-workspace",
      JSON.stringify({ workspaceId: "workspace-1" }),
    );
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
    const migration = createDeferred<ResearchWorkspaceMigrationRunResult>();
    mockRunResearchWorkspaceMigration.mockReturnValue(migration.promise);
    const view = render(<ResearchWorkspace />);
    try {
      await waitFor(() =>
        expect(mockRunResearchWorkspaceMigration).toHaveBeenCalledOnce(),
      );
      const input = mockRunResearchWorkspaceMigration.mock.calls[0][0];
      await act(async () => vi.advanceTimersByTimeAsync(5000));
      expect(mockGetWorkspaceSourcesStatus.mock.calls.length).toBeGreaterThan(
        1,
      );
      expect(mockRunResearchWorkspaceMigration).toHaveBeenCalledOnce();
      expect(input.isCurrent()).toBe(true);
    } finally {
      view.unmount();
      await act(async () =>
        migration.resolve({
          status: "not_needed",
          migrationId: null,
          manifestHash: null,
          serverMigration: null,
          localDeletionEligibility: null,
          deletedSurfaceIds: [],
          message: "No legacy content",
        }),
      );
      vi.useRealTimers();
    }
  });

  it.each(["added", "removed"])(
    "keeps %s drain-time offload stores and newly materialized split keys in migration inventory",
    async (kind) => {
      const snapshotKey = "tldw-workspace:workspace:workspace-1:snapshot";
      const chatKey = "tldw-workspace:workspace:workspace-1:chat";
      const pointers = [
        { offloadType: "workspace_artifact_payload_v1" },
        { offloadType: "workspace_chat_session_v1" },
      ];
      localStorage.setItem(
        "tldw-workspace",
        JSON.stringify({
          workspaceId: "workspace-1",
          ...(kind === "removed" ? { pointers } : {}),
        }),
      );
      mockFlushWorkspacePersistence.mockImplementation(async () => {
        localStorage.setItem(
          "tldw-workspace",
          JSON.stringify({ workspaceId: "workspace-1" }),
        );
        localStorage.setItem(
          snapshotKey,
          JSON.stringify({
            workspaceId: "workspace-1",
            ...(kind === "added" ? { pointers } : {}),
          }),
        );
        localStorage.setItem(chatKey, JSON.stringify({ messages: [] }));
      });
      render(<ResearchWorkspace />);
      await waitFor(() =>
        expect(mockRunResearchWorkspaceMigration).toHaveBeenCalledOnce(),
      );
      const input = mockRunResearchWorkspaceMigration.mock.calls[0][0];
      expect(input.discoveredLocalStorageKeys).toEqual(
        expect.arrayContaining(["tldw-workspace", snapshotKey, chatKey]),
      );
      expect(input.discoveredIndexedDbStores).toEqual(
        expect.arrayContaining([
          {
            databaseName: "tldw-workspace-storage",
            storeName: "workspace-artifact-payloads",
          },
          {
            databaseName: "tldw-workspace-storage",
            storeName: "workspace-chat-sessions",
          },
        ]),
      );
      const actual = await vi.importActual<
        typeof import("@/store/workspace-migration")
      >("@/store/workspace-migration");
      const plan = await actual.buildResearchWorkspaceMigrationPlan(input);
      expect(plan.localDeletionEligibility.eligible).toBe(false);
    },
  );

  it("runs legacy workspace migration once and shows a compact recovery status when local data is retained", async () => {
    const legacyPayload = JSON.stringify({
      workspaces: [{ id: "legacy-workspace", name: "Legacy Workspace" }]
    })
    window.localStorage.setItem("tldw-workspace", legacyPayload)
    mockRunResearchWorkspaceMigration.mockResolvedValueOnce({
      status: "finalized_not_delete_eligible",
      migrationId: "research-workspace-workspace-1-abcd",
      manifestHash: "b".repeat(64),
      serverMigration: {
        id: "research-workspace-workspace-1-abcd",
        status: "finalized",
        client_delete_eligible: true
      },
      localDeletionEligibility: {
        eligible: true,
        blockingSurfaces: [],
        unknownSurfaces: [],
        retainedLocalSurfaces: []
      },
      deletedSurfaceIds: [],
      message:
        "Server receipt was saved. Local data is retained until server deletion eligibility is available."
    })

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(mockRunResearchWorkspaceMigration).toHaveBeenCalledTimes(1)
    })

    const migrationInput = mockRunResearchWorkspaceMigration.mock.calls[0]?.[0]
    expect(migrationInput).toEqual(
      expect.objectContaining({
        targetWorkspaceId: "workspace-1",
        targetWorkspaceName: "New Research",
        discoveredLocalStorageKeys: ["tldw-workspace"]
      })
    )
    await expect(
      migrationInput.readLocalStorageValue("tldw-workspace")
    ).resolves.toBe(legacyPayload)
    expect("compareAndDeleteLocalStorageValue" in migrationInput).toBe(false)
    expect(migrationInput.deleteLocalStorageValue).toBeUndefined()
    expect(migrationInput.writeLocalStorageValue).toBeUndefined()
    expect(window.localStorage.getItem("tldw-workspace")).toBe(legacyPayload)

    const notice = await screen.findByTestId("workspace-statusbar-notice")
    expect(notice).toHaveTextContent("Legacy workspace data found")
    expect(notice).toHaveTextContent("Server receipt saved")
    expect(notice).toHaveTextContent("Local data retained")
    expect(notice).toHaveTextContent("Automatic local cleanup is disabled")
    fireEvent.click(
      screen.getByRole("button", { name: "Review migration recovery details" })
    )
    const dialog = await screen.findByRole("dialog", {
      name: "Migration recovery details"
    })
    expect(dialog).toHaveTextContent("research-workspace-workspace-1-abcd")
    expect(dialog).toHaveTextContent("Server receipt saved")
    expect(dialog).toHaveTextContent("Client deletion eligible")
    expect(within(dialog).getByText("Client deletion eligible").nextElementSibling).toHaveTextContent("Yes")
    expect(screen.queryByText(/workspace-playground/i)).not.toBeInTheDocument()
    expect(screen.queryByTestId("workspace-trust-panel")).not.toBeInTheDocument()
  })

  it("includes legacy IndexedDB offload stores when local split storage points to them", async () => {
    window.localStorage.setItem(
      "tldw-workspace",
      JSON.stringify({
        schema: "workspace_split_v1",
        state: { workspaceIds: ["workspace-1"] }
      })
    )
    window.localStorage.setItem(
      "tldw-workspace:workspace:workspace-1:chat",
      JSON.stringify({
        offloadType: "workspace_chat_session_v1",
        key: "workspace:workspace-1:chat",
        historyId: null,
        serverChatId: null,
        updatedAt: 1
      })
    )
    window.localStorage.setItem(
      "tldw-workspace:workspace:workspace-1:snapshot",
      JSON.stringify({
        generatedArtifacts: [
          {
            id: "artifact-1",
            __tldwArtifactPayloadRef: {
              offloadType: "workspace_artifact_payload_v1",
              key: "workspace:workspace-1:artifact:artifact-1",
              fields: ["content"],
              updatedAt: 1
            }
          }
        ]
      })
    )

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(mockRunResearchWorkspaceMigration).toHaveBeenCalledTimes(1)
    })

    expect(mockRunResearchWorkspaceMigration.mock.calls[0]?.[0]).toEqual(
      expect.objectContaining({
        discoveredIndexedDbStores: expect.arrayContaining([
          {
            databaseName: "tldw-workspace-storage",
            storeName: "workspace-chat-sessions"
          },
          {
            databaseName: "tldw-workspace-storage",
            storeName: "workspace-artifact-payloads"
          }
        ])
      })
    )
  })

  it("explains that local data is retained when the server receipt is saved but local inventory blocks deletion", async () => {
    window.localStorage.setItem(
      "tldw-workspace",
      JSON.stringify({
        workspaces: [{ id: "legacy-workspace", name: "Legacy Workspace" }]
      })
    )
    mockRunResearchWorkspaceMigration.mockResolvedValueOnce({
      status: "blocked",
      migrationId: "research-workspace-workspace-1-blocked",
      manifestHash: "d".repeat(64),
      serverMigration: {
        id: "research-workspace-workspace-1-blocked",
        status: "finalized",
        client_delete_eligible: false
      },
      localDeletionEligibility: {
        eligible: false,
        blockingSurfaces: [],
        unknownSurfaces: [
          {
            id: "unknown:localStorage:tldw:research-workspace:unknown",
            kind: "local_storage",
            key: "tldw:research-workspace:unknown",
            deletionPolicy: "unknown_blocks_deletion"
          }
        ],
        retainedLocalSurfaces: []
      },
      deletedSurfaceIds: [],
      message:
        "Server receipt was saved, but local deletion is blocked by the legacy inventory gate."
    })

    render(<ResearchWorkspace />)

    const notice = await screen.findByTestId("workspace-statusbar-notice")
    expect(notice).toHaveTextContent("Server receipt saved")
    expect(notice).toHaveTextContent("Local data retained")
    fireEvent.click(
      screen.getByRole("button", { name: "Review migration recovery details" })
    )
    const dialog = await screen.findByRole("dialog", {
      name: "Migration recovery details"
    })
    expect(dialog).toHaveTextContent("Unknown local surfaces")
    expect(dialog).toHaveTextContent("tldw:research-workspace:unknown")
  })

  it("passes only read-only storage access and the identity transition subscription to migration", async () => {
    window.localStorage.setItem("tldw-workspace", JSON.stringify({ workspaceId: "workspace-1" }))
    render(<ResearchWorkspace />)
    await waitFor(() => expect(mockRunResearchWorkspaceMigration).toHaveBeenCalledOnce())
    const input = mockRunResearchWorkspaceMigration.mock.calls[0][0]
    expect(input.compareAndDeleteLocalStorageValue).toBeUndefined()
    expect(input.writeLocalStorageValue).toBeUndefined()
    expect(input.readLocalStorageValueSync).toBeUndefined()
    expect(input.api.ackWorkspaceMigrationClientDelete).toBeUndefined()
    expect(input.subscribeToWorkspaceChanges).toEqual(expect.any(Function))

    window.localStorage.setItem("test-migration-key", "new edit")
    expect(await input.readLocalStorageValue("test-migration-key")).toBe("new edit")
    expect(window.localStorage.getItem("test-migration-key")).toBe("new edit")

    const identities: string[] = []
    const beforeSubscription = workspaceChangeListeners.size
    const unsubscribe = input.subscribeToWorkspaceChanges(() => {
      identities.push(input.getCurrentWorkspace().workspaceId)
    })
    switchTestWorkspace("other")
    switchTestWorkspace("workspace-1")
    unsubscribe()
    expect(identities).toEqual(["other", "workspace-1"])
    expect(workspaceChangeListeners.size).toBe(beforeSubscription)
  })

  it("truthfully shows automatic cleanup disabled for an eligible metadata receipt", async () => {
    window.localStorage.setItem("tldw-workspace", JSON.stringify({ workspaceId: "workspace-1" }))
    mockRunResearchWorkspaceMigration.mockResolvedValue({
      status: "blocked", migrationId: "receipt", manifestHash: "hash",
      serverMigration: { id: "receipt", status: "finalized", client_delete_eligible: true },
      localDeletionEligibility: { eligible: true, blockingSurfaces: [], unknownSurfaces: [], coveredContentSurfaces: [], retainedLocalSurfaces: [] },
      deletedSurfaceIds: [], message: "Automatic local cleanup is disabled. Writable legacy copies are retained."
    })
    render(<ResearchWorkspace />)
    const notice = await screen.findByTestId("workspace-statusbar-notice")
    await waitFor(() => expect(notice).toHaveTextContent(/automatic local cleanup is disabled/i))
    expect(notice).toHaveTextContent("Server receipt saved")
    expect(notice).not.toHaveTextContent(/data moved|imported/i)
  })

  it.each([
    ["API failure", []],
    ["preflight failure", []],
    ["partial removal failure", ["localStorage:tldw-workspace"]]
  ])("reports %s without denying completed local removals", async (_failure, deletedSurfaceIds) => {
    window.localStorage.setItem("tldw-workspace", JSON.stringify({ workspaceId: "workspace-1" }))
    mockRunResearchWorkspaceMigration.mockResolvedValue({
      status: "failed", migrationId: "migration", manifestHash: "hash",
      serverMigration: null, localDeletionEligibility: null, deletedSurfaceIds,
      message: "Research Workspace migration failed. Further deletion was stopped."
    })
    render(<ResearchWorkspace />)

    const notice = await screen.findByTestId("workspace-statusbar-notice")
    expect(notice).toHaveTextContent(deletedSurfaceIds.length
      ? "Migration failed after local deletion began"
      : "Migration failed before local deletion")
    if (deletedSurfaceIds.length) expect(notice).not.toHaveTextContent("before local deletion")
  })

  it("settles migration status when React StrictMode remounts effects", async () => {
    const migrationDeferred = createDeferred<{
      status: string
      migrationId: string
      manifestHash: string
      serverMigration: {
        id: string
        status: string
        client_delete_eligible: boolean
      }
      localDeletionEligibility: {
        eligible: boolean
        blockingSurfaces: unknown[]
        unknownSurfaces: unknown[]
        retainedLocalSurfaces: unknown[]
      }
      deletedSurfaceIds: string[]
      message: string
    }>()
    const legacyPayload = JSON.stringify({
      workspaces: [{ id: "legacy-workspace", name: "Legacy Workspace" }]
    })
    window.localStorage.setItem("tldw-workspace", legacyPayload)
    mockRunResearchWorkspaceMigration.mockReturnValueOnce(
      migrationDeferred.promise
    )

    render(
      <React.StrictMode>
        <ResearchWorkspace />
      </React.StrictMode>
    )

    await waitFor(() => {
      expect(mockRunResearchWorkspaceMigration).toHaveBeenCalledTimes(1)
    })
    const loadingNotice = await screen.findByTestId("workspace-statusbar-notice")
    expect(loadingNotice).toHaveTextContent("Checking local workspace data")
    expect(loadingNotice).not.toHaveTextContent("Legacy workspace data found")

    await act(async () => {
      migrationDeferred.resolve({
        status: "finalized_not_delete_eligible",
        migrationId: "research-workspace-workspace-1-strict",
        manifestHash: "c".repeat(64),
        serverMigration: {
          id: "research-workspace-workspace-1-strict",
          status: "finalized",
          client_delete_eligible: false
        },
        localDeletionEligibility: {
          eligible: true,
          blockingSurfaces: [],
          unknownSurfaces: [],
          retainedLocalSurfaces: []
        },
        deletedSurfaceIds: [],
        message:
          "Server receipt was saved. Local data is retained until server deletion eligibility is available."
      })
      await Promise.resolve()
    })

    const notice = await screen.findByTestId("workspace-statusbar-notice")
    expect(notice).toHaveTextContent("Server receipt saved")
    expect(notice).toHaveTextContent("Local data retained")
    expect(notice).toHaveTextContent("Automatic local cleanup is disabled")
    expect(window.localStorage.getItem("tldw-workspace")).toBe(legacyPayload)
  })

  it("opens and closes workspace search with keyboard shortcuts", async () => {
    render(<ResearchWorkspace />)

    fireEvent.keyDown(window, { key: "k", ctrlKey: true })

    const dialog = await screen.findByRole("dialog", { name: "Search workspace" })
    expect(dialog).toBeInTheDocument()

    fireEvent.keyDown(within(dialog).getByLabelText("Search workspace"), {
      key: "Escape"
    })

    await waitFor(() => {
      const dialog = screen.queryByRole("dialog", { name: "Search workspace" })
      if (!dialog) {
        expect(dialog).not.toBeInTheDocument()
        return
      }
      expect(dialog).toHaveClass("ant-zoom-leave")
    })
  })

  it("closes workspace search when Escape is pressed inside the search input", async () => {
    render(<ResearchWorkspace />)

    fireEvent.keyDown(window, { key: "k", altKey: true })

    const dialog = await screen.findByRole("dialog", { name: "Search workspace" })
    expect(dialog).toBeInTheDocument()

    const searchInput = screen.getByPlaceholderText(/Search sources, chat, and notes/i)
    searchInput.focus()
    fireEvent.keyDown(searchInput, { key: "Escape" })

    await waitFor(() => {
      const nextDialog = screen.queryByRole("dialog", { name: "Search workspace" })
      if (!nextDialog) {
        expect(nextDialog).not.toBeInTheDocument()
        return
      }
      expect(nextDialog).toHaveClass("ant-zoom-leave")
    })
  })

  it("routes pane focus shortcuts and workspace creation shortcuts", () => {
    render(<ResearchWorkspace />)

    fireEvent.keyDown(window, { key: "1", code: "Digit1", altKey: true, shiftKey: true })
    expect(testState.setLeftPaneCollapsed).toHaveBeenCalledWith(false)

    fireEvent.keyDown(window, { key: "3", code: "Digit3", altKey: true, shiftKey: true })
    expect(testState.setRightPaneCollapsed).toHaveBeenCalledWith(false)

    fireEvent.keyDown(window, { key: "N", altKey: true, shiftKey: true })
    expect(testState.createNewWorkspace).toHaveBeenCalledTimes(1)
  })

  it("keeps focus out of the composer while owned archive completion recovery blocks editing", async () => {
    activateOwnedFixture()
    const user = userEvent.setup()
    const view = render(
      <>
        <ResearchWorkspace />
        <div data-workspace-blocking-recovery="workspace-1">
          <button>Finish archiving</button>
        </div>
      </>
    )
    const recovery = screen.getByRole("button", { name: "Finish archiving" })
    recovery.focus()
    await user.keyboard("{Alt>}{Shift>}2{/Shift}{/Alt}")
    expect(recovery).toHaveFocus()
    expect(
      screen.getByRole("textbox", { name: "Workspace composer" })
    ).not.toHaveFocus()

    view.rerender(
      <>
        <ResearchWorkspace />
        <div />
      </>
    )
    await user.keyboard("{Alt>}{Shift>}2{/Shift}{/Alt}")
    await waitFor(() => expect(
      screen.getByRole("textbox", { name: "Workspace composer" })
    ).toHaveFocus())
  })

  it("blocks workspace creation and search behind active owned archive recovery", async () => {
    activateOwnedFixture()
    render(
      <>
        <ResearchWorkspace />
        <div data-workspace-blocking-recovery="workspace-1">
          <button>Finish archiving</button>
        </div>
      </>
    )
    const recovery = screen.getByRole("button", { name: "Finish archiving" })
    recovery.focus()
    fireEvent.keyDown(recovery, { key: "N", altKey: true, shiftKey: true })
    fireEvent.keyDown(recovery, { key: "k", altKey: true })
    expect(testState.createNewWorkspace).not.toHaveBeenCalled()
    expect(
      screen.queryByRole("dialog", { name: "Search workspace" })
    ).not.toBeInTheDocument()
    expect(recovery).toHaveFocus()
  })

  it("leaves Tab and Enter available to the recovery action", async () => {
    activateOwnedFixture()
    const finish = vi.fn()
    const user = userEvent.setup()
    render(
      <>
        <ResearchWorkspace />
        <div data-workspace-blocking-recovery="workspace-1">
          <button>Recovery details</button>
          <button onClick={finish}>Finish archiving</button>
        </div>
      </>
    )
    screen.getByRole("button", { name: "Recovery details" }).focus()
    await user.tab()
    expect(
      screen.getByRole("button", { name: "Finish archiving" })
    ).toHaveFocus()
    await user.keyboard("{Enter}")
    expect(finish).toHaveBeenCalledTimes(1)
    expect(testState.createNewWorkspace).not.toHaveBeenCalled()
  })

  it.each(["legacy", "other-workspace", "inactive"])(
    "does not block workspace shortcuts for a %s recovery marker",
    async (kind) => {
      if (kind !== "legacy") activateOwnedFixture()
      const user = userEvent.setup()
      render(
        <>
          <ResearchWorkspace />
          <div
            data-workspace-blocking-recovery={
              kind === "inactive"
                ? undefined
                : kind === "other-workspace"
                  ? "other"
                  : "workspace-1"
            }
          />
        </>
      )
      fireEvent.keyDown(window, { key: "N", altKey: true, shiftKey: true })
      expect(testState.createNewWorkspace).toHaveBeenCalledTimes(1)
      await user.keyboard("{Alt>}{Shift>}2{/Shift}{/Alt}")
      await waitFor(() => expect(
        screen.getByRole("textbox", { name: "Workspace composer" })
      ).toHaveFocus())
    }
  )

  it("starts a new note draft with Alt+N", () => {
    testState.currentNote = {
      id: undefined,
      title: "",
      content: "",
      keywords: [],
      isDirty: false
    }

    render(<ResearchWorkspace />)

    fireEvent.keyDown(window, { key: "n", altKey: true })

    expect(testState.clearCurrentNote).toHaveBeenCalledTimes(1)
    return waitFor(() => {
      expect(testState.focusWorkspaceNote).toHaveBeenCalledWith("title")
    })
  })

  it("uses undo-managed clear flow for non-empty notes from Alt+N", async () => {
    testState.currentNote = {
      id: 9,
      title: "Draft note",
      content: "Important draft",
      keywords: ["draft"],
      isDirty: true
    }

    render(<ResearchWorkspace />)

    fireEvent.keyDown(window, { key: "n", altKey: true })

    fireEvent.click(
      await screen.findByRole("button", { name: "New note" })
    )

    await waitFor(() => {
      expect(mockScheduleWorkspaceUndoAction).toHaveBeenCalledTimes(1)
      expect(testState.clearCurrentNote).toHaveBeenCalledTimes(1)
    })
  })

  it("provides skip links and labeled complementary landmarks", () => {
    render(<ResearchWorkspace />)

    expect(
      screen.getByRole("link", { name: "Skip to chat content" })
    ).toHaveAttribute("href", "#workspace-main-content")
    expect(
      screen.getByRole("link", { name: "Skip to sources panel" })
    ).toHaveAttribute("href", "#workspace-sources-panel")
    expect(
      screen.getByRole("link", { name: "Skip to studio panel" })
    ).toHaveAttribute("href", "#workspace-studio-panel")

    expect(
      screen.getByRole("region", { name: "Research chat" })
    ).toHaveAttribute("id", "workspace-main-content")
    expect(
      screen.getByRole("complementary", { name: "Sources panel" })
    ).toBeInTheDocument()
    expect(
      screen.getByRole("complementary", { name: "Studio panel" })
    ).toBeInTheDocument()
  })

  it("has no axe-core violations for landmark and naming rules", async () => {
    const { container } = render(<ResearchWorkspace />)
    const results = await axe.run(container, {
      runOnly: {
        type: "rule",
        values: [
          "landmark-one-main",
          "region",
          "button-name",
          "link-name",
          "aria-required-attr",
          "aria-valid-attr",
          "aria-valid-attr-value"
        ]
      }
    })

    expect(results.violations).toEqual([])
  })

  it("routes source search selection to source focus", async () => {
    testState.sources = [
      {
        id: "source-climate",
        mediaId: 101,
        title: "Climate Action Report",
        type: "pdf",
        addedAt: new Date("2026-02-18T09:00:00.000Z")
      }
    ]

    render(<ResearchWorkspace />)

    fireEvent.keyDown(window, { key: "k", altKey: true })
    const searchInput = await screen.findByPlaceholderText(
      "Search sources, chat, and notes..."
    )
    fireEvent.change(searchInput, { target: { value: "climate" } })

    fireEvent.click(await screen.findByRole("option", { name: /Climate Action Report/ }))

    await waitFor(() => {
      expect(testState.focusSourceById).toHaveBeenCalledWith("source-climate")
    })
  })

  it("routes chat and note selections to their focus targets", async () => {
    testState.workspaceChatSessions = {
      "workspace-1": {
        messages: [
          {
            id: "assistant-msg-1",
            isBot: true,
            name: "Assistant",
            message: "Retrieval confidence is moderate for source B.",
            sources: []
          }
        ]
      }
    }
    testState.currentNote = {
      id: 3,
      title: "Confidence tracker",
      content: "Track confidence changes over time.",
      keywords: ["confidence"],
      isDirty: false
    }

    render(<ResearchWorkspace />)

    fireEvent.keyDown(window, { key: "k", altKey: true })
    const searchInput = await screen.findByPlaceholderText(
      "Search sources, chat, and notes..."
    )

    fireEvent.change(searchInput, { target: { value: "moderate" } })
    fireEvent.click(await screen.findByRole("option", { name: /Assistant message/ }))

    await waitFor(() => {
      expect(testState.focusChatMessageById).toHaveBeenCalledWith(
        "msg:assistant-msg-1"
      )
    })

    fireEvent.keyDown(window, { key: "k", altKey: true })
    const noteSearchInput = await screen.findByPlaceholderText(
      "Search sources, chat, and notes..."
    )

    fireEvent.change(noteSearchInput, { target: { value: "confidence tracker" } })
    fireEvent.click(await screen.findByRole("option", { name: /Confidence tracker/ }))

    await waitFor(() => {
      expect(testState.focusWorkspaceNote).toHaveBeenCalledWith("title")
    })
  })

  it("loads relation tags and the observed link version when a linked global search result is opened", async () => {
    mockGetWorkspaceCapabilities.mockResolvedValue(makeCapabilitiesPayload({ versioned_quick_note_unlink: true }))
    mockBgRequest.mockImplementation(async ({ path }: { path: string }) => {
      if (path.includes("/notes/research-workspace/")) return [{
        id: "linked", title: "Linked mineral note", content: "Earlier body", workspace_note_id: 7,
        workspace_tags: ["mineral"], workspace_link_version: 4, keywords: ["library-only"]
      }]
      if (path === "/api/v1/notes/linked") return {
        id: "linked", title: "Linked mineral note", content: "Fresh body", keywords: ["library-only"], version: 8
      }
      return []
    })
    render(<ResearchWorkspace />)
    fireEvent.keyDown(window, { key: "k", altKey: true })
    fireEvent.change(await screen.findByPlaceholderText("Search sources, chat, and notes..."), {
      target: { value: "Linked mineral note" }
    })
    fireEvent.click(await screen.findByRole("option", { name: /Linked mineral note/ }))
    await waitFor(() => expect(testState.loadNote).toHaveBeenCalledWith(expect.objectContaining({
      id: "linked", content: "Fresh body", version: 8, keywords: ["mineral"],
      workspaceTagBase: expect.objectContaining({ workspaceId: "workspace-1", tags: ["mineral"], version: 4 })
    })))
    for (const path of [expect.stringContaining("/notes/research-workspace/workspace-1?"), "/api/v1/notes/linked"]) {
      expect(mockBgRequest).toHaveBeenCalledWith(expect.objectContaining({
        path, headers: { "X-TLDW-Expected-User-ID": "alice" }, abortSignal: expect.any(AbortSignal)
      }))
    }
  })

  it("loads and focuses non-current note results selected from global search", async () => {
    testState.currentNote = {
      id: 3,
      title: "Current draft",
      content: "Current draft content",
      keywords: [],
      isDirty: true
    }

    mockBgRequest.mockImplementation(async (request: { path: string }) => {
      const path = String(request.path)
      if (path.includes("/api/v1/notes/search/")) {
        return [
          {
            id: 88,
            title: "Workspace confidence note",
            content: "Detailed confidence notes",
            keywords: ["workspace:test", "confidence"]
          }
        ]
      }
      if (path.endsWith("/api/v1/notes/88")) {
        return {
          id: 88,
          title: "Workspace confidence note",
          content: "Detailed confidence notes",
          keywords: [{ keyword: "workspace:test" }, { keyword: "confidence" }],
          version: 2
        }
      }
      return { notes: [] }
    })

    render(<ResearchWorkspace />)

    fireEvent.keyDown(window, { key: "k", altKey: true })
    const searchInput = await screen.findByPlaceholderText(
      "Search sources, chat, and notes..."
    )
    fireEvent.change(searchInput, {
      target: { value: "workspace confidence note" }
    })
    fireEvent.click(
      await screen.findByRole("option", { name: /Workspace confidence note/ })
    )

    await waitFor(() => {
      expect(testState.loadNote).toHaveBeenCalledWith(
        expect.objectContaining({
          id: 88,
          title: "Workspace confidence note",
          content: "Detailed confidence notes",
          keywords: ["workspace:test", "confidence"],
          version: 2
        })
      )
      expect(testState.focusWorkspaceNote).toHaveBeenCalledWith("title")
    })
  })

  it("shows a brief transition cue when workspace id changes", () => {
    vi.useFakeTimers()

    const { rerender } = render(<ResearchWorkspace />)
    expect(
      screen.queryByTestId("workspace-switch-transition")
    ).not.toBeInTheDocument()

    act(() => {
      testState.workspaceId = "workspace-2"
      rerender(<ResearchWorkspace />)
    })

    expect(screen.getByTestId("workspace-switch-transition")).toBeInTheDocument()

    act(() => {
      vi.advanceTimersByTime(500)
    })

    expect(
      screen.queryByTestId("workspace-switch-transition")
    ).not.toBeInTheDocument()

    vi.useRealTimers()
  })

  it("keeps processing sources in processing while vector indexing is still pending", async () => {
    testState.sources = [
      {
        id: "source-processing",
        mediaId: 808,
        title: "Queued Source",
        type: "pdf",
        status: "processing",
        addedAt: new Date("2026-02-18T12:00:00.000Z")
      }
    ]
    mockGetMediaDetails.mockResolvedValue({
      content: {
        text: "Processed transcript text"
      },
      vector_processing_status: "pending"
    })

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(mockGetMediaDetails).toHaveBeenCalledWith(
        808,
        expect.objectContaining({
          include_content: true,
          suppressBackendUnavailableEvent: true
        })
      )
    })

    expect(testState.setSourceStatusById).not.toHaveBeenCalledWith(
      "source-processing",
      "ready"
    )
  })

  it("does not let media-detail fallback override active ingest on a partial source", async () => {
    const partialReadiness = {
      metadata_ready: true,
      text_extracted: true,
      fts_ready: true,
      vector_ready: false,
      citation_ready: true,
      summary_ready: false,
      tool_accessible: true
    }
    testState.sources = [
      {
        id: "source-partial",
        mediaId: 808,
        title: "Partially queryable source",
        type: "pdf",
        status: "processing",
        addedAt: new Date("2026-02-18T12:00:00.000Z")
      }
    ]
    mockGetWorkspaceSourcesStatus.mockResolvedValueOnce(
      makeStatusPayload({
        sources: [
          makeStatusSource({
            id: "source-partial",
            media_id: 808,
            title: "Partially queryable source",
            state: "partially_queryable",
            status_reason: "vector_index_pending",
            stale: false,
            job: { status: "processing", job_type: "workspace_source_ingest", id: 17 },
            readiness: partialReadiness,
            progress_percent: 75,
            progress_message:
              "Text search is available while vector indexing continues."
          })
        ],
        summary: {
          total: 1,
          selected: 1,
          queryable: 0,
          partially_queryable: 1,
          processing: 1,
          failed: 0,
          missing: 0
        }
      })
    )
    mockGetMediaDetails.mockResolvedValue({
      content: {
        text: "Extracted source text exists before vector indexing finishes."
      }
    })

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(testState.setSourceStatusById).toHaveBeenCalledWith(
        "source-partial",
        "processing",
        "Text search is available while vector indexing continues.",
        partialReadiness,
        expect.objectContaining({
          lifecycleState: "partially_queryable",
          statusReason: "vector_index_pending",
          sourceOfTruth: "workspace-status-projection",
          progressPercent: 75,
          progressMessage:
            "Text search is available while vector indexing continues.",
          stale: false,
          retryEligible: false
        })
      )
    })
    // Reads may start only before the server covers this source; later answers would be discarded.
    const covered = mockGetWorkspaceSourcesStatus.mock.invocationCallOrder[0]
    expect(mockGetMediaDetails.mock.invocationCallOrder.filter(order => order > covered)).toEqual([])

    expect(testState.setSourceStatusById).toHaveBeenLastCalledWith(
      "source-partial",
      "processing",
      "Text search is available while vector indexing continues.",
      partialReadiness,
      expect.objectContaining({
        lifecycleState: "partially_queryable",
        statusReason: "vector_index_pending",
        sourceOfTruth: "workspace-status-projection"
      })
    )
  })

  it("renders backend status projection and reconciles source statuses fail-closed", async () => {
    testState.sources = [
      {
        id: "source-ready",
        mediaId: 101,
        title: "Ready Source",
        type: "pdf",
        status: "processing",
        addedAt: new Date("2026-05-23T12:00:00.000Z")
      },
      {
        id: "source-indexing",
        mediaId: 102,
        title: "Indexing Source",
        type: "website",
        status: "ready",
        addedAt: new Date("2026-05-23T12:01:00.000Z")
      },
      {
        id: "source-missing",
        mediaId: 103,
        title: "Missing Source",
        type: "document",
        status: "processing",
        addedAt: new Date("2026-05-23T12:02:00.000Z")
      }
    ]
    mockGetWorkspaceSourcesStatus.mockResolvedValueOnce({
      workspace_id: "workspace-1",
      sources: [
        {
          id: "source-ready",
          workspace_id: "workspace-1",
          media_id: 101,
          title: "Ready Source",
          source_type: "pdf",
          selected: true,
          state: "queryable",
          status_reason: "source_queryable",
          readiness: {
            metadata_ready: true,
            text_extracted: true,
            fts_ready: true,
            vector_ready: true,
            citation_ready: true,
            summary_ready: false,
            tool_accessible: true
          },
          progress_percent: 100,
          progress_message: "Ready for grounded questions.",
          job: null,
          updated_at: "2026-05-23T12:00:00Z"
        },
        {
          id: "source-indexing",
          workspace_id: "workspace-1",
          media_id: 102,
          title: "Indexing Source",
          source_type: "web",
          selected: true,
          state: "indexing",
          status_reason: "job_indexing",
          readiness: {
            metadata_ready: true,
            text_extracted: true,
            fts_ready: true,
            vector_ready: false,
            citation_ready: true,
            summary_ready: false,
            tool_accessible: true
          },
          progress_percent: 82,
          progress_message: "Indexing",
          job: null,
          updated_at: "2026-05-23T12:01:00Z"
        },
        {
          id: "source-missing",
          workspace_id: "workspace-1",
          media_id: 103,
          title: "Missing Source",
          source_type: "doc",
          selected: true,
          state: "missing_media",
          status_reason: "media_not_found",
          readiness: {
            metadata_ready: false,
            text_extracted: false,
            fts_ready: false,
            vector_ready: false,
            citation_ready: false,
            summary_ready: false,
            tool_accessible: false
          },
          progress_percent: 0,
          progress_message: "Media item is missing.",
          job: null,
          updated_at: "2026-05-23T12:02:00Z"
        }
      ],
      summary: {
        total: 3,
        selected: 3,
        queryable: 1,
        partially_queryable: 0,
        processing: 1,
        failed: 0,
        missing: 1
      }
    })
    mockGetWorkspaceCapabilities.mockResolvedValueOnce({
      workspace_id: "workspace-1",
      workspace_kind: "research_workspace",
      access_level: "owner",
      source_summary: {
        total: 3,
        selected: 3,
        queryable: 1,
        partially_queryable: 0,
        processing: 1,
        failed: 0,
        missing: 1
      },
      workspace_services: {
        mcp: {
          state: "not_configured",
          reason_code: "no_workspace_mcp_binding",
          management_surface: "mcp_hub"
        },
        acp: {
          state: "not_configured",
          reason_code: "no_workspace_acp_binding",
          management_surface: "acp_workspace"
        },
        sandbox: {
          state: "not_configured",
          reason_code: "no_workspace_sandbox_binding",
          management_surface: "sandbox_settings"
        },
        provider: {
          state: "unknown",
          reason_code: "provider_not_evaluated",
          management_surface: "model_settings"
        }
      },
      allowed_actions: {
        ask_grounded_questions: {
          allowed: true,
          reason_code: null
        },
        run_mcp_tools: {
          allowed: false,
          reason_code: "mcp_not_configured"
        }
      }
    })

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledWith("workspace-1")
      expect(mockGetWorkspaceCapabilities).toHaveBeenCalledWith("workspace-1")
      expect(mockChatPaneProps.at(-1)?.workspaceCapabilities).toMatchObject({
        workspace_id: "workspace-1",
        workspace_services: expect.objectContaining({
          mcp: expect.objectContaining({
            state: "not_configured",
            management_surface: "mcp_hub"
          }),
          acp: expect.objectContaining({
            state: "not_configured",
            management_surface: "acp_workspace"
          }),
          sandbox: expect.objectContaining({
            state: "not_configured",
            management_surface: "sandbox_settings"
          }),
          provider: expect.objectContaining({
            state: "unknown",
            management_surface: "model_settings"
          })
        })
      })
    })

    await waitFor(() => {
      expect(testState.setSourceStatusById).toHaveBeenCalledWith(
        "source-ready",
        "ready",
        "Ready for grounded questions.",
        expect.objectContaining({
          text_extracted: true,
          vector_ready: true
        }),
        expect.objectContaining({
          lifecycleState: "queryable",
          statusReason: "source_queryable",
          sourceOfTruth: "workspace-status-projection",
          progressPercent: 100,
          progressMessage: "Ready for grounded questions.",
          stale: false,
          retryEligible: false
        })
      )
      expect(testState.setSourceStatusById).toHaveBeenCalledWith(
        "source-indexing",
        "processing",
        "Indexing",
        expect.objectContaining({
          text_extracted: true,
          vector_ready: false
        }),
        expect.objectContaining({
          lifecycleState: "indexing",
          statusReason: "job_indexing",
          sourceOfTruth: "workspace-status-projection",
          progressPercent: 82,
          progressMessage: "Indexing",
          stale: false,
          retryEligible: false
        })
      )
      expect(testState.setSourceStatusById).toHaveBeenCalledWith(
        "source-missing",
        "error",
        "Media item is missing.",
        expect.objectContaining({
          text_extracted: false,
          tool_accessible: false
        }),
        expect.objectContaining({
          lifecycleState: "missing_media",
          statusReason: "media_not_found",
          sourceOfTruth: "workspace-status-projection",
          progressPercent: 0,
          progressMessage: "Media item is missing.",
          stale: false,
          retryEligible: true
        })
      )
    })
  })

  it("reconciles source status when capabilities fail independently", async () => {
    testState.sources = [{ id: "source-ready", mediaId: 101, title: "Source", type: "pdf", addedAt: new Date() }]
    mockGetWorkspaceSourcesStatus.mockResolvedValueOnce(makeStatusPayload())
    mockGetWorkspaceCapabilities.mockRejectedValueOnce(
      new Error("Capabilities unavailable")
    )

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(testState.setSourceStatusById).toHaveBeenCalledWith(
        "source-ready",
        "ready",
        "Ready for grounded questions.",
        expect.objectContaining({
          text_extracted: true,
          vector_ready: true
        }),
        expect.objectContaining({
          lifecycleState: "queryable",
          statusReason: "source_queryable",
          sourceOfTruth: "workspace-status-projection"
        })
      )
    })
    await waitFor(() => {
      expect(
        mockStatusBarProps.some((props) => {
          const status = props.workspaceContextStatus as
            | { label?: string; detail?: string; severity?: string }
            | null
            | undefined
          return (
            status?.label === "Workspace degraded" &&
            status.detail === "Capabilities unavailable" &&
            status.severity === "warning"
          )
        })
      ).toBe(true)
    })
  })

  it("uses the canonical workspace context envelope when available", async () => {
    testState.sources = [{ id: "source-ready", mediaId: 404, title: "Source", type: "pdf", addedAt: new Date() }]
    ;(tldwClient as unknown as { getWorkspaceContext: typeof mockGetWorkspaceContext }).getWorkspaceContext =
      mockGetWorkspaceContext
    mockGetWorkspaceContext.mockResolvedValueOnce(
      makeContextPayload({
        sources: {
          items: [
            makeStatusSource({
              media_id: 404,
              progress_message: "Context source ready"
            })
          ],
          summary: sourceStatusSummary
        },
        partial_errors: [
          {
            scope: "jobs",
            code: "jobs_unavailable",
            message: "Jobs status is temporarily unavailable."
          }
        ]
      })
    )

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(mockGetWorkspaceContext).toHaveBeenCalledWith("workspace-1")
    })
    expect(mockGetWorkspaceSourcesStatus).not.toHaveBeenCalled()
    expect(mockGetWorkspaceCapabilities).not.toHaveBeenCalled()
    expect(testState.setSourceStatusById).toHaveBeenCalledWith(
      "source-ready",
      "ready",
      "Context source ready",
      expect.objectContaining({
        text_extracted: true,
        vector_ready: true
      }),
      expect.objectContaining({
        lifecycleState: "queryable",
        sourceOfTruth: "workspace-status-projection",
        progressMessage: "Context source ready"
      })
    )
  })

  it("starts status projection after workspace creation while source rows reconcile", async () => {
    const serverSourcesDeferred = createDeferred<unknown[]>()
    mockGetWorkspaceSources.mockReturnValueOnce(serverSourcesDeferred.promise)
    testState.sources = [
      {
        id: "source-ready",
        mediaId: 101,
        title: "Ready Source",
        type: "pdf",
        status: "processing",
        url: "https://example.test/ready.pdf",
        addedAt: new Date("2026-05-23T12:00:00.000Z")
      }
    ]

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledWith("workspace-1")
      expect(mockGetWorkspaceCapabilities).toHaveBeenCalledWith("workspace-1")
    })

    expect(mockUpsertWorkspace).toHaveBeenCalledWith("workspace-1", {
      name: "New Research",
      study_materials_policy: "workspace"
    })
    expect(mockGetWorkspaceSources).toHaveBeenCalledWith("workspace-1")
    expect(mockAddWorkspaceSource).not.toHaveBeenCalled()
    expect(mockUpdateWorkspaceSourceSelection).not.toHaveBeenCalled()
    expect(mockUpsertWorkspace.mock.invocationCallOrder[0]).toBeLessThan(
      mockGetWorkspaceSourcesStatus.mock.invocationCallOrder[0]
    )
    expect(mockUpsertWorkspace.mock.invocationCallOrder[0]).toBeLessThan(
      mockGetWorkspaceCapabilities.mock.invocationCallOrder[0]
    )

    serverSourcesDeferred.resolve([])
    await waitFor(() => {
      expect(mockAddWorkspaceSource).toHaveBeenCalled()
      expect(mockUpdateWorkspaceSourceSelection).toHaveBeenCalled()
    })
    expect(mockAddWorkspaceSource).toHaveBeenCalledWith("workspace-1", {
      id: "source-ready",
      media_id: 101,
      title: "Ready Source",
      source_type: "pdf",
      url: "https://example.test/ready.pdf",
      position: 0,
      selected: false
    })
    expect(mockUpdateWorkspaceSourceSelection).toHaveBeenCalledWith(
      "workspace-1",
      []
    )

    expect(
      mockUpsertWorkspace.mock.invocationCallOrder[0]
    ).toBeLessThan(mockGetWorkspaceSources.mock.invocationCallOrder[0])
    expect(
      mockGetWorkspaceSources.mock.invocationCallOrder[0]
    ).toBeLessThan(mockAddWorkspaceSource.mock.invocationCallOrder[0])
  })

  it("does not write a freshly hydrated server baseline on mount (unit store/API doubles)", async () => {
    testState.studyMaterialsPolicy = "general"
    testState.serverWorkspace = {
      scopeKey: "owner-a", notes: [],
      metadata: { ...serverWorkspaceMetadata, id: testState.workspaceId, name: testState.workspaceName },
      sourceSignature: buildResearchWorkspaceServerSourceSignature(testState.sources),
      selectedSourceSignature: testState.selectedSourceIds.join("|")
    }
    render(<ResearchWorkspace />)
    await act(async () => {})
    expect(mockUpsertWorkspace).not.toHaveBeenCalled()
    expect(mockGetWorkspaceSources).not.toHaveBeenCalled()
    expect(mockAddWorkspaceSource).not.toHaveBeenCalled()
    expect(mockUpdateWorkspaceSourceSelection).not.toHaveBeenCalled()
  })

  it.each(["settled", "in-flight"])("persists a return to the hydrated selection after a %s edit", async (timing) => {
    testState.studyMaterialsPolicy = "general"
    testState.sources = [{
      id: "local-source", mediaId: 77, title: "Paper", type: "pdf",
      status: "ready", addedAt: new Date("2026-05-23T12:00:00Z")
    }]
    testState.serverWorkspace = {
      scopeKey: "workspace-alice", notes: [],
      metadata: { ...serverWorkspaceMetadata, id: testState.workspaceId, name: testState.workspaceName },
      sourceSignature: buildResearchWorkspaceServerSourceSignature(testState.sources),
      selectedSourceSignature: ""
    }
    const layout = vi.fn()
    const getWorkspace = vi.fn(async () => ({ ...testState.serverWorkspace!.metadata, source_revision: "rev-a" }))
    Object.assign(tldwClient, { applyWorkspaceSourceLayout: layout, getWorkspace })
    const options = expect.objectContaining({
      expectedRevision: "rev-a",
      requestScope: expect.objectContaining({ userId: "alice" })
    })
    const firstWrite = createDeferred<void>()
    let persisted: string[] = []
    mockGetWorkspaceSources.mockImplementation(async () => [{
      id: "server-source", media_id: 77, selected: persisted.includes("server-source")
    }])
    mockUpdateWorkspaceSourceSelection.mockImplementation(async (_workspaceId: string, ids: string[]) => {
      if (ids.length && timing === "in-flight") await firstWrite.promise
      persisted = ids
    })
    try {
      const { rerender } = render(<ResearchWorkspace />)
      await act(async () => {})
      expect(mockUpdateWorkspaceSourceSelection).not.toHaveBeenCalled()

      testState.selectedSourceIds = ["local-source"]
      rerender(<ResearchWorkspace />)
      await waitFor(() => expect(mockUpdateWorkspaceSourceSelection).toHaveBeenCalledWith("workspace-1", ["server-source"], options))
      if (timing === "settled") expect(persisted).toEqual(["server-source"])

      testState.selectedSourceIds = []
      rerender(<ResearchWorkspace />)
      if (timing === "in-flight") {
        await act(async () => {})
        expect(mockUpdateWorkspaceSourceSelection).toHaveBeenCalledTimes(1)
        await act(async () => firstWrite.resolve())
      }
      await waitFor(() => expect(mockUpdateWorkspaceSourceSelection).toHaveBeenLastCalledWith("workspace-1", [], options))
      expect(persisted).toEqual([])
      expect(layout).not.toHaveBeenCalled()
    } finally {
      Reflect.deleteProperty(tldwClient, "getWorkspace")
      Reflect.deleteProperty(tldwClient, "applyWorkspaceSourceLayout")
      firstWrite.resolve()
    }
  })

  it("saves the server source ID matched by media during workspace bootstrap", async () => {
    testState.sources = [{
      id: "local-11", mediaId: 77, title: "Selected paper", type: "pdf",
      status: "ready", addedAt: new Date("2026-05-23T12:00:00Z")
    }]
    testState.selectedSourceIds = ["local-11"]
    mockGetWorkspaceSources.mockResolvedValue([
      { id: "server-22", media_id: 77, selected: false },
      { id: "server-old", media_id: 88, selected: true }
    ])

    render(<ResearchWorkspace />)

    await waitFor(() => expect(mockUpdateWorkspaceSourceSelection).toHaveBeenCalled())
    expect(mockUpdateWorkspaceSourceSelection).toHaveBeenCalledExactlyOnceWith("workspace-1", ["server-22"])
    expect(mockAddWorkspaceSource).not.toHaveBeenCalled()
    expect(testState.selectedSourceIds).toEqual(["local-11"])
  })

  it("persists the canonical local source selection during server bootstrap", async () => {
    testState.sources = [
      {
        id: "source-unselected",
        mediaId: 111,
        title: "Unselected Source",
        type: "pdf",
        status: "ready",
        addedAt: new Date("2026-05-23T12:00:00.000Z")
      },
      {
        id: "source-selected",
        mediaId: 222,
        title: "Selected Source",
        type: "website",
        status: "ready",
        addedAt: new Date("2026-05-23T12:01:00.000Z")
      }
    ]
    testState.selectedSourceIds = ["source-selected"]

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(mockUpdateWorkspaceSourceSelection).toHaveBeenCalledWith(
        "workspace-1",
        ["source-selected"]
      )
    })

    expect(mockAddWorkspaceSource).toHaveBeenNthCalledWith(1, "workspace-1", {
      id: "source-unselected",
      media_id: 111,
      title: "Unselected Source",
      source_type: "pdf",
      url: null,
      position: 0,
      selected: false
    })
    expect(mockAddWorkspaceSource).toHaveBeenNthCalledWith(2, "workspace-1", {
      id: "source-selected",
      media_id: 222,
      title: "Selected Source",
      source_type: "website",
      url: null,
      position: 1,
      selected: true
    })
    expect(mockUpdateWorkspaceSourceSelection).toHaveBeenCalledWith(
      "workspace-1",
      ["source-selected"]
    )
    expect(mockUpsertWorkspace.mock.invocationCallOrder[0]).toBeLessThan(
      mockUpdateWorkspaceSourceSelection.mock.invocationCallOrder[0]
    )
  })

  it("refreshes grounded-answer readiness after source selection is saved", async () => {
    const selectionWrite = createDeferred<void>()
    let selectionSaved = false
    testState.sources = [
      {
        id: "source-ready",
        mediaId: 404,
        title: "Ready source",
        type: "pdf",
        status: "ready",
        addedAt: new Date("2026-05-23T12:00:00.000Z")
      }
    ]
    testState.selectedSourceIds = ["source-ready"]
    mockUpdateWorkspaceSourceSelection.mockImplementation(async () => {
      await selectionWrite.promise
      selectionSaved = true
    })
    mockGetWorkspaceCapabilities.mockImplementation(async () =>
      makeCapabilitiesPayload({
        allowed_actions: {
          ask_grounded_questions: selectionSaved
            ? { allowed: true, reason_code: null }
            : { allowed: false, reason_code: "no_queryable_sources" }
        }
      })
    )

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(mockUpdateWorkspaceSourceSelection).toHaveBeenCalledWith(
        "workspace-1",
        ["source-ready"]
      )
      expect(
        mockChatPaneProps.at(-1)?.workspaceCapabilities?.allowed_actions
          .ask_grounded_questions.allowed
      ).toBe(false)
    })
    selectionWrite.resolve()

    await waitFor(() => {
      expect(
        mockChatPaneProps.at(-1)?.workspaceCapabilities?.allowed_actions
          .ask_grounded_questions.allowed
      ).toBe(true)
    })
  })

  it("keeps the latest source selection when a previous write is still pending", async () => {
    const firstWrite = createDeferred<void>()
    let savedSelection: string[] = []
    testState.sources = [
      {
        id: "source-ready",
        mediaId: 404,
        title: "Ready source",
        type: "pdf",
        status: "ready",
        addedAt: new Date("2026-05-23T12:00:00.000Z")
      }
    ]
    testState.selectedSourceIds = ["source-ready"]
    mockGetWorkspaceSources.mockImplementation(async () => [
      { id: "source-ready", media_id: 404, selected: savedSelection.includes("source-ready") }
    ])
    mockUpdateWorkspaceSourceSelection.mockImplementation(async (_workspaceId, selected: string[]) => {
      if (selected.length > 0) await firstWrite.promise
      savedSelection = selected
    })

    const { rerender } = render(<ResearchWorkspace />)
    await waitFor(() => {
      expect(mockUpdateWorkspaceSourceSelection).toHaveBeenCalledWith(
        "workspace-1",
        ["source-ready"]
      )
    })

    await act(async () => {
      testState.selectedSourceIds = []
      rerender(<ResearchWorkspace />)
    })
    await act(async () => {
      firstWrite.resolve()
    })

    await waitFor(() => {
      expect(mockUpdateWorkspaceSourceSelection).toHaveBeenLastCalledWith("workspace-1", [])
    })
    expect(savedSelection).toEqual([])
  })

  it("keeps source status projection closed when server bootstrap fails", async () => {
    mockUpsertWorkspace.mockRejectedValueOnce(new Error("database locked"))

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(
        mockStatusBarProps.some((props) => {
          const status = props.workspaceContextStatus as
            | { label?: string; detail?: string; severity?: string }
            | null
            | undefined
          return (
            status?.label === "Workspace degraded" &&
            status.detail === "Workspace server sync unavailable" &&
            status.severity === "warning"
          )
        })
      ).toBe(true)
    })

    expect(mockGetWorkspaceSources).not.toHaveBeenCalled()
    expect(mockGetWorkspaceSourcesStatus).not.toHaveBeenCalled()
    expect(mockGetWorkspaceCapabilities).not.toHaveBeenCalled()
    expect(screen.queryByTestId("workspace-trust-panel")).not.toBeInTheDocument()
    expect(screen.queryByText("database locked")).not.toBeInTheDocument()
  })

  it("ignores source status projection responses for a previous workspace", async () => {
    testState.sources = [{ id: "source-ready", mediaId: 201, title: "Source", type: "pdf", addedAt: new Date() }]
    mockGetWorkspaceSourcesStatus.mockResolvedValueOnce(
      makeStatusPayload({
        workspace_id: "workspace-other",
        sources: [
          makeStatusSource({
            workspace_id: "workspace-other",
            media_id: 201,
            progress_message: "Wrong workspace"
          })
        ]
      })
    )
    mockGetWorkspaceCapabilities.mockResolvedValueOnce(
      makeCapabilitiesPayload({ workspace_id: "workspace-other" })
    )

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledWith("workspace-1")
      expect(mockGetWorkspaceCapabilities).toHaveBeenCalledWith("workspace-1")
    })

    expect(testState.setSourceStatusById).not.toHaveBeenCalled()
  })

  it("fails closed for unknown lifecycle states and ignores nullable media ids", async () => {
    testState.sources = [
      { id: "source-null-media", mediaId: 301, title: "Missing", type: "pdf", addedAt: new Date() },
      { id: "source-unknown-state", mediaId: 302, title: "Unknown", type: "pdf", addedAt: new Date() }
    ]
    mockGetWorkspaceSourcesStatus.mockResolvedValueOnce(
      makeStatusPayload({
        sources: [
          makeStatusSource({
            id: "source-null-media",
            media_id: null,
            progress_message: "No media id"
          }),
          makeStatusSource({
            id: "source-unknown-state",
            media_id: 302,
            state: "unknown",
            status_reason: "unrecognized_lifecycle_state",
            progress_message: null
          })
        ],
        summary: {
          total: 2,
          selected: 2,
          queryable: 0,
          partially_queryable: 0,
          processing: 0,
          failed: 1,
          missing: 0
        }
      })
    )
    mockGetWorkspaceCapabilities.mockResolvedValueOnce(makeCapabilitiesPayload())

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(testState.setSourceStatusById).toHaveBeenCalledWith(
        "source-unknown-state",
        "error",
        "unrecognized_lifecycle_state",
        expect.objectContaining({
          text_extracted: true,
          vector_ready: true
        }),
        expect.objectContaining({
          lifecycleState: "unknown",
          statusReason: "unrecognized_lifecycle_state",
          sourceOfTruth: "workspace-status-projection",
          stale: false,
          retryEligible: false
        })
      )
    })
    expect(testState.setSourceStatusById).toHaveBeenCalledTimes(1)
  })

  it("does not start overlapping source status projection polls", async () => {
    vi.useFakeTimers()
    try {
      const statusDeferred = createDeferred<ReturnType<typeof makeStatusPayload>>()
      const capabilitiesDeferred =
        createDeferred<ReturnType<typeof makeCapabilitiesPayload>>()
      mockGetWorkspaceSourcesStatus.mockReturnValueOnce(statusDeferred.promise)
      mockGetWorkspaceCapabilities.mockReturnValueOnce(
        capabilitiesDeferred.promise
      )

      render(<ResearchWorkspace />)

      await act(async () => {
        await Promise.resolve()
        await Promise.resolve()
      })
      expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(1)
      expect(mockGetWorkspaceCapabilities).toHaveBeenCalledTimes(1)

      await act(async () => {
        vi.advanceTimersByTime(5000)
        await Promise.resolve()
      })

      expect(mockGetWorkspaceSourcesStatus).toHaveBeenCalledTimes(1)
      expect(mockGetWorkspaceCapabilities).toHaveBeenCalledTimes(1)

      statusDeferred.resolve(makeStatusPayload())
      capabilitiesDeferred.resolve(makeCapabilitiesPayload())
      await act(async () => {
        await Promise.resolve()
        await Promise.resolve()
      })
    } finally {
      vi.useRealTimers()
    }
  })

  it("promotes processing sources to ready when polling detects completed vector-ready content", async () => {
    testState.sources = [
      {
        id: "source-processing",
        mediaId: 808,
        title: "Queued Source",
        type: "pdf",
        status: "processing",
        addedAt: new Date("2026-02-18T12:00:00.000Z")
      }
    ]
    mockGetMediaDetails.mockResolvedValue({
      content: {
        text: "Processed transcript text"
      },
      vector_processing_status: "completed"
    })

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(mockGetMediaDetails).toHaveBeenCalledWith(
        808,
        expect.objectContaining({
          include_content: true
        })
      )
      expect(testState.setSourceStatusById).toHaveBeenCalledWith(
        "source-processing",
        "ready"
      )
    })
  })

  it("promotes processing sources to ready when a later vector status indicates completion", async () => {
    testState.sources = [
      {
        id: "source-processing",
        mediaId: 808,
        title: "Queued Source",
        type: "pdf",
        status: "processing",
        addedAt: new Date("2026-02-18T12:00:00.000Z")
      }
    ]
    mockGetMediaDetails.mockResolvedValue({
      vector_processing: "pending",
      processing: {
        vector_processing_status: "completed"
      }
    })

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(mockGetMediaDetails).toHaveBeenCalledWith(
        808,
        expect.objectContaining({
          include_content: true
        })
      )
      expect(testState.setSourceStatusById).toHaveBeenCalledWith(
        "source-processing",
        "ready"
      )
    })
  })

  it("shows an activity rail when sources are processing or outputs are generating", () => {
    testState.sources = [
      {
        id: "source-processing",
        mediaId: 808,
        title: "Queued Source",
        type: "pdf",
        status: "processing",
        addedAt: new Date("2026-02-18T12:00:00.000Z")
      }
    ]
    testState.isGeneratingOutput = true
    testState.generatingOutputType = "summary"

    render(<ResearchWorkspace />)

    const rail = screen.getByTestId("workspace-statusbar-activity")
    expect(rail).toBeInTheDocument()
    expect(rail).toHaveTextContent("Processing 1 source")
    expect(rail).toHaveTextContent("Generating summary")
  })

  it("marks processing sources as error after repeated non-transient polling failures", async () => {
    const statusDeferred =
      createDeferred<ReturnType<typeof makeStatusPayload>>()
    const capabilitiesDeferred =
      createDeferred<ReturnType<typeof makeCapabilitiesPayload>>()
    mockGetWorkspaceSourcesStatus.mockReturnValueOnce(statusDeferred.promise)
    mockGetWorkspaceCapabilities.mockReturnValueOnce(
      capabilitiesDeferred.promise
    )
    testState.sources = [
      {
        id: "source-processing-error",
        mediaId: 909,
        title: "Broken Source",
        type: "video",
        status: "processing",
        addedAt: new Date("2026-02-18T12:30:00.000Z")
      }
    ]

    const error = new Error("Malformed metadata") as Error & { status?: number }
    error.status = 400
    mockGetMediaDetails.mockRejectedValue(error)

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(mockGetMediaDetails).toHaveBeenCalledTimes(1)
    })
    expect(testState.setSourceStatusById).not.toHaveBeenCalled()

    statusDeferred.resolve(makeStatusPayload())
    capabilitiesDeferred.resolve(makeCapabilitiesPayload())
    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })

    await waitFor(() => {
      expect(mockGetMediaDetails).toHaveBeenCalledTimes(2)
      expect(testState.setSourceStatusById).toHaveBeenCalledWith(
        "source-processing-error",
        "error",
        "Malformed metadata"
      )
    })
  })
})
