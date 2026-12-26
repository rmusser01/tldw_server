import type { GeneratedArtifact } from "@/types/workspace"
import { bindWorkspaceArtifactOrigin } from "@/store/workspace-artifact-codec"
import {
  act,
  fireEvent,
  render as renderUI,
  screen,
  waitFor,
  within
} from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { ResearchWorkspace } from "../index"

// Match the router context provided by both deployed shells.
const render = (ui: Parameters<typeof renderUI>[0]) =>
  renderUI(ui, {
    wrapper: ({ children }) => <MemoryRouter>{children}</MemoryRouter>
  })
import { RESEARCH_WORKSPACE_LAST_MOBILE_TAB_STORAGE_KEY } from "../research-workspace-route-state"
import {
  WEB_CLIPPER_PENDING_AGENT_TASK_STORAGE_KEY,
  writePendingWebClipAgentTaskRequest
} from "@/services/web-clipper/agent-task-handoff"

vi.mock("@/services/service-prompts", async original => ({
  ...(await original<typeof import("@/services/service-prompts")>()),
  loadServicePromptSnapshot: mockLoadArtifactScope,
}))
vi.mock("@/services/workspace-artifact-persistence", async original => ({
  WORKSPACE_ARTIFACT_SAVE_TIMEOUT_MS: (await original<typeof import("@/services/workspace-artifact-persistence")>()).WORKSPACE_ARTIFACT_SAVE_TIMEOUT_MS,
  persistWorkspaceArtifact: mockArtifactSave, hasCanonicalArtifactWorkspace: () => false
}))

const ONBOARDING_KEY = "tldw:research-workspace:onboarding-dismissed:v1"
const {
  onboardingStorageState,
  mockWorkspaceStorageGetItem,
  mockWorkspaceStorageSetItem,
  mockGetResearchWorkspaceCapabilities,
  mockGetResearchBundle,
  mockArtifactSave,
  mockLoadArtifactScope,
  mockFlushArtifactPersistence,
  mockChatPaneProps,
  mockStudioPaneProps,
  mockWorkspaceHeaderProps
} = vi.hoisted(() => ({
  onboardingStorageState: {
    value: undefined as string | undefined
  },
  mockWorkspaceStorageGetItem: vi.fn(async (_key: string) => null as string | null),
  mockWorkspaceStorageSetItem: vi.fn(async (_key: string, _value: string) => undefined),
  mockGetResearchWorkspaceCapabilities: vi.fn(async () => ({
    status: "degraded",
    ttl_seconds: 30,
    timestamp: "2026-05-13T00:00:00.000Z",
    capabilities: {
      chat: {
        status: "degraded",
        mode: "warn",
        dependencies: ["llm"],
        reason_code: "llm_health_degraded"
      }
    }
  })),
  mockGetResearchBundle: vi.fn(),
  mockFlushArtifactPersistence: vi.fn(async () => {}),
  mockArtifactSave: vi.fn(async (artifact: GeneratedArtifact) => ({ ...artifact, workspaceArtifactId: artifact.id, workspaceArtifactVersion: 1 })),
  mockLoadArtifactScope: vi.fn(async (_ids: unknown, options?: { signal?: AbortSignal }) => {
    const signal = options?.signal ?? new AbortController().signal
    return { scopeKey: "server:alice", requestScope: { config: { serverUrl: "https://owned.test" }, userId: "alice" },
      scopeSignal: signal, scopeInvalidatedSignal: signal, release: vi.fn() }
  }),
  mockChatPaneProps: [] as any[],
  mockStudioPaneProps: [] as any[],
  mockWorkspaceHeaderProps: [] as any[]
}))
const chromeStorageState = vi.hoisted(() => new Map<string, unknown>())
const chromeStorageSessionGetMock = vi.hoisted(() =>
  vi.fn((key: string, callback?: (items: Record<string, unknown>) => void) => {
    const result = chromeStorageState.has(key)
      ? { [key]: chromeStorageState.get(key) }
      : {}
    callback?.(result)
    return Promise.resolve(result)
  })
)
const chromeStorageSessionSetMock = vi.hoisted(() =>
  vi.fn((items: Record<string, unknown>, callback?: () => void) => {
    for (const [key, value] of Object.entries(items)) {
      chromeStorageState.set(key, value)
    }
    callback?.()
    return Promise.resolve()
  })
)
const chromeStorageSessionRemoveMock = vi.hoisted(() =>
  vi.fn((key: string, callback?: () => void) => {
    chromeStorageState.delete(key)
    callback?.()
    return Promise.resolve()
  })
)

const mockMessageApi = {
  open: vi.fn(),
  warning: vi.fn(),
  success: vi.fn(),
  destroy: vi.fn()
}

const testState = {
  migrated: false,
  updateArtifactStatus: vi.fn(),
  importing: false,
  storeHydrated: true,
  leftPaneCollapsed: false,
  rightPaneCollapsed: false,
  workspaceId: "workspace-1",
  workspaceTag: "",
  initializeWorkspace: vi.fn(),
  createNewWorkspace: vi.fn(),
  switchWorkspace: vi.fn(),
  addSources: vi.fn(),
  setSelectedSourceIds: vi.fn(),
  captureToCurrentNote: vi.fn(),
  clearCurrentNote: vi.fn(),
  loadNote: vi.fn(),
  addArtifact: vi.fn(),
  selectedSourceIds: [] as string[],
  generatedArtifacts: [] as Array<{ id: string }>,
  setLeftPaneCollapsed: vi.fn(),
  setRightPaneCollapsed: vi.fn(),
  sources: [] as Array<{
    id: string
    mediaId: number
    title: string
    type: "pdf" | "video" | "audio" | "website" | "document" | "text"
    addedAt: Date
  }>,
  currentNote: {
    title: "",
    content: "",
    keywords: [] as string[],
    isDirty: false
  },
  workspaceChatSessions: {} as Record<string, { messages: any[] }>,
  focusSourceById: vi.fn(() => true),
  focusChatMessageById: vi.fn(() => true),
  focusWorkspaceNote: vi.fn(),
  setSourceStatusByMediaId: vi.fn()
}

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string
          },
      interpolation?: Record<string, unknown>
    ) => {
      const renderValue = (value: string) =>
        value.replace(/\{\{(\w+)\}\}/g, (_match, token) =>
          String(interpolation?.[token] ?? "")
        )
      if (typeof defaultValueOrOptions === "string") {
        return renderValue(defaultValueOrOptions)
      }
      if (defaultValueOrOptions?.defaultValue) {
        return renderValue(defaultValueOrOptions.defaultValue)
      }
      return key
    }
  })
}))

const setViewportWidth = (width: number) => {
  vi.stubGlobal("innerWidth", width)
  vi.stubGlobal("matchMedia", (query: string) => {
    const minimum = query.match(/min-width:\s*(\d+)px/)
    const maximum = query.match(/max-width:\s*(\d+)px/)
    return {
      matches: Boolean(minimum || maximum) &&
        (!minimum || width >= Number(minimum[1])) &&
        (!maximum || width <= Number(maximum[1])),
      media: query,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    }
  })
}

vi.mock("@/store/workspace", () => {
  const useWorkspaceStore = (selector: (state: typeof testState) => unknown) =>
    selector(testState)
  useWorkspaceStore.getState = () => testState
  useWorkspaceStore.subscribe = vi.fn(() => () => {})

  return {
    useWorkspaceStore,
    hasResearchWorkspaceMigrationTombstone: () => testState.migrated,
    flushWorkspacePersistence: mockFlushArtifactPersistence,
    createWorkspaceStorage: () => ({
      getItem: (key: string) => {
        mockWorkspaceStorageGetItem.mockImplementationOnce(async (requestedKey: string) =>
          requestedKey === ONBOARDING_KEY ? onboardingStorageState.value ?? null : null
        )
        return mockWorkspaceStorageGetItem(key)
      },
      setItem: (key: string, value: string) => {
        if (key === ONBOARDING_KEY) {
          onboardingStorageState.value = value
        }
        return mockWorkspaceStorageSetItem(key, value)
      },
      removeItem: vi.fn()
    })
  }
})

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getMediaDetails: vi.fn().mockResolvedValue({}),
    getResearchBundle: mockGetResearchBundle,
    getResearchWorkspaceCapabilities: mockGetResearchWorkspaceCapabilities
  }
}))

vi.mock("@/utils/use-research-workspace-prefill", () => ({
  useResearchWorkspacePrefill: () => ({
    attached: 0,
    pending: testState.importing ? 1 : 0,
    failed: 0,
    importing: testState.importing,
    error: null,
    retry: vi.fn(),
  }),
}))

vi.mock("../WorkspaceHeader", () => ({
  WorkspaceHeader: (props: any) => {
    mockWorkspaceHeaderProps.push(props)
    return <div data-testid="workspace-header" />
  }
}))

vi.mock("../SourcesPane", () => ({
  SourcesPane: () => <div data-testid="workspace-sources-pane">Sources</div>
}))

vi.mock("../ChatPane", () => ({
  ChatPane: (props: any) => {
    mockChatPaneProps.push(props)
    return <div data-testid="workspace-chat-pane">Chat</div>
  }
}))

vi.mock("../StudioPane", () => ({
  StudioPane: (props: { onRequestSources?: () => void }) => {
    mockStudioPaneProps.push(props)
    return (
      <div data-testid="workspace-studio-pane">
        Studio
        <button type="button" onClick={props.onRequestSources}>
          Open Sources tab
        </button>
      </div>
    )
  }
}))

vi.mock("../WorkspaceStatusBar", () => ({
  WorkspaceStatusBar: (props: any) => (
    <div
      data-testid="workspace-status-bar"
      data-compact={String(Boolean(props.compact))}
      aria-label={props["aria-label"]}
    />
  )
}))

vi.mock("antd", () => ({
  Drawer: ({ placement, mask, open, children }: any) => (
    <div
      data-testid={`workspace-drawer-${placement}`}
      data-mask={String(mask)}
      data-open={String(open)}
    >
      {children}
    </div>
  ),
  Tabs: ({ activeKey, items, onChange }: any) => (
    <div data-testid="workspace-mobile-tabs" data-active-key={String(activeKey)}>
      {Array.isArray(items)
        ? items.map((item: any) => (
            <div key={item.key} data-testid={`tab-label-wrapper-${item.key}`}>
              <button
                type="button"
                data-testid={`tab-label-${item.key}`}
                onClick={() => onChange?.(item.key)}
              >
                {item.label}
              </button>
            </div>
          ))
        : null}
      {Array.isArray(items)
        ? items
            .filter((item: any) => item.key === activeKey)
            .map((item: any) => (
              <div key={item.key} data-testid={`tab-${item.key}`}>
                {item.children}
              </div>
            ))
        : null}
    </div>
  ),
  Modal: ({ open, children, title }: any) =>
    open ? <div aria-label={String(title)}>{children}</div> : null,
  Button: ({ children, ...props }: any) => <button {...props}>{children}</button>,
  Input: (props: any) => <input {...props} />,
  Empty: ({ description }: any) => <div>{description}</div>,
  Skeleton: {
    Button: (props: any) => <div {...props} />
  },
  message: {
    useMessage: () => [
      mockMessageApi,
      <div key="message-context" data-testid="workspace-message-context" />
    ]
  }
}))

describe("ResearchWorkspace Stage 2 drawer responsiveness", () => {
  afterEach(() => vi.unstubAllGlobals())

  beforeEach(() => {
    vi.clearAllMocks()
    testState.migrated = false
    testState.updateArtifactStatus = vi.fn((id, _status, updates) => {
      testState.generatedArtifacts = testState.generatedArtifacts.map(artifact => artifact.id === id ? { ...artifact, ...updates } : artifact)
    })
    onboardingStorageState.value = "1"
    setViewportWidth(1024)
    testState.importing = false
    testState.storeHydrated = true
    testState.leftPaneCollapsed = false
    testState.rightPaneCollapsed = false
    testState.workspaceId = "workspace-1"
    testState.workspaceTag = ""
    testState.selectedSourceIds = []
    testState.generatedArtifacts = []
    testState.setSourceStatusByMediaId = vi.fn()
    testState.createNewWorkspace = vi.fn()
    testState.switchWorkspace = vi.fn((workspaceId: string) => {
      testState.workspaceId = workspaceId
    })
    testState.clearCurrentNote = vi.fn()
    testState.loadNote = vi.fn()
    testState.addArtifact = vi.fn((payload) => {
      const artifact = { ...payload, id: "imported-draft", createdAt: new Date() }
      testState.generatedArtifacts = [artifact, ...testState.generatedArtifacts]
      return artifact
    })
    mockGetResearchWorkspaceCapabilities.mockClear()
    mockGetResearchBundle.mockReset()
    mockChatPaneProps.length = 0
    mockStudioPaneProps.length = 0
    mockWorkspaceHeaderProps.length = 0
    chromeStorageState.clear()
    vi.stubGlobal("chrome", {
      storage: {
        onChanged: {
          addListener: vi.fn(),
          removeListener: vi.fn()
        },
        local: {
          get: chromeStorageSessionGetMock,
          set: chromeStorageSessionSetMock,
          remove: chromeStorageSessionRemoveMock
        },
        sync: {
          get: chromeStorageSessionGetMock,
          set: chromeStorageSessionSetMock,
          remove: chromeStorageSessionRemoveMock
        },
        session: {
          get: chromeStorageSessionGetMock,
          set: chromeStorageSessionSetMock,
          remove: chromeStorageSessionRemoveMock
        }
      }
    })
    window.localStorage.removeItem(RESEARCH_WORKSPACE_LAST_MOBILE_TAB_STORAGE_KEY)
    window.localStorage.removeItem(WEB_CLIPPER_PENDING_AGENT_TASK_STORAGE_KEY)
    window.sessionStorage.removeItem(WEB_CLIPPER_PENDING_AGENT_TASK_STORAGE_KEY)
    window.history.replaceState(null, "", "/research-workspace")
  })

  const createCompletedDeepResearchBundle = () => ({
    question: "Which intervention gaps remain?",
    report_markdown: "# Deep Report\n\nThe evidence supports follow-up work.",
    claims: [
      {
        text: "Claim one",
        citations: [{ source_id: "src_1", title: "Paper A" }]
      }
    ],
    source_inventory: [{ source_id: "src_1", title: "Paper A" }],
    verification_summary: {
      supported_claim_count: 1,
      unsupported_claim_count: 0
    },
    source_trust: [{ source_id: "src_1", snapshot_policy: "full_artifact" }]
  })

  it.each([768, 1023])("uses masked tablet drawers at %ipx (ADR-145)", (width) => {
    setViewportWidth(width)
    render(<ResearchWorkspace />)

    expect(screen.queryByTestId("workspace-mobile-tabs")).not.toBeInTheDocument()
    act(() => mockWorkspaceHeaderProps.at(-1)?.onToggleLeftPane())
    expect(screen.getByTestId("workspace-drawer-left")).toHaveAttribute("data-open", "true")
    expect(screen.getByTestId("workspace-drawer-left")).toHaveAttribute(
      "data-mask",
      "true"
    )
    expect(screen.getByTestId("workspace-drawer-right")).toHaveAttribute(
      "data-mask",
      "true"
    )
  })

  it("loads capability health and passes it to Chat and Studio panes", async () => {
    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(mockGetResearchWorkspaceCapabilities).toHaveBeenCalledTimes(1)
      expect(
        mockChatPaneProps.at(-1)?.researchWorkspaceCapabilities?.capabilities.chat
      ).toMatchObject({
        status: "degraded",
        mode: "warn",
        reason_code: "llm_health_degraded"
      })
      expect(
        mockStudioPaneProps.at(-1)?.researchWorkspaceCapabilities?.capabilities.chat
      ).toMatchObject({
        status: "degraded",
        mode: "warn",
        reason_code: "llm_health_degraded"
      })
      expect(
        typeof mockStudioPaneProps.at(-1)?.onRefreshResearchWorkspaceCapabilities
      ).toBe("function")
    })
  })

  it("opens the agent task handoff from the Chat pane entrypoint", async () => {
    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(typeof mockChatPaneProps.at(-1)?.onStartWorkspaceTask).toBe(
        "function"
      )
    })

    const prefill = {
      title: "Investigate chat thread",
      description: "Use the selected sources.",
      metadata: {
        entrypoint: "chat"
      }
    }

    act(() => {
      mockChatPaneProps.at(-1)?.onStartWorkspaceTask(prefill)
    })

    await waitFor(() => {
      expect(
        mockWorkspaceHeaderProps.at(-1)?.agentTaskHandoffOpenSignal
      ).toBeGreaterThan(0)
    })
    expect(mockWorkspaceHeaderProps.at(-1)?.agentTaskPrefill).toBe(prefill)
  })

  it("opens the agent task handoff from the Studio pane entrypoint", async () => {
    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(typeof mockStudioPaneProps.at(-1)?.onStartWorkspaceTask).toBe(
        "function"
      )
    })

    const prefill = {
      title: "Continue Studio work",
      description: "Use generated outputs.",
      metadata: {
        entrypoint: "studio"
      }
    }

    act(() => {
      mockStudioPaneProps.at(-1)?.onStartWorkspaceTask(prefill)
    })

    await waitFor(() => {
      expect(
        mockWorkspaceHeaderProps.at(-1)?.agentTaskHandoffOpenSignal
      ).toBeGreaterThan(0)
    })
    expect(mockWorkspaceHeaderProps.at(-1)?.agentTaskPrefill).toBe(prefill)
  })

  it("renders mobile tab count badges with AA-safe token classes", () => {
    setViewportWidth(767)
    testState.selectedSourceIds = ["source-1", "source-2"]
    testState.generatedArtifacts = [
      { id: "artifact-1" },
      { id: "artifact-2" },
      { id: "artifact-3" }
    ]

    render(<ResearchWorkspace />)

    const sourcesLabel = screen.getByTestId("tab-label-sources")
    const studioLabel = screen.getByTestId("tab-label-studio")
    const sourceCountBadge = within(sourcesLabel).getByText("2", {
      selector: "span"
    })
    const studioCountBadge = within(studioLabel).getByText("3", {
      selector: "span"
    })

    expect(sourcesLabel).toContainElement(sourceCountBadge)
    expect(studioLabel).toContainElement(studioCountBadge)
    expect(sourceCountBadge).toHaveClass("bg-surface2", "text-text")
    expect(studioCountBadge).toHaveClass("bg-surface2", "text-text")
  })

  it("omits bottom WorkspaceStatusBar on mobile in favor of the sticky 48px bottom tab bar (ADR-145)", () => {
    setViewportWidth(767)

    render(<ResearchWorkspace />)

    expect(screen.queryByTestId("workspace-status-bar")).not.toBeInTheDocument()
    expect(screen.getByTestId("workspace-mobile-tabs")).toHaveAttribute("role", "tablist")
  })

  it("starts mobile workspace controls closed while keeping tabs and status outside", () => {
    setViewportWidth(767)
    testState.importing = true
    render(<ResearchWorkspace />)
    const controls = screen.getByText("Workspace controls").closest("details")
    expect(controls).not.toHaveAttribute("open")
    expect(controls).toContainElement(screen.getByTestId("workspace-header"))
    expect(controls).not.toContainElement(screen.getByTestId("workspace-mobile-tabs"))
    const status = screen.getByText(/Knowledge evidence:/).closest<HTMLElement>('[role="status"]')
    expect(status).toBeVisible()
    expect(controls).not.toContainElement(status)
  })

  it("opens the captured Note draft in mobile Studio and requests content focus", async () => {
    setViewportWidth(767)
    render(<ResearchWorkspace />)
    await waitFor(() => expect(mockChatPaneProps.at(-1)?.onOpenNoteDraft).toBeTypeOf("function"))
    act(() => mockChatPaneProps.at(-1)?.onOpenNoteDraft())
    expect(screen.getByTestId("workspace-mobile-tabs")).toHaveAttribute("data-active-key", "studio")
    await waitFor(() => expect(testState.focusWorkspaceNote).toHaveBeenCalledWith("content"))
  })

  it("opens Studio from the mobile ?tab=studio route state", () => {
    setViewportWidth(767)
    window.history.replaceState(null, "", "/research-workspace?tab=studio")

    render(<ResearchWorkspace />)

    expect(screen.getByTestId("workspace-mobile-tabs")).toHaveAttribute(
      "data-active-key",
      "studio"
    )
    expect(screen.getByTestId("workspace-studio-pane")).toBeInTheDocument()
    expect(screen.queryByTestId("workspace-chat-pane")).not.toBeInTheDocument()
  })

  const discussion = {
    artifactId: "artifact-1",
    artifactType: "summary",
    title: "Research summary",
    content: "Workspace one findings"
  }

  it.each([
    { ...discussion, content: "  " },
    { ...discussion, content: null },
    { ...discussion, artifactType: null },
    { ...discussion, title: null }
  ])("keeps Studio open for an invalid discussion %j", (detail) => {
    setViewportWidth(767)
    window.history.replaceState(null, "", "/research-workspace?tab=studio")
    render(<ResearchWorkspace />)

    fireEvent(window, new CustomEvent("research-workspace:discuss-artifact", { detail }))

    expect(screen.getByTestId("workspace-mobile-tabs")).toHaveAttribute("data-active-key", "studio")
    expect(screen.queryByTestId("workspace-chat-pane")).not.toBeInTheDocument()
  })

  it("discards a pending Studio discussion when switching workspaces", () => {
    setViewportWidth(767)
    window.history.replaceState(null, "", "/research-workspace?tab=studio")
    const { rerender } = render(<ResearchWorkspace />)

    fireEvent(window, new CustomEvent("research-workspace:discuss-artifact", { detail: discussion }))
    expect(screen.getByTestId("workspace-mobile-tabs")).toHaveAttribute("data-active-key", "chat")
    expect(mockChatPaneProps.at(-1)?.discussion).toEqual(discussion)

    // Chat has mounted but has not acknowledged the discussion yet.
    for (const workspaceId of ["workspace-2", "workspace-1"]) {
      mockChatPaneProps.length = 0
      testState.workspaceId = workspaceId
      rerender(<ResearchWorkspace />)
      expect(mockChatPaneProps.length).toBeGreaterThan(0)
      for (const props of mockChatPaneProps) expect(props.discussion).toBeNull()
    }
  })

  it("opens Studio from HashRouter mobile ?tab=studio route state", () => {
    setViewportWidth(767)
    window.history.replaceState(
      null,
      "",
      "/options.html#/research-workspace?tab=studio"
    )

    render(<ResearchWorkspace />)

    expect(screen.getByTestId("workspace-mobile-tabs")).toHaveAttribute(
      "data-active-key",
      "studio"
    )
    expect(screen.getByTestId("workspace-studio-pane")).toBeInTheDocument()
    expect(screen.queryByTestId("workspace-chat-pane")).not.toBeInTheDocument()
  })

  it("falls back to Chat for invalid mobile tab route state", () => {
    setViewportWidth(767)
    window.history.replaceState(null, "", "/research-workspace?tab=banana")

    render(<ResearchWorkspace />)

    expect(screen.getByTestId("workspace-mobile-tabs")).toHaveAttribute(
      "data-active-key",
      "chat"
    )
    expect(screen.getByTestId("workspace-chat-pane")).toBeInTheDocument()
    expect(screen.queryByTestId("workspace-studio-pane")).not.toBeInTheDocument()
  })

  it("opens the persisted mobile tab when no URL tab is present", () => {
    setViewportWidth(767)
    window.localStorage.setItem(
      RESEARCH_WORKSPACE_LAST_MOBILE_TAB_STORAGE_KEY,
      "studio"
    )

    render(<ResearchWorkspace />)

    expect(screen.getByTestId("workspace-mobile-tabs")).toHaveAttribute(
      "data-active-key",
      "studio"
    )
    expect(screen.getByTestId("workspace-studio-pane")).toBeInTheDocument()
  })

  it("lets URL tab state override the persisted mobile tab", () => {
    setViewportWidth(767)
    window.localStorage.setItem(
      RESEARCH_WORKSPACE_LAST_MOBILE_TAB_STORAGE_KEY,
      "sources"
    )
    window.history.replaceState(null, "", "/research-workspace?tab=studio")

    render(<ResearchWorkspace />)

    expect(screen.getByTestId("workspace-mobile-tabs")).toHaveAttribute(
      "data-active-key",
      "studio"
    )
    expect(screen.getByTestId("workspace-studio-pane")).toBeInTheDocument()
  })

  it("falls back to Chat when persisted mobile tab state is invalid", () => {
    setViewportWidth(767)
    window.localStorage.setItem(
      RESEARCH_WORKSPACE_LAST_MOBILE_TAB_STORAGE_KEY,
      "banana"
    )

    render(<ResearchWorkspace />)

    expect(screen.getByTestId("workspace-mobile-tabs")).toHaveAttribute(
      "data-active-key",
      "chat"
    )
    expect(screen.getByTestId("workspace-chat-pane")).toBeInTheDocument()
  })

  it("persists mobile tab changes", () => {
    setViewportWidth(767)

    render(<ResearchWorkspace />)

    fireEvent.click(screen.getByTestId("tab-label-studio"))

    expect(screen.getByTestId("workspace-mobile-tabs")).toHaveAttribute(
      "data-active-key",
      "studio"
    )
    expect(window.localStorage.getItem(RESEARCH_WORKSPACE_LAST_MOBILE_TAB_STORAGE_KEY))
      .toBe("studio")
  })

  it("persists later mobile tab changes after initial URL tab state", () => {
    setViewportWidth(767)
    window.localStorage.setItem(
      RESEARCH_WORKSPACE_LAST_MOBILE_TAB_STORAGE_KEY,
      "sources"
    )
    window.history.replaceState(null, "", "/research-workspace?tab=chat")

    render(<ResearchWorkspace />)

    fireEvent.click(screen.getByTestId("tab-label-studio"))

    expect(screen.getByTestId("workspace-mobile-tabs")).toHaveAttribute(
      "data-active-key",
      "studio"
    )
    expect(window.localStorage.getItem(RESEARCH_WORKSPACE_LAST_MOBILE_TAB_STORAGE_KEY))
      .toBe("studio")
  })

  it("keeps shared params while opening the requested mobile tab", () => {
    setViewportWidth(767)
    window.history.replaceState(
      null,
      "",
      "/research-workspace?shared=abc&tab=studio"
    )

    render(<ResearchWorkspace />)

    expect(window.location.search).toBe("?shared=abc&tab=studio")
    expect(screen.getByTestId("workspace-mobile-tabs")).toHaveAttribute(
      "data-active-key",
      "studio"
    )
  })

  it("surfaces matching Deep Research return context and focuses Studio", async () => {
    window.history.replaceState(
      null,
      "",
      "/research-workspace?source_workspace_id=workspace-1&source_artifact_id=gap-artifact&source_artifact_template=corpus_gap_finder&source_artifact_title=Corpus%20Gap%20Finder&research_run_id=research-run-7"
    )

    render(<ResearchWorkspace />)

    const handoff = screen.getByTestId("workspace-deep-research-return-handoff")
    expect(handoff).toHaveTextContent("Deep Research return ready")
    expect(handoff).toHaveTextContent("Corpus Gap Finder")
    expect(handoff).toHaveTextContent("research-run-7")
    await waitFor(() => {
      expect(testState.setRightPaneCollapsed).toHaveBeenCalledWith(false)
    })
    expect(
      screen.getByRole("complementary", { name: "Studio panel" })
    ).toBeInTheDocument()
  })



  it("excludes an unwitnessed source artifact and route hints from newly owned provenance", async () => {
    testState.migrated = true
    const foreign = { id: "foreign-source", type: "data_table" as const, status: "completed" as const,
      title: "FOREIGN_PRIVATE_SOURCE", content: "FOREIGN_PRIVATE_SOURCE", createdAt: new Date(),
      sourceLineage: [{ sourceId: "foreign-source", title: "FOREIGN_PRIVATE_SOURCE" }] }
    bindWorkspaceArtifactOrigin(foreign, "foreign-server:bob", "workspace-1")
    testState.generatedArtifacts = [foreign]
    mockGetResearchBundle.mockResolvedValueOnce(createCompletedDeepResearchBundle())
    window.history.replaceState(null, "", "/research-workspace?source_workspace_id=workspace-1&source_artifact_id=foreign-source&source_artifact_title=FOREIGN_PRIVATE_SOURCE&source_artifact_template=corpus_gap_finder&research_run_id=research-run-7")
    render(<ResearchWorkspace />)
    fireEvent.click(screen.getByRole("button", { name: /import bundle/i }))
    await waitFor(() => expect(mockArtifactSave).toHaveBeenCalledTimes(1))
    expect(JSON.stringify(mockArtifactSave.mock.calls[0][0])).not.toContain("FOREIGN_PRIVATE_SOURCE")
    await waitFor(() => expect(screen.getByTestId("workspace-deep-research-return-handoff")).toHaveTextContent("Bundle imported"))
  })

  it("turns a current bundle timeout into an enabled retry instead of stranded Importing", async () => {
    testState.migrated = true
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] })
    try {
      mockGetResearchBundle.mockImplementationOnce((_id, options) => new Promise((_resolve, reject) => {
        options.signal.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")), { once: true })
      }))
      window.history.replaceState(null, "", "/research-workspace?source_workspace_id=workspace-1&research_run_id=research-run-7")
      render(<ResearchWorkspace />)
      await act(async () => { fireEvent.click(screen.getByRole("button", { name: /import bundle/i })); await Promise.resolve() })
      expect(mockGetResearchBundle).toHaveBeenCalledTimes(1)
      await act(async () => { await vi.advanceTimersByTimeAsync(15000) })
      expect(screen.getByTestId("workspace-deep-research-return-handoff")).toHaveTextContent("within 15 seconds")
      expect(screen.getByRole("button", { name: /import bundle/i })).toBeEnabled()
      expect(mockArtifactSave).not.toHaveBeenCalled()
    } finally { vi.useRealTimers() }
  })


  it.each([false, true])("settles a held persistence flush without late owner publication (retire=%s)", async retire => {
    testState.migrated = true
    let releaseFlush!: () => void
    mockFlushArtifactPersistence.mockImplementationOnce(() => new Promise<void>(resolve => { releaseFlush = resolve }))
    mockGetResearchBundle.mockResolvedValueOnce(createCompletedDeepResearchBundle())
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] })
    try {
      window.history.replaceState(null, "", "/research-workspace?source_workspace_id=workspace-1&research_run_id=research-run-7")
      render(<ResearchWorkspace />)
      await act(async () => { fireEvent.click(screen.getByRole("button", { name: /import bundle/i })); await Promise.resolve() })
      expect(mockFlushArtifactPersistence).toHaveBeenCalledTimes(1)
      if (retire) act(() => window.dispatchEvent(new Event("tldw:auth-principal-changed")))
      await act(async () => { await vi.advanceTimersByTimeAsync(15000) })
      const handoff = screen.getByTestId("workspace-deep-research-return-handoff")
      expect(handoff).toHaveTextContent(retire ? "account or server changed" : "within 15 seconds")
      expect(screen.getByRole("button", { name: /import bundle/i })).toBeEnabled()
      await act(async () => { releaseFlush(); await Promise.resolve() })
      expect(handoff).not.toHaveTextContent("Bundle imported")
      expect(handoff).toHaveTextContent(retire ? "account or server changed" : "within 15 seconds")
    } finally { vi.useRealTimers() }
  })

  it.each(["foreign-account", "serialized-cache"])("does not upload a same-ID %s draft from the import cache", async kind => {
    testState.migrated = true
    const foreign = { id: "foreign-draft", type: "report" as const, status: "completed" as const,
      title: "Foreign report", content: "FOREIGN-PRIVATE-CONTENT", createdAt: new Date(),
      producerMetadata: { producerType: "deep_research_bundle_import", runId: "research-run-7" } }
    bindWorkspaceArtifactOrigin(foreign, "foreign-server:bob", "workspace-1")
    testState.generatedArtifacts = [kind === "serialized-cache" ? JSON.parse(JSON.stringify(foreign)) : foreign]
    mockGetResearchBundle.mockResolvedValueOnce(createCompletedDeepResearchBundle())
    window.history.replaceState(null, "", "/research-workspace?source_workspace_id=workspace-1&research_run_id=research-run-7")
    render(<ResearchWorkspace />)
    fireEvent.click(screen.getByRole("button", { name: /import bundle/i }))
    await waitFor(() => expect(mockArtifactSave).toHaveBeenCalledTimes(1))
    const saved = mockArtifactSave.mock.calls[0][0]
    expect(saved.id).toBe("imported-draft")
    expect(saved.content).not.toContain("FOREIGN-PRIVATE-CONTENT")
    expect(testState.addArtifact).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(screen.getByTestId("workspace-deep-research-return-handoff")).toHaveTextContent("Bundle imported"))
  })

  it.each([false, true])("waits for the canonical acknowledgement and refuses retired publication (retire=%s)", async retire => {
    testState.migrated = true
    let resolveSave!: (value: Awaited<ReturnType<typeof mockArtifactSave>>) => void
    mockArtifactSave.mockImplementationOnce(() => new Promise(resolve => { resolveSave = resolve }))
    mockGetResearchBundle.mockResolvedValueOnce(createCompletedDeepResearchBundle())
    window.history.replaceState(null, "", "/research-workspace?source_workspace_id=workspace-1&research_run_id=research-run-7")
    render(<ResearchWorkspace />)
    fireEvent.click(screen.getByRole("button", { name: /import bundle/i }))
    await waitFor(() => expect(mockArtifactSave).toHaveBeenCalledTimes(1))
    expect(screen.getByTestId("workspace-deep-research-return-handoff")).not.toHaveTextContent("Bundle imported")
    if (retire) act(() => window.dispatchEvent(new Event("tldw:auth-principal-changed")))
    await act(async () => resolveSave({ ...mockArtifactSave.mock.calls[0][0], workspaceArtifactId: "canonical-draft", workspaceArtifactVersion: 1 }))
    if (retire) {
      expect(testState.updateArtifactStatus).not.toHaveBeenCalled()
      expect(screen.getByTestId("workspace-deep-research-return-handoff")).not.toHaveTextContent("Bundle imported")
    } else {
      await waitFor(() => expect(screen.getByTestId("workspace-deep-research-return-handoff")).toHaveTextContent("Bundle imported"))
      expect(testState.updateArtifactStatus).toHaveBeenCalledWith("imported-draft", "completed", expect.objectContaining({ workspaceArtifactVersion: 1 }))
    }
  })

  it("imports a completed Deep Research bundle from the return handoff", async () => {
    testState.generatedArtifacts = [
      {
        id: "gap-artifact",
        type: "data_table",
        title: "Corpus Gap Finder",
        status: "completed",
        templateId: "corpus_gap_finder",
        sourceCoverage: {
          selectedSourceIds: ["source-a", "source-b"],
          usableSources: [
            { sourceId: "source-a", mediaId: 101, title: "Paper A" },
            { sourceId: "source-b", mediaId: 102, title: "Paper B" }
          ],
          skippedSources: [],
          truncatedSources: [],
          minimumUsableSourcesMet: true
        },
        sourceLineage: [
          { sourceId: "source-a", mediaId: 101, title: "Paper A" },
          { sourceId: "source-b", mediaId: 102, title: "Paper B" }
        ],
        createdAt: new Date()
      }
    ] as any[]
    mockGetResearchBundle.mockResolvedValueOnce(createCompletedDeepResearchBundle())
    window.history.replaceState(
      null,
      "",
      "/research-workspace?source_workspace_id=workspace-1&source_artifact_id=gap-artifact&source_artifact_template=corpus_gap_finder&source_artifact_title=Corpus%20Gap%20Finder&research_run_id=research-run-7"
    )

    render(<ResearchWorkspace />)

    fireEvent.click(screen.getByRole("button", { name: /import bundle/i }))

    await waitFor(() => {
      expect(mockGetResearchBundle).toHaveBeenCalledWith("research-run-7")
    })
    expect(testState.addArtifact).toHaveBeenCalledTimes(1)
    const artifactPayload = testState.addArtifact.mock.calls[0]?.[0]
    expect(artifactPayload).toMatchObject({
      type: "report",
      status: "completed",
      title: "Deep Research: Corpus Gap Finder",
      producerMetadata: {
        producerType: "deep_research_bundle_import",
        runId: "research-run-7",
        templateId: "corpus_gap_finder"
      }
    })
    expect(artifactPayload.data.deepResearch.runId).toBe("research-run-7")
    expect(artifactPayload.data.deepResearch.selectedImportedSources).toEqual([
      {
        sourceId: "source-a",
        mediaId: 101,
        title: "Paper A",
        status: "selected"
      },
      {
        sourceId: "source-b",
        mediaId: 102,
        title: "Paper B",
        status: "selected"
      }
    ])
    expect(artifactPayload.sourceCoverage.selectedSourceIds).toEqual([
      "source-a",
      "source-b"
    ])
    expect(
      screen.getByTestId("workspace-deep-research-return-handoff")
    ).toHaveTextContent("Bundle imported")
    expect(
      screen.getByTestId("workspace-deep-research-return-handoff")
    ).toHaveTextContent("2 selected sources")
  })

  it("opens an agent-task handoff from pending web clipper context", async () => {
    await writePendingWebClipAgentTaskRequest({
      id: "handoff-1",
      clipId: "clip-123",
      noteId: "note-123",
      workspaceId: "workspace-1",
      workspaceNoteId: 42,
      pageUrl: "https://example.com/story",
      pageTitle: "Example Story",
      extractPreview: "Alpha body copy",
      hasScreenshot: false,
      createdAt: new Date().toISOString()
    })
    window.history.replaceState(
      null,
      "",
      "/research-workspace?workspace=workspace-1&agent_task_handoff=web_clip"
    )

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(
        mockWorkspaceHeaderProps.at(-1)?.agentTaskHandoffOpenSignal
      ).toBeGreaterThan(0)
    })
    expect(mockWorkspaceHeaderProps.at(-1)?.agentTaskPrefill).toMatchObject({
      title: "Review captured page: Example Story",
      description: expect.stringContaining("URL: https://example.com/story")
    })
    expect(mockWorkspaceHeaderProps.at(-1)?.agentTaskPrefill.description).toContain(
      "Alpha body copy"
    )
    expect(
      chromeStorageState.get(WEB_CLIPPER_PENDING_AGENT_TASK_STORAGE_KEY)
    ).toBeUndefined()
  })

  it("switches to the routed workspace before opening a pending web clipper agent task", async () => {
    testState.workspaceId = "workspace-current"
    testState.switchWorkspace = vi.fn()
    await writePendingWebClipAgentTaskRequest({
      id: "handoff-2",
      clipId: "clip-456",
      noteId: "note-456",
      workspaceId: "workspace-target",
      workspaceNoteId: 84,
      pageUrl: "https://example.com/target",
      pageTitle: "Target Story",
      extractPreview: "Target body copy",
      hasScreenshot: true,
      createdAt: new Date().toISOString()
    })
    window.history.replaceState(
      null,
      "",
      "/research-workspace?workspace=workspace-target&agent_task_handoff=web_clip"
    )

    const { rerender } = render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(testState.switchWorkspace).toHaveBeenCalledWith("workspace-target")
    })
    expect(
      chromeStorageState.get(WEB_CLIPPER_PENDING_AGENT_TASK_STORAGE_KEY)
    ).toBeDefined()

    testState.workspaceId = "workspace-target"
    rerender(<ResearchWorkspace />)

    await waitFor(() => {
      expect(
        mockWorkspaceHeaderProps.at(-1)?.agentTaskHandoffOpenSignal
      ).toBeGreaterThan(0)
    })
    expect(mockWorkspaceHeaderProps.at(-1)?.agentTaskPrefill).toMatchObject({
      title: "Review captured page: Target Story",
      description: expect.stringContaining("URL: https://example.com/target")
    })
    expect(
      chromeStorageState.get(WEB_CLIPPER_PENDING_AGENT_TASK_STORAGE_KEY)
    ).toBeUndefined()
  })

  it("opens a second unique web clipper agent task while the workspace stays mounted", async () => {
    await writePendingWebClipAgentTaskRequest({
      id: "handoff-1",
      clipId: "clip-123",
      noteId: "note-123",
      workspaceId: "workspace-1",
      workspaceNoteId: 42,
      pageUrl: "https://example.com/first",
      pageTitle: "First Story",
      extractPreview: "First body copy",
      hasScreenshot: false,
      createdAt: new Date().toISOString()
    })
    window.history.replaceState(
      null,
      "",
      "/research-workspace?workspace=workspace-1&agent_task_handoff=web_clip&handoff_id=handoff-1"
    )

    const { rerender } = render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(
        mockWorkspaceHeaderProps.at(-1)?.agentTaskHandoffOpenSignal
      ).toBeGreaterThan(0)
    })
    const firstSignal =
      mockWorkspaceHeaderProps.at(-1)?.agentTaskHandoffOpenSignal ?? 0

    await writePendingWebClipAgentTaskRequest({
      id: "handoff-2",
      clipId: "clip-456",
      noteId: "note-456",
      workspaceId: "workspace-1",
      workspaceNoteId: 84,
      pageUrl: "https://example.com/second",
      pageTitle: "Second Story",
      extractPreview: "Second body copy",
      hasScreenshot: false,
      createdAt: new Date().toISOString()
    })
    window.history.replaceState(
      null,
      "",
      "/research-workspace?workspace=workspace-1&agent_task_handoff=web_clip&handoff_id=handoff-2"
    )
    rerender(<ResearchWorkspace />)

    await waitFor(() => {
      expect(
        mockWorkspaceHeaderProps.at(-1)?.agentTaskHandoffOpenSignal
      ).toBeGreaterThan(firstSignal)
    })
    expect(mockWorkspaceHeaderProps.at(-1)?.agentTaskPrefill).toMatchObject({
      title: "Review captured page: Second Story",
      description: expect.stringContaining("URL: https://example.com/second")
    })
  })

  it("preserves a pending web clipper handoff when the route id does not match", async () => {
    await writePendingWebClipAgentTaskRequest({
      id: "handoff-stored",
      clipId: "clip-123",
      noteId: "note-123",
      workspaceId: "workspace-1",
      workspaceNoteId: 42,
      pageUrl: "https://example.com/stored",
      pageTitle: "Stored Story",
      extractPreview: "Stored body copy",
      hasScreenshot: false,
      createdAt: new Date().toISOString()
    })
    window.history.replaceState(
      null,
      "",
      "/research-workspace?workspace=workspace-1&agent_task_handoff=web_clip&handoff_id=handoff-other"
    )

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(chromeStorageSessionGetMock).toHaveBeenCalled()
    })
    expect(mockWorkspaceHeaderProps.at(-1)?.agentTaskPrefill).toBeNull()
    expect(
      chromeStorageState.get(WEB_CLIPPER_PENDING_AGENT_TASK_STORAGE_KEY)
    ).toMatchObject({ id: "handoff-stored" })
  })

  it("cancels a bundle import when the active workspace changes during fetch", async () => {
    let resolveBundle!: (bundle: unknown) => void
    const bundlePromise = new Promise<unknown>((resolve) => {
      resolveBundle = resolve
    })
    mockGetResearchBundle.mockReturnValueOnce(bundlePromise)
    window.history.replaceState(
      null,
      "",
      "/research-workspace?source_workspace_id=workspace-1&source_artifact_id=gap-artifact&source_artifact_template=corpus_gap_finder&source_artifact_title=Corpus%20Gap%20Finder&research_run_id=research-run-7"
    )

    const { rerender } = render(<ResearchWorkspace />)

    fireEvent.click(screen.getByRole("button", { name: /import bundle/i }))

    await waitFor(() => {
      expect(mockGetResearchBundle).toHaveBeenCalledWith("research-run-7")
    })
    expect(
      screen.getByRole("button", { name: "Importing" })
    ).toBeDisabled()

    testState.workspaceId = "workspace-2"
    rerender(<ResearchWorkspace />)
    expect(
      screen.queryByTestId("workspace-deep-research-return-handoff")
    ).not.toBeInTheDocument()

    await act(async () => {
      resolveBundle(createCompletedDeepResearchBundle())
      await bundlePromise
    })

    expect(testState.addArtifact).not.toHaveBeenCalled()
    expect(
      screen.queryByTestId("workspace-deep-research-return-handoff")
    ).not.toBeInTheDocument()
  })

  it("cancels a bundle import after the Research Workspace unmounts", async () => {
    let resolveBundle!: (bundle: unknown) => void
    const bundlePromise = new Promise<unknown>((resolve) => {
      resolveBundle = resolve
    })
    mockGetResearchBundle.mockReturnValueOnce(bundlePromise)
    window.history.replaceState(
      null,
      "",
      "/research-workspace?source_workspace_id=workspace-1&source_artifact_id=gap-artifact&source_artifact_template=corpus_gap_finder&source_artifact_title=Corpus%20Gap%20Finder&research_run_id=research-run-7"
    )

    const { unmount } = render(<ResearchWorkspace />)

    fireEvent.click(screen.getByRole("button", { name: /import bundle/i }))

    await waitFor(() => {
      expect(mockGetResearchBundle).toHaveBeenCalledWith("research-run-7")
    })
    unmount()

    await act(async () => {
      resolveBundle(createCompletedDeepResearchBundle())
      await bundlePromise
    })

    expect(testState.addArtifact).not.toHaveBeenCalled()
  })

  it("shows a bundle import error without adding an artifact", async () => {
    mockGetResearchBundle.mockResolvedValueOnce({
      question: "Which intervention gaps remain?"
    })
    window.history.replaceState(
      null,
      "",
      "/research-workspace?source_workspace_id=workspace-1&source_artifact_id=gap-artifact&source_artifact_template=corpus_gap_finder&source_artifact_title=Corpus%20Gap%20Finder&research_run_id=research-run-7"
    )

    render(<ResearchWorkspace />)

    fireEvent.click(screen.getByRole("button", { name: /import bundle/i }))

    await waitFor(() => {
      expect(mockGetResearchBundle).toHaveBeenCalledWith("research-run-7")
    })
    expect(testState.addArtifact).not.toHaveBeenCalled()
    expect(
      screen.getByTestId("workspace-deep-research-return-handoff")
    ).toHaveTextContent("could not be imported")
  })

  it("surfaces matching Deep Research return context from HashRouter search params", async () => {
    window.history.replaceState(
      null,
      "",
      "/options.html#/research-workspace?source_workspace_id=workspace-1&source_artifact_id=gap-artifact&source_artifact_template=corpus_gap_finder&source_artifact_title=Corpus%20Gap%20Finder&research_run_id=research-run-7"
    )

    render(<ResearchWorkspace />)

    const handoff = screen.getByTestId("workspace-deep-research-return-handoff")
    expect(handoff).toHaveTextContent("Deep Research return ready")
    expect(handoff).toHaveTextContent("Corpus Gap Finder")
    expect(handoff).toHaveTextContent("research-run-7")
    await waitFor(() => {
      expect(testState.setRightPaneCollapsed).toHaveBeenCalledWith(false)
    })
  })

  it("ignores Deep Research return context for a different workspace", () => {
    window.history.replaceState(
      null,
      "",
      "/research-workspace?source_workspace_id=workspace-2&source_artifact_id=gap-artifact&source_artifact_template=corpus_gap_finder&source_artifact_title=Corpus%20Gap%20Finder&research_run_id=research-run-7"
    )

    render(<ResearchWorkspace />)

    expect(
      screen.queryByTestId("workspace-deep-research-return-handoff")
    ).not.toBeInTheDocument()
    expect(testState.setRightPaneCollapsed).not.toHaveBeenCalledWith(false)
  })

  it("opens Sources from the mobile Studio source-readiness CTA", async () => {
    setViewportWidth(767)
    window.history.replaceState(null, "", "/research-workspace?tab=studio")

    render(<ResearchWorkspace />)

    fireEvent.click(
      await screen.findByRole("button", { name: /open sources tab/i })
    )

    expect(screen.getByTestId("workspace-mobile-tabs")).toHaveAttribute(
      "data-active-key",
      "sources"
    )
    expect(screen.getByTestId("workspace-sources-pane")).toBeInTheDocument()
    expect(screen.getByTestId("workspace-studio-pane")).not.toBeVisible()
  })

  it("focuses the requested Studio pane on desktop without switching layouts", async () => {
    window.history.replaceState(null, "", "/research-workspace?tab=studio")

    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(testState.setRightPaneCollapsed).toHaveBeenCalledWith(false)
    })
    expect(
      screen.getByRole("region", { name: "Research chat" })
    ).toHaveAttribute("id", "workspace-main-content")
    expect(
      screen.getByRole("complementary", { name: "Studio panel" })
    ).toBeInTheDocument()
  })
})
