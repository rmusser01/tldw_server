import { render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { ResearchWorkspace } from "../index"

const ONBOARDING_KEY = "tldw:research-workspace:onboarding-dismissed:v1"
const {
  onboardingStorageState,
  mockMessageApi,
  mockWorkspaceStorageGetItem,
  mockWorkspaceStorageSetItem,
} = vi.hoisted(() => ({
  onboardingStorageState: {
    value: undefined as string | undefined,
  },
  mockMessageApi: {
    info: vi.fn(),
    success: vi.fn(),
    destroy: vi.fn(),
  },
  mockWorkspaceStorageGetItem: vi.fn(async (_key: string) => null as string | null),
  mockWorkspaceStorageSetItem: vi.fn(async (_key: string, _value: string) => undefined),
}))

const mockStartTutorial = vi.fn()

const testState = {
  isMobile: false,
  storeHydrated: true,
  leftPaneCollapsed: false,
  rightPaneCollapsed: false,
  workspaceId: "workspace-1",
  workspaceTag: "",
  initializeWorkspace: vi.fn(),
  createNewWorkspace: vi.fn(),
  addSources: vi.fn(),
  setSelectedSourceIds: vi.fn(),
  captureToCurrentNote: vi.fn(),
  clearCurrentNote: vi.fn(),
  loadNote: vi.fn(),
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
    status?: "processing" | "ready" | "error"
  }>,
  currentNote: {
    id: undefined as number | undefined,
    title: "",
    content: "",
    keywords: [] as string[],
    isDirty: false,
  },
  workspaceChatSessions: {} as Record<string, { messages: unknown[] }>,
  focusSourceById: vi.fn(() => true),
  focusChatMessageById: vi.fn(() => true),
  focusWorkspaceNote: vi.fn(),
  setSourceStatusByMediaId: vi.fn(),
}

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
    },
  }),
}))

vi.mock("antd", async () => {
  const actual = await vi.importActual<typeof import("antd")>("antd")
  return {
    ...actual,
    message: {
      ...actual.message,
      useMessage: () => [mockMessageApi, null] as const,
    },
  }
})

vi.mock("@/hooks/useMediaQuery", () => ({
  useMobile: () => testState.isMobile,
}))

vi.mock("@/store/workspace", () => ({
  useWorkspaceStore: Object.assign(
    (selector: (state: typeof testState) => unknown) => selector(testState),
    { subscribe: vi.fn(() => () => {}) }
  ),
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
    removeItem: vi.fn(),
  }),
}))

// Launcher ownership is qualified separately with the real router/store/library.
vi.mock("@/hooks/useStartTutorial", async () => {
  const { useTutorialStore } = await import("@/store/tutorials")
  return {
    useStartTutorial: () => {
      const start = useTutorialStore((state) => state.startTutorial)
      return (id: string) => {
        start(id)
        return true
      }
    }
  }
})

vi.mock("@/store/tutorials", () => ({
  useTutorialStore: (selector: (state: Record<string, unknown>) => unknown) =>
    selector({ startTutorial: mockStartTutorial }),
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getMediaDetails: vi.fn().mockResolvedValue({}),
  },
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: vi.fn().mockResolvedValue([]),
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

vi.mock("../WorkspaceHeader", () => ({
  WorkspaceHeader: () => <div data-testid="workspace-header" />,
}))

vi.mock("../SourcesPane", () => ({
  SourcesPane: () => <div data-testid="workspace-sources-pane">Sources</div>,
}))

vi.mock("../ChatPane", () => ({
  ChatPane: () => <div data-testid="workspace-chat-pane">Chat</div>,
}))

vi.mock("../StudioPane", () => ({
  StudioPane: () => <div data-testid="workspace-studio-pane">Studio</div>,
}))

vi.mock("../WorkspaceStatusBar", () => ({
  WorkspaceStatusBar: () => <div data-testid="workspace-status-bar" />,
}))

if (!(globalThis as { ResizeObserver?: unknown }).ResizeObserver) {
  ;(globalThis as { ResizeObserver?: unknown }).ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

describe("ResearchWorkspace stage 1 onboarding walkthrough", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    onboardingStorageState.value = undefined
    testState.isMobile = false
    testState.storeHydrated = true
    testState.workspaceId = "workspace-1"
    testState.workspaceTag = ""
    testState.leftPaneCollapsed = false
    testState.rightPaneCollapsed = false
    testState.selectedSourceIds = []
    testState.generatedArtifacts = []
    testState.sources = []
    testState.currentNote = {
      id: undefined,
      title: "",
      content: "",
      keywords: [],
      isDirty: false,
    }
    testState.workspaceChatSessions = {}
  })

  it("shows an opt-in tour prompt for first-time users instead of auto-starting", async () => {
    render(<ResearchWorkspace />)

    await waitFor(() => {
      expect(screen.getByText("Start tour")).toBeInTheDocument()
    })
    expect(screen.getByText("Research Workspace")).toBeInTheDocument()
    expect(
      screen.getByText(
        "Collect sources, ask questions, and turn findings into reusable outputs."
      )
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Add sources" })
    ).toBeInTheDocument()
    expect(mockStartTutorial).not.toHaveBeenCalled()
  })

  it("starts the tour with transient feedback and persists dismissal", async () => {
    const user = userEvent.setup()
    render(<ResearchWorkspace />)

    const startButton = await screen.findByText("Start tour")
    await user.click(startButton)

    expect(mockStartTutorial).toHaveBeenCalledWith("research-workspace-basics")
    await waitFor(() => {
      expect(mockWorkspaceStorageSetItem).toHaveBeenCalledWith(ONBOARDING_KEY, "1")
    })
    expect(onboardingStorageState.value).toBe("1")
    expect(screen.queryByText("Start tour")).not.toBeInTheDocument()
    expect(mockMessageApi.info).toHaveBeenCalledWith(
      "Tour started. Follow the highlighted steps."
    )
    expect(
      screen.queryByText("Tour started. Follow the highlighted steps.")
    ).not.toBeInTheDocument()
  })

  it("persists dismissal without starting tour when user clicks Dismiss", async () => {
    const user = userEvent.setup()
    render(<ResearchWorkspace />)

    const dismissButton = await screen.findByText("Dismiss")
    await user.click(dismissButton)

    expect(mockStartTutorial).not.toHaveBeenCalled()
    await waitFor(() => {
      expect(mockWorkspaceStorageSetItem).toHaveBeenCalledWith(ONBOARDING_KEY, "1")
    })
    expect(onboardingStorageState.value).toBe("1")
    expect(screen.queryByText("Start tour")).not.toBeInTheDocument()
  })

  it("does not show tour prompt when already dismissed", () => {
    onboardingStorageState.value = "1"

    render(<ResearchWorkspace />)

    expect(screen.queryByText("Start tour")).not.toBeInTheDocument()
    expect(mockStartTutorial).not.toHaveBeenCalled()
  })

  it("does not show a blocking onboarding overlay", () => {
    render(<ResearchWorkspace />)

    expect(
      screen.queryByTestId("workspace-onboarding-overlay")
    ).not.toBeInTheDocument()
  })
})
