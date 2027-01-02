import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { getDesignSystemState } from "@/design-system"
import { ConnectionPhase, type ConnectionState } from "@/types/connection"
import { WorkspaceStatusBar } from "../WorkspaceStatusBar"

const registryLabels = vi.hoisted(() => ({
  degraded: "Registry Degraded"
}))

type MockConnectionStoreState = {
  state: ConnectionState
  checkOnce: ReturnType<typeof vi.fn>
}

const connectionStoreState: MockConnectionStoreState = {
  state: {
    phase: ConnectionPhase.CONNECTED,
    serverUrl: "http://127.0.0.1:8000",
    lastCheckedAt: null,
    lastError: null,
    lastStatusCode: null,
    isConnected: true,
    isChecking: false,
    consecutiveFailures: 0,
    knowledgeStatus: "ready" as const,
    knowledgeLastCheckedAt: null,
    knowledgeError: null,
    mode: "normal" as const,
    configStep: "none" as const,
    errorKind: "none" as const,
    hasCompletedFirstRun: true,
    userPersona: null,
    lastConfigUpdatedAt: null,
    checksSinceConfigChange: 0,
  } as ConnectionState,
  checkOnce: vi.fn(),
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

vi.mock("@/store/connection", () => ({
  useConnectionStore: (
    selector: (state: typeof connectionStoreState) => unknown
  ) => selector(connectionStoreState),
}))

vi.mock("@/design-system", async (importActual) => {
  const actual = await importActual<typeof import("@/design-system")>()

  return {
    ...actual,
    getDesignSystemState: vi.fn(
      (key: Parameters<typeof actual.getDesignSystemState>[0]) => {
        const state = actual.getDesignSystemState(key)

        return {
          ...state,
          label: key === "degraded" ? registryLabels.degraded : state.label
        }
      }
    )
  }
})

describe("WorkspaceStatusBar", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    connectionStoreState.state = {
      phase: ConnectionPhase.CONNECTED,
      serverUrl: "http://127.0.0.1:8000",
      lastCheckedAt: null,
      lastError: null,
      lastStatusCode: null,
      isConnected: true,
      isChecking: false,
      consecutiveFailures: 0,
      knowledgeStatus: "ready",
      knowledgeLastCheckedAt: null,
      knowledgeError: null,
      mode: "normal",
      configStep: "none",
      errorKind: "none",
      hasCompletedFirstRun: true,
      userPersona: null,
      lastConfigUpdatedAt: null,
      checksSinceConfigChange: 0,
    }
  })

  it.each([
    ["implicit all", 2, 1, "needs_indexing", "Not indexed"],
    ["explicit none", 0, 0, "unknown", "No sources selected"],
    ["selected subset", 1, 1, "ready", "Ready"],
    ["disabled", 1, 0, "not_configured", "Not configured"]
  ] as const)("reports vector coverage without activity for %s", (_, selected, verified, availability, label) => {
    render(<WorkspaceStatusBar vectorSearch={{ selected, verified, availability }} />)
    const footer = screen.getByTestId("workspace-status-bar")
    expect(footer).toHaveTextContent("Vector search for selected sources")
    expect(footer).toHaveTextContent(`${verified}/${selected}`)
    expect(footer).toHaveTextContent(label)
    expect(screen.queryByTestId("workspace-statusbar-activity")).not.toBeInTheDocument()
  })

  it("shows retry for retriable connection errors", () => {
    connectionStoreState.state.phase = ConnectionPhase.ERROR
    connectionStoreState.state.isConnected = false
    connectionStoreState.state.errorKind = "unreachable"

    render(<WorkspaceStatusBar />)

    expect(screen.getByRole("button", { name: "Retry" })).toBeInTheDocument()
  })

  it("shows retry for authentication errors", () => {
    connectionStoreState.state.phase = ConnectionPhase.ERROR
    connectionStoreState.state.isConnected = false
    connectionStoreState.state.errorKind = "auth"

    render(<WorkspaceStatusBar />)

    expect(screen.getByRole("button", { name: "Retry" })).toBeInTheDocument()
  })

  it("does not show retry while the workspace is still being configured", () => {
    connectionStoreState.state.phase = ConnectionPhase.UNCONFIGURED
    connectionStoreState.state.isConnected = false
    connectionStoreState.state.configStep = "url"

    render(<WorkspaceStatusBar />)

    expect(screen.queryByRole("button", { name: "Retry" })).not.toBeInTheDocument()
  })

  it("uses the design-system registry label for degraded connection status", () => {
    connectionStoreState.state.errorKind = "partial"

    render(<WorkspaceStatusBar />)

    expect(screen.getByTestId("workspace-statusbar-connection")).toHaveTextContent(
      registryLabels.degraded
    )
    expect(vi.mocked(getDesignSystemState)).toHaveBeenCalledWith("degraded")
  })

  it("prioritizes degraded workspace context over a healthy backend connection", () => {
    render(
      <WorkspaceStatusBar
        workspaceContextStatus={{
          label: "Workspace unavailable",
          detail: "Server context unavailable",
          severity: "warning"
        }}
      />
    )

    const status = screen.getByTestId("workspace-statusbar-connection")
    expect(status).toHaveTextContent("Workspace unavailable")
    expect(status).not.toHaveTextContent("Connected")
  })

  it("renders an actionable status details control when provided", () => {
    const onClick = vi.fn()

    render(
      <WorkspaceStatusBar
        statusMessages={["Legacy workspace data retained"]}
        statusAction={{
          label: "Details",
          ariaLabel: "Review migration recovery details",
          onClick
        }}
      />
    )

    fireEvent.click(
      screen.getByRole("button", { name: "Review migration recovery details" })
    )

    expect(onClick).toHaveBeenCalledTimes(1)
  })

  it("announces vector coverage as a whole", () => {
    render(<WorkspaceStatusBar vectorSearch={{ selected: 3, verified: 2, availability: "needs_indexing" }} />)
    expect(screen.getByText(/Vector search for selected sources/)).toHaveAttribute("aria-atomic", "true")
  })

  it("labels the status region and supports compact mobile density", () => {
    render(<WorkspaceStatusBar compact />)

    const statusBar = screen.getByTestId("workspace-status-bar")
    expect(statusBar).toHaveAccessibleName("Workspace status")
    expect(statusBar).toHaveClass("min-h-6", "px-2")
  })
})
