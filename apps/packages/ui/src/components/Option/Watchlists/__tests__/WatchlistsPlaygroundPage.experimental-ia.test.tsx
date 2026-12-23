// @vitest-environment jsdom

import React from "react"
import { cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react"
import { render } from "@/components/Option/Watchlists/shared/__tests__/render-with-watchlists-query"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { WatchlistsPlaygroundPage } from "../WatchlistsPlaygroundPage"

const SHOW_ALL_VIEWS_STORAGE_KEY = "watchlists:show-all-views:v1"

const mocks = vi.hoisted(() => {
  const state = {
    activeTab: "sources" as
      | "all"
      | "overview"
      | "sources"
      | "jobs"
      | "runs"
      | "items"
      | "alerts"
      | "outputs"
      | "templates"
      | "settings",
    overviewData: {
      health: {
        tabBadges: {
          sources: 1,
          runs: 2,
          outputs: 0
        },
        attention: {
          alerts: 3,
          jobs: 0
        }
      },
      sources: { total: 4, active: 3, degraded: 1 },
      jobs: { total: 2, active: 2, paused: 0 },
      runs: { recentFailed: [], recentProblemRuns: [], failed: 2 },
      outputs: { total: 5 },
      items: { unread: 7 },
      alerts: { unread: 3 }
    } as Record<string, unknown>,
    watchlists: [] as Array<Record<string, unknown>>,
    selectedWatchlistId: 42 as number | null,
    setActiveTab: vi.fn((next: string) => {
      state.activeTab = next as typeof state.activeTab
    }),
    setSelectedWatchlistId: vi.fn((nextId: number | null) => {
      state.selectedWatchlistId = nextId
    })
  }
  return {
    watchlistContainer: {
      id: 42,
      name: "Healthcare ransomware",
      description: "Track hospital impact",
      objective: "Find new ransomware affecting hospitals",
      domain: "cti_osint",
      status: "active",
      priority: "high",
      tags: ["ransomware", "hospitals"],
      created_at: "2026-05-15T00:00:00Z",
      updated_at: "2026-05-15T00:00:00Z"
    },
    createWatchlistMock: vi.fn(),
    deleteWatchlistMock: vi.fn(),
    fetchWatchlistJobsMock: vi.fn(),
    fetchWatchlistRunsMock: vi.fn(),
    fetchWatchlistsMock: vi.fn(),
    updateWatchlistMock: vi.fn(),
    updateWatchlistJobMock: vi.fn(),
    notificationDestroyMock: vi.fn(),
    notificationSuccessMock: vi.fn(),
    openSourceFormMock: vi.fn(),
    openJobFormMock: vi.fn(),
    state
  }
})

const connectionMocks = vi.hoisted(() => ({
  useConnectionUxState: vi.fn()
}))

const navigationMocks = vi.hoisted(() => ({
  navigate: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, defaultValue?: unknown, options?: Record<string, unknown>) => {
      if (typeof defaultValue !== "string") return _key
      if (!options) return defaultValue
      return defaultValue.replace(/\{\{(\w+)\}\}/g, (_, token) => String(options[token] ?? ""))
    }
  })
}))

vi.mock("antd", async () => {
  const actual = await vi.importActual<typeof import("antd")>("antd")
  const Alert = ({ title, description, closable, onClose }: any) => (
    <div>
      <div>{title}</div>
      <div>{description}</div>
      {closable ? (
        <button type="button" onClick={() => onClose?.()}>
          Dismiss
        </button>
      ) : null}
    </div>
  )

  const Tabs = ({ activeKey, items = [] }: any) => {
    const activeItem = items.find((item: any) => item.key === activeKey) || items[0]
    return (
      <div>
        {items.map((item: any) => (
          <button key={item.key} type="button" data-testid={`watchlists-tab-${item.key}`}>
            {item.label}
          </button>
        ))}
        <div>{activeItem?.children}</div>
      </div>
    )
  }

  const Modal = ({ open, title, children, footer, onOk, onCancel, okText, cancelText, afterOpenChange }: any) => {
    React.useEffect(() => {
      afterOpenChange?.(open)
    }, [afterOpenChange, open])

    return open ? (
      <div role="dialog" aria-label={typeof title === "string" ? title : "dialog"}>
        <h3>{title}</h3>
        {children}
        <div>{footer}</div>
        {onOk ? <button type="button" onClick={() => onOk()}>{okText || "OK"}</button> : null}
        {onCancel ? <button type="button" onClick={() => onCancel()}>{cancelText || "Cancel"}</button> : null}
      </div>
    ) : null
  }
  const Drawer = ({ open, title, children, onClose, "data-testid": testId }: any) =>
    open ? (
      <div data-testid={testId}>
        <h3>{title}</h3>
        <button type="button" data-testid={`${testId}-close`} onClick={() => onClose?.()}>
          Close
        </button>
        {children}
      </div>
    ) : null

  const Popover = ({ open, onOpenChange, content, children }: any) => (
    <div>
      {React.isValidElement(children)
        ? React.cloneElement(children as React.ReactElement<any>, {
            onClick: (...args: any[]) => {
              ;(children as any).props?.onClick?.(...args)
              onOpenChange?.(!open)
            }
          })
        : children}
      {open ? <div>{content}</div> : null}
    </div>
  )
  const Empty = ({ description }: any) => <div>{description}</div>
  const Tooltip = ({ children }: any) => <>{children}</>
  const Button = React.forwardRef<HTMLButtonElement, any>(
    ({ children, onClick, disabled, block: _block, loading: _loading, ...rest }, ref) => (
      <button ref={ref} type="button" onClick={() => onClick?.()} disabled={Boolean(disabled)} {...rest}>
        {children}
      </button>
    )
  )
  const Switch = ({ checked, onChange, ...rest }: any) => (
    <button
      type="button"
      aria-label={rest["aria-label"] || "Toggle"}
      aria-pressed={Boolean(checked)}
      onClick={() => onChange?.(!checked)}
      {...rest}
    />
  )
  const Select = ({
    value,
    options = [],
    onChange,
    "aria-label": ariaLabel,
    showSearch: _showSearch,
    optionFilterProp: _optionFilterProp,
    onOpenChange: _onOpenChange,
    ...rest
  }: any) => (
    <select
      aria-label={ariaLabel}
      value={value == null ? "" : String(value)}
      onChange={(event) => {
        const rawValue = event.currentTarget.value
        const numeric = Number(rawValue)
        onChange?.(Number.isFinite(numeric) && rawValue.trim() !== "" ? numeric : rawValue)
      }}
      {...rest}
    >
      {options.map((option: any) => (
        <option key={String(option.value)} value={String(option.value)}>
          {option.label}
        </option>
      ))}
    </select>
  )
  const Tag = ({ children }: any) => <span>{children}</span>
  return { ...actual, Alert, Tabs, Empty, Button, Modal, Drawer, Popover, Tooltip, Switch, Select, Tag }
})

vi.mock("@/components/Common/WorkspaceConnectionGate", () => ({
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>
}))

vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => ({
    destroy: mocks.notificationDestroyMock,
    success: mocks.notificationSuccessMock,
    error: vi.fn(),
    warning: vi.fn()
  })
}))

vi.mock("@/hooks/useServerOnline", () => ({
  useServerOnline: () => true
}))

vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionUxState: () => connectionMocks.useConnectionUxState()
}))

vi.mock("react-router-dom", async () => {
  const actual = await vi.importActual<typeof import("react-router-dom")>(
    "react-router-dom"
  )
  return {
    ...actual,
    useNavigate: () => navigationMocks.navigate
  }
})

vi.mock("@/services/watchlists", () => ({
  createWatchlist: (...args: any[]) => mocks.createWatchlistMock(...args),
  deleteWatchlist: (...args: any[]) => mocks.deleteWatchlistMock(...args),
  fetchWatchlistJobs: (...args: any[]) => mocks.fetchWatchlistJobsMock(...args),
  fetchWatchlistRuns: (...args: any[]) => mocks.fetchWatchlistRunsMock(...args),
  fetchWatchlists: (...args: any[]) => mocks.fetchWatchlistsMock(...args),
  restoreWatchlist: vi.fn(),
  updateWatchlist: (...args: any[]) => mocks.updateWatchlistMock(...args),
  updateWatchlistJob: (...args: any[]) => mocks.updateWatchlistJobMock(...args)
}))

vi.mock("@/services/watchlists-overview", () => ({
  fetchWatchlistsOverviewData: async () => mocks.state.overviewData
}))

vi.mock("@/store/watchlists", () => ({
  useWatchlistsStore: (selector: (state: Record<string, unknown>) => unknown) =>
    selector({
      activeTab: mocks.state.activeTab,
      watchlists: mocks.state.watchlists,
      watchlistsLoading: false,
      watchlistsError: null,
      selectedWatchlistId: mocks.state.selectedWatchlistId,
      setActiveTab: mocks.state.setActiveTab,
      setWatchlists: vi.fn(),
      setWatchlistsLoading: vi.fn(),
      setWatchlistsError: vi.fn(),
      setSelectedWatchlistId: mocks.state.setSelectedWatchlistId,
      addWatchlist: vi.fn(),
      updateWatchlistInList: vi.fn(),
      openSourceForm: mocks.openSourceFormMock,
      openJobForm: mocks.openJobFormMock,
      openRunDetail: vi.fn(),
      resetStore: vi.fn()
    })
}))

vi.mock("../OverviewTab/OverviewTab", () => ({
  OverviewTab: () => <div>Overview tab</div>
}))
vi.mock("../SourcesTab/SourcesTab", () => ({
  SourcesTab: () => <div>Sources tab</div>
}))
vi.mock("../JobsTab/JobsTab", () => ({
  JobsTab: () => <div>Jobs tab</div>
}))
vi.mock("../RunsTab/RunsTab", () => ({
  RunsTab: () => <div>Runs tab</div>
}))
vi.mock("../OutputsTab/OutputsTab", () => ({
  OutputsTab: () => <div>Outputs tab</div>
}))
vi.mock("../TemplatesTab/TemplatesTab", () => ({
  TemplatesTab: () => <div>Templates tab</div>
}))
vi.mock("../SettingsTab/SettingsTab", () => ({
  SettingsTab: () => <div>Settings tab</div>
}))
vi.mock("../ItemsTab/ItemsTab", () => ({
  ItemsTab: () => <div>Items tab</div>
}))
vi.mock("../AlertsTab/AlertsTab", () => ({
  AlertsTab: () => <div>Alerts tab</div>
}))

describe("WatchlistsPlaygroundPage 5-tab cadence IA", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    connectionMocks.useConnectionUxState.mockReturnValue({
      uxState: "connected_ok",
      hasCompletedFirstRun: true
    })
    mocks.state.watchlists = [mocks.watchlistContainer]
    mocks.state.selectedWatchlistId = 42
    mocks.state.activeTab = "sources"
    mocks.fetchWatchlistsMock.mockResolvedValue({
      items: [mocks.watchlistContainer],
      total: 1,
      has_more: false
    })
    mocks.fetchWatchlistRunsMock.mockResolvedValue({ items: [], total: 0, has_more: false })
    mocks.fetchWatchlistJobsMock.mockResolvedValue({ items: [], total: 0 })
    mocks.deleteWatchlistMock.mockResolvedValue({ success: true, restore_window_seconds: 15 })
    localStorage.removeItem(SHOW_ALL_VIEWS_STORAGE_KEY)
  })

  afterEach(() => {
    cleanup()
    localStorage.removeItem(SHOW_ALL_VIEWS_STORAGE_KEY)
  })

  it("renders the 5 cadence-aligned primary tabs and keeps operational badges off Updates", async () => {
    render(<WatchlistsPlaygroundPage />)

    const overviewTab = await screen.findByTestId("watchlists-tab-overview")
    const itemsTab = screen.getByTestId("watchlists-tab-items")
    const alertsTab = screen.getByTestId("watchlists-tab-alerts")
    const outputsTab = screen.getByTestId("watchlists-tab-outputs")
    const sourcesTab = screen.getByTestId("watchlists-tab-sources")

    expect(overviewTab).toHaveTextContent("Briefing")
    expect(itemsTab).toHaveTextContent("Updates")
    expect(alertsTab).toHaveTextContent("Alerts")
    expect(outputsTab).toHaveTextContent("Reports")
    expect(sourcesTab).toHaveTextContent("Setup & Health")

    // Operational run/feed attention stays on Setup & Health, never on Updates.
    await waitFor(() => {
      expect(within(sourcesTab).getByLabelText("3 attention items")).toBeInTheDocument()
    })
    expect(within(itemsTab).queryByLabelText(/attention items/i)).not.toBeInTheDocument()
    expect(within(itemsTab).getByLabelText("7 unread")).toBeInTheDocument()
    expect(within(alertsTab).getByLabelText("3 attention items")).toBeInTheDocument()

    // Secondary tabs stay tucked inside sub-views in progressive mode.
    expect(screen.queryByTestId("watchlists-tab-jobs")).not.toBeInTheDocument()
    expect(screen.queryByTestId("watchlists-tab-runs")).not.toBeInTheDocument()
    expect(screen.queryByTestId("watchlists-tab-templates")).not.toBeInTheDocument()
    expect(screen.queryByTestId("watchlists-tab-settings")).not.toBeInTheDocument()

    // Setup & Health exposes Feeds, Monitors, and Activity sub-views.
    expect(screen.getByTestId("watchlists-sub-view-sources")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-sub-view-jobs")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-sub-view-runs")).toBeInTheDocument()
  })

  it("toggles Flat tab bar from workspace actions menu and unlocks 1–9 keyboard shortcuts", async () => {
    render(<WatchlistsPlaygroundPage />)

    await screen.findByTestId("watchlists-tab-overview")

    // In progressive mode, key "5" maps to Setup & Health ("sources")
    fireEvent.keyDown(document, { key: "5" })
    expect(mocks.state.setActiveTab).toHaveBeenLastCalledWith("sources")

    fireEvent.click(screen.getByTestId("watchlists-more-actions"))
    fireEvent.click(screen.getByTestId("watchlists-show-all-views-toggle"))

    expect(await screen.findByTestId("watchlists-tab-jobs")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-tab-runs")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-tab-templates")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-tab-settings")).toBeInTheDocument()
    expect(localStorage.getItem(SHOW_ALL_VIEWS_STORAGE_KEY)).toBe("true")

    // In flat tab bar mode, key "9" maps to Settings ("settings")
    fireEvent.keyDown(document, { key: "9" })
    expect(mocks.state.setActiveTab).toHaveBeenLastCalledWith("settings")
  })

  it("makes the N keyboard shortcut context-aware for monitors, feeds, and all watchlists", () => {
    mocks.state.activeTab = "jobs"
    const view = render(<WatchlistsPlaygroundPage />)

    fireEvent.keyDown(document, { key: "n" })
    expect(mocks.openJobFormMock).toHaveBeenCalledTimes(1)

    mocks.state.activeTab = "items"
    view.rerender(<WatchlistsPlaygroundPage />)
    fireEvent.keyDown(document, { key: "n" })
    expect(mocks.state.setActiveTab).toHaveBeenCalledWith("sources")
    expect(mocks.openSourceFormMock).toHaveBeenCalledTimes(1)
  })

  it("guards N and numeric tab shortcuts when no watchlist is selected", async () => {
    mocks.state.selectedWatchlistId = null
    mocks.state.activeTab = "overview"
    mocks.fetchWatchlistsMock.mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      size: 50,
      has_more: false
    })

    render(<WatchlistsPlaygroundPage />)

    fireEvent.keyDown(document, { key: "2" })
    expect(mocks.state.setActiveTab).not.toHaveBeenCalled()

    fireEvent.keyDown(document, { key: "n" })
    expect(mocks.openSourceFormMock).not.toHaveBeenCalled()
    expect(mocks.openJobFormMock).not.toHaveBeenCalled()
    expect(await screen.findByRole("dialog")).toBeInTheDocument()
  })

  it("resets desktop activeTab from settings back to the prior tab when closing the settings drawer", async () => {
    mocks.state.activeTab = "overview"
    const view = render(<WatchlistsPlaygroundPage />)

    await screen.findByTestId("watchlists-tab-overview")
    mocks.state.activeTab = "settings"
    view.rerender(<WatchlistsPlaygroundPage />)

    const closeBtn = await screen.findByTestId("watchlists-settings-drawer-close")
    fireEvent.click(closeBtn)
    expect(mocks.state.setActiveTab).toHaveBeenLastCalledWith("overview")
  })

  it("aligns the delete undo toast duration with backend restore_window_seconds", async () => {
    render(<WatchlistsPlaygroundPage />)

    fireEvent.click(await screen.findByTestId("watchlists-more-actions"))
    fireEvent.click(screen.getByTestId("watchlists-edit-container"))
    fireEvent.click(screen.getByTestId("watchlists-delete-container"))
    const confirm = screen.getByRole("dialog", { name: "Delete Healthcare ransomware?" })
    fireEvent.click(within(confirm).getByRole("button", { name: "Delete Watchlist" }))

    await waitFor(() =>
      expect(mocks.notificationSuccessMock).toHaveBeenCalledWith(
        expect.objectContaining({ duration: 15 })
      )
    )
  })

  it("renders four starter intent cards when the workspace has no watchlists", async () => {
    mocks.state.watchlists = []
    mocks.state.selectedWatchlistId = null
    mocks.fetchWatchlistsMock.mockResolvedValue({ items: [], total: 0, has_more: false })

    render(<WatchlistsPlaygroundPage />)

    const intents = await screen.findByTestId("watchlists-starter-intents")
    expect(within(intents).getByTestId("watchlists-starter-intent-news")).toHaveTextContent("Daily News Digest")
    expect(within(intents).getByTestId("watchlists-starter-intent-cti")).toHaveTextContent("CTI / Advisory Watch")
    expect(within(intents).getByTestId("watchlists-starter-intent-research")).toHaveTextContent("Research & Release Tracker")
    expect(within(intents).getByTestId("watchlists-starter-intent-opml")).toHaveTextContent("Import OPML")
  })
})
