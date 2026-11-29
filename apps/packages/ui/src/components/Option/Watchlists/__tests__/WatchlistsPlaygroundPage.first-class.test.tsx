// @vitest-environment jsdom

import React from "react"
import { cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react"
import { render } from "@/components/Option/Watchlists/shared/__tests__/render-with-watchlists-query"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { WatchlistsPlaygroundPage } from "../WatchlistsPlaygroundPage"
import { useTutorialStore } from "@/store/tutorials"
import { getTutorialById } from "@/tutorials"
import { setViewport } from "./test-utils/viewport"

const container = {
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
}

const mocks = vi.hoisted(() => {
  const state = {
    activeTab: "sources" as
      | "overview"
      | "sources"
      | "jobs"
      | "runs"
      | "items"
      | "alerts"
      | "outputs"
      | "templates"
      | "settings",
    pollingActive: false,
    selectedWatchlistId: null as number | null,
    setActiveTab: vi.fn((next: string) => {
      state.activeTab = next as typeof state.activeTab
    }),
    setSelectedWatchlistId: vi.fn((nextId: number | null) => {
      state.selectedWatchlistId = nextId
    }),
    resetStore: vi.fn()
  }

  return {
    createWatchlistMock: vi.fn(),
    bulkCreateSourcesMock: vi.fn(),
    createWatchlistJobMock: vi.fn(),
    createWatchlistSourceMock: vi.fn(),
    fetchWatchlistRunsMock: vi.fn(),
    fetchWatchlistsMock: vi.fn(),
    updateWatchlistMock: vi.fn(),
    deleteWatchlistMock: vi.fn(),
    fetchWatchlistJobsMock: vi.fn(),
    updateWatchlistJobMock: vi.fn(),
    notificationDestroyMock: vi.fn(),
    openJobFormMock: vi.fn(),
    openRunDetailMock: vi.fn(),
    openSourceFormMock: vi.fn(),
    recordWatchlistsIaExperimentTelemetryMock: vi.fn(),
    trackWatchlistsOnboardingTelemetryMock: vi.fn(),
    state
  }
})

const connectionMocks = vi.hoisted(() => ({
  useConnectionUxState: vi.fn()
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
  const Alert = ({ title, description, action, children }: any) => (
    <div>
      <div>{title}</div>
      <div>{description}</div>
      <div>{action}</div>
      {children}
    </div>
  )
  const Button = React.forwardRef<HTMLButtonElement, any>(
    ({ children, icon, onClick, disabled, loading: _loading, ...rest }, ref) => (
      <button ref={ref} type="button" onClick={() => onClick?.({ preventDefault: vi.fn(), stopPropagation: vi.fn() })} disabled={Boolean(disabled)} {...rest}>
        {icon}
        {children}
      </button>
    )
  )
  const Drawer = ({ open, title, children }: any) =>
    open ? (
      <div>
        <h3>{title}</h3>
        {children}
      </div>
    ) : null
  const Input = ({ value, onChange, ...rest }: any) => (
    <input value={value ?? ""} onChange={(event) => onChange?.(event)} {...rest} />
  )
  Input.TextArea = ({ value, onChange, ...rest }: any) => (
    <textarea value={value ?? ""} onChange={(event) => onChange?.(event)} {...rest} />
  )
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
  const Select = ({ value, options = [], onChange, "aria-label": ariaLabel, ...rest }: any) => (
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
  const Switch = ({ checked, onChange, ...rest }: any) => (
    <button
      type="button"
      aria-label={rest["aria-label"] || "Toggle"}
      aria-pressed={Boolean(checked)}
      onClick={() => onChange?.(!checked)}
      {...rest}
    />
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
  const Tooltip = ({ children }: any) => <>{children}</>
  return { ...actual, Alert, Button, Drawer, Input, Modal, Select, Switch, Tabs, Tooltip }
})

vi.mock("@/components/Common/WorkspaceConnectionGate", () => ({
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>
}))

vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => ({
    destroy: mocks.notificationDestroyMock,
    success: vi.fn(),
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

vi.mock("@/services/watchlists", () => ({
  bulkCreateSources: (...args: unknown[]) => mocks.bulkCreateSourcesMock(...args),
  createWatchlist: (...args: unknown[]) => mocks.createWatchlistMock(...args),
  createWatchlistJob: (...args: unknown[]) => mocks.createWatchlistJobMock(...args),
  createWatchlistSource: (...args: unknown[]) => mocks.createWatchlistSourceMock(...args),
  fetchWatchlistRuns: (...args: unknown[]) => mocks.fetchWatchlistRunsMock(...args),
  fetchWatchlists: (...args: unknown[]) => mocks.fetchWatchlistsMock(...args),
  updateWatchlist: (...args: unknown[]) => mocks.updateWatchlistMock(...args),
  updateWatchlistJob: (...args: unknown[]) => mocks.updateWatchlistJobMock(...args),
  fetchWatchlistJobs: (...args: unknown[]) => mocks.fetchWatchlistJobsMock(...args),
  deleteWatchlist: (...args: unknown[]) => mocks.deleteWatchlistMock(...args),
  restoreWatchlist: vi.fn(),
  recordWatchlistsIaExperimentTelemetry: (...args: unknown[]) =>
    mocks.recordWatchlistsIaExperimentTelemetryMock(...args)
}))

vi.mock("@/utils/watchlists-onboarding-telemetry", () => ({
  trackWatchlistsOnboardingTelemetry: (...args: unknown[]) =>
    mocks.trackWatchlistsOnboardingTelemetryMock(...args)
}))

vi.mock("@/services/watchlists-overview", () => ({
  fetchWatchlistsOverviewData: async () => ({ health: null })
}))

vi.mock("@/store/watchlists", () => ({
  useWatchlistsStore: (selector: (state: Record<string, unknown>) => unknown) =>
    selector({
      ...mocks.state,
      openJobForm: mocks.openJobFormMock,
      openRunDetail: mocks.openRunDetailMock,
      openSourceForm: mocks.openSourceFormMock
    })
}))

vi.mock("../OverviewTab/OverviewTab", () => ({
  OverviewTab: () => <div data-testid="watchlists-overview-latest">Latest briefing · Next run tomorrow at 8:00 AM</div>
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
vi.mock("../shared/WatchlistsHealthBar", () => ({
  WatchlistsHealthBar: () => <div data-testid="watchlists-health-bar" />
}))

describe("WatchlistsPlaygroundPage first-class Watchlist shell", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    setViewport(1024)
    connectionMocks.useConnectionUxState.mockReturnValue({
      uxState: "connected_ok",
      hasCompletedFirstRun: true
    })
    mocks.fetchWatchlistsMock.mockResolvedValue({
      items: [container],
      total: 1,
      has_more: false
    })
    mocks.fetchWatchlistRunsMock.mockResolvedValue({ items: [], total: 0, has_more: false })
    mocks.bulkCreateSourcesMock.mockResolvedValue({ items: [], total: 0, created: 0, errors: 0 })
    mocks.createWatchlistJobMock.mockResolvedValue({
      id: 88,
      name: "Monitor",
      watchlist_id: 77,
      scope: { sources: [] },
      active: true,
      created_at: "2026-05-15T00:00:00Z",
      updated_at: "2026-05-15T00:00:00Z"
    })
    mocks.createWatchlistSourceMock.mockResolvedValue({
      id: 901,
      name: "example.com",
      url: "https://example.com/feed.xml",
      source_type: "rss",
      active: true,
      tags: [],
      created_at: "2026-05-15T00:00:00Z",
      updated_at: "2026-05-15T00:00:00Z"
    })
    mocks.recordWatchlistsIaExperimentTelemetryMock.mockResolvedValue({ accepted: true })
    mocks.trackWatchlistsOnboardingTelemetryMock.mockResolvedValue(undefined)
    mocks.state.activeTab = "sources"
    mocks.state.selectedWatchlistId = null
    useTutorialStore.getState().endTutorial()
    delete (window as { __TLDW_WATCHLISTS_IA_EXPERIMENT__?: unknown }).__TLDW_WATCHLISTS_IA_EXPERIMENT__
  })

  afterEach(() => {
    useTutorialStore.getState().endTutorial()
    cleanup()
  })

  it.each([
    { primary: "items", secondary: "runs", tab: "Activity", content: "Runs tab" },
    { primary: "sources", secondary: "jobs", tab: "Monitors", content: "Jobs tab" },
    { primary: "outputs", secondary: "templates", tab: "Templates", content: "Templates tab" }
  ] as const)("shows $tab beside $primary and opens it when a child view selects it", async ({ primary, secondary, content }) => {
    localStorage.setItem("watchlists:show-all-views:v1", "false")
    mocks.state.activeTab = primary
    mocks.state.selectedWatchlistId = container.id
    const view = render(<WatchlistsPlaygroundPage />)

    const switcher = await screen.findByTestId(`watchlists-sub-view-${secondary}`)
    expect(switcher).toBeVisible()
    expect(switcher).toHaveAttribute("aria-pressed", "false")
    fireEvent.click(switcher)
    expect(mocks.state.setActiveTab).toHaveBeenCalledWith(secondary)

    // Child views select the canonical destination directly through the shared store.
    mocks.state.activeTab = secondary
    view.rerender(<WatchlistsPlaygroundPage />)
    await waitFor(() =>
      expect(screen.getByTestId(`watchlists-sub-view-${secondary}`)).toHaveAttribute("aria-pressed", "true")
    )
    expect(await screen.findByText(content)).toBeInTheDocument()
  })

  it("exposes distinct canonical workflow controls while Watchlists Basics is active", async () => {
    setViewport(420)
    mocks.state.activeTab = "overview"
    mocks.state.selectedWatchlistId = container.id
    useTutorialStore.getState().startTutorial("watchlists-basics")

    const view = render(<WatchlistsPlaygroundPage />)
    const tutorial = getTutorialById("watchlists-basics")
    const expectations = [
      { step: 1, label: "Feeds" },
      { step: 2, label: "Monitors" },
      { step: 3, label: "Updates" }
    ]

    const targets: Element[] = []
    for (const expectation of expectations) {
      const selector = tutorial?.steps[expectation.step]?.target ?? ""
      const target = await waitFor(() => {
        const match = view.container.querySelector(selector)
        expect(match).not.toBeNull()
        return match as Element
      })
      const control = target.closest("button, [role='tab']")
      expect(control).not.toBeNull()
      expect(control).toHaveTextContent(expectation.label)
      targets.push(target)
    }

    expect(new Set(targets).size).toBe(3)
  })

  it("loads Watchlists, selects the first container, and shows project metadata", async () => {
    const view = render(<WatchlistsPlaygroundPage />)

    await waitFor(() => expect(mocks.fetchWatchlistsMock).toHaveBeenCalledWith({ page: 1, size: 100, include_summary: true }, expect.any(AbortSignal)))
    await waitFor(() => expect(mocks.state.setSelectedWatchlistId).toHaveBeenCalledWith(container.id))
    view.rerender(<WatchlistsPlaygroundPage />)

    expect(await screen.findByRole("heading", { name: "Healthcare ransomware" })).toBeInTheDocument()
    expect(screen.getByText("Find new ransomware affecting hospitals")).toBeInTheDocument()
    expect(screen.getByText("CTI / OSINT")).toBeInTheDocument()
    expect(screen.getByText("High")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-tab-alerts")).toBeInTheDocument()
  })

  it("leads Overview with identity and Latest, with project controls in the header", async () => {
    mocks.state.activeTab = "overview"
    mocks.state.selectedWatchlistId = container.id
    render(<WatchlistsPlaygroundPage />)

    const identity = await screen.findByTestId("watchlists-container-shell")
    const latest = await screen.findByTestId("watchlists-overview-latest")
    expect(identity.compareDocumentPosition(latest) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    // Overview already reports health; a second summary would repeat it.
    expect(screen.queryByTestId("watchlists-health-bar")).not.toBeInTheDocument()

    expect(screen.getByTestId("watchlists-create-container")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Edit Watchlist" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Open Watchlists settings" })).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-help-icon"))
    expect(screen.getByText("Overview: watchlist health at a glance")).toBeInTheDocument()
    expect(within(screen.getByTestId("watchlists-help-panel")).queryByTestId("watchlists-create-container")).not.toBeInTheDocument()
  })

  it("shows every Watchlist on All watchlists and opens the chosen one", async () => {
    const other = { ...container, id: container.id + 1, name: "Morning News" }
    mocks.fetchWatchlistsMock.mockResolvedValue({ items: [container, other], total: 2, has_more: false })
    mocks.state.activeTab = "all"
    mocks.state.selectedWatchlistId = container.id
    render(<WatchlistsPlaygroundPage />)

    const all = await screen.findByTestId("watchlists-all")
    expect(within(all).getByRole("heading", { name: "Morning News" })).toBeInTheDocument()
    expect(screen.queryByTestId("watchlists-tab-sources")).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Edit Watchlist" })).not.toBeInTheDocument()
    expect(screen.getByTestId("watchlists-container-selector")).toHaveValue("all")

    fireEvent.click(within(all).getByRole("button", { name: "Morning News" }))
    expect(mocks.state.setSelectedWatchlistId).toHaveBeenLastCalledWith(other.id)
    expect(mocks.state.setActiveTab).toHaveBeenLastCalledWith("overview")
  })

  it("leaves All watchlists when the selector picks one, and returns to it", async () => {
    const other = { ...container, id: container.id + 1, name: "Morning News" }
    mocks.fetchWatchlistsMock.mockResolvedValue({ items: [container, other], total: 2, has_more: false })
    mocks.state.activeTab = "all"
    mocks.state.selectedWatchlistId = container.id
    const view = render(<WatchlistsPlaygroundPage />)

    fireEvent.change(await screen.findByTestId("watchlists-container-selector"), { target: { value: String(other.id) } })
    expect(mocks.state.setSelectedWatchlistId).toHaveBeenLastCalledWith(other.id)
    expect(mocks.state.setActiveTab).toHaveBeenLastCalledWith("overview")

    mocks.state.activeTab = "sources"
    view.rerender(<WatchlistsPlaygroundPage />)
    fireEvent.change(screen.getByTestId("watchlists-container-selector"), { target: { value: "all" } })
    expect(mocks.state.setActiveTab).toHaveBeenLastCalledWith("all")
  })

  it("names the browser tab after the Watchlist", async () => {
    mocks.state.selectedWatchlistId = container.id
    render(<WatchlistsPlaygroundPage />)

    await waitFor(() => expect(document.title).toBe("Healthcare ransomware | Watchlists"))
  })

  it("hides details that say nothing, such as default priority and status", async () => {
    mocks.fetchWatchlistsMock.mockResolvedValue({
      items: [{ ...container, domain: "general", priority: "medium", status: "active" }],
      total: 1,
      has_more: false
    })
    mocks.state.selectedWatchlistId = container.id
    render(<WatchlistsPlaygroundPage />)

    const identity = within(await screen.findByTestId("watchlists-container-shell"))
    for (const label of ["General", "Medium", "Active"]) {
      expect(identity.queryByText(label)).not.toBeInTheDocument()
    }
  })

  it("deletes a Watchlist from Edit, after confirming", async () => {
    mocks.fetchWatchlistJobsMock.mockResolvedValue({ items: [{ id: 3, active: true }], total: 1 })
    mocks.updateWatchlistJobMock.mockResolvedValue({})
    mocks.deleteWatchlistMock.mockResolvedValue({ success: true })
    mocks.state.selectedWatchlistId = container.id
    render(<WatchlistsPlaygroundPage />)

    fireEvent.click(await screen.findByTestId("watchlists-edit-container"))
    fireEvent.click(screen.getByTestId("watchlists-delete-container"))
    expect(mocks.deleteWatchlistMock).not.toHaveBeenCalled()

    const confirm = screen.getByRole("dialog", { name: "Delete Healthcare ransomware?" })
    expect(confirm).toHaveTextContent("Its monitors stop running")
    fireEvent.click(within(confirm).getByRole("button", { name: "Delete Watchlist" }))

    await waitFor(() => expect(mocks.deleteWatchlistMock).toHaveBeenCalledWith(container.id))
    expect(mocks.updateWatchlistJobMock).toHaveBeenCalledWith(3, { active: false })
  })

  it("selects the preferred active Watchlist when the list loads", async () => {
    const importedPlaceholder = {
      ...container,
      id: 7,
      name: "Imported Watchlist",
      domain: "general",
      status: "paused",
      priority: "medium",
      tags: [],
      created_at: "2026-05-10T00:00:00Z",
      updated_at: "2026-05-10T00:00:00Z"
    }
    const activeNewsWatchlist = {
      ...container,
      id: 8,
      name: "Morning News",
      domain: "news",
      status: "active",
      priority: "high",
      created_at: "2026-05-15T00:00:00Z",
      updated_at: "2026-05-15T00:00:00Z"
    }
    const items = [importedPlaceholder, activeNewsWatchlist]
    mocks.fetchWatchlistsMock.mockResolvedValueOnce({
      items,
      total: 2,
      has_more: false
    })

    render(<WatchlistsPlaygroundPage />)

    await waitFor(() => {
      expect(mocks.state.setSelectedWatchlistId).toHaveBeenCalledExactlyOnceWith(activeNewsWatchlist.id)
    })
  })

  it("uses the canonical alert for container loading and error states", async () => {
    mocks.state.selectedWatchlistId = null
    mocks.fetchWatchlistsMock.mockRejectedValueOnce(new Error("Backend is offline"))
    render(<WatchlistsPlaygroundPage />)

    const loadingTitle = screen.getByText("Loading Watchlists")
    expect(loadingTitle.closest('[data-ds-component="Alert"]')).toBeInTheDocument()

    const errorTitle = await screen.findByText("Watchlists unavailable")
    expect(errorTitle.closest('[data-ds-component="Alert"]')).toBeInTheDocument()
    expect(screen.getByText("Failed to load Watchlists")).toBeInTheDocument()
  })

  it("creates a News Watchlist through the canonical container-first flow and opens Feeds", async () => {
    const created = {
      ...container,
      id: 77,
      name: "Election integrity",
      domain: "news",
      priority: "medium",
      tags: ["elections"]
    }
    mocks.createWatchlistMock.mockImplementation(async () => {
      mocks.fetchWatchlistsMock.mockResolvedValue({ items: [created, container], total: 2 })
      return created
    })
    mocks.state.activeTab = "overview"
    mocks.state.selectedWatchlistId = container.id

    render(<WatchlistsPlaygroundPage />)

    fireEvent.click(await screen.findByTestId("watchlists-create-container"))
    const wizard = within(screen.getByRole("dialog", { name: "Create Watchlist" }))
    fireEvent.change(wizard.getByLabelText("Domain preset"), { target: { value: "news" } })
    fireEvent.change(wizard.getByLabelText("Watchlist name"), { target: { value: "Election integrity" } })
    fireEvent.change(wizard.getByLabelText("Objective"), {
      target: { value: "Track source diversity and recency" }
    })
    fireEvent.click(wizard.getByRole("button", { name: "Create without a briefing" }))

    await waitFor(() =>
      expect(mocks.createWatchlistMock).toHaveBeenCalledWith(
        expect.objectContaining({
          name: "Election integrity",
          objective: "Track source diversity and recency",
          domain: "news",
          priority: "medium",
          status: "active",
          tags: ["news"]
        })
      )
    )
    await waitFor(() => expect(mocks.state.setSelectedWatchlistId).toHaveBeenCalledWith(77))
    expect(mocks.state.setActiveTab).toHaveBeenCalledWith("sources")
  })

  it("creates a CTI Watchlist through the canonical container-first flow", async () => {
    const created = {
      ...container,
      id: 88,
      name: "Healthcare ransomware"
    }
    mocks.createWatchlistMock.mockImplementation(async () => {
      mocks.fetchWatchlistsMock.mockResolvedValue({ items: [created, container], total: 2 })
      return created
    })
    mocks.state.activeTab = "overview"
    mocks.state.selectedWatchlistId = container.id

    render(<WatchlistsPlaygroundPage />)

    fireEvent.click(await screen.findByTestId("watchlists-create-container"))
    const wizard = within(screen.getByRole("dialog", { name: "Create Watchlist" }))
    fireEvent.change(wizard.getByLabelText("Domain preset"), { target: { value: "cti_osint" } })
    fireEvent.change(wizard.getByLabelText("Watchlist name"), {
      target: { value: "Healthcare ransomware" }
    })
    fireEvent.change(wizard.getByLabelText("Objective"), {
      target: { value: "Find ransomware reports affecting hospitals" }
    })
    fireEvent.click(wizard.getByRole("button", { name: "Create without a briefing" }))

    await waitFor(() =>
      expect(mocks.createWatchlistMock).toHaveBeenCalledWith(
        expect.objectContaining({
          name: "Healthcare ransomware",
          objective: "Find ransomware reports affecting hospitals",
          domain: "cti_osint",
          priority: "high",
          tags: ["cti", "osint"]
        })
      )
    )
    await waitFor(() => expect(mocks.state.setSelectedWatchlistId).toHaveBeenCalledWith(88))
    expect(mocks.state.setActiveTab).toHaveBeenCalledWith("sources")
  })
})
