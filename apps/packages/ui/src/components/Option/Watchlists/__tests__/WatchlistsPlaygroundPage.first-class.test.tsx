// @vitest-environment jsdom

import React from "react"
import { act, cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react"
import { render } from "@/components/Option/Watchlists/shared/__tests__/render-with-watchlists-query"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { WatchlistsPlaygroundPage } from "../WatchlistsPlaygroundPage"
import { useTutorialStore } from "@/store/tutorials"
import { getTutorialById } from "@/tutorials"
import type { WatchlistTab } from "@/types/watchlists"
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
    activeTab: "sources" as WatchlistTab,
    pollingActive: false,
    selectedWatchlistId: null as number | null,
    setActiveTab: vi.fn((next: WatchlistTab) => {
      state.activeTab = next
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
    getWatchlistMock: vi.fn(),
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
  const Tooltip = ({ children }: any) => <>{children}</>
  return { ...actual, Alert, Button, Drawer, Input, Modal, Popover, Select, Switch, Tabs, Tooltip }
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
  getWatchlist: (...args: unknown[]) => mocks.getWatchlistMock(...args),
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
    { primary: "sources", secondary: "runs", tab: "Activity", content: "Runs tab" },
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

  it("exposes distinct canonical workflow controls on desktop and keeps mobile navigation constrained during the tour", async () => {
    setViewport(1024)
    mocks.state.activeTab = "overview"
    mocks.state.selectedWatchlistId = container.id
    useTutorialStore.getState().startTutorial("watchlists-basics")

    const view = render(<WatchlistsPlaygroundPage />)
    const tutorial = getTutorialById("watchlists-basics")
    const expectations = [
      { step: 1, label: "Setup & Health" },
      { step: 2, label: "Updates" },
      { step: 3, label: "Reports" }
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

    // On mobile viewports, active tutorial must not force the desktop tab strip.
    view.unmount()
    setViewport(420)
    render(<WatchlistsPlaygroundPage />)
    expect(await screen.findByTestId("watchlists-constrained-nav-trigger")).toBeInTheDocument()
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

  it("leads Overview with identity and Latest, with compact health pill and project controls in the header", async () => {
    mocks.state.activeTab = "overview"
    mocks.state.selectedWatchlistId = container.id
    render(<WatchlistsPlaygroundPage />)

    const identity = await screen.findByTestId("watchlists-container-shell")
    const latest = await screen.findByTestId("watchlists-overview-latest")
    expect(identity.compareDocumentPosition(latest) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    // Persistent full-width health bar is retired in favor of the compact workspace health pill.
    expect(screen.queryByTestId("watchlists-health-bar")).not.toBeInTheDocument()
    expect(screen.getByTestId("watchlists-health-pill")).toBeInTheDocument()

    expect(screen.getByTestId("watchlists-create-container")).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("watchlists-more-actions"))
    expect(screen.getByTestId("watchlists-edit-container")).toBeInTheDocument()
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

    fireEvent.click(await screen.findByTestId("watchlists-more-actions"))
    fireEvent.click(screen.getByTestId("watchlists-edit-container"))
    fireEvent.click(screen.getByTestId("watchlists-delete-container"))
    expect(mocks.deleteWatchlistMock).not.toHaveBeenCalled()

    const confirm = screen.getByRole("dialog", { name: "Delete Healthcare ransomware?" })
    expect(confirm).toHaveTextContent("Its monitors stop running")
    fireEvent.click(within(confirm).getByRole("button", { name: "Delete Watchlist" }))

    await waitFor(() => expect(mocks.deleteWatchlistMock).toHaveBeenCalledWith(container.id))
    expect(mocks.updateWatchlistJobMock).toHaveBeenCalledWith(3, { active: false })
  })

  const catalog = Array.from({ length: 101 }, (_, i) => ({ ...container, id: 1000 + i, name: `Workspace ${i + 1}` }))
  const serveCatalog = () => {
    mocks.fetchWatchlistsMock.mockImplementation(async ({ page, size }) => ({
      items: catalog.slice((page - 1) * size, page * size), total: catalog.length
    }))
  }

  it("restores a saved workspace beyond the first catalog page and browses later workspaces on demand", async () => {
    serveCatalog()
    localStorage.setItem("watchlists:last-selected:v1", "1100")
    mocks.getWatchlistMock.mockResolvedValue(catalog[100])
    const view = render(<WatchlistsPlaygroundPage />)
    await waitFor(() => expect(mocks.state.setSelectedWatchlistId).toHaveBeenCalledWith(1100))
    view.rerender(<WatchlistsPlaygroundPage />)
    expect(await screen.findByRole("heading", { name: "Workspace 101" })).toBeInTheDocument()
    expect(mocks.state.setSelectedWatchlistId).not.toHaveBeenCalledWith(1000)
    expect(mocks.getWatchlistMock).toHaveBeenCalledWith(1100, expect.any(AbortSignal))
    expect(mocks.fetchWatchlistsMock.mock.calls.map(([p]) => p)).toEqual([{ page: 1, size: 100, include_summary: true }])

    const selector = screen.getByTestId("watchlists-container-selector")
    fireEvent.change(selector, { target: { value: "1000" } })
    view.rerender(<WatchlistsPlaygroundPage />)
    await screen.findByRole("heading", { name: "Workspace 1" })
    fireEvent.click(within(screen.getByRole("navigation", { name: "Watchlist pages" })).getByRole("button", { name: "Next" }))
    await waitFor(() => expect(within(selector).getByRole("option", { name: "Workspace 101" })).toBeInTheDocument())
    expect(screen.getByRole("heading", { name: "Workspace 1" })).toBeInTheDocument()
    fireEvent.change(selector, { target: { value: "1100" } })
    view.rerender(<WatchlistsPlaygroundPage />)
    expect(await screen.findByRole("heading", { name: "Workspace 101" })).toBeInTheDocument()
    expect(mocks.fetchWatchlistsMock.mock.calls.map(([p]) => p)).toEqual([
      { page: 1, size: 100, include_summary: true },
      { page: 2, size: 100, include_summary: true }
    ])
  })

  it("opens a watchlist from the final page of All watchlists while preserving the active selection during paging", async () => {
    serveCatalog()
    mocks.state.activeTab = "all"
    mocks.state.selectedWatchlistId = 1000
    render(<WatchlistsPlaygroundPage />)
    const all = await screen.findByTestId("watchlists-all")
    await within(all).findByRole("button", { name: "Workspace 1" })
    const nav = screen.getByRole("navigation", { name: "Watchlist pages" })
    fireEvent.click(within(nav).getByRole("button", { name: "Next" }))
    const last = await within(all).findByRole("button", { name: "Workspace 101" })
    expect(within(all).queryByRole("button", { name: "Workspace 1" })).not.toBeInTheDocument()
    expect(screen.getByTestId("watchlists-container-selector")).toHaveValue("all")
    expect(mocks.state.setSelectedWatchlistId).not.toHaveBeenCalled()
    fireEvent.click(last)
    expect(mocks.state.setSelectedWatchlistId).toHaveBeenLastCalledWith(1100)
    expect(mocks.state.setActiveTab).toHaveBeenLastCalledWith("overview")
  })

  it("retries a transient saved-workspace lookup without substituting a first-page workspace", async () => {
    serveCatalog()
    mocks.state.selectedWatchlistId = 1100
    mocks.getWatchlistMock.mockRejectedValueOnce(Object.assign(new Error("Service unavailable"), { status: 503 })).mockResolvedValueOnce(catalog[100])
    render(<WatchlistsPlaygroundPage />)
    const alert = await screen.findByTestId("watchlists-container-error")
    expect(mocks.state.setSelectedWatchlistId).not.toHaveBeenCalled()
    expect(screen.queryByText("Sources tab")).not.toBeInTheDocument()
    fireEvent.click(within(alert).getByRole("button", { name: "Retry" }))
    expect(await screen.findByRole("heading", { name: "Workspace 101" })).toBeInTheDocument()
    expect(mocks.getWatchlistMock).toHaveBeenCalledTimes(2)
    expect(mocks.fetchWatchlistsMock).toHaveBeenCalledTimes(1)
  })

  it("keeps the current workspace usable while retrying a failed catalog page", async () => {
    mocks.state.selectedWatchlistId = 1000
    mocks.fetchWatchlistsMock.mockResolvedValueOnce({ items: catalog.slice(0, 100), total: 101 })
      .mockRejectedValueOnce(new Error("Temporary page failure"))
      .mockResolvedValueOnce({ items: catalog.slice(100), total: 101 })
    render(<WatchlistsPlaygroundPage />)
    const nav = await screen.findByRole("navigation", { name: "Watchlist pages" })
    fireEvent.click(within(nav).getByRole("button", { name: "Next" }))
    const alert = await screen.findByRole("alert", { name: "" })
    expect(screen.getByRole("heading", { name: "Workspace 1" })).toBeInTheDocument()
    fireEvent.click(within(alert).getByRole("button", { name: "Retry" }))
    await within(screen.getByTestId("watchlists-container-selector")).findByRole("option", { name: "Workspace 101" })
    expect(mocks.fetchWatchlistsMock.mock.calls.map(([params]) => params.page)).toEqual([1, 2, 2])
  })

  it("ignores an old target lookup after the current workspace changes", async () => {
    serveCatalog()
    mocks.state.selectedWatchlistId = 1100
    let complete!: (value: typeof catalog[number]) => void
    mocks.getWatchlistMock.mockImplementationOnce(() => new Promise(resolve => { complete = resolve }))
    const view = render(<WatchlistsPlaygroundPage />)
    await waitFor(() => expect(mocks.getWatchlistMock).toHaveBeenCalledOnce())
    mocks.state.selectedWatchlistId = 1000
    view.rerender(<WatchlistsPlaygroundPage />)
    await screen.findByRole("heading", { name: "Workspace 1" })
    await act(async () => complete(catalog[100]))
    expect(screen.getByRole("heading", { name: "Workspace 1" })).toBeInTheDocument()
    expect(mocks.state.setSelectedWatchlistId).not.toHaveBeenCalledWith(1100)
  })

  it("falls back to an available workspace when the saved off-page workspace was deleted", async () => {
    serveCatalog()
    mocks.state.selectedWatchlistId = 7000
    mocks.getWatchlistMock.mockRejectedValueOnce(Object.assign(new Error("Not found"), { status: 404 }))
    const view = render(<WatchlistsPlaygroundPage />)
    await waitFor(() => expect(mocks.state.setSelectedWatchlistId).toHaveBeenCalledWith(1000))
    view.rerender(<WatchlistsPlaygroundPage />)
    expect(await screen.findByRole("heading", { name: "Workspace 1" })).toBeInTheDocument()
    expect(mocks.getWatchlistMock).toHaveBeenCalledExactlyOnceWith(7000, expect.any(AbortSignal))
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
