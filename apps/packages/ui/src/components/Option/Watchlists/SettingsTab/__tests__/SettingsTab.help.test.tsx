import React from "react"
import { fireEvent, screen, waitFor, within } from "@testing-library/react"
import { render } from "@/components/Option/Watchlists/shared/__tests__/render-with-watchlists-query"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { SettingsTab } from "../SettingsTab"
import { WATCHLISTS_HELP_DOCS } from "../../shared/help-docs"
import { setViewport } from "../../__tests__/test-utils/viewport"

const createLocalStorageMock = (): Storage => {
  const values = new Map<string, string>()

  return {
    get length() {
      return values.size
    },
    clear: () => values.clear(),
    getItem: (key: string) => values.get(key) ?? null,
    key: (index: number) => Array.from(values.keys())[index] ?? null,
    removeItem: (key: string) => {
      values.delete(key)
    },
    setItem: (key: string, value: string) => {
      values.set(key, value)
    }
  }
}

let testLocalStorage: Storage | undefined

const ensureLocalStorage = (): void => {
  testLocalStorage ??= createLocalStorageMock()
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: testLocalStorage
  })
  Object.defineProperty(window, "localStorage", {
    configurable: true,
    value: testLocalStorage
  })
}

const mocks = vi.hoisted(() => ({
  getWatchlistSettingsMock: vi.fn(),
  fetchWatchlistJobsMock: vi.fn(),
  fetchClaimClustersMock: vi.fn(),
  fetchJobClaimClustersMock: vi.fn(),
  subscribeJobToClusterMock: vi.fn(),
  unsubscribeJobFromClusterMock: vi.fn(),
  messageErrorMock: vi.fn(),
  selectedWatchlistId: 42 as number | null
}))

vi.mock("react-i18next", () => {
  const t = (_key: string, defaultValue?: unknown, values?: Record<string, unknown>) =>
    typeof defaultValue === "string"
      ? defaultValue.replace(/\{\{(\w+)\}\}/g, (_match, token) => {
          const value = values?.[token]
          return value == null ? "" : String(value)
        })
      : _key

  return { useTranslation: () => ({ t }) }
})

vi.mock("antd", () => {
  const Button = ({ children, onClick, loading: _loading, ...rest }: any) => (
    <button type="button" {...rest} onClick={() => onClick?.()}>
      {children}
    </button>
  )
  const Card = ({ title, children, ...rest }: any) => (
    <section data-testid={rest["data-testid"]}>
      <h2>{title}</h2>
      {children}
    </section>
  )
  const DescriptionsComponent = ({ children }: any) => <div>{children}</div>
  ;(DescriptionsComponent as any).Item = ({ label, children }: any) => (
    <div>
      <strong>{label}</strong>
      <span>{children}</span>
    </div>
  )
  const Input = {
    Search: ({ value, onChange, onSearch, ...rest }: any) => (
      <input
        data-testid={rest["data-testid"]}
        aria-label={rest["aria-label"]}
        placeholder={rest.placeholder}
        value={value || ""}
        onChange={(event) => onChange?.(event)}
        onKeyDown={(event) => {
          if (event.key === "Enter") onSearch?.(value)
        }}
      />
    )
  }
  const Select = ({ options = [], value, onChange, ...rest }: any) => (
    <select
      data-testid={rest["data-testid"]}
      value={value ?? ""}
      onChange={(event) => onChange?.(event.currentTarget.value || null)}
    >
      <option value="" />
      {options.map((option: any) => (
        <option key={String(option.value)} value={String(option.value)}>
          {String(option.label)}
        </option>
      ))}
    </select>
  )
  const Skeleton = () => <div>Loading...</div>
  const Switch = ({
    checked,
    onChange,
    disabled,
    loading: _loading,
    checkedChildren,
    unCheckedChildren,
    ...rest
  }: any) => (
    <button
      type="button"
      role="switch"
      aria-checked={checked ? "true" : "false"}
      disabled={Boolean(disabled)}
      onClick={() => onChange?.(!checked)}
      {...rest}
    >
      {checked ? checkedChildren || "On" : unCheckedChildren || "Off"}
    </button>
  )
  const Table = ({ dataSource = [], columns = [], ...rest }: any) => (
    <table data-testid={rest["data-testid"] || "settings-clusters-table"}>
      <tbody>
        {dataSource.map((record: any, rowIndex: number) => (
          <tr key={record.id ?? rowIndex}>
            {columns.map((column: any, columnIndex: number) => {
              const key = String(column.key ?? column.dataIndex ?? columnIndex)
              const value = column.dataIndex ? record[column.dataIndex] : undefined
              const content = column.render
                ? column.render(value, record, rowIndex)
                : value
              return <td key={key}>{content}</td>
            })}
          </tr>
        ))}
      </tbody>
    </table>
  )
  const Tooltip = ({ title, children }: any) => (
    <div>
      {children}
      {title}
    </div>
  )
  const Popover = ({ title, content, children }: any) => (
    <div>
      {children}
      {title}
      {content}
    </div>
  )

  return {
    Button,
    Card,
    Descriptions: DescriptionsComponent,
    Empty: ({ description }: any) => <div>{description}</div>,
    Input,
    Popover,
    Select,
    Skeleton,
    Switch,
    Table,
    Tooltip,
    message: {
      error: mocks.messageErrorMock,
      success: vi.fn(),
      warning: vi.fn()
    }
  }
})

vi.mock("@/store/watchlists", () => ({
  useWatchlistsStore: (selector: (state: Record<string, any>) => unknown) =>
    selector({
      selectedWatchlistId: mocks.selectedWatchlistId,
      settings: {
        default_output_ttl_seconds: 86400,
        temporary_output_ttl_seconds: 3600
      },
      settingsLoading: false,
      setSettings: vi.fn(),
      setSettingsLoading: vi.fn()
    })
}))

vi.mock("@/services/watchlists", () => ({
  fetchClaimClusters: (...args: any[]) => mocks.fetchClaimClustersMock(...args),
  fetchJobClaimClusters: (...args: any[]) => mocks.fetchJobClaimClustersMock(...args),
  fetchWatchlistJobs: (...args: any[]) => mocks.fetchWatchlistJobsMock(...args),
  getWatchlistSettings: (...args: any[]) => mocks.getWatchlistSettingsMock(...args),
  subscribeJobToCluster: (...args: any[]) => mocks.subscribeJobToClusterMock(...args),
  unsubscribeJobFromCluster: (...args: any[]) => mocks.unsubscribeJobFromClusterMock(...args)
}))

vi.mock("@/utils/dateFormatters", () => ({
  formatRelativeTime: () => "just now"
}))

describe("SettingsTab contextual help", () => {
  const originalDiagnosticsFlag = process.env.NEXT_PUBLIC_WATCHLISTS_SHOW_INTERNAL_DIAGNOSTICS

  beforeEach(() => {
    vi.clearAllMocks()
    mocks.selectedWatchlistId = 42
    ensureLocalStorage()
    localStorage.clear()
    setViewport(1024)
    delete process.env.NEXT_PUBLIC_WATCHLISTS_SHOW_INTERNAL_DIAGNOSTICS
    mocks.getWatchlistSettingsMock.mockResolvedValue({
      default_output_ttl_seconds: 86400,
      temporary_output_ttl_seconds: 3600
    })
    mocks.fetchWatchlistJobsMock.mockResolvedValue({ items: [], total: 0, has_more: false })
    mocks.fetchClaimClustersMock.mockResolvedValue([])
    mocks.fetchJobClaimClustersMock.mockResolvedValue([])
    mocks.subscribeJobToClusterMock.mockResolvedValue(undefined)
    mocks.unsubscribeJobFromClusterMock.mockResolvedValue(undefined)
  })

  afterEach(() => {
    vi.useRealTimers()
    if (originalDiagnosticsFlag == null) {
      delete process.env.NEXT_PUBLIC_WATCHLISTS_SHOW_INTERNAL_DIAGNOSTICS
      return
    }
    process.env.NEXT_PUBLIC_WATCHLISTS_SHOW_INTERNAL_DIAGNOSTICS = originalDiagnosticsFlag
  })

  it("shows claim cluster explanation with docs link and help trigger", async () => {
    render(<SettingsTab />)

    await waitFor(() => {
      expect(
        screen.getByText("Tracked topics")
      ).toBeInTheDocument()
    })

    expect(screen.getByTestId("watchlists-help-claimClusters")).toBeInTheDocument()
    const links = screen.getAllByRole("link", { name: "Learn more" })
    expect(
      links.some((link) => link.getAttribute("href") === WATCHLISTS_HELP_DOCS.claimClusters)
    ).toBe(true)
    expect(screen.getByTestId("settings-notifications-link")).toHaveAttribute("href", "/notifications")
  })

  it("renders settings guidance with design-system Alert primitives", async () => {
    const { container } = render(<SettingsTab />)

    await waitFor(() => {
      expect(
        screen.getByText("Set on the server by an administrator.")
      ).toBeInTheDocument()
    })

    const alerts = Array.from(
      container.querySelectorAll('[data-ds-component="Alert"]')
    )
    expect(alerts).toHaveLength(2)
    expect(
      alerts.some((alert) =>
        within(alert as HTMLElement).queryByText(
          "Set on the server by an administrator."
        )
      )
    ).toBe(true)
    expect(
      alerts.some((alert) =>
        within(alert as HTMLElement).queryByText(
          "Choose a monitor to turn tracked topics on or off."
        )
      )
    ).toBe(true)
  })

  it("hides internal diagnostics by default", async () => {
    render(<SettingsTab />)

    await waitFor(() => {
      expect(
        screen.getByText("Tracked topics")
      ).toBeInTheDocument()
    })

    expect(screen.queryByText("Internal diagnostics")).not.toBeInTheDocument()
    expect(screen.queryByText("Phase 3 Readiness")).not.toBeInTheDocument()
  })

  it("shows internal diagnostics when explicitly enabled", async () => {
    process.env.NEXT_PUBLIC_WATCHLISTS_SHOW_INTERNAL_DIAGNOSTICS = "true"
    render(<SettingsTab />)

    await waitFor(() => {
      expect(screen.getByText("Internal diagnostics")).toBeInTheDocument()
    })
  })

  it("does not expose the retired onboarding mode preference", async () => {
    render(<SettingsTab />)

    await waitFor(() => {
      expect(screen.getByText("How long reports are kept")).toBeInTheDocument()
    })

    expect(screen.queryByText("Onboarding")).not.toBeInTheDocument()
    expect(screen.queryByTestId("watchlists-settings-onboarding-path-select")).not.toBeInTheDocument()
    expect(screen.queryByText("Beginner (guided)")).not.toBeInTheDocument()
    expect(screen.queryByText("Advanced (direct forms)")).not.toBeInTheDocument()
  })

  it("renders tracked-topic subscriptions as constrained cards instead of a table", async () => {
    setViewport(420)
    mocks.fetchWatchlistJobsMock.mockResolvedValue({
      items: [{ id: 17, watchlist_id: 42, name: "CVE monitor" }],
      total: 1,
      has_more: false
    })
    mocks.fetchClaimClustersMock.mockResolvedValue([
      {
        id: 44,
        summary: "OpenSSL vulnerability cluster",
        canonical_claim_text: "OpenSSL advisory",
        member_count: 7,
        updated_at: "2026-02-24T12:00:00Z"
      }
    ])
    mocks.fetchJobClaimClustersMock.mockResolvedValue([{ cluster_id: 44 }])

    render(<SettingsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("settings-clusters-constrained-list")).toBeInTheDocument()
    })

    expect(screen.queryByTestId("settings-clusters-table")).not.toBeInTheDocument()
    expect(screen.getByText("OpenSSL vulnerability cluster")).toBeInTheDocument()
    expect(
      screen.getByRole("switch", { name: /Toggle subscription for OpenSSL vulnerability cluster/i })
    ).toBeInTheDocument()
  })

  it("scopes monitor lookup to selectedWatchlistId and keeps cleared monitor selection null", async () => {
    mocks.fetchWatchlistJobsMock.mockResolvedValue({
      items: [
        { id: 17, watchlist_id: 42, name: "Watchlist 42 Monitor" },
        { id: 99, watchlist_id: 99, name: "Other Watchlist Monitor" }
      ],
      total: 2,
      has_more: false
    })

    render(<SettingsTab />)

    await waitFor(() => {
      expect(mocks.fetchWatchlistJobsMock).toHaveBeenCalledWith(
        { watchlist_id: 42, page: 1, size: 200 },
        expect.any(AbortSignal)
      )
    })

    const monitorSelect = screen.getByTestId("settings-monitor-select") as HTMLSelectElement
    await waitFor(() => expect(monitorSelect.value).toBe("17"))
    expect(within(monitorSelect).queryByRole("option", { name: "Other Watchlist Monitor" })).toBeNull()

    // Explicitly clearing should keep selection empty rather than snapping back to jobs[0].
    fireEvent.change(monitorSelect, { target: { value: "" } })
    await waitFor(() => expect(monitorSelect.value).toBe(""))
    expect(
      screen.getByText("Choose a monitor to turn tracked topics on or off.")
    ).toBeInTheDocument()
  })

  it("debounces tracked topic cluster search by 300ms", async () => {
    render(<SettingsTab />)

    await waitFor(() => {
      expect(mocks.fetchClaimClustersMock).toHaveBeenCalledTimes(1)
    })

    mocks.fetchClaimClustersMock.mockClear()
    const searchInput = screen.getByTestId("settings-clusters-search")

    fireEvent.change(searchInput, { target: { value: "o" } })
    fireEvent.change(searchInput, { target: { value: "op" } })
    fireEvent.change(searchInput, { target: { value: "openssl" } })

    expect(mocks.fetchClaimClustersMock).not.toHaveBeenCalled()

    await waitFor(
      () => {
        expect(mocks.fetchClaimClustersMock).toHaveBeenCalledTimes(1)
        expect(mocks.fetchClaimClustersMock).toHaveBeenCalledWith(
          { limit: 200, offset: 0, keyword: "openssl" },
          expect.any(AbortSignal)
        )
      },
      { timeout: 1500 }
    )
  })

  it("renders Tracked topics independently even when getWatchlistSettings fails", async () => {
    mocks.getWatchlistSettingsMock.mockRejectedValue(new Error("settings offline"))
    mocks.fetchClaimClustersMock.mockResolvedValue([
      {
        id: 55,
        summary: "Kernel security cluster",
        member_count: 3,
        updated_at: "2026-02-24T12:00:00Z"
      }
    ])

    render(<SettingsTab />)

    expect(await screen.findByText("Settings unavailable")).toBeInTheDocument()
    expect(await screen.findByTestId("settings-tracked-topics-card")).toBeInTheDocument()
    expect(await screen.findByText("Kernel security cluster")).toBeInTheDocument()
  })
})
