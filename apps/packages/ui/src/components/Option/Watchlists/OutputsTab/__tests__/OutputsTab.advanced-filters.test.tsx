import React from "react"
import { fireEvent, screen, waitFor } from "@testing-library/react"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { OutputsTab } from "../OutputsTab"

const STORAGE_KEY = "watchlists:outputs:advanced-filters:v1"

const mocks = vi.hoisted(() => ({
  createWatchlistOutputMock: vi.fn(),
  fetchWatchlistJobsMock: vi.fn(),
  fetchWatchlistOutputsMock: vi.fn(),
  fetchWatchlistTemplatesMock: vi.fn(),
  downloadWatchlistOutputMock: vi.fn(),
  trackWatchlistsOnboardingTelemetryMock: vi.fn(),
  storeStateRef: { current: {} as Record<string, any> }
}))

vi.mock("react-i18next", async () => {
  const { watchlistsT } = await import("@/components/Option/Watchlists/shared/__tests__/watchlists-test-t")
  return { useTranslation: () => ({ t: watchlistsT }) }
})

vi.mock("antd", () => {
  const Select = ({ value, onChange, options = [], allowClear, ...rest }: any) => (
    <select
      data-testid={rest["data-testid"] || "antd-select"}
      value={value == null ? "" : String(value)}
      onChange={(event) => {
        const next = event.currentTarget.value
        onChange?.(next === "" ? null : next)
      }}
    >
      {allowClear ? <option value="" /> : null}
      {options.map((option: any) => (
        <option key={String(option.value)} value={String(option.value)} disabled={Boolean(option.disabled)}>
          {String(option.label)}
        </option>
      ))}
    </select>
  )

  const Button = ({ children, onClick, loading, ...rest }: any) => (
    <button type="button" disabled={Boolean(loading)} onClick={() => onClick?.()} {...rest}>
      {children}
    </button>
  )

  const Table = ({ dataSource = [], pagination }: any) => (
    <div data-testid="outputs-table-rows" data-pagination-total={pagination?.total ?? ""}>
      {dataSource.length}
    </div>
  )
  const Alert = ({ title, message, description, action, ...rest }: any) => (
    <div data-testid={rest["data-testid"] || "outputs-alert"}>
      <div>{title ?? message}</div>
      <div>{description}</div>
      {action}
    </div>
  )
  const Space = ({ children }: any) => <>{children}</>
  const Tag = ({ children }: any) => <span>{children}</span>
  const Tooltip = ({ children }: any) => <>{children}</>
  const Modal = ({ open, children }: any) => (open ? <div>{children}</div> : null)
  const Input = ({ value, onChange, ...rest }: any) => (
    <input
      value={value || ""}
      onChange={(event) => onChange?.(event)}
      {...rest}
    />
  )
  const InputNumber = ({ value, onChange, ...rest }: any) => (
    <input
      type="number"
      value={value ?? ""}
      onChange={(event) => onChange?.(Number(event.currentTarget.value))}
      {...rest}
    />
  )

  return {
    Alert,
    Button,
    Input,
    InputNumber,
    Modal,
    Select,
    Space,
    Table,
    Tag,
    Tooltip,
    message: {
      success: vi.fn(),
      error: vi.fn()
    }
  }
})

vi.mock("@/utils/dateFormatters", () => ({
  formatRelativeTime: () => "just now"
}))

vi.mock("@/services/watchlists", () => ({
  createWatchlistOutput: (...args: any[]) => mocks.createWatchlistOutputMock(...args),
  fetchWatchlistJobs: (...args: any[]) => mocks.fetchWatchlistJobsMock(...args),
  fetchWatchlists: async () => ({ items: [], total: 0 }),
  fetchWatchlistOutputs: (...args: any[]) => mocks.fetchWatchlistOutputsMock(...args),
  fetchWatchlistTemplates: (...args: any[]) => mocks.fetchWatchlistTemplatesMock(...args),
  downloadWatchlistOutput: (...args: any[]) => mocks.downloadWatchlistOutputMock(...args)
}))

vi.mock("@/utils/watchlists-onboarding-telemetry", () => ({
  trackWatchlistsOnboardingTelemetry: (...args: any[]) =>
    mocks.trackWatchlistsOnboardingTelemetryMock(...args)
}))

vi.mock("@/store/watchlists", () => ({
  useWatchlistsStore: (selector: (state: any) => unknown) => selector(mocks.storeStateRef.current)
}))

vi.mock("@/utils/watchlists-onboarding-telemetry", () => ({
  trackWatchlistsOnboardingTelemetry: (...args: any[]) =>
    mocks.trackWatchlistsOnboardingTelemetryMock(...args)
}))

vi.mock("../OutputPreviewDrawer", () => ({
  OutputPreviewDrawer: () => null
}))

const baseState = (overrides: Record<string, unknown> = {}) => ({
  outputsPage: 1,
  outputsPageSize: 20,
  outputsJobFilter: null,
  outputsRunFilter: null,
  outputPreviewOpen: false,
  selectedOutputId: null,
  setOutputsPage: vi.fn(),
  setOutputsPageSize: vi.fn(),
  setOutputsJobFilter: vi.fn(),
  setOutputsRunFilter: vi.fn(),
  setRunsJobFilter: vi.fn(),
  setRunsStatusFilter: vi.fn(),
  setActiveTab: vi.fn(),
  openOutputPreview: vi.fn(),
  closeOutputPreview: vi.fn(),
  ...overrides
})

const buildOutput = (id: number, deliveryStatus: string) => ({
  id,
  job_id: 8,
  run_id: 40 + id,
  title: `Output ${id}`,
  format: "md",
  content: "body",
  storage_path: null,
  metadata: {
    deliveries: [
      {
        channel: "email",
        status: deliveryStatus
      }
    ]
  },
  expires_at: null,
  expired: false,
  created_at: "2026-02-23T10:00:00Z"
})

describe("OutputsTab advanced filters disclosure", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    localStorage.removeItem(STORAGE_KEY)
    mocks.storeStateRef.current = baseState()
    mocks.fetchWatchlistOutputsMock.mockResolvedValue({ items: [], total: 0, has_more: false })
    mocks.fetchWatchlistJobsMock.mockResolvedValue({ items: [{ id: 8, name: "Weekly Digest" }], total: 1, has_more: false })
    mocks.fetchWatchlistTemplatesMock.mockResolvedValue({ items: [] })
    mocks.createWatchlistOutputMock.mockResolvedValue({})
    mocks.downloadWatchlistOutputMock.mockResolvedValue("")
  })

  it("starts collapsed, toggles open, and persists disclosure state", async () => {
    render(<OutputsTab />)

    expect(screen.queryByTestId("watchlists-outputs-job-filter")).not.toBeInTheDocument()
    expect(screen.queryByTestId("watchlists-outputs-run-filter")).not.toBeInTheDocument()
    const toggle = screen.getByTestId("watchlists-outputs-advanced-toggle")
    expect(toggle).toHaveAttribute("aria-expanded", "false")
    fireEvent.click(toggle)
    expect(toggle).toHaveAttribute("aria-expanded", "true")
    expect(screen.getByTestId("watchlists-outputs-job-filter")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-outputs-run-filter")).toBeInTheDocument()

    await waitFor(() => {
      expect(localStorage.getItem(STORAGE_KEY)).toBe("1")
    })
  })

  it("auto-opens when an output filter is active", () => {
    mocks.storeStateRef.current = baseState({ outputsJobFilter: 8 })

    render(<OutputsTab />)

    expect(screen.getByTestId("watchlists-outputs-job-filter")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-outputs-run-filter")).toBeInTheDocument()
  })

  it("auto-opens when a run filter is active", () => {
    mocks.storeStateRef.current = baseState({ outputsRunFilter: 42 })

    render(<OutputsTab />)

    expect(screen.getByTestId("watchlists-outputs-job-filter")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-outputs-run-filter")).toBeInTheDocument()
  })

  it("sends delivery_status filter to the server and preserves server total for pagination", async () => {
    const setOutputsPage = vi.fn()
    mocks.storeStateRef.current = baseState({ setOutputsPage })
    mocks.fetchWatchlistOutputsMock.mockImplementation(async (params: Record<string, unknown> = {}) => {
      if (params.delivery_status === "failed") {
        return { items: [buildOutput(1, "failed")], total: 35, has_more: true }
      }
      return {
        items: [buildOutput(1, "failed"), buildOutput(2, "sent")],
        total: 50,
        has_more: true
      }
    })

    render(<OutputsTab />)

    fireEvent.click(screen.getByTestId("watchlists-outputs-advanced-toggle"))
    expect(screen.getByTestId("watchlists-outputs-delivery-filter")).toBeInTheDocument()
    await waitFor(() => {
      expect(screen.getByTestId("outputs-table-rows")).toHaveTextContent("2")
      expect(screen.getByTestId("outputs-table-rows")).toHaveAttribute("data-pagination-total", "50")
    })

    fireEvent.change(screen.getByTestId("watchlists-outputs-delivery-filter"), {
      target: { value: "failed" }
    })

    expect(setOutputsPage).toHaveBeenCalledWith(1)
    await waitFor(() => {
      expect(mocks.fetchWatchlistOutputsMock).toHaveBeenCalledWith(
        expect.objectContaining({ delivery_status: "failed", page: 1, size: 20 }),
        expect.any(AbortSignal)
      )
      expect(screen.getByTestId("outputs-table-rows")).toHaveTextContent("1")
      expect(screen.getByTestId("outputs-table-rows")).toHaveAttribute("data-pagination-total", "35")
    })
  })

  it("highlights delivery issues and links remediation actions", async () => {
    const setRunsStatusFilter = vi.fn()
    const setRunsJobFilter = vi.fn()
    const setActiveTab = vi.fn()
    const setOutputsPage = vi.fn()

    mocks.fetchWatchlistOutputsMock.mockImplementation(async (params: Record<string, unknown> = {}) => {
      if (params.delivery_status === "issues") {
        return { items: [buildOutput(1, "failed")], total: 14, has_more: false }
      }
      return { items: [buildOutput(1, "failed"), buildOutput(2, "sent")], total: 2, has_more: false }
    })
    mocks.storeStateRef.current = baseState({
      setRunsStatusFilter,
      setRunsJobFilter,
      setActiveTab,
      setOutputsPage
    })

    render(<OutputsTab />)

    const deliveryIssuesBanner = await screen.findByTestId("watchlists-outputs-delivery-issues-banner")
    expect(deliveryIssuesBanner).toHaveAttribute("data-ds-component", "Alert")
    expect(deliveryIssuesBanner).toHaveTextContent(
      "Delivery issues detected in 1 report."
    )
    await waitFor(() => expect(screen.getByTestId("outputs-table-rows")).toHaveTextContent("2"))

    fireEvent.click(screen.getByTestId("watchlists-outputs-banner-show-failed"))

    expect(setOutputsPage).toHaveBeenCalledWith(1)
    await waitFor(() => {
      expect(mocks.fetchWatchlistOutputsMock).toHaveBeenCalledWith(
        expect.objectContaining({ delivery_status: "issues", page: 1, size: 20 }),
        expect.any(AbortSignal)
      )
      expect(screen.getByTestId("outputs-table-rows")).toHaveTextContent("1")
      expect(screen.getByTestId("outputs-table-rows")).toHaveAttribute("data-pagination-total", "14")
    })

    fireEvent.click(screen.getByTestId("watchlists-outputs-banner-open-runs"))

    expect(setRunsStatusFilter).toHaveBeenCalledWith("failed,partial")
    expect(setRunsJobFilter).toHaveBeenCalledWith(null)
    expect(setActiveTab).toHaveBeenCalledWith("runs")
  })

  it("tracks first output milestone when outputs load returns items", async () => {
    mocks.fetchWatchlistOutputsMock.mockResolvedValue({
      items: [buildOutput(501, "sent")],
      total: 1,
      has_more: false
    })

    render(<OutputsTab />)

    await waitFor(() => {
      expect(mocks.trackWatchlistsOnboardingTelemetryMock).toHaveBeenCalledWith({
        type: "first_output_succeeded",
        outputId: 501,
        format: "md"
      })
    })
  })
})
