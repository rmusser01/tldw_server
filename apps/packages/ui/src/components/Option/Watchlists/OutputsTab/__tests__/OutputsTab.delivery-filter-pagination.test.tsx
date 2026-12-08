// @vitest-environment jsdom

import React from "react"
import { fireEvent, screen, waitFor } from "@testing-library/react"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { OutputsTab } from "../OutputsTab"

const mocks = vi.hoisted(() => ({
  fetchWatchlistJobsMock: vi.fn(),
  fetchWatchlistOutputsMock: vi.fn(),
  fetchWatchlistTemplatesMock: vi.fn(),
  isConstrained: false,
  storeStateRef: { current: {} as Record<string, any> }
}))

vi.mock("react-i18next", async () => {
  const { watchlistsT } = await import("@/components/Option/Watchlists/shared/__tests__/watchlists-test-t")
  return { useTranslation: () => ({ t: watchlistsT }) }
})

vi.mock("../../shared/useWatchlistsViewport", () => ({
  useWatchlistsViewport: () => ({ isConstrained: mocks.isConstrained })
}))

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
        <option key={String(option.value)} value={String(option.value)}>
          {String(option.label)}
        </option>
      ))}
    </select>
  )
  const Button = ({ children, onClick, loading, disabled, ...rest }: any) => (
    <button type="button" disabled={Boolean(loading || disabled)} onClick={() => onClick?.()} {...rest}>
      {children}
    </button>
  )
  const Table = ({ dataSource = [], pagination }: any) => (
    <div
      data-testid="outputs-table"
      data-total={pagination?.total ?? 0}
      data-current={pagination?.current ?? 1}
    >
      {dataSource.map((item: any) => (
        <div key={item.id} data-testid={`output-row-${item.id}`}>
          {item.title}
        </div>
      ))}
      <button
        type="button"
        data-testid="outputs-table-next-page"
        onClick={() => pagination?.onChange?.((pagination?.current ?? 1) + 1, pagination?.pageSize ?? 2)}
      >
        Next page
      </button>
    </div>
  )
  const Alert = ({ title, description, action, ...rest }: any) => (
    <div data-testid={rest["data-testid"] || "outputs-alert"}>
      <div>{title}</div>
      <div>{description}</div>
      {action}
    </div>
  )
  const Space = ({ children }: any) => <>{children}</>
  const Tag = ({ children }: any) => <span>{children}</span>
  const Tooltip = ({ children }: any) => <>{children}</>
  const Modal = ({ open, children }: any) => (open ? <div>{children}</div> : null)
  const Input = ({ value, onChange, ...rest }: any) => (
    <input value={value || ""} onChange={(e) => onChange?.(e)} {...rest} />
  )
  const InputNumber = ({ value, onChange, ...rest }: any) => (
    <input type="number" value={value ?? ""} onChange={(e) => onChange?.(Number(e.currentTarget.value))} {...rest} />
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
    message: { success: vi.fn(), error: vi.fn() }
  }
})

vi.mock("@/utils/dateFormatters", () => ({ formatRelativeTime: () => "just now" }))

vi.mock("@/services/watchlists", () => ({
  createWatchlistOutput: vi.fn(),
  downloadWatchlistOutput: vi.fn(),
  downloadWatchlistOutputBinary: vi.fn(),
  fetchWatchlistJobs: (...args: any[]) => mocks.fetchWatchlistJobsMock(...args),
  fetchWatchlistOutputs: (...args: any[]) => mocks.fetchWatchlistOutputsMock(...args),
  fetchWatchlists: async () => ({ items: [], total: 0 }),
  fetchWatchlistTemplates: (...args: any[]) => mocks.fetchWatchlistTemplatesMock(...args),
  getWatchlistOutput: vi.fn()
}))

vi.mock("@/utils/watchlists-onboarding-telemetry", () => ({
  trackWatchlistsOnboardingTelemetry: vi.fn()
}))

vi.mock("@/store/watchlists", () => ({
  useWatchlistsStore: (selector: (state: any) => unknown) => selector(mocks.storeStateRef.current)
}))

vi.mock("../OutputPreviewDrawer", () => ({ OutputPreviewDrawer: () => null }))

const buildOutput = (id: number, deliveryStatus: string) => ({
  id,
  job_id: 8,
  run_id: 40 + id,
  title: `Output ${id}`,
  format: "md",
  content: "body",
  storage_path: null,
  metadata: {
    deliveries: [{ channel: "email", status: deliveryStatus }]
  },
  created_at: "2026-12-01T00:00:00Z",
  expires_at: null,
  expired: false
})

describe("OutputsTab multi-page delivery status filter pagination", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    window.localStorage.clear()
    mocks.isConstrained = false
    mocks.fetchWatchlistJobsMock.mockResolvedValue({ items: [], total: 0 })
    mocks.fetchWatchlistTemplatesMock.mockResolvedValue({ items: [] })
    const allOutputs = [
      buildOutput(1, "sent"),
      buildOutput(2, "sent"),
      buildOutput(3, "failed"),
      buildOutput(4, "failed"),
      buildOutput(5, "failed")
    ]
    mocks.fetchWatchlistOutputsMock.mockImplementation(async (params?: { page?: number }) => {
      const page = params?.page ?? 1
      const serverChunk = 2
      const start = (page - 1) * serverChunk
      const items = allOutputs.slice(start, start + serverChunk)
      return {
        items,
        total: allOutputs.length,
        page,
        size: serverChunk,
        has_more: start + items.length < allOutputs.length
      }
    })
    mocks.storeStateRef.current = {
      outputsPage: 1,
      outputsPageSize: 2,
      outputsJobFilter: null,
      outputsRunFilter: null,
      outputPreviewOpen: false,
      selectedOutputId: null,
      selectedWatchlistId: 10,
      setOutputsPage: vi.fn((nextPage: number) => {
        mocks.storeStateRef.current = { ...mocks.storeStateRef.current, outputsPage: nextPage }
      }),
      setOutputsPageSize: vi.fn(),
      setOutputsJobFilter: vi.fn(),
      setOutputsRunFilter: vi.fn(),
      setRunsJobFilter: vi.fn(),
      setRunsStatusFilter: vi.fn(),
      setActiveTab: vi.fn(),
      openJobForm: vi.fn(),
      openOutputPreview: vi.fn(),
      closeOutputPreview: vi.fn(),
      openRunDetail: vi.fn()
    }
  })

  it("fetches all pages when delivery status filter is active and paginates matching outputs across table and constrained list", async () => {
    const { rerender } = render(<OutputsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("output-row-1")).toBeInTheDocument()
    })

    // Expand advanced filters and select delivery status "failed" (all 3 live on pages 2-3)
    fireEvent.click(screen.getByTestId("watchlists-outputs-advanced-toggle"))
    fireEvent.change(screen.getByTestId("watchlists-outputs-delivery-filter"), {
      target: { value: "failed" }
    })

    await waitFor(() => {
      expect(screen.getByTestId("outputs-table")).toHaveAttribute("data-total", "3")
    })
    expect(screen.getByTestId("output-row-3")).toBeInTheDocument()
    expect(screen.getByTestId("output-row-4")).toBeInTheDocument()
    expect(screen.queryByTestId("output-row-5")).not.toBeInTheDocument()

    // Switch to page 2 and verify Output 5 is shown
    fireEvent.click(screen.getByTestId("outputs-table-next-page"))
    rerender(<OutputsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("output-row-5")).toBeInTheDocument()
    })
    expect(screen.queryByTestId("output-row-3")).not.toBeInTheDocument()

    // Verify constrained card view also slices and shows truthful page indicator ("Page 2 of 2")
    mocks.isConstrained = true
    rerender(<OutputsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-output-card-5")).toBeInTheDocument()
    })
    expect(screen.queryByTestId("watchlists-output-card-3")).not.toBeInTheDocument()
    expect(screen.getByTestId("watchlists-outputs-constrained-pagination")).toHaveTextContent("Page 2 of 2")
  })
})
