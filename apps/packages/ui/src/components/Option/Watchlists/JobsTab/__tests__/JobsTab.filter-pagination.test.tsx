// @vitest-environment jsdom

import React from "react"
import { fireEvent, screen, waitFor } from "@testing-library/react"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { JobsTab } from "../JobsTab"

const mocks = vi.hoisted(() => ({
  fetchWatchlistJobsMock: vi.fn(),
  fetchWatchlistSourcesMock: vi.fn(),
  fetchWatchlistGroupsMock: vi.fn(),
  storeStateRef: { current: {} as Record<string, any> }
}))

vi.mock("react-i18next", async () => {
  const { watchlistsT } = await import("@/components/Option/Watchlists/shared/__tests__/watchlists-test-t")
  return { useTranslation: () => ({ t: watchlistsT }) }
})

vi.mock("antd", () => {
  const Button = ({ children, onClick, loading, danger: _danger, ...rest }: any) => (
    <button type="button" disabled={Boolean(loading)} onClick={() => onClick?.()} {...rest}>
      {children}
    </button>
  )
  const Space = ({ children }: any) => <>{children}</>
  const Switch = () => null
  const Tag = ({ children, ...rest }: any) => <span {...rest}>{children}</span>
  const Tooltip = ({ children }: any) => <>{children}</>
  const Pagination = ({ current, pageSize, total, onChange }: any) => (
    <div data-testid="jobs-constrained-pagination" data-current={current} data-pagesize={pageSize} data-total={total}>
      <button type="button" onClick={() => onChange?.(current + 1, pageSize)}>
        Next constrained page
      </button>
    </div>
  )
  const Table = ({ dataSource = [], pagination }: any) => (
    <div
      data-testid="jobs-table"
      data-total={pagination?.total ?? 0}
      data-current={pagination?.current ?? 1}
      data-pagesize={pagination?.pageSize ?? 0}
    >
      {dataSource.map((job: any) => (
        <div key={job.id} data-testid={`job-row-${job.id}`}>
          {job.name}
        </div>
      ))}
      <button
        type="button"
        data-testid="jobs-table-next-page"
        onClick={() => pagination?.onChange?.((pagination?.current ?? 1) + 1, pagination?.pageSize ?? 2)}
      >
        Next page
      </button>
    </div>
  )

  return {
    Alert: ({ title, description }: any) => (
      <div>
        <div>{title}</div>
        <div>{description}</div>
      </div>
    ),
    Button,
    Modal: { confirm: vi.fn() },
    Pagination,
    Space,
    Switch,
    Table,
    Tag,
    Tooltip,
    message: { success: vi.fn(), warning: vi.fn(), error: vi.fn() }
  }
})

vi.mock("@/hooks/useUndoNotification", () => ({
  useUndoNotification: () => ({ showUndoNotification: vi.fn() })
}))

vi.mock("@/services/watchlists", () => ({
  createWatchlistJob: vi.fn(),
  deleteWatchlistJob: vi.fn(),
  fetchJobRuns: vi.fn(),
  fetchWatchlistGroups: (...args: any[]) => mocks.fetchWatchlistGroupsMock(...args),
  fetchWatchlistJobs: (...args: any[]) => mocks.fetchWatchlistJobsMock(...args),
  fetchWatchlistSources: (...args: any[]) => mocks.fetchWatchlistSourcesMock(...args),
  getWatchlistJob: vi.fn(),
  restoreWatchlistJob: vi.fn(),
  triggerWatchlistRun: vi.fn(),
  updateWatchlistJob: vi.fn()
}))

vi.mock("@/store/watchlists", () => ({
  useWatchlistsStore: (selector: (state: Record<string, any>) => unknown) =>
    selector(mocks.storeStateRef.current)
}))

vi.mock("@/utils/dateFormatters", () => ({
  formatRelativeTime: () => "just now"
}))

vi.mock("../JobFormModal", () => ({ JobFormModal: () => null }))
vi.mock("../JobPreviewModal", () => ({ JobPreviewModal: () => null }))
vi.mock("../../shared", () => ({ CronDisplay: () => <span>daily</span> }))

const buildJob = (id: number, active: boolean) => ({
  id,
  name: `Monitor ${id}`,
  description: `Description ${id}`,
  active,
  scope: { sources: [1], groups: [], tags: [] },
  schedule_expr: "0 9 * * *",
  schedule_timezone: "UTC",
  output_prefs: {},
  job_filters: null,
  created_at: "2026-12-01T00:00:00Z",
  updated_at: "2026-12-01T00:00:00Z",
  last_run_at: null,
  next_run_at: null
})

describe("JobsTab multi-page status filter pagination", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({ items: [], total: 0 })
    mocks.fetchWatchlistGroupsMock.mockResolvedValue({ items: [], total: 0 })
    const allJobs = [
      buildJob(1, true),
      buildJob(2, true),
      buildJob(3, false),
      buildJob(4, false),
      buildJob(5, false)
    ]
    mocks.fetchWatchlistJobsMock.mockImplementation(async (params?: { page?: number; size?: number }) => {
      const page = params?.page ?? 1
      // Simulate server returning 2 items per page even when a larger page size is requested
      const serverChunk = 2
      const start = (page - 1) * serverChunk
      const items = allJobs.slice(start, start + serverChunk)
      return {
        items,
        total: allJobs.length,
        page,
        size: serverChunk,
        has_more: start + items.length < allJobs.length
      }
    })
    mocks.storeStateRef.current = {
      jobsPage: 1,
      jobsPageSize: 2,
      jobFormOpen: false,
      jobFormEditId: null,
      selectedWatchlistId: 10,
      setJobsPage: vi.fn((nextPage: number) => {
        mocks.storeStateRef.current = { ...mocks.storeStateRef.current, jobsPage: nextPage }
      }),
      setJobsPageSize: vi.fn(),
      setActiveTab: vi.fn(),
      openJobForm: vi.fn(),
      closeJobForm: vi.fn()
    }
  })

  it("fetches all pages when filtering by status and paginates matching monitors from page 2+", async () => {
    const { rerender } = render(<JobsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("job-row-1")).toBeInTheDocument()
    })
    expect(screen.getByTestId("jobs-table")).toHaveAttribute("data-total", "5")

    // Filter to inactive monitors — all 3 inactive monitors live on server pages 2 and 3
    fireEvent.change(screen.getByTestId("watchlists-jobs-status-filter"), {
      target: { value: "inactive" }
    })

    await waitFor(() => {
      expect(screen.getByTestId("jobs-table")).toHaveAttribute("data-total", "3")
    })
    expect(screen.getByTestId("job-row-3")).toBeInTheDocument()
    expect(screen.getByTestId("job-row-4")).toBeInTheDocument()
    expect(screen.queryByTestId("job-row-5")).not.toBeInTheDocument()

    // Navigate to filtered page 2 and verify Monitor 5 is rendered
    fireEvent.click(screen.getByTestId("jobs-table-next-page"))
    rerender(<JobsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("job-row-5")).toBeInTheDocument()
    })
    expect(screen.queryByTestId("job-row-3")).not.toBeInTheDocument()
    expect(screen.getByTestId("jobs-table")).toHaveAttribute("data-total", "3")
    expect(screen.getByTestId("jobs-table")).toHaveAttribute("data-current", "2")
  })
})
