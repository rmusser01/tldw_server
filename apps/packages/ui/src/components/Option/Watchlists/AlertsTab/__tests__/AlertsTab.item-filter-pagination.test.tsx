// @vitest-environment jsdom

import React from "react"
import { fireEvent, screen, waitFor } from "@testing-library/react"
import { render } from "@/components/Option/Watchlists/shared/__tests__/render-with-watchlists-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { AlertsTab } from "../AlertsTab"

const mocks = vi.hoisted(() => ({
  fetchAlerts: vi.fn(),
  fetchRules: vi.fn(),
  fetchSources: vi.fn(),
  fetchJobs: vi.fn(),
  fetchClaimClusters: vi.fn(),
  fetchJobClaimClusters: vi.fn(),
  alertsItemFilter: 777 as number | null
}))

vi.mock("react-i18next", () => {
  const t = (key: string, defaultValue?: unknown, options?: Record<string, unknown>) => {
    if (typeof defaultValue !== "string") return key
    if (!options) return defaultValue
    return defaultValue.replace(/\{\{(\w+)\}\}/g, (_, token) => String(options[token] ?? ""))
  }
  return { useTranslation: () => ({ t }) }
})

vi.mock("antd", async () => {
  const actual = await vi.importActual<typeof import("antd")>("antd")
  const Button = ({ children, icon, onClick, disabled, loading: _loading, danger: _danger, type: _type, ...rest }: any) => (
    <button type="button" onClick={(event) => onClick?.(event)} disabled={Boolean(disabled)} {...rest}>
      {icon}
      {children}
    </button>
  )
  const Pagination = ({ current, pageSize, total, onChange }: any) => (
    <div data-testid="alerts-pagination" data-current={current} data-pagesize={pageSize} data-total={total}>
      <button type="button" data-testid="alerts-next-page" onClick={() => onChange?.(current + 1)}>
        Next page
      </button>
    </div>
  )
  const Modal = Object.assign(actual.Modal, {
    useModal: () => [{ confirm: vi.fn() }, null]
  })
  return { ...actual, Button, Modal, Pagination }
})

vi.mock("@/store/watchlists", () => ({
  useWatchlistsStore: (selector: (state: Record<string, unknown>) => unknown) =>
    selector({
      selectedWatchlistId: 42,
      alertsItemFilter: mocks.alertsItemFilter,
      alertsRuleFilter: null,
      setAlertsItemFilter: vi.fn(),
      setAlertsRuleFilter: vi.fn(),
      setActiveTab: vi.fn(),
      setItemsSelectedSourceId: vi.fn(),
      setItemsSearchQuery: vi.fn(),
      setSourcesSearch: vi.fn(),
      setRunsJobFilter: vi.fn(),
      setRunsStatusFilter: vi.fn(),
      openRunDetail: vi.fn(),
      openJobForm: vi.fn()
    })
}))

vi.mock("@/services/watchlists", () => ({
  createWatchlistContentAlertRule: vi.fn(),
  deleteWatchlistContentAlertRule: vi.fn(),
  fetchClaimClusters: (...args: unknown[]) => mocks.fetchClaimClusters(...args),
  fetchJobClaimClusters: (...args: unknown[]) => mocks.fetchJobClaimClusters(...args),
  fetchWatchlistContentAlertRules: (...args: unknown[]) => mocks.fetchRules(...args),
  fetchWatchlistContentAlerts: (...args: unknown[]) => mocks.fetchAlerts(...args),
  fetchWatchlistJobs: (...args: unknown[]) => mocks.fetchJobs(...args),
  fetchWatchlistSources: (...args: unknown[]) => mocks.fetchSources(...args),
  subscribeJobToCluster: vi.fn(),
  unsubscribeJobFromCluster: vi.fn(),
  updateWatchlistContentAlert: vi.fn(),
  updateWatchlistContentAlertRule: vi.fn()
}))

const buildAlert = (id: number, itemId: number) => ({
  id,
  watchlist_id: 42,
  rule_id: 1,
  rule_name: "Security rule",
  item_id: itemId,
  source_id: 10,
  source_name: "Feed A",
  severity: "high",
  status: "unread",
  title: `Alert #${id} for item ${itemId}`,
  matched_text: `match-${id}`,
  snippet: `snippet-${id}`,
  created_at: "2026-12-01T00:00:00Z"
})

describe("AlertsTab multi-page item filter pagination", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.alertsItemFilter = 777
    mocks.fetchRules.mockResolvedValue({ items: [], total: 0, page: 1, size: 100 })
    mocks.fetchSources.mockResolvedValue({ items: [], total: 0, page: 1, size: 200 })
    mocks.fetchJobs.mockResolvedValue({ items: [], total: 0, page: 1, size: 200 })
    mocks.fetchClaimClusters.mockResolvedValue([])
    mocks.fetchJobClaimClusters.mockResolvedValue([])
  })

  it("fetches all pages for alertsItemFilter so matching alerts on page 2+ remain visible and paginated", async () => {
    // Page 1 has 50 alerts for item 111; Page 2 has 51 matching alerts for item 777
    const allAlerts = [
      ...Array.from({ length: 50 }, (_, idx) => buildAlert(idx + 1, 111)),
      ...Array.from({ length: 51 }, (_, idx) => buildAlert(idx + 51, 777))
    ]
    mocks.fetchAlerts.mockImplementation(
      async (_watchlistId: number, params?: { page?: number }) => {
        const page = params?.page ?? 1
        const chunkSize = 50
        const start = (page - 1) * chunkSize
        const items = allAlerts.slice(start, start + chunkSize)
        return {
          items,
          total: allAlerts.length,
          page,
          size: chunkSize,
          has_more: start + items.length < allAlerts.length
        }
      }
    )

    render(<AlertsTab />)

    await waitFor(() => {
      expect(screen.getByText("Alert #51 for item 777")).toBeInTheDocument()
    })
    // 51 matching alerts span 2 client pages (50 + 1)
    expect(screen.getByTestId("alerts-pagination")).toHaveAttribute("data-total", "51")
    expect(screen.queryByText("Alert #101 for item 777")).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("alerts-next-page"))

    await waitFor(() => {
      expect(screen.getByText("Alert #101 for item 777")).toBeInTheDocument()
    })
    expect(screen.queryByText("Alert #51 for item 777")).not.toBeInTheDocument()
    expect(screen.getByTestId("alerts-pagination")).toHaveAttribute("data-current", "2")
  })
})
