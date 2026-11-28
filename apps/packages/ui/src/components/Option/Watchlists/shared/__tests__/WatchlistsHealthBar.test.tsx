// @vitest-environment jsdom

import React from "react"
import { act, fireEvent, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { WatchlistsHealthBar } from "../WatchlistsHealthBar"
import { render } from "./render-with-watchlists-query"
import type { WatchlistsOverviewData } from "@/services/watchlists-overview"

const healthBarMocks = vi.hoisted(() => ({
  fetchOverviewMock: vi.fn(),
  setActiveTab: vi.fn()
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

vi.mock("antd", () => ({
  Button: ({ children, onClick, danger: _danger, ...rest }: any) => (
    <button type="button" onClick={(event) => onClick?.(event)} {...rest}>
      {children}
    </button>
  ),
  Spin: () => <span data-testid="health-bar-spinner" />,
  Tag: ({ children, onClick, ...rest }: any) => (
    <button type="button" onClick={onClick} {...rest}>
      {children}
    </button>
  ),
  Tooltip: ({ children }: any) => <>{children}</>
}))

vi.mock("@/services/watchlists-overview", () => ({
  fetchWatchlistsOverviewData: (...args: unknown[]) => healthBarMocks.fetchOverviewMock(...args)
}))

vi.mock("@/store/watchlists", () => ({
  useWatchlistsStore: (selector: (state: Record<string, unknown>) => unknown) =>
    selector({
      setActiveTab: healthBarMocks.setActiveTab,
      selectedWatchlistId: 5
    })
}))

const buildHealth = (overrides: Partial<WatchlistsOverviewData["health"]> = {}): WatchlistsOverviewData["health"] => ({
  statuses: {
    sources: "unknown",
    jobs: "unknown",
    runs: "unknown",
    outputs: "unknown"
  },
  attention: {
    sources: 0,
    jobs: 0,
    runs: 0,
    outputs: 0,
    total: 0
  },
  tabBadges: {
    sources: 0,
    runs: 0,
    outputs: 0
  },
  ...overrides
})

const buildOverviewData = (
  overrides: Partial<WatchlistsOverviewData> = {}
): WatchlistsOverviewData => ({
  fetchedAt: "2026-05-19T12:00:00Z",
  latestBriefing: null,
  sources: {
    total: 0,
    healthy: 0,
    degraded: 0,
    inactive: 0,
    unknown: 0
  },
  jobs: {
    total: 0,
    active: 0,
    nextRunAt: null,
    nextActiveJob: null,
    attention: 0
  },
  items: {
    unread: 0
  },
  alerts: {
    unread: 0
  },
  runs: {
    running: 0,
    pending: 0,
    failed: 0,
    recentFailed: []
  },
  outputs: {
    total: 0,
    expired: 0,
    deliveryIssues: 0,
    attention: 0
  },
  health: buildHealth(),
  systemHealth: "healthy",
  ...overrides
})

describe("WatchlistsHealthBar", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    healthBarMocks.fetchOverviewMock.mockResolvedValue(buildOverviewData())
  })

  it("shares one request between health views and refreshes on a principal change", async () => {
    render(<><WatchlistsHealthBar /><WatchlistsHealthBar /></>)

    expect(await screen.findAllByText("No watchlist data yet")).toHaveLength(2)
    expect(healthBarMocks.fetchOverviewMock).toHaveBeenCalledTimes(1)

    act(() => { window.dispatchEvent(new Event("tldw:auth-principal-changed")) })
    await waitFor(() => expect(healthBarMocks.fetchOverviewMock).toHaveBeenCalledTimes(2))
  })

  it("turns the empty health summary into concrete setup actions", async () => {
    const onNavigate = vi.fn()
    render(<WatchlistsHealthBar onNavigate={onNavigate} />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-health-bar-summary")).toHaveTextContent(
        "No watchlist data yet"
      )
    })

    fireEvent.click(screen.getByTestId("watchlists-health-setup-feeds"))
    expect(onNavigate).toHaveBeenCalledWith("sources")
  })

  it("names global health controls and offers one setup recovery action", async () => {
    const onNavigate = vi.fn()
    const onOpenSettings = vi.fn()
    render(
      <WatchlistsHealthBar
        onNavigate={onNavigate}
        onOpenSettings={onOpenSettings}
      />
    )

    await screen.findByText("No watchlist data yet")

    const disclosure = screen.getByRole("button", {
      name: "Show Watchlists health details"
    })
    expect(disclosure).toHaveAttribute("aria-describedby", "watchlists-health-bar-summary")
    expect(screen.getByRole("button", { name: "Refresh Watchlists health" })).toBeVisible()
    expect(screen.getByRole("button", { name: "Open Watchlists settings" })).toBeVisible()
    expect(screen.getByTestId("watchlists-health-setup-feeds")).toBeVisible()
    expect(screen.queryByTestId("watchlists-health-setup-monitors")).not.toBeInTheDocument()
  })

  it("reports on the selected Watchlist only", async () => {
    render(<WatchlistsHealthBar />)

    await screen.findByText("No watchlist data yet")
    expect(healthBarMocks.fetchOverviewMock.mock.calls[0][0]).toEqual({ watchlist_id: 5 })
  })

  it("places failed run recovery next to the Activity health state", async () => {
    const health = buildHealth({
      statuses: {
        sources: "healthy",
        jobs: "healthy",
        runs: "attention",
        outputs: "healthy"
      },
      attention: {
        sources: 0,
        jobs: 0,
        runs: 2,
        outputs: 0,
        total: 2
      },
      tabBadges: {
        sources: 0,
        runs: 2,
        outputs: 0
      }
    })
    healthBarMocks.fetchOverviewMock.mockResolvedValue(
      buildOverviewData({
        health,
        sources: {
          total: 3,
          healthy: 3,
          degraded: 0,
          inactive: 0,
          unknown: 0
        },
        jobs: {
          total: 2,
          active: 2,
          nextRunAt: null,
          nextActiveJob: null,
          attention: 0
        },
        runs: {
          running: 0,
          pending: 0,
          failed: 2,
          recentFailed: []
        }
      })
    )
    const onNavigate = vi.fn()
    render(<WatchlistsHealthBar onNavigate={onNavigate} />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-health-bar-summary")).toHaveTextContent("2 failed")
    })

    fireEvent.click(screen.getByLabelText("Show Watchlists health details"))
    fireEvent.click(screen.getByTestId("watchlists-health-open-activity"))

    expect(onNavigate).toHaveBeenCalledWith("runs")
  })

  it("uses native buttons for health cards without nested interactive controls", async () => {
    const user = userEvent.setup()
    const onNavigate = vi.fn()
    render(<WatchlistsHealthBar onNavigate={onNavigate} />)

    await screen.findByText("No watchlist data yet")
    const disclosure = screen.queryByRole("button", { name: "Show Watchlists health details" })
    if (disclosure) await user.click(disclosure)

    const feedsCard = screen.getByRole("button", { name: /Feeds\s+0/ })
    const monitorsCard = screen.getByRole("button", { name: /Monitors\s+0\/0/ })
    expect(feedsCard).toHaveAttribute("type", "button")
    expect(feedsCard).not.toHaveAttribute("role")
    expect(feedsCard.querySelector("button, input, select, textarea, a[href]")).toBeNull()

    await user.click(feedsCard)
    expect(onNavigate).toHaveBeenCalledWith("sources")

    monitorsCard.focus()
    await user.keyboard("{Enter}")
    expect(onNavigate).toHaveBeenCalledWith("jobs")

    const activityCard = screen.getByRole("button", { name: /Activity\s+OK/ })
    expect(activityCard.tagName).toBe("BUTTON")
    expect(activityCard).not.toHaveAttribute("tabindex")
  })
})
