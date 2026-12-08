// @vitest-environment jsdom

import React from "react"
import { ConfigProvider } from "antd"
import { fireEvent, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { watchlistsT } from "../../shared/__tests__/watchlists-test-t"
import type {
  StarterListApplyResponse,
  StarterListsResponse
} from "@/types/watchlists"
import { WatchlistSetupWizard } from "../WatchlistSetupWizard"

const mocks = vi.hoisted(() => ({
  fetchWatchlistStarterLists: vi.fn(),
  applyWatchlistStarterList: vi.fn(),
  trackWatchlistsOnboardingTelemetry: vi.fn(),
  notificationSuccess: vi.fn(),
  notificationDestroy: vi.fn()
}))

vi.mock("../../shared/AudioProviderNotice", () => ({
  AudioProviderNotice: () => null
}))

vi.mock("@/services/watchlists", () => ({
  triggerWatchlistRun: vi.fn(),
  getWatchlistRunBriefing: vi.fn(),
  createWatchlistOutput: vi.fn(),
  deleteWatchlistSource: vi.fn(),
  testWatchlistSourceDraft: vi.fn(),
  previewWatchlistSchedule: vi.fn(),
  fetchWatchlistStarterLists: (...args: unknown[]) =>
    mocks.fetchWatchlistStarterLists(...args),
  applyWatchlistStarterList: (...args: unknown[]) =>
    mocks.applyWatchlistStarterList(...args)
}))

vi.mock("@/utils/watchlists-onboarding-telemetry", () => ({
  trackWatchlistsOnboardingTelemetry: (...args: unknown[]) =>
    mocks.trackWatchlistsOnboardingTelemetry(...args)
}))

vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => ({
    success: (...args: unknown[]) => mocks.notificationSuccess(...args),
    info: vi.fn(),
    warning: vi.fn(),
    error: vi.fn(),
    open: vi.fn(),
    destroy: (...args: unknown[]) => mocks.notificationDestroy(...args)
  })
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: watchlistsT
  })
}))

const CATALOG: StarterListsResponse = {
  schema_version: 1,
  packs: [
    {
      id: "world-news",
      name: "World & General News",
      description: "Major international public news wires and broadcasters.",
      domain: "news",
      default_objective: "Track major world news developments.",
      tags: ["news", "world"],
      recommended_schedule: "daily",
      icon: "globe",
      feed_count: 2,
      subscribed_count: 0,
      in_watchlist_count: 0,
      feeds: [
        {
          name: "BBC World News",
          url: "https://feeds.bbci.co.uk/news/world/rss.xml",
          source_type: "rss",
          description: "International breaking news.",
          region: "Global",
          language: "en",
          tags: ["world"],
          paywall_free: true,
          content_mode: "summary",
          already_subscribed: false,
          already_in_watchlist: false
        },
        {
          name: "NPR News",
          url: "https://feeds.npr.org/1001/rss.xml",
          source_type: "rss",
          description: "National and international news.",
          region: "US",
          language: "en",
          tags: ["us"],
          paywall_free: true,
          content_mode: "summary",
          already_subscribed: false,
          already_in_watchlist: false
        }
      ]
    }
  ],
  total: 1
}

const makeApplyResponse = (
  withMonitor: boolean
): StarterListApplyResponse => ({
  watchlist: {
    id: 77,
    name: "World & General News",
    description: null,
    objective: "Track major world news developments.",
    domain: "news",
    status: "active",
    priority: "medium",
    tags: ["news", "world"],
    created_at: "2026-12-07T00:00:00Z",
    updated_at: "2026-12-07T00:00:00Z"
  },
  created_watchlist: true,
  sources_created: 2,
  sources_existing: 0,
  sources: [
    {
      id: 101,
      name: "BBC World News",
      url: "https://feeds.bbci.co.uk/news/world/rss.xml",
      source_type: "rss",
      active: true,
      tags: ["world"],
      created_at: "2026-12-07T00:00:00Z",
      updated_at: "2026-12-07T00:00:00Z"
    },
    {
      id: 102,
      name: "NPR News",
      url: "https://feeds.npr.org/1001/rss.xml",
      source_type: "rss",
      active: true,
      tags: ["us"],
      created_at: "2026-12-07T00:00:00Z",
      updated_at: "2026-12-07T00:00:00Z"
    }
  ],
  monitor_job: withMonitor
    ? {
        id: 505,
        name: "World & General News monitor",
        watchlist_id: 77,
        scope: { sources: [101, 102] },
        schedule_expr: "0 8 * * *",
        timezone: "UTC",
        active: true,
        created_at: "2026-12-07T00:00:00Z"
      }
    : null
})

const renderWizard = (overrides: Record<string, unknown> = {}) => {
  const props = {
    open: true,
    onCancel: vi.fn(),
    onCreateWatchlist: vi.fn(),
    onCreateSources: vi.fn(),
    onUpdateSource: vi.fn(),
    onCreateJob: vi.fn(),
    onUpdateJob: vi.fn(),
    onComplete: vi.fn(),
    ...overrides
  }
  const view = render(
    <ConfigProvider theme={{ token: { motion: false } }}>
      <WatchlistSetupWizard {...props} />
    </ConfigProvider>
  )
  return { props, ...view }
}

describe("WatchlistSetupWizard starter lists inline mode", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.fetchWatchlistStarterLists.mockResolvedValue(CATALOG)
    mocks.applyWatchlistStarterList.mockResolvedValue(makeApplyResponse(true))
    mocks.trackWatchlistsOnboardingTelemetry.mockResolvedValue(undefined)
  })

  it("switches to StarterListsBrowser inline without stacked modals, hides custom footer, and resets on reopen", async () => {
    const { props, rerender } = renderWizard()

    expect(screen.getByTestId("setup-wizard-start-mode")).toBeInTheDocument()
    expect(screen.getByTestId("setup-wizard-mode-custom")).toBeInTheDocument()
    expect(screen.getByTestId("setup-wizard-mode-starter-pack")).toBeInTheDocument()
    expect(screen.getByLabelText("Watchlist name")).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Create without a briefing" })
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Continue to Sources" })
    ).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("setup-wizard-mode-starter-pack"))

    // Inline inside the single wizard dialog (no stacked/nested modals)
    expect(screen.getAllByRole("dialog")).toHaveLength(1)
    expect(await screen.findByTestId("starter-lists-browser")).toBeInTheDocument()
    expect(
      screen.queryByTestId("watchlists-starter-lists-modal")
    ).not.toBeInTheDocument()

    // Custom form fields and custom footer actions are hidden while browsing starter packs
    expect(screen.queryByLabelText("Watchlist name")).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Create without a briefing" })
    ).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Continue to Sources" })
    ).not.toBeInTheDocument()

    // Cancel inside inline StarterListsBrowser invokes wizard onCancel
    const dialog = within(screen.getByRole("dialog"))
    fireEvent.click(dialog.getByRole("button", { name: "Cancel" }))
    expect(props.onCancel).toHaveBeenCalledTimes(1)

    // Reopening the wizard resets back to "custom"
    rerender(
      <ConfigProvider theme={{ token: { motion: false } }}>
        <WatchlistSetupWizard {...props} open={false} />
      </ConfigProvider>
    )
    rerender(
      <ConfigProvider theme={{ token: { motion: false } }}>
        <WatchlistSetupWizard {...props} open />
      </ConfigProvider>
    )
    expect(await screen.findByLabelText("Watchlist name")).toBeInTheDocument()
    expect(
      screen.queryByTestId("starter-lists-browser")
    ).not.toBeInTheDocument()
  })

  it("forwards onApplied to onComplete with destination 'jobs' when monitor_job is returned", async () => {
    const responseWithMonitor = makeApplyResponse(true)
    mocks.applyWatchlistStarterList.mockResolvedValueOnce(responseWithMonitor)
    const { props } = renderWizard()

    fireEvent.click(screen.getByTestId("setup-wizard-mode-starter-pack"))
    fireEvent.click(await screen.findByTestId("starter-pack-card-world-news"))

    // Create-new target only (allowCurrentWatchlistTarget={false})
    expect(
      screen.queryByTestId("starter-pack-target-mode")
    ).not.toBeInTheDocument()
    expect(screen.getByTestId("starter-pack-watchlist-name")).toHaveValue(
      "World & General News"
    )

    fireEvent.click(screen.getByTestId("starter-pack-apply-button"))

    await waitFor(() => {
      expect(props.onComplete).toHaveBeenCalledWith({
        destination: "jobs",
        watchlist: responseWithMonitor.watchlist,
        sourceIds: [101, 102],
        job: responseWithMonitor.monitor_job,
        suppressCreatedNotification: true
      })
    })
  })

  it("forwards onApplied to onComplete with destination 'sources' and omits job when monitor_job is null", async () => {
    const responseWithoutMonitor = makeApplyResponse(false)
    mocks.applyWatchlistStarterList.mockResolvedValueOnce(
      responseWithoutMonitor
    )
    const { props } = renderWizard()

    fireEvent.click(screen.getByTestId("setup-wizard-mode-starter-pack"))
    fireEvent.click(await screen.findByTestId("starter-pack-card-world-news"))
    fireEvent.click(screen.getByTestId("starter-pack-create-monitor"))
    fireEvent.click(screen.getByTestId("starter-pack-apply-button"))

    await waitFor(() => {
      expect(props.onComplete).toHaveBeenCalledWith({
        destination: "sources",
        watchlist: responseWithoutMonitor.watchlist,
        sourceIds: [101, 102],
        suppressCreatedNotification: true
      })
    })
    const completedResult = props.onComplete.mock.calls[0][0] as Record<
      string,
      unknown
    >
    expect("job" in completedResult).toBe(false)
  })
})
