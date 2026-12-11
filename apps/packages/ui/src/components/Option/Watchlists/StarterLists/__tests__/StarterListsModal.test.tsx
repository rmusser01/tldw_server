// @vitest-environment jsdom

import React from "react"
import { ConfigProvider } from "antd"
import { fireEvent, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { watchlistsT } from "../../shared/__tests__/watchlists-test-t"
import type {
  StarterListApplyResponse,
  StarterListsResponse
} from "@/types/watchlists"
import { StarterListsModal } from "../StarterListsModal"

const mocks = vi.hoisted(() => ({
  fetchWatchlistStarterLists: vi.fn(),
  applyWatchlistStarterList: vi.fn(),
  trackWatchlistsOnboardingTelemetry: vi.fn(),
  notificationSuccess: vi.fn(),
  notificationDestroy: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: watchlistsT
  })
}))

vi.mock("@/services/watchlists", () => ({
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

const CATALOG: StarterListsResponse = {
  schema_version: 1,
  packs: [
    {
      id: "world-news",
      name: "World & General News",
      description: "Major international public broadcasters.",
      domain: "news",
      default_objective: "Track major world news developments.",
      tags: ["news", "world"],
      recommended_schedule: "daily",
      icon: "globe",
      feed_count: 1,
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
        }
      ]
    }
  ],
  total: 1
}

const APPLY_RESPONSE: StarterListApplyResponse = {
  watchlist: {
    id: 15,
    name: "World & General News",
    domain: "news",
    status: "active",
    priority: "medium",
    tags: ["news"],
    created_at: "2026-12-07T00:00:00Z"
  },
  created_watchlist: true,
  sources_created: 1,
  sources_existing: 0,
  sources: [],
  monitor_job: null
}

describe("StarterListsModal", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.fetchWatchlistStarterLists.mockResolvedValue(CATALOG)
    mocks.applyWatchlistStarterList.mockResolvedValue(APPLY_RESPONSE)
    mocks.trackWatchlistsOnboardingTelemetry.mockResolvedValue(undefined)
  })

  it("renders StarterListsBrowser inside modal, closes on apply, and restores focus to trigger element", async () => {
    const trigger = document.createElement("button")
    trigger.type = "button"
    trigger.textContent = "Starter Lists"
    document.body.appendChild(trigger)
    trigger.focus()

    const onApplied = vi.fn()
    const onOpenDiscoveryChat = vi.fn()

    const Harness = () => {
      const [open, setOpen] = React.useState(true)
      return (
        <ConfigProvider theme={{ token: { motion: false } }}>
          <StarterListsModal
            open={open}
            onClose={() => setOpen(false)}
            activeWatchlist={null}
            onApplied={onApplied}
            onOpenDiscoveryChat={onOpenDiscoveryChat}
          />
        </ConfigProvider>
      )
    }

    render(<Harness />)

    expect(await screen.findByRole("dialog")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-starter-lists-modal")).toBeInTheDocument()

    fireEvent.click(await screen.findByTestId("starter-pack-card-world-news"))
    fireEvent.click(screen.getByTestId("starter-pack-apply-button"))

    await waitFor(() => {
      expect(onApplied).toHaveBeenCalledWith(APPLY_RESPONSE)
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    })

    await waitFor(() => {
      expect(trigger).toHaveFocus()
    })

    // Notification shortcut closes modal (already closed) and triggers onOpenDiscoveryChat
    const noticeConfig = mocks.notificationSuccess.mock.calls[0][0] as {
      actions?: React.ReactNode
    }
    const { container } = render(<>{noticeConfig.actions}</>)
    fireEvent.click(
      container.querySelector('[data-testid="starter-lists-discover-more-ai"]')!
    )
    expect(onOpenDiscoveryChat).toHaveBeenCalledTimes(1)

    trigger.remove()
  })

  it("restores focus when closed via Cancel/X without applying", async () => {
    const trigger = document.createElement("button")
    trigger.type = "button"
    trigger.textContent = "Browse starter lists"
    document.body.appendChild(trigger)
    trigger.focus()

    const { rerender } = render(
      <ConfigProvider theme={{ token: { motion: false } }}>
        <StarterListsModal
          open
          onClose={vi.fn()}
          activeWatchlist={{ id: 1, name: "Default" }}
        />
      </ConfigProvider>
    )

    expect(await screen.findByRole("dialog")).toBeInTheDocument()

    rerender(
      <ConfigProvider theme={{ token: { motion: false } }}>
        <StarterListsModal
          open={false}
          onClose={vi.fn()}
          activeWatchlist={{ id: 1, name: "Default" }}
        />
      </ConfigProvider>
    )

    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
      expect(trigger).toHaveFocus()
    })

    trigger.remove()
  })
})
