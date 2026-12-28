// @vitest-environment jsdom

import React from "react"
import { QueryClient } from "@tanstack/react-query"
import { act, fireEvent, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { watchlistsT } from "../../shared/__tests__/watchlists-test-t"
import type {
  StarterListApplyResponse,
  StarterListPack,
  StarterListsResponse
} from "@/types/watchlists"
import { StarterListsBrowser } from "../StarterListsBrowser"

const mocks = vi.hoisted(() => {
  let generation = 1
  const listeners = new Set<() => void>()
  return {
    fetchWatchlistStarterLists: vi.fn(),
    fetchWatchlistJobs: vi.fn(),
    applyWatchlistStarterList: vi.fn(),
    trackWatchlistsOnboardingTelemetry: vi.fn(),
    notificationSuccess: vi.fn(),
    notificationDestroy: vi.fn(),
    getGeneration: () => generation,
    subscribe: (listener: () => void) => {
      listeners.add(listener)
      return () => {
        listeners.delete(listener)
      }
    },
    bumpGeneration: () => {
      generation += 1
      for (const listener of listeners) {
        listener()
      }
    },
    resetGeneration: () => {
      generation = 1
      listeners.clear()
    }
  }
})

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: watchlistsT
  })
}))

vi.mock("@/services/watchlists", () => ({
  fetchWatchlistStarterLists: (...args: unknown[]) =>
    mocks.fetchWatchlistStarterLists(...args),
  fetchWatchlistJobs: (...args: unknown[]) =>
    mocks.fetchWatchlistJobs(...args),
  applyWatchlistStarterList: (...args: unknown[]) =>
    mocks.applyWatchlistStarterList(...args)
}))

vi.mock("@/utils/watchlists-onboarding-telemetry", () => ({
  trackWatchlistsOnboardingTelemetry: (...args: unknown[]) =>
    mocks.trackWatchlistsOnboardingTelemetry(...args)
}))

vi.mock("@/services/watchlists-account-boundary", () => ({
  getWatchlistsAccountGeneration: () => mocks.getGeneration(),
  watchWatchlistsAccountChanges: (listener: () => void) => mocks.subscribe(listener)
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

const PACK_NEWS: StarterListPack = {
  id: "world-news",
  name: "World & General News",
  description: "Major international public broadcasters.",
  domain: "news",
  default_objective: "Track major world news developments.",
  tags: ["news", "world"],
  recommended_schedule: "daily",
  icon: "globe",
  feed_count: 2,
  subscribed_count: 1,
  in_watchlist_count: 1,
  feeds: [
    {
      name: "BBC World News",
      url: "https://feeds.bbci.co.uk/news/world/rss.xml",
      source_type: "rss",
      description: "International breaking news from BBC.",
      region: "Global",
      language: "en",
      tags: ["world", "uk"],
      paywall_free: true,
      content_mode: "summary",
      last_verified_at: "2026-12-07",
      already_subscribed: true,
      already_in_watchlist: true
    },
    {
      name: "NPR News",
      url: "https://feeds.npr.org/1001/rss.xml",
      source_type: "rss",
      description: "Top national and international news stories.",
      region: "US / Global",
      language: "en",
      tags: ["us", "public-media"],
      paywall_free: true,
      content_mode: "summary",
      last_verified_at: "2026-12-07",
      already_subscribed: true,
      already_in_watchlist: false
    }
  ]
}

const PACK_CTI: StarterListPack = {
  id: "cybersecurity-osint",
  name: "Cybersecurity & CTI / OSINT",
  description: "Threat advisories and security research feeds.",
  domain: "cti_osint",
  default_objective: "Track security advisories and threat intelligence.",
  tags: ["security", "cti"],
  recommended_schedule: "weekdays",
  icon: "shield",
  feed_count: 2,
  subscribed_count: 0,
  in_watchlist_count: 0,
  feeds: [
    {
      name: "CISA Advisories",
      url: "https://www.cisa.gov/cybersecurity-advisories/all.xml",
      source_type: "rss",
      description: "Official cybersecurity advisories.",
      region: "US",
      language: "en",
      tags: ["advisories"],
      paywall_free: true,
      content_mode: "full",
      last_verified_at: "2026-12-07",
      already_subscribed: false,
      already_in_watchlist: false
    },
    {
      name: "Unsafe Test Feed",
      url: "javascript:alert(1)",
      source_type: "rss",
      description: "Malformed URL test entry.",
      region: "EU",
      language: "en",
      tags: ["research"],
      paywall_free: false,
      content_mode: "summary",
      last_verified_at: null,
      already_subscribed: false,
      already_in_watchlist: false
    }
  ]
}

const PACK_ALL_ADDED: StarterListPack = {
  id: "science-research",
  name: "Science & Research",
  description: "Peer-reviewed and science journalism feeds.",
  domain: "general",
  default_objective: "Follow scientific breakthroughs.",
  tags: ["science"],
  recommended_schedule: "none",
  icon: "flask-conical",
  feed_count: 2,
  subscribed_count: 2,
  in_watchlist_count: 2,
  feeds: [
    {
      name: "Nature News",
      url: "https://www.nature.com/nature.rss",
      source_type: "rss",
      description: "Science news and research highlights.",
      region: "Global",
      language: "en",
      tags: ["science"],
      paywall_free: true,
      content_mode: "summary",
      already_subscribed: true,
      already_in_watchlist: true
    },
    {
      name: "Quanta Magazine",
      url: "https://api.quantamagazine.org/feed/",
      source_type: "rss",
      description: "In-depth mathematics and physics coverage.",
      region: "Global",
      language: "en",
      tags: ["math", "physics"],
      paywall_free: true,
      content_mode: "full",
      already_subscribed: true,
      already_in_watchlist: true
    }
  ]
}

const CATALOG: StarterListsResponse = {
  schema_version: 1,
  packs: [PACK_NEWS, PACK_CTI, PACK_ALL_ADDED],
  total: 3
}

const makeApplyResponse = (
  overrides: Partial<StarterListApplyResponse> = {}
): StarterListApplyResponse => ({
  watchlist: {
    id: 42,
    name: "Custom World Watch",
    domain: "news",
    status: "active",
    priority: "medium",
    tags: ["news", "world"],
    created_at: "2026-12-07T00:00:00Z"
  },
  created_watchlist: true,
  sources_created: 2,
  sources_existing: 0,
  sources: [],
  monitor_job: {
    id: 99,
    name: "Custom World Watch monitor",
    watchlist_id: 42,
    scope: { sources: [1, 2] },
    schedule_expr: "0 8 * * *",
    timezone: "UTC",
    active: true,
    created_at: "2026-12-07T00:00:00Z"
  },
  ...overrides
})

describe("StarterListsBrowser", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.resetGeneration()
    mocks.fetchWatchlistStarterLists.mockResolvedValue(CATALOG)
    mocks.fetchWatchlistJobs.mockResolvedValue({ items: [], total: 0, has_more: false })
    mocks.applyWatchlistStarterList.mockResolvedValue(makeApplyResponse())
    mocks.trackWatchlistsOnboardingTelemetry.mockResolvedValue(undefined)
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("loads catalog, supports Retry on error, and filters packs by domain pill and search query client-side", async () => {
    mocks.fetchWatchlistStarterLists
      .mockRejectedValueOnce(new Error("Server unavailable"))
      .mockResolvedValueOnce(CATALOG)

    render(
      <StarterListsBrowser
        activeWatchlist={{ id: 7, name: "My Watchlist" }}
      />
    )

    const errorAlert = await screen.findByTestId("starter-lists-error")
    expect(errorAlert).toHaveAttribute("data-ds-component", "Alert")
    fireEvent.click(within(errorAlert).getByRole("button", { name: "Retry" }))

    await waitFor(() => {
      expect(screen.getByTestId("starter-pack-card-world-news")).toBeInTheDocument()
    })

    // Expect "N already added" badge using in_watchlist_count when activeWatchlist is set
    const addedBadge = screen.getByTestId("starter-pack-added-badge-world-news")
    expect(addedBadge).toHaveAttribute("data-ds-component", "Badge")
    expect(addedBadge).toHaveTextContent("1 already added")
    expect(
      screen.queryByTestId("starter-pack-added-badge-cybersecurity-osint")
    ).not.toBeInTheDocument()

    // Filter by domain pill: CTI / OSINT
    fireEvent.click(screen.getByTestId("starter-domain-pill-cti_osint"))
    expect(screen.getByTestId("starter-pack-card-cybersecurity-osint")).toBeInTheDocument()
    expect(screen.queryByTestId("starter-pack-card-world-news")).not.toBeInTheDocument()
    expect(screen.queryByTestId("starter-pack-card-science-research")).not.toBeInTheDocument()

    // Switch back to All, then search by feed tags / region / name (no extra network call)
    fireEvent.click(screen.getByTestId("starter-domain-pill-all"))
    expect(screen.getByTestId("starter-pack-card-world-news")).toBeInTheDocument()

    const searchInput = screen.getByTestId("starter-lists-search")
    fireEvent.change(searchInput, { target: { value: "Quanta" } })
    expect(screen.getByTestId("starter-pack-card-science-research")).toBeInTheDocument()
    expect(screen.queryByTestId("starter-pack-card-world-news")).not.toBeInTheDocument()

    // Search by feed region/tag
    fireEvent.change(searchInput, { target: { value: "public-media" } })
    expect(screen.getByTestId("starter-pack-card-world-news")).toBeInTheDocument()
    expect(screen.queryByTestId("starter-pack-card-science-research")).not.toBeInTheDocument()

    // Only initial fetch + retry fetch (zero network chatter during filtering)
    expect(mocks.fetchWatchlistStarterLists).toHaveBeenCalledTimes(2)
  })

  it("applies current-watchlist checkbox defaults, badges, safe links, select/deselect all, and resets selections when switching target modes", async () => {
    render(
      <StarterListsBrowser
        activeWatchlist={{ id: 7, name: "Daily Briefing" }}
      />
    )

    const worldCard = await screen.findByTestId("starter-pack-card-world-news")
    fireEvent.click(worldCard)

    // Defaults to "current" mode when activeWatchlist is provided
    const bbcCheckbox = screen.getByTestId("starter-feed-checkbox-0") as HTMLInputElement
    const nprCheckbox = screen.getByTestId("starter-feed-checkbox-1") as HTMLInputElement
    expect(bbcCheckbox.checked).toBe(false)
    expect(nprCheckbox.checked).toBe(true)
    expect(screen.getByTestId("starter-pack-selected-count")).toHaveTextContent("1 of 2 selected")

    expect(screen.getByText("In this watchlist")).toHaveAttribute(
      "data-ds-variant",
      "secondary"
    )
    expect(screen.getByText("In another watchlist")).toHaveAttribute(
      "data-ds-variant",
      "info"
    )
    expect(
      within(screen.getByTestId("starter-feed-row-0")).getByText("Paywall-free")
    ).toHaveAttribute("data-ds-variant", "success")

    // Select all / Deselect all convenience controls
    fireEvent.click(screen.getByTestId("starter-pack-select-all"))
    expect(screen.getByTestId("starter-pack-selected-count")).toHaveTextContent("2 of 2 selected")
    fireEvent.click(screen.getByTestId("starter-pack-deselect-all"))
    expect(screen.getByTestId("starter-pack-selected-count")).toHaveTextContent("0 of 2 selected")
    expect(screen.getByTestId("starter-pack-apply-button")).toBeDisabled()

    // Safe URL rendering for https feeds
    const bbcLink = screen.getByTestId("starter-feed-link-0")
    expect(bbcLink).toHaveAttribute("href", "https://feeds.bbci.co.uk/news/world/rss.xml")
    expect(bbcLink).toHaveAttribute("target", "_blank")
    expect(bbcLink).toHaveAttribute("rel", "noopener noreferrer")

    // Go back and open pack where ALL feeds are already in watchlist
    fireEvent.click(screen.getByTestId("starter-pack-back"))
    fireEvent.click(screen.getByTestId("starter-pack-card-science-research"))

    const applyButton = screen.getByTestId("starter-pack-apply-button")
    expect(applyButton).toBeDisabled()
    const allAddedNote = screen.getByTestId("starter-pack-all-added-note")
    expect(allAddedNote).toHaveAttribute("data-ds-component", "Alert")
    expect(allAddedNote).toHaveTextContent(
      "All feeds in this pack are already in this watchlist"
    )

    // Switch target mode to "Create new Watchlist" -> automatically selects all feeds & enables Apply
    fireEvent.click(screen.getByTestId("starter-pack-target-create"))
    expect((screen.getByTestId("starter-feed-checkbox-0") as HTMLInputElement).checked).toBe(
      true
    )
    expect((screen.getByTestId("starter-feed-checkbox-1") as HTMLInputElement).checked).toBe(
      true
    )
    expect(screen.queryByTestId("starter-pack-all-added-note")).not.toBeInTheDocument()
    expect(screen.getByTestId("starter-pack-apply-button")).not.toBeDisabled()

    // recommended_schedule === "none" defaults monitor switch to false
    expect(screen.getByTestId("starter-pack-create-monitor")).toHaveAttribute(
      "aria-checked",
      "false"
    )

    // Switch back to "Add to current Watchlist" -> re-applies !already_in_watchlist defaults
    fireEvent.click(screen.getByTestId("starter-pack-target-current"))
    expect((screen.getByTestId("starter-feed-checkbox-0") as HTMLInputElement).checked).toBe(
      false
    )
    expect((screen.getByTestId("starter-feed-checkbox-1") as HTMLInputElement).checked).toBe(
      false
    )
    expect(screen.getByTestId("starter-pack-apply-button")).toBeDisabled()
  })

  it("respects allowCurrentWatchlistTarget={false} and defaultTargetMode='create' even with an active watchlist", async () => {
    render(
      <StarterListsBrowser
        activeWatchlist={{ id: 7, name: "Daily Briefing" }}
        defaultTargetMode="create"
        allowCurrentWatchlistTarget={false}
      />
    )

    fireEvent.click(await screen.findByTestId("starter-pack-card-world-news"))

    expect(screen.queryByTestId("starter-pack-target-mode")).not.toBeInTheDocument()
    expect(screen.getByTestId("starter-pack-watchlist-name")).toHaveValue("World & General News")
    expect((screen.getByTestId("starter-feed-checkbox-0") as HTMLInputElement).checked).toBe(true)
    expect((screen.getByTestId("starter-feed-checkbox-1") as HTMLInputElement).checked).toBe(true)
  })

  it("blocks unsafe javascript: URLs from rendering anchor links and submits Create New payload with browser timezone", async () => {
    const resolvedTz = Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC"
    const invalidateSpy = vi.spyOn(QueryClient.prototype, "invalidateQueries")
    const onApplied = vi.fn()
    const onOpenDiscoveryChat = vi.fn()

    render(
      <StarterListsBrowser
        activeWatchlist={null}
        onApplied={onApplied}
        onOpenDiscoveryChat={onOpenDiscoveryChat}
      />
    )

    fireEvent.click(await screen.findByTestId("starter-pack-card-cybersecurity-osint"))

    // CISA has safe https link; javascript:alert(1) must NOT render an <a> link
    expect(screen.getByTestId("starter-feed-link-0")).toHaveAttribute(
      "href",
      "https://www.cisa.gov/cybersecurity-advisories/all.xml"
    )
    expect(screen.queryByTestId("starter-feed-link-1")).not.toBeInTheDocument()
    expect(document.querySelector('a[href^="javascript:"]')).toBeNull()

    // Edit Watchlist name
    const nameInput = screen.getByTestId("starter-pack-watchlist-name")
    expect(nameInput).toHaveValue("Cybersecurity & CTI / OSINT")
    fireEvent.change(nameInput, { target: { value: "Security Desk" } })

    // recommended_schedule === "weekdays" defaults monitor switch to true
    expect(screen.getByTestId("starter-pack-create-monitor")).toHaveAttribute(
      "aria-checked",
      "true"
    )
    expect(screen.getByTestId("starter-pack-timezone")).toHaveValue(resolvedTz)

    fireEvent.click(screen.getByTestId("starter-pack-apply-button"))

    await waitFor(() => {
      expect(mocks.applyWatchlistStarterList).toHaveBeenCalledWith(
        "cybersecurity-osint",
        {
          watchlist_name: "Security Desk",
          selected_urls: [
            "https://www.cisa.gov/cybersecurity-advisories/all.xml",
            "javascript:alert(1)"
          ],
          create_monitor: true,
          schedule_preset: "weekdays",
          timezone: resolvedTz
        }
      )
    })

    await waitFor(() => {
      expect(invalidateSpy).toHaveBeenCalled()
      expect(mocks.trackWatchlistsOnboardingTelemetry).toHaveBeenCalledWith({
        type: "starter_pack_applied",
        packId: "cybersecurity-osint",
        createdWatchlist: true,
        sourcesCreated: 2,
        createMonitor: true
      })
      expect(onApplied).toHaveBeenCalledTimes(1)
      expect(mocks.notificationSuccess).toHaveBeenCalledTimes(1)
    })

    // Render and click optional "Discover more with AI" shortcut from success notification
    const noticeConfig = mocks.notificationSuccess.mock.calls[0][0] as {
      actions?: React.ReactNode
    }
    expect(noticeConfig.actions).toBeTruthy()
    const { container } = render(<>{noticeConfig.actions}</>)
    const discoverBtn = within(container).getByRole("button", {
      name: "Discover more with AI"
    })
    fireEvent.click(discoverBtn)
    expect(onOpenDiscoveryChat).toHaveBeenCalledTimes(1)
  })

  it("omits Discover more with AI shortcut when onOpenDiscoveryChat is not provided", async () => {
    render(<StarterListsBrowser activeWatchlist={null} />)

    await screen.findByTestId("starter-pack-card-world-news")
    expect(screen.queryByTestId("starter-lists-footer-discover-ai")).not.toBeInTheDocument()

    fireEvent.change(screen.getByTestId("starter-lists-search"), {
      target: { value: "nonexistent-topic-xyz" }
    })
    expect(screen.queryByTestId("starter-lists-empty-discover-ai")).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Reset filters" }))

    fireEvent.click(screen.getByTestId("starter-pack-card-world-news"))
    fireEvent.click(screen.getByTestId("starter-pack-apply-button"))

    await waitFor(() => {
      expect(mocks.notificationSuccess).toHaveBeenCalledTimes(1)
    })

    const noticeConfig = mocks.notificationSuccess.mock.calls[0][0] as {
      actions?: React.ReactNode
    }
    expect(noticeConfig.actions).toBeUndefined()
  })

  it("offers direct Discover more with AI handoff from both catalog footer and empty-search state", async () => {
    const onOpenDiscoveryChat = vi.fn()
    render(
      <StarterListsBrowser
        activeWatchlist={null}
        onOpenDiscoveryChat={onOpenDiscoveryChat}
      />
    )

    await screen.findByTestId("starter-pack-card-world-news")
    const footerDiscoverBtn = screen.getByTestId("starter-lists-footer-discover-ai")
    fireEvent.click(footerDiscoverBtn)
    expect(onOpenDiscoveryChat).toHaveBeenCalledTimes(1)

    fireEvent.change(screen.getByTestId("starter-lists-search"), {
      target: { value: "quantum-biology-no-match" }
    })
    const emptyDiscoverBtn = screen.getByTestId("starter-lists-empty-discover-ai")
    fireEvent.click(emptyDiscoverBtn)
    expect(onOpenDiscoveryChat).toHaveBeenCalledTimes(2)
  })

  it("aborts post-apply side effects when account changes mid-request", async () => {
    const invalidateSpy = vi.spyOn(QueryClient.prototype, "invalidateQueries")
    const onApplied = vi.fn()
    let resolveApply!: (value: StarterListApplyResponse) => void
    mocks.applyWatchlistStarterList.mockReturnValueOnce(
      new Promise<StarterListApplyResponse>((resolve) => {
        resolveApply = resolve
      })
    )

    render(
      <StarterListsBrowser
        activeWatchlist={null}
        onApplied={onApplied}
      />
    )

    fireEvent.click(await screen.findByTestId("starter-pack-card-world-news"))
    fireEvent.click(screen.getByTestId("starter-pack-apply-button"))

    await waitFor(() => {
      expect(mocks.applyWatchlistStarterList).toHaveBeenCalledTimes(1)
    })

    // Simulate account switch before response resolves
    act(() => {
      mocks.bumpGeneration()
    })

    await act(async () => {
      resolveApply(makeApplyResponse())
    })

    expect(invalidateSpy).not.toHaveBeenCalled()
    expect(mocks.trackWatchlistsOnboardingTelemetry).not.toHaveBeenCalled()
    expect(mocks.notificationSuccess).not.toHaveBeenCalled()
    expect(onApplied).not.toHaveBeenCalled()
    expect(screen.queryByTestId("starter-pack-apply-error")).not.toBeInTheDocument()
  })

  it("preserves user feed selections and custom watchlist name when apply fails", async () => {
    mocks.applyWatchlistStarterList.mockRejectedValueOnce(new Error("Validation failed"))

    render(<StarterListsBrowser activeWatchlist={null} />)

    fireEvent.click(await screen.findByTestId("starter-pack-card-world-news"))
    fireEvent.change(screen.getByTestId("starter-pack-watchlist-name"), {
      target: { value: "My Custom World List" }
    })
    fireEvent.click(screen.getByTestId("starter-feed-checkbox-0"))
    expect((screen.getByTestId("starter-feed-checkbox-0") as HTMLInputElement).checked).toBe(
      false
    )

    fireEvent.click(screen.getByTestId("starter-pack-apply-button"))

    expect(await screen.findByTestId("starter-pack-apply-error")).toHaveAttribute(
      "data-ds-component",
      "Alert"
    )
    expect(screen.getByTestId("starter-pack-watchlist-name")).toHaveValue(
      "My Custom World List"
    )
    expect((screen.getByTestId("starter-feed-checkbox-0") as HTMLInputElement).checked).toBe(
      false
    )
    expect((screen.getByTestId("starter-feed-checkbox-1") as HTMLInputElement).checked).toBe(
      true
    )
  })

  it("handles prototype-property icon keys safely and disables detail controls while applying", async () => {
    const prototypeIconCatalog: StarterListsResponse = {
      schema_version: 1,
      packs: [{ ...PACK_NEWS, icon: "toString" }],
      total: 1
    }
    mocks.fetchWatchlistStarterLists.mockResolvedValueOnce(prototypeIconCatalog)

    let resolveApply!: (value: StarterListApplyResponse) => void
    mocks.applyWatchlistStarterList.mockReturnValueOnce(
      new Promise<StarterListApplyResponse>((resolve) => {
        resolveApply = resolve
      })
    )

    render(
      <StarterListsBrowser activeWatchlist={{ id: 7, name: "Daily Briefing" }} />
    )

    fireEvent.click(await screen.findByTestId("starter-pack-card-world-news"))
    fireEvent.click(screen.getByTestId("starter-pack-target-create"))

    expect(screen.getByLabelText("Watchlist name")).toHaveAttribute("id")
    expect(screen.getByLabelText("Timezone")).toHaveAttribute("id")

    fireEvent.click(screen.getByTestId("starter-pack-apply-button"))

    await waitFor(() => {
      expect(screen.getByTestId("starter-pack-back")).toBeDisabled()
      expect(screen.getByTestId("starter-pack-watchlist-name")).toBeDisabled()
      expect(screen.getByTestId("starter-pack-create-monitor")).toBeDisabled()
      expect(screen.getByTestId("starter-pack-timezone")).toBeDisabled()
      expect(screen.getByTestId("starter-pack-deselect-all")).toBeDisabled()
      expect(screen.getByTestId("starter-feed-checkbox-0")).toBeDisabled()
    })

    await act(async () => {
      resolveApply(makeApplyResponse())
    })

    await waitFor(() => {
      expect(screen.getByTestId("starter-pack-back")).not.toBeDisabled()
    })
  })

  it("offers Create daily monitor when adding a pack to an unscheduled existing Watchlist", async () => {
    const resolvedTz = Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC"
    mocks.fetchWatchlistJobs.mockResolvedValue({ items: [], total: 0, has_more: false })

    render(<StarterListsBrowser activeWatchlist={{ id: 7, name: "Daily Briefing" }} />)

    fireEvent.click(await screen.findByTestId("starter-pack-card-world-news"))

    const monitorSwitch = await screen.findByTestId("starter-pack-create-monitor")
    expect(monitorSwitch).toHaveAttribute("aria-checked", "true")
    expect(screen.getByText("Create daily monitor")).toBeInTheDocument()
    expect(screen.queryByTestId("starter-pack-auto-update-note")).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("starter-pack-apply-button"))

    await waitFor(() => {
      expect(mocks.applyWatchlistStarterList).toHaveBeenCalledWith("world-news", {
        target_watchlist_id: 7,
        selected_urls: ["https://feeds.npr.org/1001/rss.xml"],
        create_monitor: true,
        schedule_preset: "daily",
        timezone: resolvedTz
      })
    })
  })

  it("shows an auto-update note and skips creating a duplicate monitor when an all-feeds schedule already exists", async () => {
    mocks.fetchWatchlistJobs.mockResolvedValue({
      items: [
        {
          id: 91,
          name: "Daily All Feeds",
          watchlist_id: 7,
          active: true,
          schedule_expr: "0 8 * * *",
          scope: { all_watchlist_sources: true },
          created_at: "2026-12-07T00:00:00Z"
        }
      ],
      total: 1,
      has_more: false
    })

    render(<StarterListsBrowser activeWatchlist={{ id: 7, name: "Daily Briefing" }} />)

    fireEvent.click(await screen.findByTestId("starter-pack-card-world-news"))

    expect(await screen.findByTestId("starter-pack-auto-update-note")).toHaveTextContent(
      "auto-update"
    )
    expect(screen.queryByTestId("starter-pack-create-monitor")).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("starter-pack-apply-button"))

    await waitFor(() => {
      expect(mocks.applyWatchlistStarterList).toHaveBeenCalledWith("world-news", {
        target_watchlist_id: 7,
        selected_urls: ["https://feeds.npr.org/1001/rss.xml"],
        create_monitor: false
      })
    })
  })
})
