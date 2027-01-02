// @vitest-environment jsdom

import React from "react"
import { act, fireEvent, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { watchlistsT } from "../../shared/__tests__/watchlists-test-t"
import { useWatchlistsKeyboardShortcuts } from "../../shared/useWatchlistsKeyboardShortcuts"
import { DISCUSS_WATCHLIST_PROMPT_SETTING } from "@/services/settings/ui-settings"
import type { WatchlistDiscoveryHandoffPayload } from "@/services/tldw/watchlist-chat-handoff"
import { ConnectionPhase, type ConnectionState } from "@/types/connection"
import type { DiscoveryChatMessage } from "../types"
import type { UseWatchlistsDiscoveryChatResult } from "../useWatchlistsDiscoveryChat"
import {
  WatchlistsDiscoveryChatDrawer,
  type Watchlist
} from "../index"

const mocks = vi.hoisted(() => ({
  hookCallArgs: [] as Array<Record<string, unknown>>,
  hookState: {} as UseWatchlistsDiscoveryChatResult,
  sendMessage: vi.fn(),
  stopStreaming: vi.fn(),
  clearChat: vi.fn(),
  addVerifiedFeed: vi.fn(),
  addAllVerifiedFeeds: vi.fn(),
  testUrlInline: vi.fn(),
  buildOpenInChatPayload: vi.fn(),
  setSetting: vi.fn(),
  navigate: vi.fn(),
  fetchWatchlistJobs: vi.fn(),
  fetchWatchlistSources: vi.fn(),
  messageInfo: vi.fn(),
  throwMissingRouter: false,
  connectionState: {
    phase: "connected" as ConnectionPhase,
    serverUrl: "http://127.0.0.1:8000",
    lastCheckedAt: 1,
    lastError: null,
    lastStatusCode: 200,
    isConnected: true,
    isChecking: false,
    consecutiveFailures: 0,
    offlineBypass: false,
    knowledgeStatus: "ready",
    knowledgeLastCheckedAt: 1,
    knowledgeError: null,
    mode: "normal",
    configStep: "none",
    errorKind: "none",
    hasCompletedFirstRun: true,
    userPersona: null,
    lastConfigUpdatedAt: null,
    checksSinceConfigChange: 0
  } as ConnectionState
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: watchlistsT
  })
}))

vi.mock("react-router-dom", async () => {
  const actual = await vi.importActual<typeof import("react-router-dom")>(
    "react-router-dom"
  )
  return {
    ...actual,
    useNavigate: () => {
      if (mocks.throwMissingRouter) {
        throw new Error("useNavigate() may be used only in the context of a <Router>.")
      }
      return mocks.navigate
    }
  }
})

vi.mock("@/services/settings", () => ({
  setSetting: (...args: unknown[]) => mocks.setSetting(...args)
}))

vi.mock("@/services/watchlists", () => ({
  fetchWatchlistJobs: (...args: unknown[]) => mocks.fetchWatchlistJobs(...args),
  fetchWatchlistSources: (...args: unknown[]) => mocks.fetchWatchlistSources(...args)
}))

vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => ({
    info: (...args: unknown[]) => mocks.messageInfo(...args),
    success: vi.fn(),
    warning: vi.fn(),
    error: vi.fn()
  })
}))

vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionState: () => mocks.connectionState
}))

vi.mock("@/components/Common/ModelSelect", () => ({
  ModelSelect: ({ showSelectedName }: { showSelectedName?: boolean }) => (
    <button
      type="button"
      data-testid="mock-model-select"
      data-show-selected-name={String(Boolean(showSelectedName))}
    >
      ModelSelect
    </button>
  )
}))

vi.mock("@/components/Common/Markdown", () => ({
  default: ({ message }: { message: string }) => (
    <div data-testid="discovery-markdown">{message}</div>
  ),
  Markdown: ({ message }: { message: string }) => (
    <div data-testid="discovery-markdown">{message}</div>
  )
}))

vi.mock("../useWatchlistsDiscoveryChat", () => ({
  useWatchlistsDiscoveryChat: (opts: Record<string, unknown>) => {
    mocks.hookCallArgs.push(opts)
    return mocks.hookState
  }
}))

const WATCHLISTS: Watchlist[] = [
  { id: 1, name: "General Tech", domain: "general", tags: [] },
  {
    id: 2,
    name: "AI Security",
    domain: "cti_osint",
    objective: "Track advisories",
    tags: ["ai"],
    is_default: true
  }
]

const resetHookState = (
  overrides: Partial<UseWatchlistsDiscoveryChatResult> = {}
) => {
  mocks.hookState = {
    messages: [],
    isStreaming: false,
    error: null,
    toolsLoading: false,
    toolsLoaded: true,
    capabilities: {
      canVerifyFeeds: true,
      canWebSearch: true,
      canManageWatchlists: true
    },
    modelReadiness: "working",
    activeModel: "openai:gpt-4o",
    modelSupportsTools: true,
    sendMessage: mocks.sendMessage,
    stopStreaming: mocks.stopStreaming,
    clearChat: mocks.clearChat,
    addVerifiedFeed: mocks.addVerifiedFeed,
    addAllVerifiedFeeds: mocks.addAllVerifiedFeeds,
    testUrlInline: mocks.testUrlInline,
    buildOpenInChatPayload: mocks.buildOpenInChatPayload,
    ...overrides
  }
}

describe("WatchlistsDiscoveryChatDrawer", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.hookCallArgs = []
    mocks.throwMissingRouter = false
    mocks.fetchWatchlistJobs.mockResolvedValue({ items: [], total: 0, has_more: false })
    mocks.fetchWatchlistSources.mockResolvedValue({ items: [], total: 0, has_more: false })
    window.location.hash = "#/watchlists"
    mocks.connectionState = {
      phase: ConnectionPhase.CONNECTED,
      serverUrl: "http://127.0.0.1:8000",
      lastCheckedAt: 1,
      lastError: null,
      lastStatusCode: 200,
      isConnected: true,
      isChecking: false,
      consecutiveFailures: 0,
      offlineBypass: false,
      knowledgeStatus: "ready",
      knowledgeLastCheckedAt: 1,
      knowledgeError: null,
      mode: "normal",
      configStep: "none",
      errorKind: "none",
      hasCompletedFirstRun: true,
      userPersona: null,
      lastConfigUpdatedAt: null,
      checksSinceConfigChange: 0
    }
    mocks.sendMessage.mockResolvedValue(undefined)
    mocks.addVerifiedFeed.mockResolvedValue(true)
    mocks.addAllVerifiedFeeds.mockResolvedValue({ created: 0, existing: 0, failed: 0 })
    mocks.testUrlInline.mockResolvedValue(undefined)
    mocks.buildOpenInChatPayload.mockReturnValue(null)
    mocks.setSetting.mockResolvedValue(undefined)
    resetHookState()
  })

  it("shows target watchlist badge when selectedWatchlistId is set, or target Select defaulting to is_default in All Watchlists mode", async () => {
    const { rerender } = render(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={vi.fn()}
        selectedWatchlistId={2}
        watchlists={WATCHLISTS}
        existingSources={[]}
      />
    )

    expect(screen.getByTestId("discovery-target-watchlist-badge")).toHaveTextContent(
      "AI Security"
    )
    expect(
      screen.queryByTestId("discovery-target-watchlist-select")
    ).not.toBeInTheDocument()
    expect(
      mocks.hookCallArgs[mocks.hookCallArgs.length - 1]?.targetWatchlist
    ).toMatchObject({ id: 2, name: "AI Security" })

    // All Watchlists mode with multiple watchlists -> Select defaults to is_default (id: 2)
    rerender(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={vi.fn()}
        selectedWatchlistId={null}
        watchlists={WATCHLISTS}
        existingSources={[]}
      />
    )

    const selectEl = screen.getByTestId("discovery-target-watchlist-select")
    expect(selectEl).toBeInTheDocument()
    expect(
      mocks.hookCallArgs[mocks.hookCallArgs.length - 1]?.targetWatchlist
    ).toMatchObject({ id: 2, name: "AI Security" })

    // Switching the target watchlist Select updates targetWatchlist
    const combobox = screen.getByRole("combobox", { name: "Target watchlist" })
    fireEvent.mouseDown(combobox)
    const option = await screen.findByText("General Tech")
    fireEvent.click(option)
    await waitFor(() => {
      expect(
        mocks.hookCallArgs[mocks.hookCallArgs.length - 1]?.targetWatchlist
      ).toMatchObject({ id: 1, name: "General Tech" })
    })

    // Without is_default, defaults to watchlists[0]
    rerender(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={vi.fn()}
        selectedWatchlistId={null}
        watchlists={[{ id: 11, name: "First List" }, { id: 12, name: "Second List" }]}
        existingSources={[]}
      />
    )
    expect(
      mocks.hookCallArgs[mocks.hookCallArgs.length - 1]?.targetWatchlist
    ).toMatchObject({ id: 11, name: "First List" })

    // Zero watchlists -> friendly Default Watchlist badge and null targetWatchlist
    rerender(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={vi.fn()}
        selectedWatchlistId={null}
        watchlists={[]}
        existingSources={[]}
      />
    )

    expect(screen.getByTestId("discovery-target-watchlist-badge")).toHaveTextContent(
      "Default Watchlist"
    )
    expect(
      mocks.hookCallArgs[mocks.hookCallArgs.length - 1]?.targetWatchlist
    ).toBeNull()
  })

  it("renders starter chips when empty and sends prompt on click", async () => {
    render(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={vi.fn()}
        selectedWatchlistId={2}
        watchlists={WATCHLISTS}
        existingSources={[]}
      />
    )

    const chips = screen.getAllByTestId("discovery-starter-chip")
    expect(chips.length).toBeGreaterThanOrEqual(3)

    const firstChipText = chips[0].textContent ?? ""
    fireEvent.click(chips[0])
    expect(mocks.sendMessage).toHaveBeenCalledTimes(1)
    expect(mocks.sendMessage).toHaveBeenCalledWith(firstChipText)
  })

  it("renders tool activity pills, VerifiedFeedCardList, and inline Test URL chips for untested prose URLs", async () => {
    const messages: DiscoveryChatMessage[] = [
      {
        id: "u1",
        role: "user",
        content: "Find cybersecurity feeds",
        createdAt: 100
      },
      {
        id: "a1",
        role: "assistant",
        content:
          "Verified https://verified.example/rss.xml and already tracked https://tracked.example/rss.xml. Also try https://untested.example/feed.xml and https://discovered.example/atom.xml or javascript:alert(1).",
        createdAt: 200,
        toolActivities: [
          {
            id: "act-1",
            chatName: "web_search",
            rawName: "web.search",
            label: "web.search",
            status: "success"
          },
          {
            id: "act-2",
            chatName: "watchlists_sources_test",
            rawName: "watchlists.sources.test",
            label: "watchlists.sources.test",
            status: "running"
          }
        ],
        verifiedFeeds: [
          {
            resolvedUrl: "https://verified.example/rss.xml",
            sourceType: "rss",
            suggestedName: "Verified Sec",
            feedTitle: "Verified Sec",
            itemCount: 2,
            headlines: [{ title: "Post 1" }],
            alreadyTracked: false
          }
        ],
        discoveredFeeds: ["https://discovered.example/atom.xml"]
      }
    ]
    resetHookState({ messages })

    render(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={vi.fn()}
        selectedWatchlistId={2}
        watchlists={WATCHLISTS}
        existingSources={[{ url: "https://tracked.example/rss.xml" }]}
      />
    )

    expect(screen.getAllByTestId("discovery-tool-activity")).toHaveLength(2)
    expect(screen.getByText("Verified Sec")).toBeInTheDocument()
    expect(
      screen.getByTestId("discovery-test-discovered-feed")
    ).toHaveTextContent("https://discovered.example/atom.xml")

    const proseChips = screen.getAllByTestId("discovery-test-prose-url")
    expect(proseChips).toHaveLength(1)
    expect(proseChips[0]).toHaveTextContent("https://untested.example/feed.xml")

    fireEvent.click(proseChips[0])
    expect(mocks.testUrlInline).toHaveBeenCalledTimes(1)
    expect(mocks.testUrlInline).toHaveBeenCalledWith(
      "https://untested.example/feed.xml",
      "a1"
    )
  })

  it("handles Open in Chat (persists kind: discovery, dispatches tldw:discuss-watchlist, closes, navigates) and Clear chat", async () => {
    const handoffPayload: WatchlistDiscoveryHandoffPayload = {
      kind: "discovery",
      customPrompt: 'Continue Watchlists feed discovery for "AI Security".',
      sessionTitle: "Feed discovery: AI Security",
      watchlistName: "AI Security",
      verifiedUrls: ["https://verified.example/rss.xml"]
    }
    mocks.buildOpenInChatPayload.mockReturnValue(handoffPayload)

    const onClose = vi.fn()
    const onNavigate = vi.fn()
    const dispatchSpy = vi.spyOn(window, "dispatchEvent")

    // Empty chat disables Clear and Open in Chat
    resetHookState({ messages: [] })
    const { rerender } = render(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={onClose}
        selectedWatchlistId={2}
        watchlists={WATCHLISTS}
        existingSources={[]}
        onNavigate={onNavigate}
      />
    )

    expect(screen.getByTestId("discovery-clear-chat")).toBeDisabled()
    expect(screen.getByTestId("discovery-open-in-chat")).toBeDisabled()

    // Populated chat enables both
    resetHookState({
      messages: [
        { id: "u1", role: "user", content: "Find feeds", createdAt: 100 },
        { id: "a1", role: "assistant", content: "Here you go.", createdAt: 200 }
      ]
    })
    rerender(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={onClose}
        selectedWatchlistId={2}
        watchlists={WATCHLISTS}
        existingSources={[]}
        onNavigate={onNavigate}
      />
    )

    fireEvent.click(screen.getByTestId("discovery-open-in-chat"))

    await waitFor(() => {
      expect(onNavigate).toHaveBeenCalledWith("/chat")
    })
    expect(mocks.setSetting).toHaveBeenCalledWith(
      DISCUSS_WATCHLIST_PROMPT_SETTING,
      handoffPayload
    )
    expect(
      dispatchSpy.mock.calls.some(
        ([event]) =>
          event instanceof CustomEvent &&
          event.type === "tldw:discuss-watchlist" &&
          event.detail === handoffPayload
      )
    ).toBe(true)
    expect(onClose).toHaveBeenCalledTimes(1)

    // Router-free hash fallback when neither onNavigate nor Router is present
    mocks.throwMissingRouter = true
    rerender(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={onClose}
        selectedWatchlistId={2}
        watchlists={WATCHLISTS}
        existingSources={[]}
      />
    )
    fireEvent.click(screen.getByTestId("discovery-open-in-chat"))
    await waitFor(() => {
      expect(window.location.hash).toBe("#/chat")
    })

    // Clear chat
    fireEvent.click(screen.getByTestId("discovery-clear-chat"))
    expect(mocks.clearChat).toHaveBeenCalledTimes(1)

    dispatchSpy.mockRestore()
  })

  it("renders shared notices and badges for degraded availability without losing actions or tooltips", async () => {
    // 1. No LLM configured -> disabled composer + Settings -> Providers alert
    resetHookState({ activeModel: null, modelReadiness: null })
    const onClose = vi.fn()
    const { rerender } = render(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={onClose}
        selectedWatchlistId={2}
        watchlists={WATCHLISTS}
        existingSources={[]}
      />
    )

    const providersLink = screen.getByRole("link", { name: "Settings -> Providers" })
    expect(providersLink).toHaveAttribute("href", "#/settings/model")
    fireEvent.click(providersLink)
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(mocks.navigate).toHaveBeenCalledWith("/settings/model")
    expect(screen.getByTestId("discovery-unavailable-alert")).toHaveAttribute(
      "data-ds-component",
      "Alert"
    )
    expect(screen.getByTestId("discovery-composer-input")).toBeDisabled()
    expect(screen.getByTestId("discovery-send-button")).toBeDisabled()

    // 2. Server offline -> disabled composer + alert
    mocks.connectionState = {
      ...mocks.connectionState,
      phase: ConnectionPhase.ERROR,
      isConnected: false,
      errorKind: "unreachable"
    }
    resetHookState({ activeModel: "openai:gpt-4o", modelReadiness: "working" })
    rerender(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={vi.fn()}
        selectedWatchlistId={2}
        watchlists={WATCHLISTS}
        existingSources={[]}
      />
    )
    expect(screen.getByTestId("discovery-unavailable-alert")).toBeInTheDocument()
    expect(screen.getByTestId("discovery-composer-input")).toBeDisabled()

    // 2b. Unreachable selected model -> disabled composer + Settings link
    mocks.connectionState = {
      ...mocks.connectionState,
      phase: ConnectionPhase.CONNECTED,
      isConnected: true,
      errorKind: "none"
    }
    resetHookState({ activeModel: "openai:gpt-4o", modelReadiness: "unreachable" })
    rerender(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={vi.fn()}
        selectedWatchlistId={2}
        watchlists={WATCHLISTS}
        existingSources={[]}
      />
    )
    expect(screen.getByTestId("discovery-unavailable-alert")).toBeInTheDocument()
    expect(screen.getByTestId("discovery-composer-input")).toBeDisabled()

    // 3. Ready, but model lacks tools + web search off + preview disabled
    mocks.connectionState = {
      ...mocks.connectionState,
      phase: ConnectionPhase.CONNECTED,
      isConnected: true,
      errorKind: "none"
    }
    resetHookState({
      activeModel: "openai:vision-only",
      modelReadiness: "not_checked",
      modelSupportsTools: false,
      toolsLoaded: true,
      capabilities: {
        canVerifyFeeds: false,
        canWebSearch: false,
        canManageWatchlists: true
      }
    })
    rerender(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={vi.fn()}
        selectedWatchlistId={2}
        watchlists={WATCHLISTS}
        existingSources={[]}
      />
    )

    expect(
      screen.queryByTestId("discovery-unavailable-alert")
    ).not.toBeInTheDocument()
    expect(screen.getByTestId("discovery-composer-input")).not.toBeDisabled()
    const previewBadge = screen.getByTestId("discovery-capability-preview-off")
    fireEvent.mouseEnter(previewBadge)
    const tooltip = await screen.findByRole("tooltip")
    expect(tooltip).toHaveTextContent("Live feed preview is disabled by server policy.")
    expect(screen.getByTestId("discovery-no-tools-banner")).toHaveAttribute(
      "data-ds-component",
      "Alert"
    )
    expect(screen.getByTestId("discovery-capability-no-web-search")).toHaveAttribute(
      "data-ds-variant",
      "secondary"
    )
    expect(previewBadge).toHaveAttribute("data-ds-component", "Badge")
    expect(previewBadge).toHaveAttribute("data-ds-variant", "warning")
  })

  it("supports Enter to send, Shift+Enter newline, Stop while streaming, and dismissible error banner", async () => {
    resetHookState({ error: "Upstream timeout" })
    const { rerender } = render(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={vi.fn()}
        selectedWatchlistId={2}
        watchlists={WATCHLISTS}
        existingSources={[]}
      />
    )

    const errorBanner = screen.getByTestId("discovery-error-banner")
    expect(errorBanner).toHaveAttribute("data-ds-component", "Alert")
    expect(errorBanner).toHaveTextContent("Upstream timeout")
    const errorCloseBtn = screen.getByRole("button", { name: "Dismiss" })
    fireEvent.click(errorCloseBtn)
    await waitFor(() => {
      expect(
        screen.queryByTestId("discovery-error-banner")
      ).not.toBeInTheDocument()
    })

    const input = screen.getByTestId("discovery-composer-input")
    fireEvent.change(input, { target: { value: "Line 1" } })
    fireEvent.keyDown(input, { key: "Enter", shiftKey: true })
    expect(mocks.sendMessage).not.toHaveBeenCalled()

    fireEvent.keyDown(input, { key: "Enter", shiftKey: false })
    expect(mocks.sendMessage).toHaveBeenCalledWith("Line 1")

    resetHookState({ isStreaming: true })
    rerender(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={vi.fn()}
        selectedWatchlistId={2}
        watchlists={WATCHLISTS}
        existingSources={[]}
      />
    )

    const stopBtn = screen.getByTestId("discovery-stop-button")
    fireEvent.click(stopBtn)
    expect(mocks.stopStreaming).toHaveBeenCalledTimes(1)
  })

  it("restores focus to the launch trigger on close and suppresses single-key Watchlists shortcuts while open", async () => {
    const shortcutActions = {
      onOpenCommandPalette: vi.fn(),
      onSwitchTab: vi.fn(),
      onNewEntity: vi.fn(),
      onRefresh: vi.fn(),
      onFocusSearch: vi.fn(),
      onShowHelp: vi.fn()
    }

    const trigger = document.createElement("button")
    trigger.type = "button"
    trigger.textContent = "Find Feeds"
    document.body.appendChild(trigger)
    trigger.focus()

    const Harness = ({ open }: { open: boolean }) => {
      useWatchlistsKeyboardShortcuts(shortcutActions)
      return (
        <WatchlistsDiscoveryChatDrawer
          open={open}
          onClose={vi.fn()}
          selectedWatchlistId={2}
          watchlists={WATCHLISTS}
          existingSources={[]}
        />
      )
    }

    const { rerender } = render(<Harness open />)

    // While drawer is open, real AntD Drawer renders a visible [role="dialog"]
    await waitFor(() => {
      expect(screen.getByRole("dialog")).toBeInTheDocument()
    })

    // Single-key Watchlists shortcuts must be suppressed while drawer is open
    act(() => {
      fireEvent.keyDown(document, { key: "r" })
      fireEvent.keyDown(document, { key: "1" })
      fireEvent.keyDown(document, { key: "n" })
      fireEvent.keyDown(document, { key: "." })
    })
    expect(shortcutActions.onRefresh).not.toHaveBeenCalled()
    expect(shortcutActions.onSwitchTab).not.toHaveBeenCalled()
    expect(shortcutActions.onNewEntity).not.toHaveBeenCalled()
    expect(shortcutActions.onOpenCommandPalette).not.toHaveBeenCalled()

    // Close drawer -> focus restores to trigger and shortcuts work again once drawer closes
    rerender(<Harness open={false} />)

    await waitFor(() => {
      expect(trigger).toHaveFocus()
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    })

    act(() => {
      fireEvent.keyDown(document, { key: "r" })
    })
    expect(shortcutActions.onRefresh).toHaveBeenCalledTimes(1)

    trigger.remove()
  })

  it("shows an unscheduled hint after adding a verified feed when the watchlist has no active all-feeds monitor", async () => {
    mocks.fetchWatchlistJobs.mockResolvedValue({ items: [], total: 0, has_more: false })
    mocks.addVerifiedFeed.mockResolvedValue(true)
    resetHookState({
      messages: [
        {
          id: "msg-add-1",
          role: "assistant",
          content: "Found one verified feed.",
          createdAt: "2026-12-28T00:00:00Z",
          verifiedFeeds: [
            {
              resolvedUrl: "https://example.com/rss.xml",
              suggestedName: "Example Security",
              sourceType: "rss",
              itemCount: 10,
              sampleTitles: ["Sample"],
              alreadyTracked: false,
              adding: false,
              added: false
            }
          ]
        }
      ]
    })

    render(
      <WatchlistsDiscoveryChatDrawer
        open
        onClose={vi.fn()}
        selectedWatchlistId={2}
        watchlists={WATCHLISTS}
        existingSources={[]}
      />
    )

    await waitFor(() => {
      expect(mocks.fetchWatchlistJobs).toHaveBeenCalledWith(
        expect.objectContaining({ watchlist_id: 2 }),
        expect.any(AbortSignal)
      )
    })

    fireEvent.click(await screen.findByRole("button", { name: /Add to watchlist/i }))

    await waitFor(() => {
      expect(mocks.addVerifiedFeed).toHaveBeenCalledTimes(1)
      expect(mocks.messageInfo).toHaveBeenCalledWith("Added · Not on a schedule yet")
    })
  })
})
