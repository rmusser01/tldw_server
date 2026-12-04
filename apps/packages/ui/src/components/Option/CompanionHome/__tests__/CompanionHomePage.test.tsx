// @vitest-environment jsdom

import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { MemoryRouter } from "react-router-dom"
import { DEFAULT_COMPANION_HOME_LAYOUT } from "@/store/companion-home-layout"

const mocks = vi.hoisted(() => ({
  fetchCompanionHomeSnapshot: vi.fn(),
  fetchPersonalizationProfile: vi.fn(),
  listScheduledTasks: vi.fn(),
  listScheduledTaskResults: vi.fn(),
  listNotifications: vi.fn(),
  updatePersonalizationOptIn: vi.fn(),
  loadCompanionHomeLayout: vi.fn(),
  saveCompanionHomeLayout: vi.fn(),
  callerRefresh: vi.fn(),
  callerForbidden: vi.fn(),
  capabilitiesState: {
    capabilities: { hasPersonalization: true, hasPersona: true, hasCompanion: true },
    refresh: vi.fn(async () => {}),
    loading: false
  } as {
    capabilities: { hasCompanion?: boolean; hasPersonalization: boolean; hasPersona?: boolean } | null
    loading: boolean
    refresh: () => Promise<void>
  }
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => mocks.capabilitiesState
}))

vi.mock("@/hooks/useConnectionState", () => ({ useIsConnected: () => true }))
vi.mock("@/hooks/useCallerCapabilities", async () => {
  const { buildChatSurfaceScopeKeyFromConfig } = await import("@/services/chat-surface-scope")
  return {
  useCallerCapabilities: () => ({
    scheduledTasks: "allowed", notifications: "allowed", monitoringAlerts: "denied",
    loading: false, userId: 7,
    scopeKey: `${buildChatSurfaceScopeKeyFromConfig({ serverUrl: "https://home.test", authMode: "multi-user" }, { userId: 7 })}:manual`,
    refresh: mocks.callerRefresh, refreshAfterForbidden: mocks.callerForbidden
  })
  }
})
vi.mock("@/services/tldw/TldwApiClient", async importOriginal => {
  const actual = await importOriginal<typeof import("@/services/tldw/TldwApiClient")>()
  return { ...actual, tldwClient: {
    ...actual.tldwClient,
    getConfig: async () => null,
    ensureConfigForRequest: async () => ({ serverUrl: "https://home.test", authMode: "multi-user" })
  } }
})
vi.mock("@/services/service-prompts", () => ({
  isServicePromptScopeUnresolvedError: () => false,
  loadServicePromptSnapshot: async (_ids: string[], { signal }: { signal: AbortSignal }) => ({
    requestScope: { config: { serverUrl: "https://home.test", authMode: "multi-user" }, userId: 7 },
    scopeSignal: signal, release: vi.fn()
  })
}))

vi.mock("@/design-system", async () => {
  const actual = await vi.importActual<typeof import("@/design-system")>(
    "@/design-system"
  )

  return {
    ...actual,
    getDesignSystemState: (
      key: Parameters<typeof actual.getDesignSystemState>[0]
    ) => {
      const state = actual.getDesignSystemState(key)
      if (key === "setup_required" && state) {
        return {
          ...state,
          label: "Registry setup required"
        }
      }
      return state
    }
  }
})

vi.mock("@/services/companion-home", () => ({
  fetchCompanionHomeSnapshot: (...args: unknown[]) =>
    mocks.fetchCompanionHomeSnapshot(...args)
}))

vi.mock("@/services/companion", () => ({
  fetchPersonalizationProfile: (...args: unknown[]) =>
    mocks.fetchPersonalizationProfile(...args),
  updatePersonalizationOptIn: (...args: unknown[]) =>
    mocks.updatePersonalizationOptIn(...args)
}))

vi.mock("@/services/scheduled-tasks-control-plane", async () => {
  const actual = await vi.importActual<typeof import("@/services/scheduled-tasks-control-plane")>(
    "@/services/scheduled-tasks-control-plane"
  )

  return {
    ...actual,
    listScheduledTasks: (...args: unknown[]) => mocks.listScheduledTasks(...args),
    listScheduledTaskResults: (...args: unknown[]) =>
      mocks.listScheduledTaskResults(...args)
  }
})

vi.mock("@/services/notifications", async () => {
  const actual = await vi.importActual<typeof import("@/services/notifications")>(
    "@/services/notifications"
  )

  return {
    ...actual,
    listNotifications: (...args: unknown[]) => mocks.listNotifications(...args)
  }
})

vi.mock("@/store/companion-home-layout", async () => {
  const actual = await vi.importActual<typeof import("@/store/companion-home-layout")>(
    "@/store/companion-home-layout"
  )

  return {
    ...actual,
    DEFAULT_COMPANION_HOME_LAYOUT: [
      {
        id: "inbox-preview",
        title: "Inbox Preview",
        kind: "system",
        fixed: true,
        visible: true
      },
      {
        id: "needs-attention",
        title: "Needs Attention",
        kind: "system",
        fixed: true,
        visible: true
      },
      {
        id: "resume-work",
        title: "Resume Work",
        kind: "core",
        fixed: false,
        visible: true
      },
      {
        id: "goals-focus",
        title: "Goals / Focus",
        kind: "core",
        fixed: false,
        visible: true
      },
      {
        id: "recent-activity",
        title: "Recent Activity",
        kind: "core",
        fixed: false,
        visible: true
      },
      {
        id: "reading-queue",
        title: "Reading Queue",
        kind: "core",
        fixed: false,
        visible: true
      }
    ],
    loadCompanionHomeLayout: (...args: unknown[]) =>
      mocks.loadCompanionHomeLayout(...args),
    saveCompanionHomeLayout: (...args: unknown[]) =>
      mocks.saveCompanionHomeLayout(...args)
  }
})

import { CompanionHomePage } from "../CompanionHomePage"

const createDeferred = <T,>() => {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return {
    promise,
    resolve,
    reject
  }
}

const buildSnapshot = (overrides: Record<string, unknown> = {}) => ({
  surface: "options",
  inbox: [
    {
      id: "inbox-1",
      entityId: "reflection-1",
      entityType: "notification",
      source: "canonical_inbox",
      title: "Unread reflection",
      summary: "This is still waiting in your inbox.",
      updatedAt: "2026-03-20T10:00:00Z",
      href: "/companion"
    }
  ],
  needsAttention: [
    {
      id: "attention-1",
      entityId: "goal-1",
      entityType: "goal",
      source: "goal",
      title: "Finish queue review",
      summary: "Progress needs an explicit update.",
      updatedAt: "2026-03-18T10:00:00Z",
      href: "/companion"
    }
  ],
  resumeWork: [
    {
      id: "resume-1",
      entityId: "note-1",
      entityType: "note",
      source: "note",
      title: "Draft outline",
      summary: "Turn the queue review into a checklist.",
      updatedAt: "2026-03-19T12:00:00Z",
      href: "/notes"
    }
  ],
  goalsFocus: [
    {
      id: "goal-1",
      entityId: "goal-1",
      entityType: "goal",
      source: "goal",
      title: "Finish queue review",
      summary: "0 / 3 complete",
      updatedAt: "2026-03-19T09:00:00Z",
      href: "/companion"
    }
  ],
  recentActivity: [
    {
      id: "activity-1",
      entityId: "reading-1",
      entityType: "reading_item",
      source: "reading",
      title: "Queue article",
      summary: "Captured while researching.",
      updatedAt: "2026-03-20T08:00:00Z",
      href: "/collections"
    }
  ],
  readingQueue: [
    {
      id: "reading-1",
      entityId: "reading-1",
      entityType: "reading_item",
      source: "reading",
      title: "Queue article",
      summary: "Saved for later reading.",
      updatedAt: "2026-03-20T07:00:00Z",
      href: "/collections"
    }
  ],
  degradedSources: [],
  summary: {
    activityCount: 1,
    inboxCount: 1,
    needsAttentionCount: 1,
    resumeWorkCount: 1
  },
  ...overrides
})

const buildScheduledTask = (overrides: Record<string, unknown> = {}) => ({
  id: "watchlist_job:release",
  primitive: "watchlist_job",
  title: "Release monitor",
  description: "Track releases",
  status: "scheduled",
  enabled: true,
  schedule_summary: "Every morning",
  timezone: "UTC",
  next_run_at: "2030-01-02T09:00:00Z",
  last_run_at: "2030-01-01T09:00:00Z",
  edit_mode: "external",
  manage_url: "/watchlists?tab=jobs",
  source_ref: {
    job_id: 42,
    latest_run_id: 101,
    latest_output_id: 202,
    result_count: 2,
    source_label: "Release feed"
  },
  ...overrides
})

const renderPage = (
  props: Partial<React.ComponentProps<typeof CompanionHomePage>> = {}
) =>
  render(
    <MemoryRouter>
      <CompanionHomePage surface="options" {...props} />
    </MemoryRouter>
  )

describe("CompanionHomePage", () => {
  it("keeps enabled Personalization and other Home sources when the Companion router is absent", async () => {
    mocks.capabilitiesState.capabilities = { hasPersonalization: true, hasPersona: true, hasCompanion: false }
    renderPage()
    expect((await screen.findByText("Companion routes are unavailable")).isConnected).toBe(true)
    await screen.findByText("Nothing new from automations.")
    expect(mocks.fetchPersonalizationProfile).toHaveBeenCalledTimes(1)
    expect(mocks.fetchCompanionHomeSnapshot).toHaveBeenCalledWith("options", { companionAvailable: false })
    expect(mocks.listScheduledTasks).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole("button", { name: "Enable Companion" })).toBeNull()
    expect(screen.queryByRole("link", { name: "Open conversation" })).toBeNull()
    expect((screen.getByRole("heading", { name: "Automation Inbox" })).isConnected).toBe(true)
  })

  beforeEach(() => {
    vi.clearAllMocks()
    mocks.capabilitiesState.capabilities = { hasPersonalization: true, hasPersona: true, hasCompanion: true }
    mocks.capabilitiesState.loading = false
    mocks.fetchCompanionHomeSnapshot.mockResolvedValue(buildSnapshot())
    mocks.listScheduledTasks.mockResolvedValue({
      items: [],
      total: 0,
      partial: false,
      errors: []
    })
    mocks.listScheduledTaskResults.mockResolvedValue({
      items: [],
      total: 0,
      limit: 50,
      offset: 0,
      has_more: false
    })
    mocks.listNotifications.mockResolvedValue({
      items: [],
      total: 0
    })
    mocks.fetchPersonalizationProfile.mockResolvedValue({
      enabled: true,
      updated_at: "2026-03-20T10:00:00Z"
    })
    mocks.updatePersonalizationOptIn.mockResolvedValue({
      enabled: true,
      updated_at: "2026-03-20T10:05:00Z"
    })
    mocks.loadCompanionHomeLayout.mockResolvedValue([
      {
        id: "inbox-preview",
        title: "Inbox Preview",
        kind: "system",
        fixed: true,
        visible: true
      },
      {
        id: "needs-attention",
        title: "Needs Attention",
        kind: "system",
        fixed: true,
        visible: true
      },
      {
        id: "resume-work",
        title: "Resume Work",
        kind: "core",
        fixed: false,
        visible: true
      },
      {
        id: "goals-focus",
        title: "Goals / Focus",
        kind: "core",
        fixed: false,
        visible: true
      },
      {
        id: "recent-activity",
        title: "Recent Activity",
        kind: "core",
        fixed: false,
        visible: true
      },
      {
        id: "reading-queue",
        title: "Reading Queue",
        kind: "core",
        fixed: false,
        visible: true
      }
    ])
    mocks.saveCompanionHomeLayout.mockResolvedValue(undefined)
  })

  it("shows a setup band that names the waiting cards instead of a dead-end when personalization is unavailable", async () => {
    mocks.capabilitiesState.capabilities = { hasPersonalization: false, hasPersona: false, hasCompanion: true }
    mocks.listScheduledTasks.mockResolvedValueOnce({
      items: [
        buildScheduledTask({
          title: "Source monitor",
          source_ref: {
            job_id: 55,
            latest_run_id: 155,
            latest_output_id: 255,
            result_count: 1
          }
        })
      ],
      total: 1,
      partial: false,
      errors: []
    })

    renderPage()

    expect(await screen.findByText("Companion setup required")).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Personalization configuration guide" })).toHaveAttribute("href", "https://github.com/rmusser01/tldw_server/blob/main/Docs/Product/Personalization_Design.md#current-status-v02x-dev")
    expect(screen.getByRole("heading", { name: "Automation Inbox" })).toBeInTheDocument()
    expect(await screen.findByRole("link", { name: /Source monitor/i })).toHaveAttribute(
      "href",
      "/scheduled-tasks?tab=results&result_id=255"
    )
    // XS-17: the empty personalized cards are named once in the setup band.
    expect(screen.getByTestId("companion-home-waiting-on-setup")).toHaveTextContent("Inbox Preview")
    expect(
      screen.queryByText("Companion unavailable")
    ).not.toBeInTheDocument()
    expect(mocks.fetchCompanionHomeSnapshot).not.toHaveBeenCalled()
    expect(mocks.fetchPersonalizationProfile).not.toHaveBeenCalled()
    expect(mocks.listScheduledTasks).toHaveBeenCalledTimes(1)
  })

  it("renders the default core dashboard cards", async () => {
    const snapshot = createDeferred<ReturnType<typeof buildSnapshot>>()
    mocks.fetchCompanionHomeSnapshot.mockReturnValueOnce(snapshot.promise)
    renderPage()

    await waitFor(() => {
      expect(mocks.fetchCompanionHomeSnapshot).toHaveBeenCalledWith("options", { companionAvailable: true })
    })

    expect(screen.getByText("Loading your companion home dashboard.")).toBeInTheDocument()
    await act(async () => {
      snapshot.resolve(buildSnapshot())
    })
    expect(await screen.findByRole("heading", { name: "Inbox Preview" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Automation Inbox" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Needs Attention" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Resume Work" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Goals / Focus" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Recent Activity" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Reading Queue" })).toBeInTheDocument()

    const summary = screen.getByTestId("companion-home-summary")
    expect(within(summary).getByText("Inbox")).toBeInTheDocument()
    expect(within(summary).getByText("Goals")).toBeInTheDocument()
    expect(within(summary).getByText("Reading")).toBeInTheDocument()
    expect(within(summary).getByText("Resume")).toBeInTheDocument()
  })

  // Setup-blocked cards fold into the setup band (XS-17, covered below).
  it.each([
    [true, true, true, "Temporarily unavailable"],
    [true, true, false, "Reading queue is clear"]
  ])("classifies an empty reading queue by its actual prerequisites (%s, %s, %s)", async (available, enabled, degraded, label) => {
    mocks.capabilitiesState.capabilities = { hasPersonalization: available, hasPersona: true, hasCompanion: true }
    mocks.fetchPersonalizationProfile.mockResolvedValue({ enabled })
    mocks.fetchCompanionHomeSnapshot.mockResolvedValue(buildSnapshot({
      readingQueue: [],
      degradedSources: degraded ? ["reading"] : []
    }))
    renderPage()
    const heading = await screen.findByRole("heading", { name: "Reading Queue" })
    const card = within(heading.closest("section")!)
    expect(card.getAllByText(label).length).toBeGreaterThan(0)
  })

  it.each([
    ["personalization is unavailable", false, true],
    ["the Companion is turned off", true, false]
  ])("XS-17: folds the setup-blocked cards into one notice when %s", async (_label, available, enabled) => {
    const layout = createDeferred<typeof DEFAULT_COMPANION_HOME_LAYOUT>()
    mocks.loadCompanionHomeLayout.mockReturnValueOnce(layout.promise)
    mocks.capabilitiesState.capabilities = { hasPersonalization: available, hasPersona: true, hasCompanion: true }
    mocks.fetchPersonalizationProfile.mockResolvedValue({ enabled })
    mocks.fetchCompanionHomeSnapshot.mockResolvedValue(buildSnapshot({
      inbox: [],
      needsAttention: [],
      resumeWork: [],
      goalsFocus: [],
      recentActivity: [],
      readingQueue: []
    }))
    renderPage()

    const notice = await screen.findByTestId("companion-home-waiting-on-setup")
    expect(screen.getByTestId("companion-home-core-layout-loading")).toBeInTheDocument()
    expect(notice).toHaveTextContent("Inbox Preview, Needs Attention.")
    // The setup notice exists before the persisted core layout is available.
    layout.resolve(DEFAULT_COMPANION_HOME_LAYOUT)
    await waitFor(() => {
      for (const title of [
        "Inbox Preview",
        "Needs Attention",
        "Resume Work",
        "Goals / Focus",
        "Recent Activity",
        "Reading Queue"
      ]) {
        expect(notice).toHaveTextContent(title)
        expect(screen.queryByRole("heading", { name: title })).not.toBeInTheDocument()
      }
    })
    expect(screen.queryByText("Registry setup required")).not.toBeInTheDocument()
    expect(screen.getAllByText("Companion setup required")).toHaveLength(1)
    expect(screen.getByRole("heading", { name: "Automation Inbox" })).toBeInTheDocument()
    if (!available) expect(mocks.fetchCompanionHomeSnapshot).not.toHaveBeenCalled()
  })

  it("XS-17: keeps a card that already has items while the Companion is turned off", async () => {
    mocks.fetchPersonalizationProfile.mockResolvedValue({ enabled: false })
    mocks.fetchCompanionHomeSnapshot.mockResolvedValue(buildSnapshot({
      inbox: [],
      needsAttention: [],
      resumeWork: [],
      goalsFocus: [],
      recentActivity: []
    }))
    renderPage()

    expect(await screen.findByRole("heading", { name: "Reading Queue" })).toBeInTheDocument()
    const notice = await screen.findByTestId("companion-home-waiting-on-setup")
    expect(notice).toHaveTextContent("Inbox Preview")
    expect(notice).not.toHaveTextContent("Reading Queue")
  })

  it("XS-17: shows no setup notice once the Companion is ready", async () => {
    renderPage()

    expect(await screen.findByRole("heading", { name: "Reading Queue" })).toBeInTheDocument()
    expect(screen.queryByTestId("companion-home-waiting-on-setup")).not.toBeInTheDocument()
  })

  it("renders scheduled-task result and failure signals in Automation Inbox", async () => {
    mocks.listScheduledTasks.mockResolvedValueOnce({
      items: [
        buildScheduledTask(),
        buildScheduledTask({
          id: "watchlist_job:failed",
          title: "Broken monitor",
          status: "failed",
          source_ref: {
            job_id: 43,
            latest_run_id: 103
          }
        })
      ],
      total: 2,
      partial: false,
      errors: []
    })

    renderPage()

    expect(await screen.findByRole("heading", { name: "Automation Inbox" })).toBeInTheDocument()
    expect(screen.getByRole("link", { name: /Release monitor/i })).toHaveAttribute(
      "href",
      "/scheduled-tasks?tab=results&result_id=202"
    )
    expect(screen.getByText("New result")).toBeInTheDocument()
    expect(screen.getAllByText("Watchlists").length).toBeGreaterThan(0)
    expect(screen.getByRole("link", { name: /Broken monitor/i })).toHaveAttribute(
      "href",
      "/scheduled-tasks?tab=results&run_id=103"
    )
    expect(screen.getByText("Needs attention")).toBeInTheDocument()
  })

  it("prefers surfaced normalized scheduled-task results in Automation Inbox", async () => {
    mocks.listScheduledTaskResults.mockResolvedValueOnce({
      total: 2,
      limit: 50,
      offset: 0,
      has_more: false,
      items: [
        {
          id: "rq-result-42",
          definition_id: "definition-7",
          run_id: "run-42",
          kind: "finding",
          title: "Possible answer found",
          summary: "One relevant source matched the open question.",
          answer: "The latest policy memo mentions the missing constraint.",
          answer_mode: "generated_answer",
          confidence: { label: "medium" },
          source_refs: [
            {
              source_id: "media-9",
              title: "Policy memo",
              snippet: "Short redacted evidence excerpt",
              citation_ref: "memo#p4"
            }
          ],
          dedupe_key: "rq:def-7:policy",
          visibility_destination: { home: true, results: true },
          review_state: "unread",
          created_at: "2030-01-03T09:00:00Z",
          updated_at: "2030-01-03T09:00:00Z"
        },
        {
          id: "rq-result-dismissed",
          definition_id: "definition-8",
          run_id: "run-43",
          kind: "finding",
          title: "Dismissed answer",
          summary: "This should stay out of Home after review.",
          answer: null,
          answer_mode: "evidence_only",
          confidence: { label: "low" },
          source_refs: [],
          dedupe_key: "rq:def-8:dismissed",
          visibility_destination: { home: true, results: true },
          review_state: "dismissed",
          created_at: "2030-01-03T08:00:00Z",
          updated_at: "2030-01-03T08:00:00Z"
        },
        {
          id: "rq-result-results-only",
          definition_id: "definition-9",
          run_id: "run-44",
          kind: "finding",
          title: "Results only answer",
          summary: "This result should remain on the Scheduled Tasks results tab.",
          answer: null,
          answer_mode: "evidence_only",
          confidence: { label: "medium" },
          source_refs: [],
          dedupe_key: "rq:def-9:results-only",
          visibility_destination: { home: false, results: true },
          review_state: "unread",
          created_at: "2030-01-03T07:00:00Z",
          updated_at: "2030-01-03T07:00:00Z"
        }
      ]
    })

    renderPage()

    expect(await screen.findByRole("heading", { name: "Automation Inbox" })).toBeInTheDocument()
    expect(screen.getByRole("link", { name: /Possible answer found/i })).toHaveAttribute(
      "href",
      "/scheduled-tasks?tab=results&result_id=rq-result-42"
    )
    expect(screen.getByText("New result")).toBeInTheDocument()
    expect(screen.getByText("Scheduled Tasks")).toBeInTheDocument()
    expect(screen.queryByText("Dismissed answer")).not.toBeInTheDocument()
    expect(screen.queryByText("Results only answer")).not.toBeInTheDocument()
    expect(mocks.listScheduledTaskResults).toHaveBeenCalledWith(
      { limit: 50, destination: "home" },
      expect.objectContaining({
        servicePromptConfig: expect.objectContaining({ expectedUserId: 7 })
      })
    )
  })

  it("keeps Companion Home usable when scheduled-task loading fails", async () => {
    mocks.listScheduledTasks.mockRejectedValueOnce(new Error("scheduled tasks unavailable"))

    renderPage()

    expect(await screen.findByRole("heading", { name: "Inbox Preview" })).toBeInTheDocument()
    expect(screen.getByText("Unread reflection")).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Automation Inbox" })).toBeInTheDocument()
    expect(screen.getByText("Automation signals unavailable")).toBeInTheDocument()
  })

  it("surfaces partial automation state when normalized result loading fails", async () => {
    mocks.listScheduledTasks.mockResolvedValueOnce({
      items: [buildScheduledTask()],
      total: 1,
      partial: false,
      errors: []
    })
    mocks.listScheduledTaskResults.mockRejectedValueOnce(
      new Error("scheduled task results unavailable")
    )

    renderPage()

    expect(await screen.findByRole("heading", { name: "Automation Inbox" })).toBeInTheDocument()
    expect(screen.getByRole("link", { name: /Release monitor/i })).toHaveAttribute(
      "href",
      "/scheduled-tasks?tab=results&result_id=202"
    )
    expect(screen.getByText("Partial automation data")).toBeInTheDocument()
    expect(screen.getByText("Scheduled-task results could not be loaded.")).toBeInTheDocument()
  })

  it("dedupes notification-derived automation signals against projected task results", async () => {
    mocks.listScheduledTasks.mockResolvedValueOnce({
      items: [buildScheduledTask()],
      total: 1,
      partial: false,
      errors: []
    })
    mocks.listNotifications.mockResolvedValueOnce({
      total: 1,
      items: [
        {
          id: 91,
          kind: "job_completed",
          title: "Release monitor notification",
          message: "Output ready",
          severity: "info",
          created_at: "2030-01-01T09:05:00Z",
          link_type: "scheduled_task_result",
          link_id: "202",
          source_task_id: "watchlist_job:release",
          source_task_run_id: "101"
        }
      ]
    })

    renderPage()

    expect(await screen.findByRole("heading", { name: "Automation Inbox" })).toBeInTheDocument()
    expect(screen.getAllByRole("link", { name: /Release monitor/i })).toHaveLength(1)
    expect(mocks.listNotifications).toHaveBeenCalledWith({ limit: 50 }, expect.objectContaining({
      servicePromptConfig: expect.objectContaining({ expectedUserId: 7 })
    }))
  })

  it("does not flash the default core layout before the persisted layout resolves", async () => {
    const deferred = createDeferred<
      Awaited<ReturnType<typeof mocks.loadCompanionHomeLayout>>
    >()
    mocks.loadCompanionHomeLayout.mockReturnValueOnce(deferred.promise)

    renderPage()

    await screen.findByRole("button", { name: "Customize Home" })
    expect(screen.getByRole("heading", { name: "Inbox Preview" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Needs Attention" })).toBeInTheDocument()
    expect(screen.queryByRole("heading", { name: "Resume Work" })).not.toBeInTheDocument()
    expect(screen.queryByRole("heading", { name: "Goals / Focus" })).not.toBeInTheDocument()
    expect(screen.queryByRole("heading", { name: "Recent Activity" })).not.toBeInTheDocument()
    expect(screen.queryByRole("heading", { name: "Reading Queue" })).not.toBeInTheDocument()

    deferred.resolve([
      {
        id: "inbox-preview",
        title: "Inbox Preview",
        kind: "system",
        fixed: true,
        visible: true
      },
      {
        id: "needs-attention",
        title: "Needs Attention",
        kind: "system",
        fixed: true,
        visible: true
      },
      {
        id: "recent-activity",
        title: "Recent Activity",
        kind: "core",
        fixed: false,
        visible: true
      },
      {
        id: "resume-work",
        title: "Resume Work",
        kind: "core",
        fixed: false,
        visible: true
      },
      {
        id: "goals-focus",
        title: "Goals / Focus",
        kind: "core",
        fixed: false,
        visible: false
      },
      {
        id: "reading-queue",
        title: "Reading Queue",
        kind: "core",
        fixed: false,
        visible: true
      }
    ])

    const recent = await screen.findByRole("heading", { name: "Recent Activity" })
    const resume = screen.getByRole("heading", { name: "Resume Work" })
    expect(screen.queryByRole("heading", { name: "Goals / Focus" })).not.toBeInTheDocument()
    expect(recent.compareDocumentPosition(resume) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it("renders core cards according to the persisted layout override", async () => {
    mocks.loadCompanionHomeLayout.mockResolvedValueOnce([
      {
        id: "inbox-preview",
        title: "Inbox Preview",
        kind: "system",
        fixed: true,
        visible: true
      },
      {
        id: "needs-attention",
        title: "Needs Attention",
        kind: "system",
        fixed: true,
        visible: true
      },
      {
        id: "recent-activity",
        title: "Recent Activity",
        kind: "core",
        fixed: false,
        visible: true
      },
      {
        id: "resume-work",
        title: "Resume Work",
        kind: "core",
        fixed: false,
        visible: true
      },
      {
        id: "goals-focus",
        title: "Goals / Focus",
        kind: "core",
        fixed: false,
        visible: false
      },
      {
        id: "reading-queue",
        title: "Reading Queue",
        kind: "core",
        fixed: false,
        visible: true
      }
    ])

    renderPage()

    await waitFor(() => {
      expect(mocks.loadCompanionHomeLayout).toHaveBeenCalledWith("options")
    })

    expect(screen.queryByRole("heading", { name: "Goals / Focus" })).not.toBeInTheDocument()

    const recent = screen.getByRole("heading", { name: "Recent Activity" })
    const resume = screen.getByRole("heading", { name: "Resume Work" })
    expect(recent.compareDocumentPosition(resume) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it("opens the customize drawer and persists layout changes", async () => {
    renderPage()

    await screen.findByRole("button", { name: "Customize Home" })
    fireEvent.click(screen.getByRole("button", { name: "Customize Home" }))

    expect(screen.getByRole("dialog", { name: "Customize Home" })).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: /hide goals \/ focus/i }))

    await waitFor(() => {
      expect(mocks.saveCompanionHomeLayout).toHaveBeenCalledWith(
        "options",
        expect.arrayContaining([
          expect.objectContaining({
            id: "goals-focus",
            visible: false
          })
        ])
      )
    })
    expect(screen.queryByRole("heading", { name: "Goals / Focus" })).not.toBeInTheDocument()
  })

  it("does not let a slow persisted load clobber an earlier user layout change", async () => {
    const deferred = createDeferred<
      Awaited<ReturnType<typeof mocks.loadCompanionHomeLayout>>
    >()
    mocks.loadCompanionHomeLayout.mockReturnValueOnce(deferred.promise)

    renderPage()

    await screen.findByRole("button", { name: "Customize Home" })
    fireEvent.click(screen.getByRole("button", { name: "Customize Home" }))
    fireEvent.click(screen.getByRole("button", { name: /hide goals \/ focus/i }))

    await waitFor(() => {
      expect(mocks.saveCompanionHomeLayout).toHaveBeenCalledWith(
        "options",
        expect.arrayContaining([
          expect.objectContaining({
            id: "goals-focus",
            visible: false
          })
        ])
      )
    })
    expect(screen.queryByRole("heading", { name: "Goals / Focus" })).not.toBeInTheDocument()

    deferred.resolve([
      {
        id: "inbox-preview",
        title: "Inbox Preview",
        kind: "system",
        fixed: true,
        visible: true
      },
      {
        id: "needs-attention",
        title: "Needs Attention",
        kind: "system",
        fixed: true,
        visible: true
      },
      {
        id: "resume-work",
        title: "Resume Work",
        kind: "core",
        fixed: false,
        visible: true
      },
      {
        id: "goals-focus",
        title: "Goals / Focus",
        kind: "core",
        fixed: false,
        visible: true
      },
      {
        id: "recent-activity",
        title: "Recent Activity",
        kind: "core",
        fixed: false,
        visible: true
      },
      {
        id: "reading-queue",
        title: "Reading Queue",
        kind: "core",
        fixed: false,
        visible: true
      }
    ])

    await waitFor(() => {
      expect(screen.queryByRole("heading", { name: "Goals / Focus" })).not.toBeInTheDocument()
    })
  })

  it("shows scoped degraded states for mixed cards when upstream sources are unavailable", async () => {
    mocks.fetchCompanionHomeSnapshot.mockResolvedValueOnce(
      buildSnapshot({
        needsAttention: [],
        resumeWork: [],
        degradedSources: ["workspace", "reading"]
      })
    )

    renderPage()

    expect(
      await screen.findByText(
        "Needs-attention signals are limited until companion and reading sources come back."
      )
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        "Resume suggestions are limited until companion, reading, and note sources are available."
      )
    ).toBeInTheDocument()
  })

  it("notifies the shell after enabling personalization successfully", async () => {
    mocks.fetchPersonalizationProfile.mockResolvedValueOnce({
      enabled: false,
      updated_at: "2026-03-20T10:00:00Z"
    })
    const onPersonalizationEnabled = vi.fn()

    renderPage({ onPersonalizationEnabled })

    fireEvent.click(await screen.findByRole("button", { name: "Enable Companion" }))

    await waitFor(() => {
      expect(mocks.updatePersonalizationOptIn).toHaveBeenCalledWith(true)
    })
    await waitFor(() => {
      expect(onPersonalizationEnabled).toHaveBeenCalledTimes(1)
    })
  })
})
