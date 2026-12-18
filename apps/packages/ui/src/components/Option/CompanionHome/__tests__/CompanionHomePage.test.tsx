// @vitest-environment jsdom

import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { MemoryRouter } from "react-router-dom"
import * as deploymentMode from "@/services/tldw/deployment-mode"
import { resolveGuideTarget, resolveTargetElement } from "@/components/Common/tutorial-target"
import { gettingStartedTutorials } from "@/tutorials/definitions/getting-started"

const mocks = vi.hoisted(() => ({
  fetchCompanionHomeSnapshot: vi.fn(),
  fetchPersonalizationProfile: vi.fn(),
  listScheduledTasks: vi.fn(),
  listScheduledTaskResults: vi.fn(),
  listNotifications: vi.fn(),
  markNotificationsRead: vi.fn(),
  updatePersonalizationOptIn: vi.fn(),
  loadCompanionHomeLayout: vi.fn(),
  saveCompanionHomeLayout: vi.fn(),
  loadWebHomeLayout: vi.fn(),
  saveWebHomeLayout: vi.fn(),
  resetWebHomeLayout: vi.fn(),
  listChats: vi.fn(),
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
      scheduledTasks: "allowed",
      notifications: "allowed",
      monitoringAlerts: "denied",
      loading: false,
      userId: 7,
      scopeKey: `${buildChatSurfaceScopeKeyFromConfig(
        { serverUrl: "https://home.test", authMode: "multi-user" },
        { userId: 7 }
      )}:manual`,
      refresh: mocks.callerRefresh,
      refreshAfterForbidden: mocks.callerForbidden
    })
  }
})
vi.mock("@/services/tldw/TldwApiClient", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/services/tldw/TldwApiClient")>()
  return {
    ...actual,
    tldwClient: {
      ...actual.tldwClient,
      getConfig: async () => null,
      ensureConfigForRequest: async () => ({
        serverUrl: "https://home.test",
        authMode: "multi-user"
      }),
      listChats: (...args: unknown[]) => mocks.listChats(...args)
    }
  }
})
vi.mock("@/services/service-prompts", () => ({
  isServicePromptScopeUnresolvedError: () => false,
  loadServicePromptSnapshot: async (_ids: string[], { signal }: { signal: AbortSignal }) => ({
    requestScope: {
      config: { serverUrl: "https://home.test", authMode: "multi-user" },
      userId: 7
    },
    scopeSignal: signal,
    release: vi.fn()
  })
}))

vi.mock("@/services/companion-home", () => ({
  fetchCompanionHomeSnapshot: (...args: unknown[]) =>
    mocks.fetchCompanionHomeSnapshot(...args)
}))

vi.mock("@/services/companion", () => ({
  fetchPersonalizationProfile: (...args: unknown[]) =>
    mocks.fetchPersonalizationProfile(...args),
  updatePersonalizationOptIn: (...args: unknown[]) =>
    mocks.updatePersonalizationOptIn(...args),
  updateCompanionGoal: vi.fn(),
  setCompanionGoalStatus: vi.fn()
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
    listNotifications: (...args: unknown[]) => mocks.listNotifications(...args),
    markNotificationsRead: (...args: unknown[]) => mocks.markNotificationsRead(...args)
  }
})

vi.mock("@/store/companion-home-layout", async () => {
  const actual = await vi.importActual<typeof import("@/store/companion-home-layout")>(
    "@/store/companion-home-layout"
  )
  return {
    ...actual,
    loadCompanionHomeLayout: (...args: unknown[]) => mocks.loadCompanionHomeLayout(...args),
    saveCompanionHomeLayout: (...args: unknown[]) => mocks.saveCompanionHomeLayout(...args),
    loadWebHomeLayout: (...args: unknown[]) => mocks.loadWebHomeLayout(...args),
    saveWebHomeLayout: (...args: unknown[]) => mocks.saveWebHomeLayout(...args),
    resetWebHomeLayout: (...args: unknown[]) => mocks.resetWebHomeLayout(...args)
  }
})

import {
  DEFAULT_COMPANION_HOME_LAYOUT,
  DEFAULT_WEB_HOME_LAYOUT
} from "@/store/companion-home-layout"
import { CompanionHomePage } from "../CompanionHomePage"

const buildSnapshot = (overrides: Record<string, unknown> = {}) => ({
  surface: "options",
  inbox: [
    {
      id: "inbox-1",
      entityId: "reflection-1",
      entityType: "reflection",
      source: "canonical_inbox",
      title: "Unread reflection",
      summary: "This is still waiting in your inbox.",
      updatedAt: "2030-01-02T10:00:00Z",
      href: "/companion?section=reflections&id=reflection-1"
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
      updatedAt: "2030-01-01T10:00:00Z",
      href: "/companion?section=goals&id=goal-1"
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
      updatedAt: "2030-01-02T12:00:00Z",
      href: "/notes?note=note-1"
    }
  ],
  continueWorking: [
    {
      id: "resume-1",
      entityId: "note-1",
      entityType: "note",
      source: "note",
      title: "Draft outline",
      summary: "Turn the queue review into a checklist.",
      updatedAt: "2030-01-02T12:00:00Z",
      href: "/notes?note=note-1"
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
      updatedAt: "2030-01-02T09:00:00Z",
      href: "/companion?section=goals&id=goal-1",
      meta: { completedCount: 0, targetCount: 3 }
    }
  ],
  recentActivity: [],
  readingQueue: [
    {
      id: "reading-1",
      entityId: "reading-1",
      entityType: "reading_item",
      source: "reading",
      title: "Queue article",
      summary: "Saved for later reading.",
      updatedAt: "2030-01-02T07:00:00Z",
      href: "/collections?item=reading-1"
    }
  ],
  degradedSources: [],
  summary: {
    activityCount: 0,
    inboxCount: 1,
    needsAttentionCount: 1,
    resumeWorkCount: 1,
    continueWorkingCount: 1
  },
  ...overrides
})

const buildScheduledTask = () => ({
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
  }
})

const renderPage = (
  props: Partial<React.ComponentProps<typeof CompanionHomePage>> = {}
) =>
  render(
    <MemoryRouter>
      <CompanionHomePage surface="options" {...props} />
    </MemoryRouter>
  )

describe("CompanionHomePage (WebUI Control Center + Sidepanel divergence)", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.capabilitiesState.capabilities = {
      hasPersonalization: true,
      hasPersona: true,
      hasCompanion: true
    }
    mocks.capabilitiesState.loading = false
    mocks.fetchCompanionHomeSnapshot.mockResolvedValue(buildSnapshot())
    mocks.listScheduledTasks.mockResolvedValue({ items: [], total: 0, partial: false, errors: [] })
    mocks.listScheduledTaskResults.mockResolvedValue({
      items: [],
      total: 0,
      limit: 50,
      offset: 0,
      has_more: false
    })
    mocks.listNotifications.mockResolvedValue({ items: [], total: 0 })
    mocks.markNotificationsRead.mockResolvedValue({ updated: 1 })
    mocks.listChats.mockResolvedValue([
      { id: "chat-1", title: "Weekly research chat", updated_at: "2030-01-02T11:00:00Z" }
    ])
    mocks.fetchPersonalizationProfile.mockResolvedValue({
      enabled: true,
      updated_at: "2030-01-02T10:00:00Z"
    })
    mocks.updatePersonalizationOptIn.mockResolvedValue({
      enabled: true,
      updated_at: "2030-01-02T10:05:00Z"
    })
    mocks.loadCompanionHomeLayout.mockResolvedValue(
      DEFAULT_COMPANION_HOME_LAYOUT.map((c) => ({ ...c }))
    )
    mocks.saveCompanionHomeLayout.mockResolvedValue(undefined)
    mocks.loadWebHomeLayout.mockResolvedValue(
      DEFAULT_WEB_HOME_LAYOUT.map((c) => ({ ...c }))
    )
    mocks.saveWebHomeLayout.mockResolvedValue(undefined)
    mocks.resetWebHomeLayout.mockResolvedValue(
      DEFAULT_WEB_HOME_LAYOUT.map((c) => ({ ...c }))
    )
  })

  it("prefers surfaced normalized scheduled-task results in Automation Inbox", async () => {
    mocks.listScheduledTaskResults.mockResolvedValueOnce({
      total: 3,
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

    renderPage({ surface: "sidepanel" })

    expect(await screen.findByRole("heading", { name: "Automation Inbox" })).toBeInTheDocument()
    expect(await screen.findByRole("link", { name: /Possible answer found/i })).toHaveAttribute(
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

    renderPage({ surface: "sidepanel" })

    expect(await screen.findByRole("heading", { name: "Inbox Preview" })).toBeInTheDocument()
    expect(screen.getByText("Unread reflection")).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Automation Inbox" })).toBeInTheDocument()
    expect(await screen.findByText("Automation signals unavailable")).toBeInTheDocument()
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

    renderPage({ surface: "sidepanel" })

    expect(await screen.findByRole("heading", { name: "Automation Inbox" })).toBeInTheDocument()
    expect(await screen.findByRole("link", { name: /Release monitor/i })).toHaveAttribute(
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

    renderPage({ surface: "sidepanel" })

    expect(await screen.findByRole("heading", { name: "Automation Inbox" })).toBeInTheDocument()
    expect(await screen.findAllByRole("link", { name: /Release monitor/i })).toHaveLength(1)
    expect(mocks.listNotifications).toHaveBeenCalledWith({ limit: 50 }, expect.objectContaining({
      servicePromptConfig: expect.objectContaining({ expectedUserId: 7 })
    }))
  })

  it("renders the asymmetric WebUI Control Center with Action Center, Continue Working, Companions, Workspace Hub, and System Health", async () => {
    mocks.listNotifications.mockResolvedValueOnce({
      total: 1,
      items: [
        {
          id: 50,
          kind: "reminder",
          title: "Review model quota",
          message: "Daily budget reached 80%",
          severity: "warning",
          created_at: "2030-01-02T11:30:00Z"
        }
      ]
    })

    renderPage({ modelCount: 4 })

    expect(await screen.findByTestId("home-control-center-grid")).toBeInTheDocument()
    expect(screen.getByRole("heading", { level: 1, name: "Home" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Action Center" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Continue Working" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Companions" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Workspace Hub" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "System Health" })).toBeInTheDocument()

    expect(await screen.findByRole("link", { name: "Review model quota" })).toHaveAttribute(
      "href",
      "/notifications?selected=50"
    )
    expect(screen.getByRole("link", { name: "Weekly research chat" })).toHaveAttribute(
      "href",
      "/chat?serverChatId=chat-1"
    )
    expect(screen.getByTestId("system-health-row-models")).toHaveTextContent("4 ready")
  })

  it.each([
    { visible: true, hosted: false, paths: ["/chat", "/knowledge", "/media-multi"] },
    { visible: true, hosted: true, paths: ["/chat", "/knowledge", null] },
    { visible: false, hosted: false, paths: ["/chat", null, null] }
  ])("resolves tour and guide links with hub visible=$visible, hosted=$hosted", async ({ visible, hosted, paths }) => {
    vi.spyOn(deploymentMode, "isHostedTldwDeployment").mockReturnValue(hosted)
    mocks.loadWebHomeLayout.mockResolvedValueOnce(
      DEFAULT_WEB_HOME_LAYOUT.map((zone) =>
        zone.id === "workspace-hub" ? { ...zone, visible } : zone
      )
    )
    renderPage()
    await screen.findByTestId("home-control-center-grid")
    await waitFor(() => expect(Boolean(screen.queryByTestId("home-workspace-hub"))).toBe(visible))

    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(
      new DOMRect(10, 10, 120, 40)
    )
    const { steps } = gettingStartedTutorials[0]
    const tour = steps.map((step) => resolveTargetElement(step.target))
    expect(tour[0]).toBe(screen.getByTestId("home-primary-new-chat"))
    expect(tour.map((link) => link?.getAttribute("href") ?? null)).toEqual(paths)
    steps.forEach((step, index) => expect(resolveGuideTarget(step)).toBe(tour[index]))
    expect(steps.slice(1).every((step) => step.optional)).toBe(true)
  })

  it("never gates Notifications, Automations, Reading, or Notes on Personalization opt-in (Decision #5)", async () => {
    mocks.capabilitiesState.capabilities = {
      hasPersonalization: false,
      hasPersona: false,
      hasCompanion: false
    }
    mocks.fetchCompanionHomeSnapshot.mockResolvedValueOnce(
      buildSnapshot({ inbox: [], needsAttention: [], goalsFocus: [] })
    )
    mocks.listNotifications.mockResolvedValueOnce({
      total: 1,
      items: [
        {
          id: 77,
          kind: "reminder",
          title: "Standalone alert works without personalization",
          message: "No opt-in gate",
          severity: "info",
          created_at: "2030-01-02T11:00:00Z"
        }
      ]
    })

    renderPage()

    expect(await screen.findByRole("heading", { name: "Action Center" })).toBeInTheDocument()
    expect(
      await screen.findByRole("link", { name: "Standalone alert works without personalization" })
    ).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Draft outline" })).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Queue article" })).toBeInTheDocument()
    expect(mocks.fetchCompanionHomeSnapshot).toHaveBeenCalledWith("options", {
      companionAvailable: false
    })
    expect(mocks.fetchPersonalizationProfile).not.toHaveBeenCalled()
  })

  it("opens Customize Home drawer for WebUI zones, persists hide/reset, and calls onPersonalizationEnabled from scoped Goals opt-in", async () => {
    mocks.fetchPersonalizationProfile.mockResolvedValue({
      enabled: false,
      updated_at: "2030-01-02T10:00:00Z"
    })
    mocks.fetchCompanionHomeSnapshot.mockResolvedValue(
      buildSnapshot({ inbox: [], goalsFocus: [] })
    )
    const onPersonalizationEnabled = vi.fn()

    renderPage({ onPersonalizationEnabled })

    await screen.findByRole("button", { name: "Customize Home" })
    fireEvent.click(screen.getByRole("button", { name: "Customize Home" }))
    expect(screen.getByRole("dialog", { name: "Customize Home" })).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: /Hide System Health/i }))
    await waitFor(() => {
      expect(mocks.saveWebHomeLayout).toHaveBeenCalledWith(
        expect.arrayContaining([
          expect.objectContaining({ id: "system-health", visible: false })
        ]),
        null
      )
    })
    expect(screen.queryByRole("heading", { name: "System Health" })).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("customize-home-reset"))
    await waitFor(() => {
      expect(mocks.resetWebHomeLayout).toHaveBeenCalledTimes(1)
    })
    expect(screen.getByRole("heading", { name: "System Health" })).toBeInTheDocument()

    fireEvent.keyDown(document, { key: "Escape" })

    // Scoped Personalization opt-in inside Continue Working -> Goals tab
    fireEvent.click(screen.getByTestId("continue-working-tab-goals"))
    fireEvent.click(
      within(screen.getByTestId("continue-working-goals-opt-in")).getByRole("button", {
        name: "Enable Personalization"
      })
    )
    await waitFor(() => {
      expect(mocks.updatePersonalizationOptIn).toHaveBeenCalledWith(true)
      expect(onPersonalizationEnabled).toHaveBeenCalledTimes(1)
    })
  })

  it("renders the compact sidepanel stack when surface is sidepanel", async () => {
    renderPage({ surface: "sidepanel" })

    expect(await screen.findByRole("heading", { name: "Automation Inbox" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { level: 1, name: "Companion" })).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: "Inbox Preview" })).toBeInTheDocument()
    expect(screen.queryByTestId("home-control-center-grid")).not.toBeInTheDocument()
  })
})
