// @vitest-environment jsdom

import React from "react"
import { act, fireEvent, screen, waitFor, within } from "@testing-library/react"
import { render } from "@/components/Option/Watchlists/shared/__tests__/render-with-watchlists-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { OverviewTab } from "../OverviewTab"

const mocks = vi.hoisted(() => ({
  fetchOverviewMock: vi.fn(),
  fetchWatchlistSourcesMock: vi.fn(),
  fetchWatchlistRunsMock: vi.fn(),
  bulkCreateSourcesMock: vi.fn(),
  createWatchlistSourceMock: vi.fn(),
  updateWatchlistSourceMock: vi.fn(),
  checkWatchlistSourcesNowMock: vi.fn(),
  createWatchlistJobMock: vi.fn(),
  deleteWatchlistJobMock: vi.fn(),
  deleteWatchlistSourceMock: vi.fn(),
  triggerWatchlistRunMock: vi.fn(),
  getRunBriefing: vi.fn(),
  fetchJobRuns: vi.fn(),
  getWatchlistJobMock: vi.fn(),
  retryWatchlistBriefingStageMock: vi.fn(),
  createWatchlistOutputMock: vi.fn(),
  getWatchlistTemplateMock: vi.fn(),
  previewWatchlistTemplateMock: vi.fn(),
  testWatchlistSourceDraftMock: vi.fn(),
  trackWatchlistsOnboardingTelemetryMock: vi.fn(),
  setActiveTabMock: vi.fn(),
  setOutputsRunFilterMock: vi.fn(),
  setRunsStatusFilterMock: vi.fn(),
  setOverviewHealthMock: vi.fn(),
  openSourceFormMock: vi.fn(),
  openJobFormMock: vi.fn(),
  openRunDetailMock: vi.fn(),
  openOutputPreviewMock: vi.fn(),
  selectedWatchlistId: 42 as number | null
}))

vi.mock("react-i18next", () => {
  const t = (
      key: string,
      fallbackOrOptions?: string | { defaultValue?: string },
      maybeOptions?: Record<string, unknown>
    ) => {
      if (typeof fallbackOrOptions === "string") {
        return fallbackOrOptions.replace(/\{\{(\w+)\}\}/g, (_match, token) => {
          const value = maybeOptions?.[token]
          return value == null ? "" : String(value)
        })
      }
      if (fallbackOrOptions && typeof fallbackOrOptions === "object") {
        const fallback = fallbackOrOptions.defaultValue
        if (typeof fallback === "string") return fallback
      }
      return key
    }
  return {
    useTranslation: () => ({
      i18n: { resolvedLanguage: "en-US", language: "en-US", dir: () => "ltr" },
      t
    })
  }
})

vi.mock("@/services/watchlists-overview", () => ({
  fetchWatchlistsOverviewData: (...args: unknown[]) => mocks.fetchOverviewMock(...args),
  getOverviewTabBadges: (model?: { tabBadges?: { sources?: number; runs?: number; outputs?: number } } | null) => ({
    sources: Number(model?.tabBadges?.sources || 0),
    runs: Number(model?.tabBadges?.runs || 0),
    outputs: Number(model?.tabBadges?.outputs || 0)
  })
}))

vi.mock("@/services/watchlists", () => ({
  fetchWatchlistSources: (...args: unknown[]) => mocks.fetchWatchlistSourcesMock(...args),
  fetchWatchlistRuns: (...args: unknown[]) => mocks.fetchWatchlistRunsMock(...args),
  bulkCreateSources: (...args: unknown[]) => mocks.bulkCreateSourcesMock(...args),
  createWatchlistSource: (...args: unknown[]) => mocks.createWatchlistSourceMock(...args),
  updateWatchlistSource: (...args: unknown[]) => mocks.updateWatchlistSourceMock(...args),
  checkWatchlistSourcesNow: (...args: unknown[]) => mocks.checkWatchlistSourcesNowMock(...args),
  createWatchlistJob: (...args: unknown[]) => mocks.createWatchlistJobMock(...args),
  deleteWatchlistJob: (...args: unknown[]) => mocks.deleteWatchlistJobMock(...args),
  deleteWatchlistSource: (...args: unknown[]) => mocks.deleteWatchlistSourceMock(...args),
  getWatchlistRunBriefing: (...args: unknown[]) => mocks.getRunBriefing(...args),
  fetchJobRuns: (...args: unknown[]) => mocks.fetchJobRuns(...args),
  triggerWatchlistRun: (...args: unknown[]) => mocks.triggerWatchlistRunMock(...args),
  getWatchlistJob: (...args: unknown[]) => mocks.getWatchlistJobMock(...args),
  retryWatchlistBriefingStage: (...args: unknown[]) =>
    mocks.retryWatchlistBriefingStageMock(...args),
  createWatchlistOutput: (...args: unknown[]) => mocks.createWatchlistOutputMock(...args),
  getWatchlistTemplate: (...args: unknown[]) => mocks.getWatchlistTemplateMock(...args),
  previewWatchlistTemplate: (...args: unknown[]) => mocks.previewWatchlistTemplateMock(...args),
  testWatchlistSourceDraft: (...args: unknown[]) => mocks.testWatchlistSourceDraftMock(...args)
}))

vi.mock("@/utils/watchlists-onboarding-telemetry", () => ({
  trackWatchlistsOnboardingTelemetry: (...args: unknown[]) =>
    mocks.trackWatchlistsOnboardingTelemetryMock(...args)
}))

vi.mock("@/store/watchlists", () => ({
  useWatchlistsStore: (selector: (state: Record<string, unknown>) => unknown) =>
    selector({
      setActiveTab: mocks.setActiveTabMock,
      setOutputsRunFilter: mocks.setOutputsRunFilterMock,
      setRunsStatusFilter: mocks.setRunsStatusFilterMock,
      setOverviewHealth: mocks.setOverviewHealthMock,
      openSourceForm: mocks.openSourceFormMock,
      openJobForm: mocks.openJobFormMock,
      openRunDetail: mocks.openRunDetailMock,
      openOutputPreview: mocks.openOutputPreviewMock,
      selectedWatchlistId: mocks.selectedWatchlistId
    })
}))

vi.mock("@/utils/dateFormatters", () => ({
  formatRelativeTime: () => "just now"
}))

const createOverviewPayload = (overrides?: Partial<Record<string, unknown>>) => ({
  fetchedAt: "2026-05-15T12:00:00Z",
  latestBriefing: null,
  sources: {
    total: 1,
    healthy: 1,
    degraded: 0,
    inactive: 0,
    unknown: 0,
    ...(overrides?.sources as Record<string, unknown> | undefined)
  },
  jobs: {
    total: 1,
    active: 1,
    nextRunAt: null,
    attention: 0,
    ...(overrides?.jobs as Record<string, unknown> | undefined)
  },
  items: {
    unread: 0,
    ...(overrides?.items as Record<string, unknown> | undefined)
  },
  alerts: {
    unread: 0,
    ...(overrides?.alerts as Record<string, unknown> | undefined)
  },
  runs: {
    running: 0,
    pending: 0,
    failed: 0,
    recentFailed: [],
    ...(overrides?.runs as Record<string, unknown> | undefined)
  },
  outputs: {
    total: 0,
    expired: 0,
    deliveryIssues: 0,
    attention: 0,
    ...(overrides?.outputs as Record<string, unknown> | undefined)
  },
  health: {
    statuses: {
      sources: "healthy",
      jobs: "healthy",
      runs: "unknown",
      outputs: "unknown"
    },
    attention: {
      total: 0,
      sources: 0,
      jobs: 0,
      runs: 0,
      outputs: 0
    },
    tabBadges: {
      sources: 0,
      runs: 0,
      outputs: 0
    },
    ...(overrides?.health as Record<string, unknown> | undefined)
  },
  systemHealth: "healthy" as const,
  ...overrides
})

describe("OverviewTab alert and health summary", () => {
  beforeEach(() => {
    mocks.triggerWatchlistRunMock.mockReset()
    mocks.checkWatchlistSourcesNowMock.mockReset()
    mocks.getWatchlistJobMock.mockReset().mockResolvedValue({ id: 1, name: "Monitor", output_prefs: {} })
    vi.clearAllMocks()
    mocks.fetchOverviewMock.mockReset()
    mocks.selectedWatchlistId = 42
    mocks.trackWatchlistsOnboardingTelemetryMock.mockResolvedValue(undefined)
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({ items: [], total: 0 })
    mocks.fetchWatchlistRunsMock.mockResolvedValue({ items: [], total: 0 })
  })

  it("lists what needs attention once, with content alerts kept apart from health", async () => {
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload({
      alerts: { unread: 4 },
      runs: {
        failed: 2,
        recentFailed: [
          { id: 91, job_id: 1, job_name: "Morning sweep", status: "failed", error_msg: "Timed out", finished_at: "2026-05-15T11:00:00Z" }
        ]
      },
      health: {
        attention: { total: 7, sources: 5, jobs: 0, runs: 2, outputs: 0 },
        tabBadges: { sources: 5, runs: 2, outputs: 0 }
      },
      systemHealth: "degraded"
    }))

    render(<OverviewTab />)

    const attention = await screen.findByTestId("watchlists-overview-attention")
    expect(within(attention).getByRole("heading", { name: "Needs attention" })).toBeInTheDocument()
    // Runs fail because feeds fail; adding the two counts together overstates the problem.
    expect(attention).not.toHaveTextContent("7")
    expect(within(attention).getByTestId("watchlists-overview-attention-sources")).toHaveTextContent("5")
    expect(within(attention).getByTestId("watchlists-overview-attention-runs")).toHaveTextContent("2")
    expect(attention).toHaveTextContent("Morning sweep")
    expect(attention).toHaveTextContent("Timed out")
    expect(screen.queryByText("Recent Failed Runs")).not.toBeInTheDocument()
    expect(screen.queryByText("System requires attention")).not.toBeInTheDocument()

    fireEvent.click(within(attention).getByRole("button", { name: "View run: Morning sweep" }))
    expect(mocks.openRunDetailMock).toHaveBeenCalledWith(91)

    const alerts = screen.getByTestId("watchlists-overview-content-alerts")
    expect(alerts).toHaveTextContent("4")
    fireEvent.click(alerts)
    expect(mocks.setActiveTabMock).toHaveBeenCalledWith("alerts")
  })

  it("says in one line when everything works", async () => {
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload())

    render(<OverviewTab />)

    expect(await screen.findByTestId("watchlists-overview-all-clear")).toHaveTextContent("No problems found")
    expect(screen.queryByTestId("watchlists-overview-attention")).not.toBeInTheDocument()
    expect(screen.queryByText("Setup complete")).not.toBeInTheDocument()
  })

  it("does not call an overdue run a clean bill of health", async () => {
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload({
      jobs: { nextRunAt: "2020-01-01T00:00:00Z" }
    }))

    render(<OverviewTab />)

    const attention = await screen.findByTestId("watchlists-overview-attention")
    expect(screen.queryByTestId("watchlists-overview-all-clear")).not.toBeInTheDocument()
    fireEvent.click(within(attention).getByRole("button", { name: /^Overdue, was due/ }))
    expect(mocks.setActiveTabMock).toHaveBeenCalledWith("jobs")
  })

  it("leads a new Watchlist to setup instead of reporting on nothing", async () => {
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload({
      sources: { total: 0, healthy: 0 },
      jobs: { total: 0, active: 0 }
    }))

    render(<OverviewTab />)

    const start = await screen.findByTestId("watchlists-overview-first-run")
    expect(screen.queryByTestId("watchlists-overview-all-clear")).not.toBeInTheDocument()
    expect(screen.queryByTestId("watchlists-overview-stats")).not.toBeInTheDocument()

    fireEvent.click(within(start).getByRole("button", { name: "Add a feed" }))
    expect(mocks.setActiveTabMock).toHaveBeenCalledWith("sources")
    expect(mocks.openSourceFormMock).toHaveBeenCalled()
  })

  it("renders Overview load failures with the design-system Alert", async () => {
    const consoleErrorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined)

    try {
      mocks.fetchOverviewMock.mockRejectedValue(new Error("overview unavailable"))

      render(<OverviewTab />)

      const failureTitle = await screen.findByText("Failed to load Briefing")
      expect(failureTitle.closest('[data-ds-component="Alert"]')).toBeInTheDocument()
    } finally {
      consoleErrorSpy.mockRestore()
    }
  })

  it("mounts one polite and one assertive briefing region and deduplicates poll refreshes", async () => {
    const running = {
      occurrence_id: 31,
      run_id: 123,
      job_id: 7,
      artifact_status: "running",
      delivery_status: "waiting_for_artifacts",
      stages: {
        persist_text: { status: "ready" },
        generate_audio: { status: "running" }
      },
      output: { id: 71, title: "Signal Check", created_at: "2026-07-10T19:20:00Z" },
      audio: null,
      editorial: { outcome_noun: "briefing", show_name: "Signal Check" },
      selection: { candidate_count: 5, included_count: 3, omitted_count: 2 },
      next_run_at: "2026-07-12T18:00:00-07:00",
      timezone: "America/Los_Angeles",
      recovery: { can_open_report: true }
    }
    const ready = {
      ...running,
      artifact_status: "ready",
      delivery_status: "delivered",
      stages: {
        persist_text: { status: "ready" },
        generate_audio: { status: "ready" },
        persist_audio: { status: "ready" }
      },
      audio: { run_id: 123, status: "completed", download_url: "/audio/123" }
    }
    mocks.fetchOverviewMock
      .mockResolvedValueOnce(createOverviewPayload({ latestBriefing: running }))
      .mockResolvedValueOnce(createOverviewPayload({ latestBriefing: ready }))
      .mockResolvedValueOnce(createOverviewPayload({ latestBriefing: ready }))

    vi.useFakeTimers()
    try {
      render(<OverviewTab />)
      await act(async () => { await vi.advanceTimersByTimeAsync(10) })
      expect(screen.getByRole("heading", { name: "Latest briefing" })).toBeVisible()
      expect(screen.getAllByTestId("watchlists-overview-live-polite")).toHaveLength(1)
      expect(screen.getAllByTestId("watchlists-overview-live-assertive")).toHaveLength(1)

      await act(async () => { await vi.advanceTimersByTimeAsync(30_010) })
      expect(screen.getByTestId("watchlists-overview-live-polite")).toHaveTextContent(
        "Signal Check is ready. Audio and show notes are available."
      )

      await act(async () => { await vi.advanceTimersByTimeAsync(30_010) })
      expect(mocks.fetchOverviewMock).toHaveBeenCalledTimes(3)
      expect(screen.getByTestId("watchlists-overview-live-assertive")).toHaveTextContent("")
    } finally {
      vi.useRealTimers()
    }
  })

  it("opens the exact briefing report and suppresses AbortError refresh noise", async () => {
    const projection = {
      occurrence_id: 31,
      run_id: 123,
      job_id: 7,
      artifact_status: "ready",
      delivery_status: "delivered",
      stages: { persist_text: { status: "ready" } },
      output: { id: 71, title: "Signal Check", created_at: "2026-07-10T19:20:00Z" },
      audio: null,
      editorial: { outcome_noun: "briefing", show_name: "Signal Check" },
      selection: { candidate_count: 5, included_count: 3, omitted_count: 2 },
      next_run_at: null,
      timezone: "UTC",
      recovery: { can_open_report: true }
    }
    mocks.fetchOverviewMock
      .mockResolvedValueOnce(createOverviewPayload({ latestBriefing: projection }))
      .mockRejectedValueOnce(Object.assign(new Error("superseded"), { name: "AbortError" }))

    vi.useFakeTimers()
    try {
      render(<OverviewTab />)
      await act(async () => { await vi.advanceTimersByTimeAsync(10) })
      fireEvent.click(screen.getByRole("button", { name: "Open report for Signal Check" }))
      expect(mocks.setActiveTabMock).toHaveBeenCalledWith("outputs")
      expect(mocks.openOutputPreviewMock).toHaveBeenCalledWith(71)

      await act(async () => { await vi.advanceTimersByTimeAsync(30_010) })
      expect(mocks.fetchOverviewMock).toHaveBeenCalledTimes(2)
      expect(screen.queryByText("Failed to load Briefing")).not.toBeInTheDocument()
      expect(screen.getByTestId("watchlists-overview-live-polite")).toHaveTextContent("")
      expect(screen.getByTestId("watchlists-overview-live-assertive")).toHaveTextContent("")
    } finally {
      vi.useRealTimers()
    }
  })

  it("leads with Latest and tests the earliest active monitor before any occurrence exists", async () => {
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload({
      jobs: {
        total: 2,
        active: 2,
        nextRunAt: "2026-07-12T18:00:00-07:00",
        nextActiveJob: {
          id: 19,
          nextRunAt: "2026-07-12T18:00:00-07:00",
          timezone: "America/Los_Angeles"
        },
        attention: 0
      }
    }))
    mocks.triggerWatchlistRunMock.mockResolvedValue({ id: 99 })

    const { container } = render(<OverviewTab />)
    const heading = await screen.findByRole("heading", { name: "Latest briefing" })
    const latest = heading.closest("section") as HTMLElement
    const alertHealthSummary = screen.getByTestId("watchlists-overview-stats")
    expect(latest.compareDocumentPosition(alertHealthSummary) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(screen.getByText(/Sunday, July 12 at 6:00 PM GMT-7/)).toBeVisible()

    const trigger = within(latest).getByRole("button", { name: "Generate briefing now" })
    fireEvent.click(trigger)
    expect(trigger).toBeDisabled()
    fireEvent.click(trigger)
    await waitFor(() => expect(mocks.triggerWatchlistRunMock).toHaveBeenCalledWith(19))
    expect(mocks.triggerWatchlistRunMock).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(trigger).toBeEnabled())
    expect(screen.getByText(/Run #99/)).toBeVisible()
    fireEvent.click(trigger)
    const confirmation = await screen.findByRole("dialog")
    expect(confirmation).toHaveTextContent("Start another run?")
    expect(mocks.triggerWatchlistRunMock).toHaveBeenCalledTimes(1)
    fireEvent.click(within(confirmation).getByRole("button", { name: "Run again" }))
    await waitFor(() => expect(mocks.triggerWatchlistRunMock).toHaveBeenCalledTimes(2))
    expect(container).toBeInTheDocument()
  })

  it("checks Activity after a lost acknowledgement before allowing another run", async () => {
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload({
      jobs: { total: 1, active: 1, nextActiveJob: { id: 19 }, attention: 0 }
    }))
    mocks.triggerWatchlistRunMock.mockRejectedValueOnce(new Error("request timeout"))
    mocks.fetchJobRuns.mockResolvedValue({ items: [{ id: 105, status: "running", job_id: 19 }] })
    render(<OverviewTab />)
    const trigger = await screen.findByRole("button", { name: "Generate briefing now" })
    fireEvent.click(trigger)
    expect(await screen.findByText(/Run request unconfirmed/)).toBeVisible()
    await waitFor(() => expect(trigger).toBeEnabled())
    fireEvent.click(trigger)
    expect(await screen.findByText(/Run #105/)).toBeVisible()
    expect(mocks.triggerWatchlistRunMock).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole("button", { name: "Review Activity" }))
    expect(mocks.openRunDetailMock).toHaveBeenCalledWith(105)
  })

  it("confirms before a run that delivers outside Reports", async () => {
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload({
      jobs: {
        total: 1,
        active: 1,
        nextRunAt: null,
        nextActiveJob: { id: 19, nextRunAt: null, timezone: "UTC" },
        attention: 0
      }
    }))
    mocks.getWatchlistJobMock.mockResolvedValue({
      id: 19,
      name: "Morning sweep",
      output_prefs: {
        briefing_pipeline: {
          version: 1,
          delivery: {
            email: { enabled: true, recipients: ["a@example.com", "b@example.com"] },
            chatbook: { enabled: true }
          }
        }
      }
    })
    mocks.triggerWatchlistRunMock.mockResolvedValue({ id: 99 })

    render(<OverviewTab />)
    fireEvent.click(await screen.findByRole("button", { name: "Generate briefing now" }))

    const dialog = await screen.findByRole("dialog")
    expect(dialog).toHaveTextContent("Email: a@example.com, b@example.com")
    expect(dialog).toHaveTextContent("Chatbook")
    expect(mocks.triggerWatchlistRunMock).not.toHaveBeenCalled()

    fireEvent.click(within(dialog).getByRole("button", { name: "Run and deliver" }))
    await waitFor(() => expect(mocks.triggerWatchlistRunMock).toHaveBeenCalledWith(19))
  })

  it("does not run when delivery settings cannot be checked", async () => {
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload({
      jobs: {
        total: 1,
        active: 1,
        nextRunAt: null,
        nextActiveJob: { id: 19, nextRunAt: null, timezone: "UTC" },
        attention: 0
      }
    }))
    mocks.getWatchlistJobMock.mockRejectedValue(new Error("offline"))

    render(<OverviewTab />)
    fireEvent.click(await screen.findByRole("button", { name: "Generate briefing now" }))

    await waitFor(() => expect(mocks.getWatchlistJobMock).toHaveBeenCalledWith(19))
    expect(mocks.triggerWatchlistRunMock).not.toHaveBeenCalled()
  })

  it("preserves the queued run announcement through an unchanged poll until a real transition", async () => {
    const running = {
      occurrence_id: 31,
      run_id: 123,
      job_id: 7,
      artifact_status: "running",
      delivery_status: "waiting_for_artifacts",
      stages: { persist_text: { status: "ready" }, generate_audio: { status: "running" } },
      output: { id: 71, title: "Signal Check" },
      audio: null,
      editorial: { outcome_noun: "briefing", show_name: "Signal Check" },
      selection: { candidate_count: 5, included_count: 3, omitted_count: 2 },
      next_run_at: null,
      timezone: "UTC",
      recovery: { can_open_report: true }
    }
    const ready = {
      ...running,
      artifact_status: "ready",
      stages: { ...running.stages, generate_audio: { status: "ready" } }
    }
    mocks.fetchOverviewMock
      .mockResolvedValueOnce(createOverviewPayload({ latestBriefing: running }))
      .mockResolvedValueOnce(createOverviewPayload({ latestBriefing: running }))
      .mockResolvedValueOnce(createOverviewPayload({ latestBriefing: ready }))
    mocks.triggerWatchlistRunMock.mockResolvedValue({ id: 99 })

    vi.useFakeTimers()
    try {
      render(<OverviewTab />)
      await act(async () => { await vi.advanceTimersByTimeAsync(10) })
      expect(screen.getByRole("heading", { name: "Latest briefing" })).toBeVisible()
      fireEvent.click(screen.getByRole("button", { name: "Update briefing now: Signal Check" }))
      await act(async () => { await Promise.resolve(); await Promise.resolve() })
      expect(screen.getByTestId("watchlists-overview-live-polite")).toHaveTextContent(
        "Run queued. Progress will appear in the latest briefing."
      )

      await act(async () => { await vi.advanceTimersByTimeAsync(30_010) })
      expect(screen.getByTestId("watchlists-overview-live-polite")).toHaveTextContent(
        "Signal Check is ready. The report is available."
      )
    } finally {
      vi.useRealTimers()
    }
  })

  it("opens the exact monitor when unknown delivery asks to review settings", async () => {
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload({
      latestBriefing: {
        occurrence_id: 31,
        run_id: 123,
        job_id: 7,
        artifact_status: "ready",
        delivery_status: "unknown",
        stages: {
          persist_text: { status: "ready" },
          "deliver:email": { status: "failed", outcome: "unknown" }
        },
        output: { id: 71, title: "Signal Check" },
        audio: null,
        editorial: { outcome_noun: "briefing", show_name: "Signal Check" },
        delivery: { email: { adapter: "email", recipient_count: 2, masked_label: "2 recipients" } },
        selection: { candidate_count: 5, included_count: 3, omitted_count: 2 },
        next_run_at: null,
        timezone: "UTC",
        recovery: { can_open_report: true, requires_unknown_delivery_confirmation: true }
      }
    }))

    render(<OverviewTab />)
    fireEvent.click(await screen.findByRole("button", {
      name: "Review and retry email delivery for Signal Check"
    }))
    fireEvent.click(await screen.findByRole("button", { name: "Review delivery settings" }))

    expect(mocks.setActiveTabMock).toHaveBeenCalledWith("jobs")
    expect(mocks.openJobFormMock).toHaveBeenCalledWith(7)
  })

  it("refreshes a stale retry status instead of repeating an accepted request", async () => {
    const failed = {
      occurrence_id: 31,
      run_id: 123,
      job_id: 7,
      artifact_status: "failed",
      delivery_status: "waiting_for_artifacts",
      stages: { persist_text: { status: "failed", retryable: true } },
      output: null,
      audio: null,
      editorial: { outcome_noun: "briefing", show_name: "Old occurrence" },
      selection: { candidate_count: 5, included_count: 3, omitted_count: 2 },
      next_run_at: null,
      timezone: "UTC",
      recovery: { can_retry_text: true }
    }
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload({ latestBriefing: failed }))
    mocks.retryWatchlistBriefingStageMock.mockResolvedValue(failed)
    mocks.getRunBriefing.mockResolvedValue({ ...failed, stages: { persist_text: { status: "running" } } })
    render(<OverviewTab />)
    const retry = await screen.findByRole("button", { name: "Retry saving report for Old occurrence" })
    fireEvent.click(retry)
    expect(await screen.findByText(/Retry requested/)).toBeVisible()
    await waitFor(() => expect(retry).toBeEnabled())
    fireEvent.click(retry)
    await waitFor(() => expect(mocks.getRunBriefing).toHaveBeenCalled())
    expect(mocks.retryWatchlistBriefingStageMock).toHaveBeenCalledTimes(1)
  })

  it("aborts and ignores a retry response when a newer occurrence becomes latest", async () => {
    const failed = {
      occurrence_id: 31,
      run_id: 123,
      job_id: 7,
      artifact_status: "failed",
      delivery_status: "waiting_for_artifacts",
      stages: { persist_text: { status: "failed", retryable: true } },
      output: null,
      audio: null,
      editorial: { outcome_noun: "briefing", show_name: "Old occurrence" },
      selection: { candidate_count: 5, included_count: 3, omitted_count: 2 },
      next_run_at: null,
      timezone: "UTC",
      recovery: { can_retry_text: true }
    }
    const newer = {
      ...failed,
      occurrence_id: 32,
      run_id: 124,
      artifact_status: "ready",
      stages: { persist_text: { status: "ready" } },
      output: { id: 72, title: "New occurrence" },
      editorial: { outcome_noun: "briefing", show_name: "New occurrence" }
    }
    let resolveRetry!: (value: typeof failed) => void
    mocks.retryWatchlistBriefingStageMock.mockImplementation(() =>
      new Promise((resolve) => { resolveRetry = resolve })
    )
    mocks.fetchOverviewMock
      .mockResolvedValueOnce(createOverviewPayload({ latestBriefing: failed }))
      .mockResolvedValueOnce(createOverviewPayload({ latestBriefing: newer }))

    vi.useFakeTimers()
    try {
      render(<OverviewTab />)
      await act(async () => { await vi.advanceTimersByTimeAsync(10) })
      const retry = screen.getByRole("button", { name: "Retry saving report for Old occurrence" })
      fireEvent.click(retry)
      expect(retry).toBeDisabled()
      fireEvent.click(retry)
      await act(async () => { await vi.advanceTimersByTimeAsync(10) })
      expect(mocks.retryWatchlistBriefingStageMock).toHaveBeenCalledTimes(1)
      const retryOptions = mocks.retryWatchlistBriefingStageMock.mock.calls[0][2]
      expect(retryOptions.signal).toBeInstanceOf(AbortSignal)

      await act(async () => { await vi.advanceTimersByTimeAsync(30_010) })
      expect(screen.getByText("New occurrence")).toBeVisible()
      expect(retryOptions.signal.aborted).toBe(true)

      await act(async () => resolveRetry(failed))
      expect(screen.queryByText("Old occurrence")).not.toBeInTheDocument()
      expect(screen.getByText("New occurrence")).toBeVisible()
    } finally {
      vi.useRealTimers()
    }
  })

  it("resets announcement identity when the selected Watchlist changes", async () => {
    const running = {
      occurrence_id: 31,
      run_id: 123,
      job_id: 7,
      artifact_status: "running",
      delivery_status: "waiting_for_artifacts",
      stages: { generate_audio: { status: "running" } },
      output: { id: 71, title: "First Watchlist" },
      audio: null,
      editorial: { outcome_noun: "briefing", show_name: "First Watchlist" },
      selection: { candidate_count: 1, included_count: 1, omitted_count: 0 },
      next_run_at: null,
      timezone: "UTC",
      recovery: { can_open_report: true }
    }
    const ready = {
      ...running,
      artifact_status: "ready",
      stages: { generate_audio: { status: "ready" }, persist_audio: { status: "ready" } },
      audio: { run_id: 123, status: "completed", download_url: null }
    }
    const otherWatchlist = {
      ...ready,
      occurrence_id: 91,
      run_id: 223,
      job_id: 17,
      output: { id: 81, title: "Second Watchlist" },
      editorial: { outcome_noun: "briefing", show_name: "Second Watchlist" }
    }
    mocks.fetchOverviewMock
      .mockResolvedValueOnce(createOverviewPayload({ latestBriefing: running }))
      .mockResolvedValueOnce(createOverviewPayload({ latestBriefing: ready }))
      .mockResolvedValueOnce(createOverviewPayload({ latestBriefing: otherWatchlist }))

    vi.useFakeTimers()
    try {
      const { rerender } = render(<OverviewTab />)
      await act(async () => { await vi.advanceTimersByTimeAsync(10) })
      expect(screen.getByText("First Watchlist")).toBeVisible()
      await act(async () => { await vi.advanceTimersByTimeAsync(30_010) })
      expect(screen.getByTestId("watchlists-overview-live-polite"))
        .toHaveTextContent("First Watchlist is ready")

      mocks.selectedWatchlistId = 99
      rerender(<OverviewTab />)
      await act(async () => { await vi.advanceTimersByTimeAsync(10) })
      expect(screen.getByText("Second Watchlist")).toBeVisible()
      expect(screen.getByTestId("watchlists-overview-live-polite")).toHaveTextContent("")
      expect(screen.getByTestId("watchlists-overview-live-assertive")).toHaveTextContent("")
    } finally {
      vi.useRealTimers()
    }
  })

  it("renders auto-paused feeds inline with 1-click Resume and Edit, and filters failed/partial runs", async () => {
    mocks.updateWatchlistSourceMock.mockResolvedValue({ id: 55, active: true })
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload({
      pausedSources: [
        {
          id: 55,
          name: "Broken RSS",
          status: "paused:http_404"
        }
      ],
      runs: {
        failed: 0,
        partial: 1,
        recentFailed: [],
        recentProblemRuns: [
          {
            id: 99,
            job_id: 1,
            job_name: "Evening check",
            status: "partial",
            error_msg: "1 feed timed out",
            finished_at: "2026-05-15T11:30:00Z"
          }
        ]
      },
      health: {
        attention: { total: 2, sources: 1, jobs: 0, runs: 1, outputs: 0 },
        tabBadges: { sources: 1, runs: 1, outputs: 0 }
      },
      systemHealth: "degraded"
    }))

    render(<OverviewTab />)

    const pausedList = await screen.findByTestId("watchlists-overview-paused-sources")
    expect(pausedList).toHaveTextContent("Broken RSS")
    expect(pausedList).toHaveTextContent("Paused: 404")

    fireEvent.click(screen.getByTestId("watchlists-overview-resume-source-55"))
    await waitFor(() => expect(mocks.updateWatchlistSourceMock).toHaveBeenCalledWith(55, { active: true }))

    fireEvent.click(screen.getByTestId("watchlists-overview-edit-source-55"))
    expect(mocks.setActiveTabMock).toHaveBeenCalledWith("sources")
    expect(mocks.openSourceFormMock).toHaveBeenCalledWith(55)

    const attention = screen.getByTestId("watchlists-overview-attention")
    expect(attention).toHaveTextContent("Evening check")
    fireEvent.click(screen.getByTestId("watchlists-overview-attention-runs"))
    expect(mocks.setRunsStatusFilterMock).toHaveBeenCalledWith("failed,partial")
  })

  it("offers Retry on fetch error and keeps Set up briefing accessible with active monitors", async () => {
    const consoleErrorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined)
    try {
      mocks.fetchOverviewMock
        .mockRejectedValueOnce(new Error("temporary network error"))
        .mockResolvedValueOnce(createOverviewPayload({
          items: { unread: 6 },
          alerts: { unread: 2 },
          jobs: {
            total: 1,
            active: 1,
            nextRunAt: "2026-07-12T18:00:00Z",
            nextActiveJob: { id: 19, nextRunAt: "2026-07-12T18:00:00Z", timezone: "UTC" },
            attention: 0
          }
        }))

      render(<OverviewTab />)
      const retry = await screen.findByRole("button", { name: "Retry" })
      fireEvent.click(retry)

      const glance = await screen.findByTestId("watchlists-overview-stats")
      expect(glance).toHaveTextContent("Unread Updates")
      expect(glance).toHaveTextContent("Open Alerts")
      expect(glance).toHaveTextContent("Next Scheduled Check")
      expect(screen.getByTestId("watchlists-overview-setup-briefing")).toBeInTheDocument()
    } finally {
      consoleErrorSpy.mockRestore()
    }
  })

  it("routes Edit briefing directly to the existing monitor in empty and projection states", async () => {
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload({
      jobs: {
        total: 1,
        active: 1,
        nextActiveJob: { id: 19, nextRunAt: null, timezone: "UTC" },
        attention: 0
      }
    }))

    const { unmount } = render(<OverviewTab />)
    fireEvent.click(await screen.findByTestId("watchlists-overview-edit-briefing"))
    expect(mocks.setActiveTabMock).toHaveBeenCalledWith("jobs")
    expect(mocks.openJobFormMock).toHaveBeenCalledWith(19)
    unmount()

    vi.clearAllMocks()
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload({
      latestBriefing: {
        occurrence_id: 31,
        run_id: 123,
        job_id: 7,
        artifact_status: "ready",
        delivery_status: "delivered",
        stages: { persist_text: { status: "ready" } },
        output: { id: 71, title: "Signal Check" },
        audio: null,
        editorial: { outcome_noun: "briefing", show_name: "Signal Check" },
        selection: { candidate_count: 5, included_count: 3, omitted_count: 2 },
        next_run_at: null,
        timezone: "UTC",
        recovery: { can_open_report: true }
      }
    }))

    render(<OverviewTab />)
    fireEvent.click(await screen.findByTestId("watchlists-overview-edit-briefing"))
    expect(mocks.setActiveTabMock).toHaveBeenCalledWith("jobs")
    expect(mocks.openJobFormMock).toHaveBeenCalledWith(7)
    expect(screen.queryByTestId("watchlists-overview-setup-briefing")).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("latest-briefing-more-actions"))
    const menu = await screen.findByTestId("latest-briefing-more-menu")
    expect(within(menu).getByTestId("watchlists-overview-setup-briefing")).toBeInTheDocument()
  })

  it("checks feeds only from the overflow menu, guards overlapping briefing runs, and shows concise status toasts", async () => {
    const projection = {
      occurrence_id: 31,
      run_id: 123,
      job_id: 7,
      artifact_status: "ready",
      delivery_status: "delivered",
      stages: { persist_text: { status: "ready" } },
      output: { id: 71, title: "Signal Check" },
      audio: null,
      editorial: { outcome_noun: "briefing", show_name: "Signal Check" },
      selection: { candidate_count: 5, included_count: 3, omitted_count: 2 },
      next_run_at: null,
      timezone: "UTC",
      recovery: { can_open_report: true }
    }
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload({
      sources: { total: 2, healthy: 2 },
      latestBriefing: projection
    }))

    let resolveCheck!: (value: { items: unknown[]; total: number; success: number; failed: number; ingested: number }) => void
    mocks.checkWatchlistSourcesNowMock.mockImplementationOnce(() => new Promise((resolve) => {
      resolveCheck = resolve
    }))

    render(<OverviewTab />)
    const updateButton = await screen.findByRole("button", { name: "Update briefing now: Signal Check" })
    fireEvent.click(screen.getByTestId("latest-briefing-more-actions"))
    const checkFeedsButton = await screen.findByTestId("watchlists-overview-check-feeds")
    fireEvent.click(checkFeedsButton)
    fireEvent.click(checkFeedsButton)

    await waitFor(() => expect(mocks.checkWatchlistSourcesNowMock).toHaveBeenCalledWith([], {
      watchlist_id: 42,
      all_watchlist_sources: true
    }))
    expect(mocks.checkWatchlistSourcesNowMock).toHaveBeenCalledTimes(1)
    expect(updateButton).toBeDisabled()
    fireEvent.click(updateButton)
    expect(mocks.triggerWatchlistRunMock).not.toHaveBeenCalled()

    await act(async () => {
      resolveCheck({ items: [], total: 2, success: 2, failed: 0, ingested: 3 })
    })
    expect(await screen.findByText("Checked 2 feeds · 3 new updates")).toBeInTheDocument()
    await waitFor(() => expect(updateButton).toBeEnabled())

    mocks.checkWatchlistSourcesNowMock.mockResolvedValueOnce({
      items: [],
      total: 2,
      success: 2,
      failed: 0,
      ingested: 0
    })
    fireEvent.click(screen.getByTestId("latest-briefing-more-actions"))
    fireEvent.click(await screen.findByTestId("watchlists-overview-check-feeds"))
    expect(await screen.findByText("Checked 2 feeds · All up to date")).toBeInTheDocument()

    mocks.checkWatchlistSourcesNowMock.mockResolvedValueOnce({
      items: [],
      total: 0,
      success: 0,
      failed: 0,
      ingested: 0
    })
    fireEvent.click(screen.getByTestId("latest-briefing-more-actions"))
    fireEvent.click(await screen.findByTestId("watchlists-overview-check-feeds"))
    expect(await screen.findByText("No active feeds to check")).toBeInTheDocument()
  })

  it("hides Check feeds only when the watchlist has no sources", async () => {
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload({
      sources: { total: 0, healthy: 0 },
      latestBriefing: {
        occurrence_id: 31,
        run_id: 123,
        job_id: 7,
        artifact_status: "ready",
        delivery_status: "delivered",
        stages: { persist_text: { status: "ready" } },
        output: { id: 71, title: "Signal Check" },
        audio: null,
        editorial: { outcome_noun: "briefing", show_name: "Signal Check" },
        selection: { candidate_count: 5, included_count: 3, omitted_count: 2 },
        next_run_at: null,
        timezone: "UTC",
        recovery: { can_open_report: true }
      }
    }))

    render(<OverviewTab />)
    await screen.findByRole("button", { name: "Update briefing now: Signal Check" })
    fireEvent.click(screen.getByTestId("latest-briefing-more-actions"))
    await screen.findByTestId("latest-briefing-more-menu")
    expect(screen.queryByTestId("watchlists-overview-check-feeds")).not.toBeInTheDocument()
  })

  it("blocks stage retry recovery while Check feeds only is in flight", async () => {
    const failed = {
      occurrence_id: 31,
      run_id: 123,
      job_id: 7,
      artifact_status: "failed",
      delivery_status: "waiting_for_artifacts",
      stages: { persist_text: { status: "failed", retryable: true } },
      output: null,
      audio: null,
      editorial: { outcome_noun: "briefing", show_name: "Old occurrence" },
      selection: { candidate_count: 5, included_count: 3, omitted_count: 2 },
      next_run_at: null,
      timezone: "UTC",
      recovery: { can_retry_text: true }
    }
    mocks.fetchOverviewMock.mockResolvedValue(createOverviewPayload({
      sources: { total: 2, healthy: 2 },
      latestBriefing: failed
    }))
    let resolveCheck!: (value: { items: unknown[]; total: number; success: number; failed: number; ingested: number }) => void
    mocks.checkWatchlistSourcesNowMock.mockImplementationOnce(() => new Promise((resolve) => {
      resolveCheck = resolve
    }))

    render(<OverviewTab />)
    const retryButton = await screen.findByRole("button", { name: "Retry saving report for Old occurrence" })
    fireEvent.click(screen.getByTestId("latest-briefing-more-actions"))
    fireEvent.click(await screen.findByTestId("watchlists-overview-check-feeds"))

    await waitFor(() => expect(retryButton).toBeDisabled())
    fireEvent.click(retryButton)
    expect(mocks.retryWatchlistBriefingStageMock).not.toHaveBeenCalled()

    await act(async () => {
      resolveCheck({ items: [], total: 2, success: 2, failed: 0, ingested: 0 })
    })
    await waitFor(() => expect(retryButton).toBeEnabled())
  })
})
