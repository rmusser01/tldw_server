// @vitest-environment jsdom

import React from "react"
import { fireEvent, screen, waitFor, within } from "@testing-library/react"
import { render } from "@/components/Option/Watchlists/shared/__tests__/render-with-watchlists-query"
import userEvent from "@testing-library/user-event"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { extractPipelineErrorMessage, OverviewTab } from "../OverviewTab"

const mocks = vi.hoisted(() => ({
  fetchOverview: vi.fn(),
  fetchSources: vi.fn(),
  fetchRuns: vi.fn(),
  createSource: vi.fn(),
  updateSource: vi.fn(),
  createJob: vi.fn(),
  updateJob: vi.fn(),
  triggerRun: vi.fn(),
  getBriefing: vi.fn(),
  createOutput: vi.fn(),
  getTemplate: vi.fn(),
  previewTemplate: vi.fn(),
  previewSchedule: vi.fn(),
  testSource: vi.fn(),
  setActiveTab: vi.fn(),
  setOutputsRunFilter: vi.fn(),
  setOverviewHealth: vi.fn(),
  openOutputPreview: vi.fn(),
  openSourceForm: vi.fn(),
  openJobForm: vi.fn(),
  openRunDetail: vi.fn(),
  selectedWatchlistId: 42 as number | null
}))

vi.mock("../../shared/AudioProviderNotice", () => ({ AudioProviderNotice: () => null }))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    i18n: { resolvedLanguage: "en-US", language: "en-US", dir: () => "ltr" },
    t: (_key: string, fallback?: string, options?: Record<string, unknown>) =>
      (typeof fallback === "string" ? fallback : _key).replace(
        /\{\{(\w+)\}\}/g,
        (_match, token) => String(options?.[token] ?? "")
      )
  })
}))

vi.mock("@/services/watchlists-overview", () => ({
  fetchWatchlistsOverviewData: (...args: unknown[]) => mocks.fetchOverview(...args),
  getOverviewTabBadges: () => ({ sources: 0, runs: 0, outputs: 0 })
}))

vi.mock("@/services/watchlists", () => ({
  fetchWatchlistSources: (...args: unknown[]) => mocks.fetchSources(...args),
  fetchWatchlistRuns: (...args: unknown[]) => mocks.fetchRuns(...args),
  bulkCreateSources: vi.fn().mockResolvedValue({ items: [], total: 0 }),
  createWatchlistSource: (...args: unknown[]) => mocks.createSource(...args),
  updateWatchlistSource: (...args: unknown[]) => mocks.updateSource(...args),
  deleteWatchlistSource: vi.fn(),
  createWatchlistJob: (...args: unknown[]) => mocks.createJob(...args),
  deleteWatchlistJob: vi.fn(),
  updateWatchlistJob: (...args: unknown[]) => mocks.updateJob(...args),
  triggerWatchlistRun: (...args: unknown[]) => mocks.triggerRun(...args),
  getWatchlistRunBriefing: (...args: unknown[]) => mocks.getBriefing(...args),
  createWatchlistOutput: (...args: unknown[]) => mocks.createOutput(...args),
  getWatchlistTemplate: (...args: unknown[]) => mocks.getTemplate(...args),
  previewWatchlistTemplate: (...args: unknown[]) => mocks.previewTemplate(...args),
  previewWatchlistSchedule: (...args: unknown[]) => mocks.previewSchedule(...args),
  testWatchlistSourceDraft: (...args: unknown[]) => mocks.testSource(...args)
}))

vi.mock("@/utils/watchlists-onboarding-telemetry", () => ({
  trackWatchlistsOnboardingTelemetry: vi.fn().mockResolvedValue(undefined)
}))

vi.mock("@/store/watchlists", () => ({
  useWatchlistsStore: (selector: (state: Record<string, unknown>) => unknown) =>
    selector({
      setActiveTab: mocks.setActiveTab,
      setOutputsRunFilter: mocks.setOutputsRunFilter,
      setRunsStatusFilter: vi.fn(),
      setOverviewHealth: mocks.setOverviewHealth,
      openSourceForm: mocks.openSourceForm,
      openJobForm: mocks.openJobForm,
      openRunDetail: mocks.openRunDetail,
      openOutputPreview: mocks.openOutputPreview,
      selectedWatchlistId: mocks.selectedWatchlistId
    })
}))

vi.mock("@/utils/dateFormatters", () => ({ formatRelativeTime: () => "just now" }))

const overview = (sourceCount = 2, jobCount = 1) => ({
  fetchedAt: "2026-07-10T12:00:00Z",
  sources: { total: sourceCount, healthy: sourceCount, degraded: 0, inactive: 0, unknown: 0 },
  jobs: { total: jobCount, active: jobCount, nextRunAt: null, attention: 0 },
  items: { unread: 0 },
  runs: { running: 0, pending: 0, failed: 0, recentFailed: [] },
  outputs: { total: 0, expired: 0, deliveryIssues: 0, attention: 0 },
  health: {
    statuses: { sources: "healthy", jobs: "healthy", runs: "healthy", outputs: "healthy" },
    attention: { total: 0, sources: 0, jobs: 0, runs: 0, outputs: 0 },
    tabBadges: { sources: 0, runs: 0, outputs: 0 }
  },
  systemHealth: "healthy"
})

const pipeline = () => within(screen.getByRole("dialog", { name: "Set up briefing" }))
const readyPipelineAction = async (name: string) => {
  const button = pipeline().getByRole("button", { name: new RegExp(`${name}$`) })
  await waitFor(() => expect(button).not.toHaveClass("ant-btn-loading"))
  return button
}

const openPipelineWithSources = async (triggerName = "Set up briefing") => {
  const sourceFetchesBeforeOpen = mocks.fetchSources.mock.calls.length
  fireEvent.click(await screen.findByRole("button", { name: triggerName }))
  await screen.findByRole("dialog", { name: "Set up briefing" })
  await waitFor(() => {
    expect(mocks.fetchSources).toHaveBeenCalledTimes(sourceFetchesBeforeOpen + 1)
    expect(pipeline().queryByText("Loading feeds...")).not.toBeInTheDocument()
    expect(pipeline().getByLabelText("AI Feed")).toBeEnabled()
  })
}

const setExistingSourceSelected = async (sourceName: string, selected: boolean) => {
  // Click-and-verify inside one waitFor: loaded CI runners can swallow a
  // single click during re-render, so waiting alone never converges. The
  // click is state-guarded, so retries are idempotent (#2911).
  await waitFor(
    () => {
      const source = pipeline().getByLabelText(sourceName)
      if ((source as HTMLInputElement).checked !== selected) {
        fireEvent.click(source)
      }
      const currentSource = pipeline().getByLabelText(sourceName)
      if (selected) expect(currentSource).toBeChecked()
      else expect(currentSource).not.toBeChecked()
    },
    { timeout: 15_000 }
  )
}

const reachTestStep = async () => {
  await setExistingSourceSelected("AI Feed", true)
  fireEvent.click(pipeline().getByRole("button", { name: "Next: Cadence" }))
  await waitFor(() => expect(pipeline().getByLabelText("Monitor name")).toBeInTheDocument())
  fireEvent.change(pipeline().getByLabelText("Monitor name"), { target: { value: "Morning Brief" } })
  fireEvent.click(pipeline().getByRole("button", { name: "Next: Briefing" }))
  await waitFor(() => expect(pipeline().getByRole("button", { name: "Next: Delivery" })).toBeInTheDocument())
  // Audio is opt-in; these tests cover the audio path.
  const audio = pipeline().getByRole("switch", { name: "Audio" })
  if (audio.getAttribute("aria-checked") !== "true") fireEvent.click(audio)
  fireEvent.click(pipeline().getByRole("button", { name: "Next: Delivery" }))
  await waitFor(() => expect(pipeline().getByRole("button", { name: "Next: Test" })).toBeInTheDocument())
  fireEvent.click(pipeline().getByRole("button", { name: "Next: Test" }))
  await waitFor(() => {
    expect(pipeline().getByRole("button", { name: "Generate 60-second sample" })).toBeInTheDocument()
  })
}

beforeEach(() => {
  vi.clearAllMocks()
  mocks.selectedWatchlistId = 42
  mocks.fetchOverview.mockResolvedValue(overview())
  mocks.fetchSources.mockResolvedValue({
    items: [
      { id: 11, name: "AI Feed", url: "https://example.com/ai.xml", source_type: "rss", active: true },
      { id: 12, name: "Security Feed", url: "https://example.com/security.xml", source_type: "rss", active: true }
    ],
    total: 2
  })
  mocks.fetchRuns.mockResolvedValue({ items: [], total: 0, has_more: false })
  mocks.createJob.mockResolvedValue({ id: 303, active: false })
  mocks.createSource.mockResolvedValue({ id: 501, active: true, was_created: true, was_attached: true })
  mocks.updateSource.mockResolvedValue({ id: 501, active: true })
  mocks.updateJob.mockResolvedValue({ id: 303, active: true })
  mocks.triggerRun.mockResolvedValue({ id: 404 })
  mocks.getBriefing.mockResolvedValue({
    occurrence_id: 405,
    run_id: 404,
    job_id: 303,
    artifact_status: "ready",
    delivery_status: "not_configured",
    stages: {
      collect: { status: "ready" },
      render_text: { status: "ready" },
      persist_text: { status: "ready" }
    },
    output: { id: 505 },
    audio: null,
    editorial: {},
    selection: {},
    next_run_at: null,
    recovery: {}
  })
  mocks.createOutput.mockResolvedValue({ id: 505 })
  mocks.testSource.mockResolvedValue({ items: [], total: 0, ingestable: 0, filtered: 0 })
  mocks.previewSchedule.mockResolvedValue({
    next_run_at: "2027-02-01T08:00:00Z",
    following_run_at: "2027-03-01T08:00:00Z"
  })
})

describe("extractPipelineErrorMessage", () => {
  it("preserves string and structured error details", () => {
    expect(extractPipelineErrorMessage("template_not_found")).toBe("template_not_found")
    expect(extractPipelineErrorMessage({ response: { data: { detail: { message: "missing template" } } } })).toBe("missing template")
  })
})

// Suite-scoped timeout: these tests drive the full PipelineWizard antd
// tree through many userEvent interactions under jsdom; individual tests
// legitimately take 20-30s (no timers or hangs involved - see the
// per-suite precedent in sidepanel-flashcards.test.tsx). describe options
// keep the raised timeout from leaking into other files.
describe("OverviewTab canonical setup", { timeout: 60_000 }, () => {
  it("keeps setup scoped to a selected Watchlist", async () => {
    mocks.selectedWatchlistId = null
    render(<OverviewTab />)

    expect(await screen.findByTestId("watchlists-overview-no-watchlist")).toBeInTheDocument()
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
  })

  it("leads with Latest and exposes one canonical setup action", async () => {
    mocks.fetchOverview.mockResolvedValue(overview(0, 0))
    mocks.fetchSources.mockResolvedValue({ items: [], total: 0 })
    render(<OverviewTab />)

    const latestHeading = await screen.findByRole("heading", { name: "Latest briefing" })
    expect(screen.queryByText("Add initial collection")).not.toBeInTheDocument()
    expect(screen.queryByText("Onboarding mode")).not.toBeInTheDocument()
    expect(screen.queryByText("Beginner (guided)")).not.toBeInTheDocument()
    expect(screen.queryByText("Advanced (direct forms)")).not.toBeInTheDocument()
    expect(screen.queryByTestId("watchlists-overview-cta-guided-setup")).not.toBeInTheDocument()
    expect(screen.queryByTestId("watchlists-overview-cta-pipeline-builder")).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "View all reports" })).not.toBeInTheDocument()
    expect(screen.getAllByRole("button", { name: "Set up briefing" })).toHaveLength(1)
    expect(latestHeading.compareDocumentPosition(screen.getByTestId("watchlists-overview-first-run")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()

    const setupTrigger = screen.getByRole("button", { name: "Set up briefing" })
    const sourceFetchesBeforeOpen = mocks.fetchSources.mock.calls.length
    setupTrigger.focus()
    fireEvent.click(setupTrigger)
    expect(await screen.findByRole("dialog", { name: "Set up briefing" })).toBeInTheDocument()
    await waitFor(() =>
      expect(mocks.fetchSources).toHaveBeenCalledTimes(sourceFetchesBeforeOpen + 1)
    )
    // With no feeds yet there is nothing to reuse (disabled radio toggle stays hidden).
    expect(pipeline().queryByLabelText("Use existing feeds")).not.toBeInTheDocument()
    expect(pipeline().getByLabelText("Feed URL")).toBeInTheDocument()
    expect(screen.queryByRole("dialog", { name: "Add initial collection" })).not.toBeInTheDocument()

    fireEvent.click(pipeline().getByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(setupTrigger).toHaveFocus())
  })

  it("offers the canonical briefing setup when feeds exist but no monitor is scheduled", async () => {
    mocks.fetchOverview.mockResolvedValue(overview(3, 0))
    render(<OverviewTab />)

    const setupTrigger = await screen.findByRole("button", { name: "Set up briefing" })
    expect(screen.queryByText("Add initial collection")).not.toBeInTheDocument()
    setupTrigger.focus()
    fireEvent.click(setupTrigger)

    expect(await screen.findByRole("dialog", { name: "Set up briefing" })).toBeInTheDocument()
    expect(pipeline().getByLabelText("Use existing feeds")).toBeChecked()
    fireEvent.click(pipeline().getByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(setupTrigger).toHaveFocus())
  })

  it("adapts advanced schedule previews through the authenticated service", async () => {
    render(<OverviewTab />)
    await openPipelineWithSources()
    await setExistingSourceSelected("AI Feed", true)
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Cadence" }))
    await waitFor(() => expect(pipeline().getByLabelText("Schedule")).toBeInTheDocument())

    fireEvent.mouseDown(pipeline().getByLabelText("Schedule"))
    fireEvent.click(await screen.findByText("Advanced cron", {
      selector: ".ant-select-item-option-content"
    }))
    fireEvent.change(pipeline().getByLabelText("Cron expression"), {
      target: { value: "0 8 1 * MON" }
    })

    await waitFor(() => expect(mocks.previewSchedule).toHaveBeenCalledWith(
      { schedule_expr: "0 8 1 * MON", timezone: expect.any(String) },
      expect.any(AbortSignal)
    ), { timeout: 2_000 })
  })

  it("tests an inactive monitor and activates the same id without creating a duplicate", async () => {
    render(<OverviewTab />)

    await openPipelineWithSources()
    await setExistingSourceSelected("AI Feed", true)
    fireEvent.click(pipeline().getByRole("button", { name: "Test feed" }))
    await waitFor(() => expect(mocks.testSource).toHaveBeenCalledWith(
      { url: "https://example.com/ai.xml", source_type: "rss" },
      { limit: 6 }
    ))
    await setExistingSourceSelected("AI Feed", false)
    await reachTestStep()

    fireEvent.click(pipeline().getByRole("button", { name: "Generate 60-second sample" }))
    await waitFor(() => expect(mocks.triggerRun).toHaveBeenCalledWith(303))
    expect(mocks.createJob).toHaveBeenCalledWith(expect.objectContaining({
      active: false,
      watchlist_id: 42,
      output_prefs: expect.objectContaining({ briefing_pipeline: expect.any(Object) })
    }))
    expect(mocks.getBriefing).toHaveBeenCalledWith(404, expect.any(AbortSignal))
    expect(mocks.createOutput).not.toHaveBeenCalled()
    expect(mocks.setActiveTab).not.toHaveBeenCalled()
    expect(pipeline().getByText("Test completed. Your briefing is ready. This draft stays inactive until you activate its schedule.")).toBeInTheDocument()

    fireEvent.click(await readyPipelineAction("Activate schedule"))
    await waitFor(() => expect(mocks.updateJob).toHaveBeenCalledWith(303, { active: true }))
    expect(await screen.findByRole("button", { name: "Edit future briefings" })).toBeInTheDocument()
    expect(mocks.createJob).toHaveBeenCalledTimes(1)
  })

  it("applies a safe test contract and restores full delivery on activation", async () => {
    render(<OverviewTab />)
    await openPipelineWithSources()
    await reachTestStep()
    fireEvent.click(pipeline().getByRole("button", { name: "Delivery" }))
    fireEvent.click(pipeline().getByRole("switch", { name: "Email" }))
    fireEvent.change(pipeline().getByLabelText("Email recipients"), {
      target: { value: "coach@example.com" }
    })
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Test" }))

    fireEvent.click(pipeline().getByRole("button", { name: "Generate 60-second sample" }))
    await waitFor(() => expect(mocks.createJob).toHaveBeenCalledWith(expect.objectContaining({
      output_prefs: expect.objectContaining({
        briefing_pipeline: expect.objectContaining({
          audio: expect.objectContaining({ target_minutes: 1 }),
          delivery: expect.objectContaining({
            email: expect.objectContaining({ enabled: false, recipients: [] })
          })
        })
      })
    })))

    fireEvent.click(await readyPipelineAction("Activate schedule"))
    await waitFor(() => expect(mocks.updateJob).toHaveBeenCalledWith(
      303,
      expect.objectContaining({
        output_prefs: expect.objectContaining({
          briefing_pipeline: expect.objectContaining({
            audio: expect.objectContaining({ target_minutes: 8 }),
            delivery: expect.objectContaining({
              email: expect.objectContaining({ enabled: true, recipients: ["coach@example.com"] })
            })
          })
        })
      })
    ))
  })

  it("updates the inactive job with the current existing source selection", async () => {
    render(<OverviewTab />)
    await openPipelineWithSources()
    await reachTestStep()

    fireEvent.click(pipeline().getByRole("button", { name: "Generate 60-second sample" }))
    await waitFor(() => expect(mocks.createJob).toHaveBeenCalledTimes(1))

    fireEvent.click(pipeline().getByRole("button", { name: "Feeds" }))
    fireEvent.click(pipeline().getByLabelText("AI Feed"))
    fireEvent.click(pipeline().getByLabelText("Security Feed"))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Cadence" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Briefing" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Delivery" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Test" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Generate full test episode" }))

    await waitFor(() => expect(mocks.updateJob).toHaveBeenCalledWith(
      303,
      expect.objectContaining({ scope: { sources: [12] }, active: false })
    ))
    expect(mocks.createJob).toHaveBeenCalledTimes(1)
  })

  it("updates a persisted new source when its draft identity changes", async () => {
    mocks.fetchOverview.mockResolvedValue(overview(0, 0))
    mocks.fetchSources.mockResolvedValue({ items: [], total: 0 })
    render(<OverviewTab />)
    fireEvent.click(await screen.findByRole("button", { name: "Set up briefing" }))
    if (pipeline().queryByLabelText("Add a new feed")) {
      fireEvent.click(pipeline().getByLabelText("Add a new feed"))
    }

    fireEvent.change(pipeline().getByLabelText("Feed name"), { target: { value: "Policy feed" } })
    fireEvent.change(pipeline().getByLabelText("Feed URL"), { target: { value: "https://example.com/one.xml" } })
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Cadence" }))
    fireEvent.change(pipeline().getByLabelText("Monitor name"), { target: { value: "Policy monitor" } })
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Briefing" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Delivery" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Test" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Generate test report" }))
    await waitFor(() => expect(mocks.createSource).toHaveBeenCalledTimes(1))

    fireEvent.click(pipeline().getByRole("button", { name: "Feeds" }))
    fireEvent.change(pipeline().getByLabelText("Feed URL"), { target: { value: "https://example.com/two.xml" } })
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Cadence" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Briefing" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Delivery" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Test" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Generate test report" }))

    await waitFor(() => expect(mocks.updateSource).toHaveBeenCalledWith(
      501,
      expect.objectContaining({ url: "https://example.com/two.xml" })
    ))
    expect(mocks.updateSource.mock.calls[0]?.[1]).not.toHaveProperty("watchlist_id")
    expect(mocks.updateJob).toHaveBeenCalledWith(
      303,
      expect.objectContaining({ scope: { all_watchlist_sources: true }, active: false })
    )
    expect(mocks.createJob).toHaveBeenCalledTimes(1)
  })

  it("never updates a pre-existing source when switching from existing to new", async () => {
    render(<OverviewTab />)
    await openPipelineWithSources()
    await reachTestStep()
    fireEvent.click(pipeline().getByRole("button", { name: "Generate 60-second sample" }))
    await waitFor(() => expect(mocks.createJob).toHaveBeenCalledTimes(1))

    fireEvent.click(pipeline().getByRole("button", { name: "Feeds" }))
    fireEvent.click(pipeline().getByLabelText("Add a new feed"))
    fireEvent.change(pipeline().getByLabelText("Feed name"), { target: { value: "New policy feed" } })
    fireEvent.change(pipeline().getByLabelText("Feed URL"), { target: { value: "https://example.com/new.xml" } })
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Cadence" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Briefing" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Delivery" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Test" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Generate full test episode" }))

    await waitFor(() => expect(mocks.createSource).toHaveBeenCalledTimes(1))
    expect(mocks.updateSource).not.toHaveBeenCalled()
    expect(mocks.updateJob).toHaveBeenCalledWith(
      303,
      expect.objectContaining({ scope: { sources: [501] }, active: false })
    )
  })

  it("rebinds a wizard-created source job to the current existing selection", async () => {
    mocks.fetchOverview.mockResolvedValue(overview(0, 0))
    render(<OverviewTab />)
    fireEvent.click(await screen.findByRole("button", { name: "Set up briefing" }))
    if (pipeline().queryByLabelText("Add a new feed")) {
      fireEvent.click(pipeline().getByLabelText("Add a new feed"))
    }
    fireEvent.change(pipeline().getByLabelText("Feed name"), { target: { value: "New feed" } })
    fireEvent.change(pipeline().getByLabelText("Feed URL"), { target: { value: "https://example.com/new.xml" } })
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Cadence" }))
    fireEvent.change(pipeline().getByLabelText("Monitor name"), { target: { value: "Monitor" } })
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Briefing" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Delivery" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Test" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Generate test report" }))
    await waitFor(() => expect(mocks.createSource).toHaveBeenCalledTimes(1))

    fireEvent.click(pipeline().getByRole("button", { name: "Feeds" }))
    fireEvent.click(pipeline().getByLabelText("Use existing feeds"))
    fireEvent.click(pipeline().getByLabelText("Security Feed"))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Cadence" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Briefing" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Delivery" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Test" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Generate test report" }))

    await waitFor(() => expect(mocks.updateJob).toHaveBeenCalledWith(
      303,
      expect.objectContaining({ scope: { sources: [12] }, active: false })
    ))
    expect(mocks.updateSource).not.toHaveBeenCalled()
  })

  it("emits all_watchlist_sources when all existing Watchlist feeds are selected", async () => {
    render(<OverviewTab />)
    await openPipelineWithSources()
    await setExistingSourceSelected("Security Feed", true)
    await reachTestStep()
    fireEvent.click(pipeline().getByRole("button", { name: "Generate 60-second sample" }))

    await waitFor(() => expect(mocks.createJob).toHaveBeenCalledWith(
      expect.objectContaining({
        scope: { all_watchlist_sources: true },
        active: false,
        watchlist_id: 42
      })
    ))
  })

  it("keeps all_watchlist_sources when activating after sources refetch returns the newly created feed", async () => {
    mocks.fetchOverview.mockResolvedValue(overview(0, 0))
    let created = false
    mocks.fetchSources.mockImplementation(async () =>
      created
        ? {
            items: [
              { id: 501, name: "Policy feed", url: "https://example.com/one.xml", source_type: "rss", active: true }
            ],
            total: 1
          }
        : { items: [], total: 0 }
    )
    mocks.createSource.mockImplementationOnce(async () => {
      created = true
      return { id: 501, active: true, was_created: true, was_attached: true }
    })

    render(<OverviewTab />)
    fireEvent.click(await screen.findByRole("button", { name: "Set up briefing" }))
    if (pipeline().queryByLabelText("Add a new feed")) {
      fireEvent.click(pipeline().getByLabelText("Add a new feed"))
    }
    fireEvent.change(pipeline().getByLabelText("Feed name"), { target: { value: "Policy feed" } })
    fireEvent.change(pipeline().getByLabelText("Feed URL"), { target: { value: "https://example.com/one.xml" } })
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Cadence" }))
    fireEvent.change(pipeline().getByLabelText("Monitor name"), { target: { value: "Policy monitor" } })
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Briefing" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Delivery" }))
    fireEvent.click(pipeline().getByRole("button", { name: "Next: Test" }))
    const fetchesBeforeTest = mocks.fetchSources.mock.calls.length
    fireEvent.click(pipeline().getByRole("button", { name: "Generate test report" }))

    await waitFor(() => {
      expect(mocks.createJob).toHaveBeenCalledWith(
        expect.objectContaining({ scope: { all_watchlist_sources: true }, active: false })
      )
      expect(mocks.fetchSources.mock.calls.length).toBeGreaterThan(fetchesBeforeTest)
    })

    fireEvent.click(await readyPipelineAction("Activate schedule"))

    await waitFor(() => {
      expect(mocks.updateJob).toHaveBeenCalledWith(
        303,
        expect.objectContaining({ scope: { all_watchlist_sources: true }, active: false })
      )
      expect(mocks.updateJob).toHaveBeenCalledWith(303, { active: true })
    })
  })
})
