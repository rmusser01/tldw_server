// @vitest-environment jsdom

import React from "react"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { WatchlistSetupWizard } from "../WatchlistSetupWizard"

const services = vi.hoisted(() => ({
  triggerRun: vi.fn(),
  getBriefing: vi.fn(),
  createOutput: vi.fn(),
  testSource: vi.fn(),
  previewSchedule: vi.fn()
}))

vi.mock("../../shared/AudioProviderNotice", () => ({ AudioProviderNotice: () => null }))

vi.mock("@/services/watchlists", () => ({
  triggerWatchlistRun: (...args: unknown[]) => services.triggerRun(...args),
  getWatchlistRunBriefing: (...args: unknown[]) => services.getBriefing(...args),
  createWatchlistOutput: (...args: unknown[]) => services.createOutput(...args),
  deleteWatchlistSource: vi.fn(),
  testWatchlistSourceDraft: (...args: unknown[]) => services.testSource(...args),
  previewWatchlistSchedule: (...args: unknown[]) => services.previewSchedule(...args)
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string, options?: Record<string, unknown>) =>
      (fallback || _key).replace(/\{\{(\w+)\}\}/g, (_match, token) => String(options?.[token] ?? ""))
  })
}))

const watchlist = {
  id: 501,
  name: "Lakers weekly",
  description: null,
  objective: null,
  domain: "general" as const,
  status: "active" as const,
  priority: "medium" as const,
  tags: [],
  created_at: "2026-07-10T00:00:00Z",
  updated_at: "2026-07-10T00:00:00Z"
}

const inactiveJob = {
  id: 77,
  name: "Lakers weekly monitor",
  watchlist_id: 501,
  scope: { sources: [301] },
  active: false,
  created_at: "2026-07-10T00:00:00Z"
}

const renderWizard = (overrides: Record<string, unknown> = {}) => {
  const props = {
    onCancel: vi.fn(),
    onCreateWatchlist: vi.fn().mockResolvedValue(watchlist),
    onCreateSources: vi.fn().mockResolvedValue([301]),
    onUpdateSource: vi.fn().mockResolvedValue({ id: 301, active: true }),
    onCreateJob: vi.fn().mockResolvedValue(inactiveJob),
    onUpdateJob: vi.fn().mockResolvedValue({ ...inactiveJob, active: true }),
    onComplete: vi.fn(),
    ...overrides
  }
  render(<WatchlistSetupWizard open {...props} />)
  return props
}

beforeEach(() => {
  vi.clearAllMocks()
  services.triggerRun.mockResolvedValue({ id: 88 })
  services.getBriefing.mockResolvedValue({
    occurrence_id: 89,
    run_id: 88,
    job_id: 77,
    artifact_status: "ready",
    delivery_status: "not_configured",
    stages: {
      collect: { status: "ready" },
      render_text: { status: "ready" },
      persist_text: { status: "ready" }
    },
    output: { id: 99 },
    audio: null,
    editorial: {},
    selection: {},
    next_run_at: null,
    recovery: {}
  })
  services.createOutput.mockResolvedValue({ id: 99 })
  services.testSource.mockResolvedValue({ total: 1, ingestable: 1, filtered: 0, items: [] })
  services.previewSchedule.mockResolvedValue({
    next_run_at: "2027-02-01T08:00:00Z",
    following_run_at: "2027-03-01T08:00:00Z"
  })
})

describe("WatchlistSetupWizard", () => {
  it("starts a daily briefing directly at source choice", async () => {
    const props = renderWizard()
    fireEvent.click(screen.getByRole("button", { name: "Start a daily briefing" }))
    expect(await screen.findByLabelText("Feed URL")).toBeInTheDocument()
    expect(props.onCreateWatchlist).not.toHaveBeenCalled()
  })

  it("continues in the canonical wizard at Feeds without saving anything and supports going Back", async () => {
    const props = renderWizard()

    fireEvent.change(screen.getByLabelText("Watchlist name"), {
      target: { value: "Lakers weekly" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Continue to feeds" }))

    const pipeline = within(await screen.findByRole("dialog", { name: "Set up briefing" }))
    expect(pipeline.queryByLabelText("Use existing feeds")).not.toBeInTheDocument()
    expect(pipeline.getByLabelText("Feed URL")).toBeInTheDocument()
    expect(pipeline.getAllByRole("listitem").map((item) => item.textContent)).toEqual([
      expect.stringContaining("Feeds"),
      expect.stringContaining("Cadence"),
      expect.stringContaining("Briefing"),
      expect.stringContaining("Delivery"),
      expect.stringContaining("Test")
    ])

    // Back from step 0 returns to the Watchlist container step preserving the name.
    fireEvent.click(pipeline.getByRole("button", { name: "Back" }))
    expect(await screen.findByLabelText("Watchlist name")).toHaveValue("Lakers weekly")
    fireEvent.click(screen.getByRole("button", { name: "Continue to feeds" }))
    const reopened = within(await screen.findByRole("dialog", { name: "Set up briefing" }))

    fireEvent.click(reopened.getByRole("button", { name: "Cancel" }))
    expect(props.onCancel).toHaveBeenCalledTimes(1)
    expect(props.onCreateWatchlist).not.toHaveBeenCalled()
    expect(props.onComplete).not.toHaveBeenCalled()
  })

  it("can create just the Watchlist", async () => {
    const props = renderWizard()
    fireEvent.change(screen.getByLabelText("Watchlist name"), { target: { value: "Reading list" } })
    fireEvent.click(screen.getByRole("button", { name: "Create without a briefing" }))

    await waitFor(() => expect(props.onComplete).toHaveBeenCalledWith({
      destination: "sources",
      watchlist,
      sourceIds: []
    }))
    expect(props.onCreateJob).not.toHaveBeenCalled()
  })

  it("keeps the form when creating just the Watchlist fails", async () => {
    renderWizard({ onCreateWatchlist: vi.fn().mockRejectedValue(new Error("Server unavailable")) })
    fireEvent.change(screen.getByLabelText("Watchlist name"), { target: { value: "Reading list" } })
    fireEvent.click(screen.getByRole("button", { name: "Create without a briefing" }))

    expect(await screen.findByText("Server unavailable")).toBeInTheDocument()
    expect(screen.getByLabelText("Watchlist name")).toHaveValue("Reading list")
  })

  it("uses the same advanced schedule preview adapter after container setup", async () => {
    renderWizard()
    fireEvent.change(screen.getByLabelText("Watchlist name"), { target: { value: "Lakers weekly" } })
    fireEvent.click(screen.getByRole("button", { name: "Continue to feeds" }))
    const pipeline = within(await screen.findByRole("dialog", { name: "Set up briefing" }))
    fireEvent.change(pipeline.getByLabelText("Feed URL"), { target: { value: "https://example.com/lakers.xml" } })
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Cadence" }))

    fireEvent.mouseDown(pipeline.getByLabelText("Schedule"))
    fireEvent.click(await screen.findByText("Advanced cron", {
      selector: ".ant-select-item-option-content"
    }))
    fireEvent.change(pipeline.getByLabelText("Cron expression"), {
      target: { value: "0 8 1 * MON" }
    })

    await waitFor(() => expect(services.previewSchedule).toHaveBeenCalledWith(
      { schedule_expr: "0 8 1 * MON", timezone: expect.any(String) },
      expect.any(AbortSignal)
    ), { timeout: 2_000 })
  })

  it("keeps the draft when the Watchlist cannot be created, and creates it once on retry", async () => {
    const onCreateWatchlist = vi.fn()
      .mockRejectedValueOnce(new Error("Server unavailable"))
      .mockResolvedValue(watchlist)
    const props = renderWizard({ onCreateWatchlist })

    fireEvent.change(screen.getByLabelText("Watchlist name"), { target: { value: "Research watchlist" } })
    fireEvent.click(screen.getByRole("button", { name: "Continue to feeds" }))
    const pipeline = within(await screen.findByRole("dialog", { name: "Set up briefing" }))
    fireEvent.change(pipeline.getByLabelText("Feed URL"), { target: { value: "example.com/feed.xml" } })
    for (const step of ["Cadence", "Briefing", "Delivery", "Test"]) {
      fireEvent.click(pipeline.getByRole("button", { name: `Next: ${step}` }))
    }

    fireEvent.click(pipeline.getByRole("button", { name: "Generate test report" }))
    expect(await pipeline.findByText(/Server unavailable/)).toBeInTheDocument()
    expect(props.onCreateSources).not.toHaveBeenCalled()

    const retry = pipeline.getByRole("button", { name: /Generate test report$/ })
    await waitFor(() => expect(retry).not.toHaveClass("ant-btn-loading"))
    fireEvent.click(retry)
    await waitFor(() => expect(props.onCreateJob).toHaveBeenCalledTimes(1))
    expect(onCreateWatchlist).toHaveBeenCalledTimes(2)
    expect(onCreateWatchlist).toHaveBeenLastCalledWith(expect.objectContaining({ name: "Research watchlist" }))
  }, 20_000)

  it("keeps what a test already saved when the user stops there", async () => {
    const props = renderWizard()
    fireEvent.change(screen.getByLabelText("Watchlist name"), { target: { value: "Policy" } })
    fireEvent.click(screen.getByRole("button", { name: "Continue to feeds" }))
    const pipeline = within(await screen.findByRole("dialog", { name: "Set up briefing" }))
    fireEvent.change(pipeline.getByLabelText("Feed URL"), { target: { value: "example.com/feed.xml" } })
    for (const step of ["Cadence", "Briefing", "Delivery", "Test"]) {
      fireEvent.click(pipeline.getByRole("button", { name: `Next: ${step}` }))
    }
    const test = pipeline.getByRole("button", { name: /Generate test report$/ })
    fireEvent.click(test)
    await waitFor(() => expect(props.onCreateJob).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(test).not.toHaveClass("ant-btn-loading"))

    fireEvent.click(pipeline.getByRole("button", { name: "Cancel" }))
    expect(props.onComplete).toHaveBeenCalledWith(expect.objectContaining({ watchlist, sourceIds: [301] }))
  }, 20_000)

  it("tests an inactive canonical monitor and activates the same id", async () => {
    const props = renderWizard()
    fireEvent.change(screen.getByLabelText("Watchlist name"), { target: { value: "Lakers weekly" } })
    fireEvent.click(screen.getByRole("button", { name: "Continue to feeds" }))
    const pipeline = within(await screen.findByRole("dialog", { name: "Set up briefing" }))

    fireEvent.change(pipeline.getByLabelText("Feed URL"), { target: { value: "https://example.com/lakers.xml" } })
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Cadence" }))
    fireEvent.change(pipeline.getByLabelText("Monitor name"), { target: { value: "Lakers weekly monitor" } })
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Briefing" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Delivery" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Test" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Generate test report" }))

    await waitFor(() => {
      expect(props.onCreateJob).toHaveBeenCalledWith(
        501,
        expect.objectContaining({ active: false, watchlist_id: 501 })
      )
    })
    expect(services.triggerRun).toHaveBeenCalledWith(77)
    expect(services.getBriefing).toHaveBeenCalledWith(88, expect.any(AbortSignal))
    expect(services.createOutput).not.toHaveBeenCalled()

    const activateButton = pipeline.getByRole("button", { name: /Activate schedule$/ })
    await waitFor(() => expect(activateButton).not.toHaveClass("ant-btn-loading"))
    fireEvent.click(activateButton)
    await waitFor(() => expect(props.onUpdateJob).toHaveBeenCalledWith(77, { active: true }))
    expect(props.onCreateJob).toHaveBeenCalledTimes(1)
    expect(props.onComplete).toHaveBeenCalledWith(expect.objectContaining({
      watchlist,
      sourceIds: [301],
      job: expect.objectContaining({ id: 77, active: true })
    }))
  }, 20_000)

  it("clears a tested schedule before saving the same monitor for manual use", async () => {
    const props = renderWizard()
    fireEvent.click(screen.getByRole("button", { name: "Start a daily briefing" }))
    const pipeline = within(await screen.findByRole("dialog", { name: "Set up briefing" }))
    fireEvent.change(pipeline.getByLabelText("Feed URL"), { target: { value: "example.com/feed.xml" } })
    for (const step of ["Cadence", "Briefing", "Delivery", "Test"]) {
      fireEvent.click(pipeline.getByRole("button", { name: `Next: ${step}` }))
    }
    fireEvent.click(pipeline.getByRole("button", { name: "Generate test report" }))
    await pipeline.findByText(/Test completed/)
    fireEvent.click(pipeline.getByRole("button", { name: "Cadence" }))
    fireEvent.mouseDown(pipeline.getByLabelText("Schedule"))
    fireEvent.click(await screen.findByText("Manual only"))
    for (const step of ["Briefing", "Delivery", "Test"]) {
      fireEvent.click(pipeline.getByRole("button", { name: `Next: ${step}` }))
    }
    fireEvent.click(pipeline.getByRole("button", { name: "Save for manual use" }))
    await waitFor(() => expect(props.onUpdateJob).toHaveBeenNthCalledWith(
      1, 77, expect.objectContaining({ active: false, schedule_expr: null })
    ))
    expect(services.triggerRun).toHaveBeenCalledTimes(1)
  }, 20_000)

  it("updates a changed wizard-owned source and keeps the same inactive job scope", async () => {
    const onCreateSources = vi.fn().mockResolvedValue([301])
    const onUpdateSource = vi.fn().mockResolvedValue({ id: 301, active: true })
    const props = renderWizard({ onCreateSources, onUpdateSource })
    fireEvent.change(screen.getByLabelText("Watchlist name"), { target: { value: "Policy" } })
    fireEvent.click(screen.getByRole("button", { name: "Continue to feeds" }))
    const pipeline = within(await screen.findByRole("dialog", { name: "Set up briefing" }))

    fireEvent.change(pipeline.getByLabelText("Feed name"), { target: { value: "Policy feed" } })
    fireEvent.change(pipeline.getByLabelText("Feed URL"), { target: { value: "https://example.com/one.xml" } })
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Cadence" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Briefing" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Delivery" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Test" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Generate test report" }))
    await waitFor(() => expect(onCreateSources).toHaveBeenCalledTimes(1))

    fireEvent.click(pipeline.getByRole("button", { name: "Feeds" }))
    fireEvent.change(pipeline.getByLabelText("Feed URL"), { target: { value: "https://example.com/two.xml" } })
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Cadence" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Briefing" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Delivery" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Test" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Generate test report" }))

    await waitFor(() => expect(onUpdateSource).toHaveBeenCalledWith(
      301,
      expect.objectContaining({ url: "https://example.com/two.xml" })
    ))
    expect(onCreateSources).toHaveBeenCalledTimes(1)
    expect(props.onUpdateJob).toHaveBeenCalledWith(
      77,
      expect.objectContaining({ scope: { all_watchlist_sources: true }, active: false })
    )
    expect(props.onCreateJob).toHaveBeenCalledTimes(1)
  }, 20_000)

  it("rebinds existing to new without updating the pre-existing source", async () => {
    const existingSource = {
      id: 12,
      name: "Existing feed",
      url: "https://example.com/existing.xml",
      source_type: "rss" as const,
      active: true
    }
    const props = renderWizard({ sources: [existingSource] })
    fireEvent.change(screen.getByLabelText("Watchlist name"), { target: { value: "Policy" } })
    fireEvent.click(screen.getByRole("button", { name: "Continue to feeds" }))
    const pipeline = within(await screen.findByRole("dialog", { name: "Set up briefing" }))

    fireEvent.click(pipeline.getByLabelText("Use existing feeds"))
    fireEvent.click(pipeline.getByLabelText("Existing feed"))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Cadence" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Briefing" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Delivery" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Test" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Generate test report" }))
    await waitFor(() => expect(props.onCreateJob).toHaveBeenCalledTimes(1))

    fireEvent.click(pipeline.getByRole("button", { name: "Feeds" }))
    fireEvent.click(pipeline.getByLabelText("Add a new feed"))
    fireEvent.change(pipeline.getByLabelText("Feed name"), { target: { value: "New feed" } })
    fireEvent.change(pipeline.getByLabelText("Feed URL"), { target: { value: "https://example.com/new.xml" } })
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Cadence" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Briefing" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Delivery" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Test" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Generate test report" }))

    await waitFor(() => expect(props.onCreateSources).toHaveBeenCalledTimes(1))
    expect(props.onUpdateSource).not.toHaveBeenCalled()
    expect(props.onUpdateJob).toHaveBeenCalledWith(
      77,
      expect.objectContaining({ scope: { all_watchlist_sources: true }, active: false })
    )

    fireEvent.click(pipeline.getByRole("button", { name: "Feeds" }))
    fireEvent.click(pipeline.getByLabelText("Use existing feeds"))
    fireEvent.click(pipeline.getByLabelText("Existing feed"))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Cadence" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Briefing" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Delivery" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Next: Test" }))
    fireEvent.click(pipeline.getByRole("button", { name: "Generate test report" }))

    await waitFor(() => expect(props.onUpdateJob).toHaveBeenCalledWith(
      77,
      expect.objectContaining({ scope: { all_watchlist_sources: true }, active: false })
    ))
    expect(props.onCreateSources).toHaveBeenCalledTimes(1)
    expect(props.onUpdateSource).not.toHaveBeenCalled()
  }, 20_000)
})
