import React from "react"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { PipelineWizard } from "../PipelineWizard"

const i18nMocks = vi.hoisted(() => ({
  language: "en-US",
  translations: {} as Record<string, string>
}))

vi.mock("@/services/recipe-persistence-uncertainty", () => ({
  resolveRecipePersistenceOwnerView: async () => ({ ownerId: "current-owner" })
}))

vi.mock("../../shared/AudioProviderNotice", () => ({
  AudioProviderNotice: () => <div data-testid="audio-provider-notice" />
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string, options?: Record<string, unknown>) =>
      (i18nMocks.translations[_key] || fallback || _key).replace(/\{\{(\w+)\}\}/g, (_match, token) => {
        const value = options?.[token]
        return value == null ? "" : String(value)
      }),
    i18n: {
      get language() { return i18nMocks.language },
      get resolvedLanguage() { return i18nMocks.language }
    }
  })
}))

const sources = Array.from({ length: 8 }, (_value, index) => ({
  id: index + 1,
  name: `Lakers source ${index + 1}`,
  url: `https://example.com/lakers-${index + 1}.xml`,
  source_type: "rss" as const,
  active: true,
  tags: [],
  created_at: "2026-07-01T00:00:00Z"
}))

const sportscastDraft = {
  sourceIds: sources.map((source) => source.id),
  monitorName: "Purple and Gold Weekly",
  scheduleMode: "weekly" as const,
  scheduleWeekday: "SUN" as const,
  scheduleHour: 18,
  scheduleMinute: 0,
  timezone: "America/Los_Angeles",
  nextRunAt: "2026-07-12T18:00:00-07:00",
  createScheduledOutput: true,
  templateName: "briefing_markdown",
  programFormat: "sportscast" as const,
  outcomeNoun: "episode" as const,
  showName: "Purple and Gold Weekly",
  showNotes: true,
  audioEnabled: true,
  targetAudioMinutes: 20,
  audioSpeakers: [
    { id: "host", label: "Host", role: "host", voice: "alloy" },
    { id: "analyst", label: "Analyst", role: "analyst", voice: "nova" }
  ]
}

const renderWizard = (
  overrides: Partial<React.ComponentProps<typeof PipelineWizard>> = {}
) => {
  const callbacks = {
    onCancel: vi.fn(),
    onSaveDraft: vi.fn(),
    onTest: vi.fn().mockResolvedValue({ jobId: 77, status: "ready" }),
    onActivate: vi.fn().mockResolvedValue({ jobId: 77, status: "active" }),
    onTestSource: vi.fn().mockResolvedValue({ status: "ready" })
  }
  const props = { ...callbacks, ...overrides }
  render(
    <PipelineWizard
      open
      sources={sources}
      sourcesLoading={false}
      submitting={false}
      submitError={null}
      onCancel={props.onCancel}
      onSaveDraft={props.onSaveDraft}
      onTest={props.onTest}
      onActivate={props.onActivate}
      onTestSource={props.onTestSource}
      {...overrides}
    />
  )
  return props
}

const dialog = () => screen.getByRole("dialog", { name: "Set up briefing" })
const inDialog = () => within(dialog())
const readyActionButton = async (name: string) => {
  const button = inDialog().getByRole("button", { name: new RegExp(`${name}$`) })
  await waitFor(() => expect(button).not.toHaveClass("ant-btn-loading"))
  return button
}

const readyProjection = (stages: Record<string, { status: string }> = {}) => ({
  occurrence_id: 1,
  run_id: 2,
  job_id: 77,
  artifact_status: "ready" as const,
  delivery_status: "not_configured" as const,
  stages,
  output: { id: 3 },
  audio: null,
  editorial: {},
  selection: {},
  next_run_at: null,
  recovery: {}
})

describe("PipelineWizard", () => {
  beforeEach(() => {
    i18nMocks.language = "en-US"
    i18nMocks.translations = {}
  })

  it("restores settings without delivery, feed credentials, tests or activation", async () => {
    sessionStorage.clear()
    renderWizard({
      watchlistId: 4,
      initialDraft: {
        ...sportscastDraft,
        sourceUrl: "https://user:secret@example.com",
        emailDeliveryEnabled: true,
        emailRecipients: ["private@example.com"],
        audioProvider: "private-provider"
      }
    })
    fireEvent.click(await screen.findByText("Save draft in this tab"))
    const stored = JSON.stringify(sessionStorage)
    expect(stored).toContain("Purple and Gold Weekly")
    expect(stored).not.toMatch(/secret|private/)
    cleanup()
    const props = renderWizard({ watchlistId: 4 })
    fireEvent.click(await screen.findByText("Resume draft"))
    expect(props.onSaveDraft).toHaveBeenCalledWith(expect.objectContaining({
      monitorName: "Purple and Gold Weekly",
      sourceIds: sportscastDraft.sourceIds,
      emailDeliveryEnabled: false,
      emailRecipients: [],
      sourceUrl: ""
    }))
    expect(props.onActivate).not.toHaveBeenCalled()
    expect(props.onTest).not.toHaveBeenCalled()
    sessionStorage.clear()
  })

  it("saves manual briefings without promising a scheduled check or an LLM call", async () => {
    const props = renderWizard({
      initialStep: "test",
      initialDraft: { ...sportscastDraft, audioEnabled: false, scheduleMode: "manual", nextRunAt: undefined }
    })
    expect(dialog()).toHaveTextContent("No automatic checks")
    expect(dialog()).toHaveTextContent("Template rendering")
    expect(dialog()).toHaveTextContent("Hosted providers may receive source excerpts")
    fireEvent.click(await readyActionButton("Save for manual use"))
    await waitFor(() => expect(props.onActivate).toHaveBeenCalledTimes(1))
  })

  it("uses the single outcome-first step sequence", () => {
    renderWizard()

    expect(inDialog().getAllByRole("listitem").map((item) => item.textContent)).toEqual([
      expect.stringContaining("Feeds"),
      expect.stringContaining("Cadence"),
      expect.stringContaining("Briefing"),
      expect.stringContaining("Delivery"),
      expect.stringContaining("Test")
    ])
    expect(inDialog().getAllByRole("button").filter((button) => button.classList.contains("ant-btn-primary"))).toHaveLength(1)
  })

  it("shows a 24-hour time with its zone and offers a 7 am shortcut", () => {
    const props = renderWizard({ initialStep: "cadence", initialDraft: { ...sportscastDraft, scheduleMode: "daily" } })
    fireEvent.click(inDialog().getByRole("button", { name: "07:00" }))
    expect(inDialog().getByTestId("schedule-clock")).toHaveTextContent("07:00")
    expect(inDialog().getByTestId("schedule-clock")).toHaveTextContent(sportscastDraft.timezone)
    expect(props.onSaveDraft).toHaveBeenLastCalledWith(expect.objectContaining({ scheduleHour: 7, scheduleMinute: 0 }))
  })

  it("persists multiple existing source selections before cadence", async () => {
    const props = renderWizard({ initialDraft: { sourceIds: [] } })

    fireEvent.click(inDialog().getByLabelText("Lakers source 1"))
    expect(window.dispatchEvent(new Event("beforeunload", { cancelable: true }))).toBe(false)
    const search = inDialog().getByLabelText("Search feeds by name or URL")
    fireEvent.change(search, { target: { value: "lakers-2.xml" } })
    expect(inDialog().queryByLabelText("Lakers source 1")).toBeNull()
    fireEvent.click(inDialog().getByLabelText("Lakers source 2"))
    fireEvent.change(search, { target: { value: "" } })
    fireEvent.click(inDialog().getByLabelText("Lakers source 3"))

    await waitFor(() => {
      expect(props.onSaveDraft).toHaveBeenLastCalledWith(
        expect.objectContaining({ sourceIds: [1, 2, 3] })
      )
    })
    fireEvent.click(inDialog().getByRole("button", { name: "Next: Cadence" }))
    expect(inDialog().getByRole("heading", { name: "Cadence" })).toBeInTheDocument()
  })

  it("keeps the step sequence scrollable and uses logical alignment for narrow RTL layouts", () => {
    renderWizard()
    dialog().setAttribute("dir", "rtl")

    const progress = inDialog().getByRole("navigation", { name: "Briefing setup steps" })
    expect(within(progress).getByRole("list")).toHaveClass("overflow-x-auto")
    expect(within(progress).getByRole("button", { name: "Feeds" })).toHaveClass("text-start")
  })

  it("shows a complete activation receipt", () => {
    renderWizard({ initialStep: "test", initialDraft: sportscastDraft })

    const receipt = screen.getByTestId("watchlists-pipeline-receipt")
    expect(receipt).toHaveTextContent("Sunday, July 12 at 6:00 PM PDT")
    expect(receipt).toHaveTextContent("America/Los_Angeles")
    expect(receipt).toHaveTextContent("8 feeds")
    expect(receipt).toHaveTextContent("two-host sportscast")
    expect(receipt).toHaveTextContent("targeting 20 minutes")
    expect(receipt).toHaveTextContent("Reports")
    expect(receipt).toHaveTextContent(
      "Sunday, July 12 at 6:00 PM PDT (America/Los_Angeles), collect updates from 8 feeds, generate text show notes and audio as a two-host sportscast, targeting 20 minutes, then save and deliver them to Reports."
    )
  })

  it.each([false, true])("checks speech next to the audio option (audio on: %s)", (audioEnabled) => {
    renderWizard({ initialStep: "briefing", initialDraft: { ...sportscastDraft, audioEnabled } })

    expect(inDialog().getByRole("switch", { name: "Audio" })).toBeInTheDocument()
    expect(inDialog().getByTestId("audio-provider-notice")).toBeInTheDocument()
  })

  it.each([["", "Server default"], ["custom-speech", "custom-speech"]])(
    "explains the requested provider and unknowns before enabling audio (%s)", (provider, label) => {
      renderWizard({
        initialStep: "briefing",
        initialDraft: { ...sportscastDraft, audioEnabled: false, audioProvider: provider }
      })
      const audio = inDialog().getByRole("switch", { name: "Audio" })
      expect(audio).not.toBeChecked()
      expect(audio).toHaveAccessibleDescription(expect.stringContaining(label))
      expect(audio).toHaveAccessibleDescription(/60 seconds/)
      expect(audio).toHaveAccessibleDescription(/cost.*capacity.*location/i)
      expect(audio).toHaveAccessibleDescription(/hosted providers/i)
    }
  )

  it("requires a successful current-draft audio test before activation", async () => {
    const props = renderWizard({ initialStep: "test", initialDraft: sportscastDraft })
    const activate = inDialog().getByRole("button", { name: "Activate schedule" })

    expect(activate).toBeDisabled()
    expect(inDialog().getByText("Generate a successful audio sample or full test before activation.")).toBeInTheDocument()

    fireEvent.click(inDialog().getByRole("button", { name: "Generate 60-second sample" }))

    await waitFor(() => expect(activate).toBeEnabled())
    fireEvent.click(await readyActionButton("Activate schedule"))
    await waitFor(() => expect(props.onActivate).toHaveBeenCalledTimes(1))
  })

  it("keeps text-only activation available without an audio capability test", () => {
    renderWizard({
      initialStep: "test",
      initialDraft: { ...sportscastDraft, audioEnabled: false, audioSpeakers: [] }
    })

    expect(inDialog().getByRole("button", { name: "Activate schedule" })).toBeEnabled()
  })

  it("keeps a schedule classified as scheduled when projection is unavailable", () => {
    renderWizard({
      initialStep: "test",
      initialDraft: { ...sportscastDraft, nextRunAt: "projection-unavailable" }
    })

    const receipt = screen.getByTestId("watchlists-pipeline-receipt")
    expect(receipt).toHaveTextContent("Save a valid schedule to calculate the exact time.")
    expect(receipt).not.toHaveTextContent("Manual only")
  })

  it("cancels stale advanced previews and uses the latest exact backend receipt", async () => {
    let resolveFirst: ((value: { nextRunAt?: string; followingRunAt?: string }) => void) | undefined
    const onPreviewSchedule = vi.fn()
      .mockImplementationOnce((_draft, _options) => new Promise((resolve) => {
        resolveFirst = resolve
      }))
      .mockResolvedValueOnce({
        nextRunAt: "2026-08-03T08:00:00Z",
        followingRunAt: "2026-09-01T08:00:00Z"
      })
    renderWizard({
      initialStep: "cadence",
      initialDraft: {
        ...sportscastDraft,
        scheduleMode: "advanced",
        scheduleAdvancedCron: "0 8 1 * MON",
        timezone: "UTC",
        nextRunAt: undefined,
        followingRunAt: undefined
      },
      onPreviewSchedule
    } as Partial<React.ComponentProps<typeof PipelineWizard>>)

    await waitFor(() => expect(onPreviewSchedule).toHaveBeenCalledTimes(1), { timeout: 2_000 })
    expect(inDialog().getByText("Calculating the exact schedule…")).toBeInTheDocument()
    const firstSignal = onPreviewSchedule.mock.calls[0]?.[1]?.signal as AbortSignal

    fireEvent.change(inDialog().getByLabelText("Cron expression"), {
      target: { value: "0 8 1 * TUE" }
    })

    await waitFor(() => expect(onPreviewSchedule).toHaveBeenCalledTimes(2), { timeout: 2_000 })
    expect(firstSignal.aborted).toBe(true)
    resolveFirst?.({ nextRunAt: "2026-07-01T08:00:00Z" })
    expect(await inDialog().findByText(/Monday, August 3 at 8:00 AM UTC/)).toBeInTheDocument()
    expect(inDialog().queryByText(/Wednesday, July 1/)).not.toBeInTheDocument()

    fireEvent.click(inDialog().getByRole("button", { name: "Next: Briefing" }))
    fireEvent.click(inDialog().getByRole("button", { name: "Next: Delivery" }))
    fireEvent.click(inDialog().getByRole("button", { name: "Next: Test" }))
    expect(screen.getByTestId("watchlists-pipeline-receipt")).toHaveTextContent(
      "Monday, August 3 at 8:00 AM UTC"
    )
    expect(screen.getByTestId("watchlists-pipeline-receipt")).not.toHaveTextContent("Manual only")
  })

  it("isolates identical advanced previews across setup sessions", async () => {
    let resolveSessionA: ((value: { nextRunAt?: string }) => void) | undefined
    const onPreviewSchedule = vi.fn()
      .mockImplementationOnce((_draft, _options) => new Promise((resolve) => {
        resolveSessionA = resolve
      }))
      .mockResolvedValueOnce({
        nextRunAt: "2026-08-03T08:00:00Z",
        followingRunAt: "2026-09-01T08:00:00Z"
      })
    const initialDraft = {
      ...sportscastDraft,
      scheduleMode: "advanced" as const,
      scheduleAdvancedCron: "0 8 1 * MON",
      timezone: "UTC",
      nextRunAt: undefined,
      followingRunAt: undefined
    }
    const commonProps = {
      open: true,
      initialStep: "cadence" as const,
      initialDraft,
      sources,
      onCancel: vi.fn(),
      onPreviewSchedule
    }
    const view = render(<PipelineWizard {...commonProps} sessionKey="session-a" />)

    await waitFor(() => expect(onPreviewSchedule).toHaveBeenCalledTimes(1), { timeout: 2_000 })
    const sessionASignal = onPreviewSchedule.mock.calls[0]?.[1]?.signal as AbortSignal

    view.rerender(<PipelineWizard {...commonProps} sessionKey="session-b" />)

    await waitFor(() => expect(onPreviewSchedule).toHaveBeenCalledTimes(2), { timeout: 2_000 })
    expect(sessionASignal.aborted).toBe(true)
    resolveSessionA?.({ nextRunAt: "2026-07-01T08:00:00Z" })

    expect(await inDialog().findByText(/Monday, August 3 at 8:00 AM UTC/)).toBeInTheDocument()
    expect(inDialog().queryByText(/Wednesday, July 1/)).not.toBeInTheDocument()
  })

  it("does not preview manual schedules and surfaces advanced preview failures", async () => {
    const manualPreview = vi.fn()
    const manualView = render(
      <PipelineWizard
        open
        initialStep="cadence"
        initialDraft={{ ...sportscastDraft, scheduleMode: "manual", nextRunAt: undefined }}
        sources={sources}
        onCancel={vi.fn()}
        onPreviewSchedule={manualPreview as never}
      />
    )
    await new Promise((resolve) => setTimeout(resolve, 350))
    expect(manualPreview).not.toHaveBeenCalled()
    manualView.unmount()

    renderWizard({
      initialStep: "cadence",
      initialDraft: {
        ...sportscastDraft,
        scheduleMode: "advanced",
        scheduleAdvancedCron: "0 8 1 * MON",
        nextRunAt: undefined
      },
      onPreviewSchedule: vi.fn().mockRejectedValue(new Error("invalid_schedule_expr"))
    } as Partial<React.ComponentProps<typeof PipelineWizard>>)

    expect(await inDialog().findByText("Could not calculate the exact schedule. Review the cron expression and timezone.", {}, { timeout: 2_000 })).toBeInTheDocument()
  })

  it("does not send external delivery during the default test", async () => {
    const props = renderWizard({
      initialStep: "test",
      initialDraft: {
        ...sportscastDraft,
        emailDeliveryEnabled: true,
        emailRecipients: ["coach@example.com"]
      }
    })

    fireEvent.click(inDialog().getByRole("button", { name: "Generate 60-second sample" }))

    await waitFor(() => {
      expect(props.onTest).toHaveBeenCalledWith(
        expect.objectContaining({ emailRecipients: ["coach@example.com"] }),
        expect.objectContaining({
          externalDelivery: false,
          audioSampleSeconds: 60
        }),
        expect.any(Function)
      )
    })
  })

  it("renders only durable stages observed from the exact-run projection", async () => {
    const projection = readyProjection({
      collect: { status: "ready" },
      render_text: { status: "ready" }
    })
    const onTest = vi.fn().mockImplementation(async (
      _draft: unknown,
      _options: unknown,
      onProgress: (value: typeof projection) => void
    ) => {
      onProgress(projection)
      return { jobId: 77, runId: 2, status: "ready", briefing: projection }
    })
    renderWizard({ initialStep: "test", initialDraft: sportscastDraft, onTest })

    expect(inDialog().queryByText("Select updates")).not.toBeInTheDocument()
    fireEvent.click(inDialog().getByRole("button", { name: "Generate 60-second sample" }))

    expect(await inDialog().findByText("Collect feeds")).toBeInTheDocument()
    expect(inDialog().getByText("Create report")).toBeInTheDocument()
    expect(inDialog().getAllByText("Ready")).toHaveLength(2)
    expect(inDialog().queryByText("Create audio")).not.toBeInTheDocument()
    expect(inDialog().queryByText("Check test delivery")).not.toBeInTheDocument()

    fireEvent.click(inDialog().getByRole("button", { name: "Feeds" }))
    fireEvent.click(inDialog().getByLabelText("Lakers source 1"))
    expect(inDialog().queryByText(/Test started/)).not.toBeInTheDocument()
    expect(inDialog().queryByText("Collect feeds")).not.toBeInTheDocument()
  })

  it("uses text-only test actions, disclosure, receipt, and metadata", async () => {
    const props = renderWizard({
      initialStep: "test",
      initialDraft: {
        ...sportscastDraft,
        programFormat: "concise_briefing",
        outcomeNoun: "briefing",
        showNotes: false,
        audioEnabled: false,
        audioSpeakers: []
      }
    })

    expect(inDialog().getByText(/Text-only tests do not use text-to-speech/)).toBeInTheDocument()
    expect(inDialog().getByRole("button", { name: "Generate test report" })).toBeInTheDocument()
    expect(inDialog().queryByRole("button", { name: "Generate 60-second sample" })).not.toBeInTheDocument()
    expect(inDialog().queryByRole("button", { name: "Generate full test episode" })).not.toBeInTheDocument()
    expect(screen.getByTestId("watchlists-pipeline-receipt")).toHaveTextContent("text report")
    expect(screen.getByTestId("watchlists-pipeline-receipt")).not.toHaveTextContent("audio")

    fireEvent.click(inDialog().getByRole("button", { name: "Generate test report" }))
    await waitFor(() => expect(props.onTest).toHaveBeenCalledWith(
      expect.any(Object),
      expect.objectContaining({ audioSampleSeconds: null }),
      expect.any(Function)
    ))
  })

  it("offers sample, full, send, and activation actions while reusing the inactive job id", async () => {
    const props = renderWizard({
      initialStep: "test",
      initialDraft: {
        ...sportscastDraft,
        emailDeliveryEnabled: true,
        emailRecipients: ["coach@example.com"]
      }
    })

    fireEvent.click(inDialog().getByRole("button", { name: "Generate 60-second sample" }))
    await waitFor(() => expect(props.onTest).toHaveBeenCalledTimes(1))

    fireEvent.click(await readyActionButton("Generate full test episode"))
    await waitFor(() => {
      expect(props.onTest).toHaveBeenLastCalledWith(
        expect.any(Object),
        expect.objectContaining({
          externalDelivery: false,
          audioSampleSeconds: null,
          jobId: 77
        }),
        expect.any(Function)
      )
    })

    fireEvent.click(await readyActionButton("Send test"))
    await waitFor(() => {
      expect(props.onTest).toHaveBeenLastCalledWith(
        expect.any(Object),
        expect.objectContaining({
          externalDelivery: true,
          audioSampleSeconds: 60,
          jobId: 77
        }),
        expect.any(Function)
      )
    })

    fireEvent.click(await readyActionButton("Activate schedule"))
    await waitFor(() => {
      expect(props.onActivate).toHaveBeenCalledWith(
        expect.any(Object),
        { jobId: 77 }
      )
    })
  }, 20_000)

  it("starts Briefing with all six formats and reveals custom controls progressively", () => {
    renderWizard({ initialStep: "briefing", initialDraft: sportscastDraft })

    expect(inDialog().getByRole("heading", { name: "What are you making?" })).toBeInTheDocument()
    for (const label of [
      "Concise briefing",
      "Solo update",
      "Host discussion",
      "Sportscast",
      "Culture roundtable",
      "Custom"
    ]) {
      expect(inDialog().getByLabelText(label)).toBeInTheDocument()
    }
    expect(inDialog().getByLabelText("Target duration in minutes")).toHaveAttribute("min", "1")
    expect(inDialog().getByLabelText("Target duration in minutes")).toHaveAttribute("max", "60")

    fireEvent.click(inDialog().getByLabelText("Custom"))
    fireEvent.click(inDialog().getByText("Advanced briefing settings"))
    expect(inDialog().getByLabelText("Custom editorial instructions")).toBeInTheDocument()
    expect(inDialog().getByLabelText("Speaker 1 persona")).toBeInTheDocument()
  })

  it("tests new sources without leaving Sources", async () => {
    const props = renderWizard({
      initialDraft: {
        sourceMode: "new",
        sourceName: "Policy feed",
        sourceUrl: "https://example.com/policy.xml"
      },
      onTestSource: vi.fn().mockResolvedValue({
        status: "ready",
        sourceTests: [{
          name: "Policy feed",
          url: "https://example.com/policy.xml",
          result: {
            total: 3,
            ingestable: 2,
            filtered: 1,
            items: [
              { source_id: 1, source_type: "rss", title: "Ready item", decision: "ingest" },
              { source_id: 1, source_type: "rss", title: "Filtered item", decision: "filtered" }
            ]
          }
        }]
      })
    })

    fireEvent.click(inDialog().getByRole("button", { name: "Test feed" }))

    await waitFor(() => {
      expect(props.onTestSource).toHaveBeenCalledWith(
        expect.objectContaining({
          sourceMode: "new",
          sourceUrl: "https://example.com/policy.xml"
        })
      )
    })
    expect(inDialog().getByText("2 ready, 1 filtered")).toBeInTheDocument()
    const sample = inDialog().getByRole("list", { name: "Sample items" })
    const [readyItem, filteredItem] = within(sample).getAllByRole("listitem")
    expect(within(readyItem).getByText("Ready item")).toBeInTheDocument()
    expect(within(readyItem).getByText("Ready")).toBeInTheDocument()
    expect(within(filteredItem).getByText("Filtered item")).toBeInTheDocument()
    expect(within(filteredItem).getByText("Filtered")).toBeInTheDocument()
  })

  it("reports an unreachable source as a failure, not as ready", async () => {
    renderWizard({
      initialDraft: {
        sourceMode: "new",
        sourceName: "Dead feed",
        sourceUrl: "https://example.com/nope.xml"
      },
      onTestSource: vi.fn().mockResolvedValue({
        status: "ready",
        sourceTests: [{
          name: "Dead feed",
          url: "https://example.com/nope.xml",
          result: {
            total: 0,
            ingestable: 0,
            filtered: 0,
            items: [],
            diagnostics: { fetch_mode: "rss", fetch_status: 404, fetch_error: "HTTP 404" }
          }
        }]
      })
    })

    fireEvent.click(inDialog().getByRole("button", { name: "Test feed" }))

    expect(await inDialog().findByText("Feed test failed. HTTP 404")).toBeInTheDocument()
    expect(inDialog().queryByText(/ready/i)).not.toBeInTheDocument()
  })

  it("warns when a reachable source returned nothing to collect", async () => {
    renderWizard({
      initialDraft: {
        sourceMode: "new",
        sourceName: "Empty feed",
        sourceUrl: "https://example.com/empty.xml"
      },
      onTestSource: vi.fn().mockResolvedValue({
        status: "ready",
        sourceTests: [{
          name: "Empty feed",
          url: "https://example.com/empty.xml",
          result: { total: 0, ingestable: 0, filtered: 0, items: [] }
        }]
      })
    })

    fireEvent.click(inDialog().getByRole("button", { name: "Test feed" }))

    expect(
      await inDialog().findByText(/reachable but returned no updates/i)
    ).toBeInTheDocument()
  })

  it("shows every source's outcome when several are tested", async () => {
    renderWizard({
      initialDraft: { sourceMode: "new", sourceUrl: "good.example\nbad.example" },
      onTestSource: vi.fn().mockResolvedValue({
        status: "ready",
        sourceTests: [
          { name: "good.example", url: "https://good.example", result: { total: 4, ingestable: 4, filtered: 0, items: [] } },
          { name: "bad.example", url: "https://bad.example", error: "Timed out" }
        ]
      })
    })

    expect(inDialog().queryByLabelText("Feed name")).not.toBeInTheDocument()
    fireEvent.click(inDialog().getByRole("button", { name: "Test feed" }))

    const results = await inDialog().findByRole("list", { name: "Feed test results" })
    const [good, bad] = within(results).getAllByRole("listitem")
    expect(good).toHaveTextContent("good.example: 4 ready, 0 filtered")
    expect(bad).toHaveTextContent("bad.example: Feed test failed. Timed out")
    expect(bad).toHaveTextContent("bad.example")
  })

  it("offers the feed a pasted web page advertises", async () => {
    const onTestSource = vi.fn().mockResolvedValue({
      status: "ready",
      sourceTests: [{
        name: "news.example",
        url: "https://news.example/",
        result: {
          total: 0,
          ingestable: 0,
          filtered: 0,
          items: [],
          diagnostics: {
            fetch_error: "This is a web page, not a feed",
            suggested_feed_urls: ["https://news.example/rss.xml"]
          }
        }
      }]
    })
    renderWizard({
      initialDraft: { sourceMode: "new", sourceUrl: "https://other.example/feed\nhttps://news.example/" },
      onTestSource
    })

    fireEvent.click(inDialog().getByRole("button", { name: "Test feed" }))
    fireEvent.click(await inDialog().findByRole("button", { name: "Use https://news.example/rss.xml" }))

    expect(inDialog().getByLabelText("Feed URL")).toHaveValue(
      "https://other.example/feed\nhttps://news.example/rss.xml"
    )
    expect(inDialog().queryByRole("list", { name: "Feed test results" })).not.toBeInTheDocument()
  })

  it("lets someone without speech providers drop audio and activate", async () => {
    const props = renderWizard({ initialStep: "test", initialDraft: sportscastDraft })

    expect(await readyActionButton("Activate schedule")).toBeDisabled()
    fireEvent.click(inDialog().getByRole("button", { name: "Turn off audio" }))
    const activate = await readyActionButton("Activate schedule")
    expect(activate).toBeEnabled()
    fireEvent.click(activate)
    await waitFor(() =>
      expect(props.onActivate).toHaveBeenCalledWith(expect.objectContaining({ audioEnabled: false }), expect.any(Object))
    )
  })

  it("keeps the draft after server failure and distinguishes explicit cancellation", async () => {
    const onTest = vi
      .fn()
      .mockRejectedValueOnce(new Error("Provider unavailable"))
      .mockResolvedValueOnce({ jobId: 77, status: "cancelled" })
    renderWizard({ initialStep: "test", initialDraft: sportscastDraft, onTest })

    fireEvent.click(await readyActionButton("Generate 60-second sample"))
    expect(await inDialog().findByText(/Provider unavailable/)).toHaveTextContent(
      "Test failed. Your draft is saved. Provider unavailable"
    )

    fireEvent.click(await readyActionButton("Generate 60-second sample"))
    expect(await inDialog().findByText("Test cancelled. Your draft is saved.")).toBeInTheDocument()

    fireEvent.click(inDialog().getByRole("button", { name: "Back" }))
    fireEvent.click(inDialog().getByRole("button", { name: "Back" }))
    expect(inDialog().getByLabelText("Show name")).toHaveValue("Purple and Gold Weekly")
  }, 10_000)

  it("does not show success when the durable projection failed", async () => {
    const projection = {
      ...readyProjection(),
      artifact_status: "failed" as const,
      stages: {
        persist_text: {
          status: "failed" as const,
          code: "report_persist_failed",
          retryable: true
        }
      }
    }
    renderWizard({
      initialStep: "test",
      initialDraft: sportscastDraft,
      onTest: vi.fn().mockResolvedValue({
        jobId: 77,
        runId: 2,
        status: "ready",
        briefing: projection
      })
    })

    fireEvent.click(inDialog().getByRole("button", { name: "Generate 60-second sample" }))

    expect(await inDialog().findByTestId("watchlists-pipeline-action-error")).toHaveTextContent(
      "Save report in Reports failed (report_persist_failed). Open run 2 and retry this stage."
    )
    expect(inDialog().queryByText(/Test started/)).not.toBeInTheDocument()
  })

  it("reports a bounded foreground poll as still running with run context", async () => {
    const projection = {
      ...readyProjection({ generate_audio: { status: "running" } }),
      run_id: 88,
      artifact_status: "running" as const,
      delivery_status: "waiting_for_artifacts" as const
    }
    renderWizard({
      initialStep: "test",
      initialDraft: sportscastDraft,
      onTest: vi.fn().mockResolvedValue({
        jobId: 77,
        runId: 88,
        status: "running",
        briefing: projection
      })
    })

    fireEvent.click(inDialog().getByRole("button", { name: "Generate 60-second sample" }))

    expect(await inDialog().findByText("Run 88 is still running: Create audio. You can close setup and monitor it from Briefing.")).toBeInTheDocument()
    expect(inDialog().queryByText(/Test started/)).not.toBeInTheDocument()
  })

  it("localizes ready, failed, and running terminal outcomes", async () => {
    i18nMocks.language = "es"
    i18nMocks.translations = {
      "watchlists:overview.pipelineSetup.test.ready": "Prueba completada. El informe está listo.",
      "watchlists:overview.pipelineSetup.test.failedWithCode": "{{stage}} falló ({{code}}). Abre la ejecución {{runId}} y reintenta esta etapa.",
      "watchlists:overview.pipelineSetup.test.running": "La ejecución {{runId}} sigue activa: {{stage}}. Supervísala en Resumen.",
      "watchlists:overview.pipelineSetup.test.stages.persistence": "Guardar informe en Informes",
      "watchlists:overview.pipelineSetup.test.stages.audio": "Crear audio"
    }
    const outcomes = [
      {
        projection: readyProjection(),
        expected: "Prueba completada. El informe está listo."
      },
      {
        projection: {
          ...readyProjection(),
          artifact_status: "failed" as const,
          stages: { persist_text: { status: "failed" as const, code: "persist_failed" } }
        },
        expected: "Guardar informe en Informes falló (persist_failed). Abre la ejecución 2 y reintenta esta etapa."
      },
      {
        projection: {
          ...readyProjection(),
          artifact_status: "running" as const,
          stages: { generate_audio: { status: "running" as const } }
        },
        expected: "La ejecución 2 sigue activa: Crear audio. Supervísala en Resumen."
      }
    ]

    for (const { projection, expected } of outcomes) {
      renderWizard({
        initialStep: "test",
        initialDraft: sportscastDraft,
        onTest: vi.fn().mockResolvedValue({ status: "ready", briefing: projection })
      })
      fireEvent.click(inDialog().getByRole("button", { name: "Generate 60-second sample" }))
      expect(await inDialog().findByText(expected)).toBeInTheDocument()
      cleanup()
    }
  })

  it("surfaces a current AbortError instead of assuming it is stale", async () => {
    const abortError = new Error("superseded")
    abortError.name = "AbortError"
    renderWizard({
      initialStep: "test",
      initialDraft: sportscastDraft,
      onTest: vi.fn().mockRejectedValue(abortError)
    })

    fireEvent.click(inDialog().getByRole("button", { name: "Generate 60-second sample" }))

    expect(await inDialog().findByTestId("watchlists-pipeline-action-error")).toHaveTextContent(
      "superseded"
    )
  })

  it("rehydrates a new open session and ignores completion from the superseded session", async () => {
    let resolveFirst: ((value: unknown) => void) | undefined
    const onTest = vi.fn().mockImplementation(() => new Promise((resolve) => {
      resolveFirst = resolve
    }))
    const firstProps = {
      open: true,
      sessionKey: "first",
      sources,
      initialStep: "test" as const,
      initialDraft: sportscastDraft,
      onCancel: vi.fn(),
      onTest,
      onActivate: vi.fn()
    }
    const view = render(<PipelineWizard {...(firstProps as React.ComponentProps<typeof PipelineWizard>)} />)
    fireEvent.click(inDialog().getByRole("button", { name: "Generate 60-second sample" }))
    await waitFor(() => expect(onTest).toHaveBeenCalledTimes(1))
    const firstSignal = onTest.mock.calls[0]?.[1]?.signal as AbortSignal

    view.rerender(
      <PipelineWizard
        {...(firstProps as React.ComponentProps<typeof PipelineWizard>)}
        {...({ sessionKey: "second" } as Record<string, unknown>)}
        initialStep="sources"
        initialDraft={{ sourceMode: "new", sourceName: "Fresh feed", sourceUrl: "https://example.com/fresh.xml" }}
      />
    )
    expect(inDialog().getByLabelText("Feed name")).toHaveValue("Fresh feed")
    expect(firstSignal.aborted).toBe(true)
    resolveFirst?.({ jobId: 77, status: "ready" })
    await waitFor(() => {
      expect(inDialog().queryByText(/Test started/)).not.toBeInTheDocument()
      expect(inDialog().getByLabelText("Feed name")).toHaveValue("Fresh feed")
    })
  })

  it("connects localized validation messages and focuses the first invalid control", async () => {
    renderWizard({ initialDraft: { sourceMode: "new", sourceName: "", sourceUrl: "" } })

    fireEvent.click(inDialog().getByRole("button", { name: "Next: Cadence" }))

    const sourceUrl = inDialog().getByLabelText("Feed URL")
    await waitFor(() => expect(sourceUrl).toHaveFocus())
    expect(sourceUrl).toHaveAttribute("id", "pipeline-source-url")
    expect(sourceUrl).toHaveAttribute("aria-invalid", "true")
    expect(sourceUrl).toHaveAttribute("aria-describedby", "pipeline-source-url-error")
    expect(inDialog().getByText("Enter a valid HTTP or HTTPS feed URL.")).toHaveAttribute(
      "id",
      "pipeline-source-url-error"
    )
  })

  it("opens advanced details, annotates, and focuses the first invalid voice", async () => {
    renderWizard({
      initialStep: "test",
      initialDraft: {
        ...sportscastDraft,
        audioSpeakers: [
          { id: "host", label: "Host", role: "host", voice: "alloy" },
          { id: "host", label: "Analyst", role: "analyst", voice: "" }
        ]
      }
    })

    fireEvent.click(inDialog().getByRole("button", { name: "Generate 60-second sample" }))

    const voice = await inDialog().findByRole("combobox", { name: "Speaker 2 voice" })
    await waitFor(() => expect(voice).toHaveFocus())
    expect(voice).toHaveAttribute("id", "pipeline-speaker-2-voice")
    expect(voice).toHaveAttribute("aria-invalid", "true")
    expect(voice).toHaveAttribute("aria-describedby", "pipeline-speaker-2-voice-error")
    expect(inDialog().getByText("Choose a voice for every speaker.")).toHaveAttribute(
      "id",
      "pipeline-speaker-2-voice-error"
    )
    expect(voice.closest("details")).toHaveAttribute("open")
  })

  it("localizes destination step and default source/speaker grammar", () => {
    i18nMocks.translations = {
      "watchlists:overview.pipelineSetup.steps.cadence": "Ritmo",
      "watchlists:overview.pipelineSetup.actions.next": "Siguiente: {{step}}",
      "watchlists:overview.pipelineSetup.speaker.defaultLabel": "Locutor {{index}}",
      "watchlists:overview.pipelineSetup.speaker.defaultRole": "presentador",
      "watchlists:overview.pipelineSetup.source.fallback": "Fuente {{id}}"
    }
    renderWizard({
      sources: [{ ...sources[0], name: "" }],
      initialDraft: { sourceIds: [1], audioEnabled: true }
    })

    expect(inDialog().getByRole("button", { name: "Siguiente: Ritmo" })).toBeInTheDocument()
    expect(inDialog().getByLabelText("Fuente 1")).toBeInTheDocument()
    fireEvent.click(inDialog().getByRole("button", { name: "Siguiente: Ritmo" }))
    fireEvent.change(inDialog().getByLabelText("Monitor name"), { target: { value: "Monitor" } })
    fireEvent.click(inDialog().getByRole("button", { name: "Siguiente: Briefing" }))
    expect(inDialog().getByLabelText("Speaker 1 label")).toHaveValue("Locutor 1")
    expect(inDialog().getByLabelText("Speaker 1 role")).toHaveValue("presentador")
  })

  it("constrains the modal and wraps full-width controls for narrow coarse pointers", () => {
    renderWizard({ initialStep: "briefing", initialDraft: sportscastDraft })

    expect(dialog()).toHaveClass("w-[min(760px,calc(100vw-2rem))]")
    expect(inDialog().getByTestId("watchlists-pipeline-scroll-region")).toHaveClass("overflow-y-auto")
    expect(inDialog().getByRole("button", { name: "Cancel" })).toHaveClass("w-full", "whitespace-normal")
    expect(inDialog().getByRole("switch", { name: "Audio" }).className).toContain(
      "[@media(pointer:coarse)]:min-h-11"
    )
    expect(dialog()).toHaveClass("watchlists-pipeline-wizard")
    expect(inDialog().getByLabelText("Target duration in minutes")).toHaveClass("ant-input")
    expect(inDialog().getByRole("combobox", { name: "Cast size" }).closest(".ant-select")).toContainElement(
      inDialog().getByRole("combobox", { name: "Cast size" })
    )
    expect(inDialog().getByLabelText("Sportscast").closest(".ant-radio-wrapper")).toBeInTheDocument()
  })

  it("hides podcast and audio-program controls for written briefings until Audio is enabled", () => {
    renderWizard({
      initialStep: "briefing",
      initialDraft: {
        programFormat: "concise_briefing",
        audioEnabled: false
      }
    })

    const audioSwitch = inDialog().getByRole("switch", { name: "Audio" })
    expect(audioSwitch).toHaveAttribute("aria-checked", "false")
    expect(inDialog().queryByLabelText("Show name")).not.toBeInTheDocument()
    expect(inDialog().queryByLabelText("Target duration in minutes")).not.toBeInTheDocument()
    expect(inDialog().queryByLabelText("Sportscast")).not.toBeInTheDocument()

    fireEvent.click(audioSwitch)
    expect(inDialog().getByLabelText("Target duration in minutes")).toBeInTheDocument()
    expect(inDialog().getByLabelText("Sportscast")).toBeInTheDocument()
    fireEvent.click(inDialog().getByLabelText("Sportscast"))
    expect(inDialog().getByLabelText("Show name")).toBeInTheDocument()
  })

  it("hides Use existing feeds when the watchlist has no feeds yet and supports searchable timezone select", () => {
    renderWizard({ sources: [] })
    expect(inDialog().queryByLabelText("Use existing feeds")).not.toBeInTheDocument()
    expect(inDialog().getByLabelText("Feed URL")).toBeInTheDocument()

    fireEvent.change(inDialog().getByLabelText("Feed URL"), { target: { value: "https://example.com/feed.xml" } })
    fireEvent.click(inDialog().getByRole("button", { name: "Next: Cadence" }))
    const tzSelect = inDialog().getByLabelText("Timezone")
    expect(tzSelect.closest(".ant-select")).toBeInTheDocument()
  })
})
