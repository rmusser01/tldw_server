// @vitest-environment jsdom

import { beforeEach, describe, expect, it, vi } from "vitest"
import { fireEvent, screen, waitFor } from "@testing-library/react"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { Modal, message } from "antd"
import { JobFormModal } from "../JobFormModal"
import { setViewport } from "../../__tests__/test-utils/viewport"
import { buildBriefingPipelineContract } from "../../shared/briefing-contract"

const servicesMock = vi.hoisted(() => ({
  applyWatchlistOutputPreset: vi.fn(),
  createWatchlistJob: vi.fn(),
  createWatchlistOutputPreset: vi.fn(),
  deleteWatchlistOutputPreset: vi.fn(),
  updateWatchlistJob: vi.fn(),
  updateWatchlistOutputPreset: vi.fn(),
  fetchWatchlistSources: vi.fn(),
  fetchWatchlistGroups: vi.fn(),
  fetchJobOutputTemplates: vi.fn(),
  fetchWatchlistOutputPresets: vi.fn(),
  fetchWatchlistTemplates: vi.fn(),
  previewWatchlistJob: vi.fn(),
  testWatchlistAudioSettings: vi.fn()
}))

const telemetryMock = vi.hoisted(() => ({
  trackWatchlistsPreventionTelemetry: vi.fn()
}))

const interpolate = (template: string, values?: Record<string, unknown>) => {
  if (!values) return template
  return template.replace(/\{\{(\w+)\}\}/g, (_match, token) => {
    const value = values[token]
    return value == null ? "" : String(value)
  })
}

const translationMock = vi.hoisted(() => ({
  catalog: {
    "watchlists:jobs.form.scheduleTooFrequent":
      "Schedule is too frequent. Minimum interval is every {{minutes}} minutes.",
    "watchlists:schedule.tooFrequentRemediation":
      "Increase schedule interval to meet the minimum cadence."
  } as Record<string, string>,
  t: (
    key: string,
    fallbackOrOptions?: string | { defaultValue?: string },
    maybeOptions?: Record<string, unknown>
  ) => {
    const templateFromCatalog = translationMock.catalog[key]
    if (typeof fallbackOrOptions === "string") {
      return interpolate(templateFromCatalog || fallbackOrOptions, maybeOptions)
    }
    if (fallbackOrOptions && typeof fallbackOrOptions === "object") {
      const maybeDefault = fallbackOrOptions.defaultValue
      if (typeof maybeDefault === "string") {
        return interpolate(templateFromCatalog || maybeDefault, maybeOptions)
      }
    }
    return templateFromCatalog || key
  }
}))

const mockMessageHandle = (): ReturnType<typeof message.error> =>
  undefined as unknown as ReturnType<typeof message.error>

vi.mock("../../shared/AudioProviderNotice", () => ({
  AudioProviderNotice: ({ preserveContext }: { preserveContext?: boolean }) => (
    <div data-testid="audio-provider-notice" data-preserve-context={String(Boolean(preserveContext))} />
  )
}))

vi.mock("react-i18next", async () => {
  const { watchlistsT } = await import("@/components/Option/Watchlists/shared/__tests__/watchlists-test-t")
  return {
    useTranslation: () => ({
      t: (key: string, fallbackOrOptions?: string | { defaultValue?: string }, maybeOptions?: Record<string, unknown>) =>
        translationMock.catalog[key]
          ? translationMock.t(key, fallbackOrOptions, maybeOptions)
          : watchlistsT(key, fallbackOrOptions, maybeOptions)
    })
  }
})

vi.mock("@/services/watchlists", () => ({
  applyWatchlistOutputPreset: (...args: unknown[]) => servicesMock.applyWatchlistOutputPreset(...args),
  createWatchlistJob: (...args: unknown[]) => servicesMock.createWatchlistJob(...args),
  createWatchlistOutputPreset: (...args: unknown[]) => servicesMock.createWatchlistOutputPreset(...args),
  deleteWatchlistOutputPreset: (...args: unknown[]) => servicesMock.deleteWatchlistOutputPreset(...args),
  updateWatchlistJob: (...args: unknown[]) => servicesMock.updateWatchlistJob(...args),
  updateWatchlistOutputPreset: (...args: unknown[]) => servicesMock.updateWatchlistOutputPreset(...args),
  fetchWatchlistSources: (...args: unknown[]) => servicesMock.fetchWatchlistSources(...args),
  fetchWatchlistGroups: (...args: unknown[]) => servicesMock.fetchWatchlistGroups(...args),
  fetchJobOutputTemplates: (...args: unknown[]) => servicesMock.fetchJobOutputTemplates(...args),
  fetchWatchlistOutputPresets: (...args: unknown[]) => servicesMock.fetchWatchlistOutputPresets(...args),
  fetchWatchlistTemplates: (...args: unknown[]) => servicesMock.fetchWatchlistTemplates(...args),
  previewWatchlistJob: (...args: unknown[]) => servicesMock.previewWatchlistJob(...args),
  testWatchlistAudioSettings: (...args: unknown[]) => servicesMock.testWatchlistAudioSettings(...args)
}))

vi.mock("@/utils/watchlists-prevention-telemetry", () => ({
  trackWatchlistsPreventionTelemetry: (...args: unknown[]) =>
    telemetryMock.trackWatchlistsPreventionTelemetry(...args)
}))

vi.mock("../ScopeSelector", () => ({
  ScopeSelector: ({ onChange }: { onChange: (value: unknown) => void }) => (
    <div>
      <button
        type="button"
        data-testid="scope-setter"
        onClick={() => onChange({ sources: [1], tags: ["tech"] })}
      >
        Set scope
      </button>
      <button
        type="button"
        data-testid="scope-setter-10"
        onClick={() =>
          onChange({
            sources: Array.from({ length: 10 }, (_value, index) => index + 1),
            tags: ["tech"]
          })}
      >
        Set scope 10
      </button>
      <button
        type="button"
        data-testid="scope-setter-50"
        onClick={() =>
          onChange({
            sources: Array.from({ length: 50 }, (_value, index) => index + 1),
            tags: ["tech"]
          })}
      >
        Set scope 50
      </button>
    </div>
  )
}))

vi.mock("../SchedulePicker", () => ({
  SchedulePicker: ({ onChange }: { onChange: (value: string | null) => void }) => (
    <div>
      <button
        type="button"
        data-testid="schedule-setter"
        onClick={() => onChange("0 9 * * *")}
      >
        Set schedule
      </button>
      <button
        type="button"
        data-testid="schedule-setter-too-frequent"
        onClick={() => onChange("* * * * *")}
      >
        Set too-frequent schedule
      </button>
      <button type="button" onClick={() => onChange(null)}>Clear schedule</button>
    </div>
  )
}))

vi.mock("../FilterBuilder", () => ({
  FilterBuilder: ({ onChange, requireInclude, onRequireIncludeChange }: React.ComponentProps<typeof import("../FilterBuilder").FilterBuilder>) => (
    <>
      <button type="button" aria-pressed={requireInclude === true} onClick={() => onRequireIncludeChange?.(true)}>Require include match</button>
      <button
        type="button"
        data-testid="filters-setter"
        onClick={() =>
          onChange([
            {
              type: "keyword",
              action: "include",
              value: { keywords: ["ai"], match: "any" },
              is_active: true
            }
          ])
        }
      >
        Set filters
      </button>
    </>
  )
}))

describe("JobFormModal live summary", () => {
  type ConfirmConfig = Parameters<typeof Modal.confirm>[0]
  type ConfirmResult = ReturnType<typeof Modal.confirm>
  const createObjectUrlMock = vi.fn(() => "blob:job-form-audio-preview")
  const revokeObjectUrlMock = vi.fn()

  beforeEach(() => {
    vi.clearAllMocks()
    setViewport(1024)
    telemetryMock.trackWatchlistsPreventionTelemetry.mockResolvedValue(undefined)
    vi.spyOn(Modal, "confirm").mockImplementation((config: ConfirmConfig) => {
      config?.onOk?.()
      return {
        destroy: vi.fn(),
        update: vi.fn()
      } as ConfirmResult
    })
    servicesMock.fetchWatchlistSources.mockResolvedValue({
      items: [
        {
          id: 1,
          name: "Source One",
          url: "https://example.com/rss.xml",
          source_type: "rss",
          active: true,
          tags: ["tech"],
          created_at: "2026-01-15T00:00:00Z",
          updated_at: "2026-01-15T00:00:00Z",
          last_scraped_at: null,
          status: "healthy"
        }
      ],
      total: 1,
      page: 1,
      size: 500,
      has_more: false
    })
    servicesMock.fetchWatchlistGroups.mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      size: 500,
      has_more: false
    })
    servicesMock.fetchJobOutputTemplates.mockResolvedValue({
      items: [],
      total: 0
    })
    servicesMock.fetchWatchlistOutputPresets.mockResolvedValue({
      items: []
    })
    servicesMock.fetchWatchlistTemplates.mockResolvedValue({
      items: []
    })
    servicesMock.createWatchlistOutputPreset.mockImplementation(async (payload) => ({
      id: 44,
      name: payload.name,
      description: payload.description ?? null,
      output_prefs: payload.output_prefs,
      is_default: Boolean(payload.is_default),
      created_at: "2026-01-15T00:00:00Z",
      updated_at: "2026-01-15T00:00:00Z"
    }))
    servicesMock.updateWatchlistOutputPreset.mockImplementation(async (presetId, payload) => ({
      id: presetId,
      name: payload.name ?? "Saved preset",
      description: payload.description ?? null,
      output_prefs: payload.output_prefs ?? {},
      is_default: Boolean(payload.is_default),
      created_at: "2026-01-15T00:00:00Z",
      updated_at: "2026-01-16T00:00:00Z"
    }))
    servicesMock.applyWatchlistOutputPreset.mockResolvedValue({
      output_prefs: {}
    })
    servicesMock.deleteWatchlistOutputPreset.mockResolvedValue(undefined)
    servicesMock.previewWatchlistJob.mockResolvedValue({
      items: [],
      total: 0,
      ingestable: 0,
      filtered: 0
    })
    servicesMock.testWatchlistAudioSettings.mockResolvedValue(
      new Uint8Array([1, 2, 3, 4]).buffer
    )

    ;(URL as unknown as { createObjectURL?: (blob: Blob) => string }).createObjectURL =
      createObjectUrlMock
    ;(URL as unknown as { revokeObjectURL?: (url: string) => void }).revokeObjectURL =
      revokeObjectUrlMock
  })

  const saveCanonicalContract = async ({
    id,
    name,
    contract
  }: {
    id: number
    name: string
    contract: ReturnType<typeof buildBriefingPipelineContract>
  }) => {
    servicesMock.updateWatchlistJob.mockResolvedValueOnce({ id })
    render(
      <JobFormModal
        open
        onClose={vi.fn()}
        onSuccess={vi.fn()}
        initialValues={{
          id,
          name,
          description: null,
          scope: { sources: [1] },
          schedule_expr: "0 9 * * *",
          timezone: "UTC",
          active: true,
          output_prefs: { briefing_pipeline: contract },
          job_filters: null,
          created_at: "2026-01-15T00:00:00Z"
        }}
      />
    )

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() => {
      expect(servicesMock.updateWatchlistJob).toHaveBeenCalledTimes(1)
    })

    const [, payload] = servicesMock.updateWatchlistJob.mock.calls[0]
    return payload.output_prefs.briefing_pipeline as ReturnType<
      typeof buildBriefingPipelineContract
    >
  }

  it("sends a null schedule when clearing an existing monitor", async () => {
    servicesMock.updateWatchlistJob.mockResolvedValueOnce({ id: 91 })
    render(
      <JobFormModal
        open
        onClose={vi.fn()}
        onSuccess={vi.fn()}
        initialValues={{
          id: 91,
          name: "Feed monitor",
          description: null,
          scope: { sources: [1] },
          schedule_expr: "0 9 * * *",
          timezone: "UTC",
          active: true,
          created_at: "2026-01-15T00:00:00Z"
        }}
      />
    )
    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Schedule", { selector: ".ant-collapse-header span" }))
    fireEvent.click(screen.getByRole("button", { name: "Clear schedule" }))
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() =>
      expect(servicesMock.updateWatchlistJob).toHaveBeenCalledWith(
        91,
        expect.objectContaining({ schedule_expr: null, active: true })
      )
    )
  })

  it("uses full-width constrained drawer chrome with visible create and cancel actions", async () => {
    setViewport(420)

    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    const drawerWrapper = document.querySelector(".ant-drawer-content-wrapper") as HTMLElement | null
    expect(drawerWrapper).not.toBeNull()
    expect(drawerWrapper?.style.width).toBe("100%")
    expect(screen.getByRole("button", { name: "Cancel" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Create" })).toBeInTheDocument()
  })

  it("updates the live summary as authoring fields change", async () => {
    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
      expect(servicesMock.fetchJobOutputTemplates).toHaveBeenCalled()
    })

    expect(screen.getByTestId("job-form-summary-name")).toHaveTextContent("Untitled monitor")
    expect(screen.getByTestId("job-form-summary-scope")).toHaveTextContent("No feeds selected")
    expect(screen.getByTestId("job-form-summary-schedule")).toHaveTextContent("Not scheduled")
    expect(screen.getByTestId("job-form-summary-filters")).toHaveTextContent("No filters configured")
    expect(screen.getByTestId("job-form-summary-preview")).toHaveTextContent(
      "Save this monitor once to load sample candidates for live filter preview."
    )

    fireEvent.change(
      screen.getByPlaceholderText("e.g., Daily Tech News"),
      { target: { value: "Morning Brief" } }
    )
    fireEvent.click(screen.getByTestId("scope-setter"))
    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    const collapseHeaders = Array.from(document.querySelectorAll(".ant-collapse-header"))
    fireEvent.click(collapseHeaders[1] as Element)
    fireEvent.click(screen.getByTestId("schedule-setter"))
    fireEvent.click(collapseHeaders[2] as Element)
    fireEvent.click(screen.getByTestId("filters-setter"))

    await waitFor(() => {
      expect(screen.getByTestId("job-form-summary-name")).toHaveTextContent("Morning Brief")
      expect(screen.getByTestId("job-form-summary-scope")).toHaveTextContent("1 feed, 1 tag")
      expect(screen.getByTestId("job-form-summary-schedule")).toHaveTextContent("Daily at 09:00")
      expect(screen.getByTestId("job-form-summary-filters")).toHaveTextContent("1 filters configured")
      expect(screen.getByTestId("job-form-summary-scope-lines")).toHaveTextContent("Source One")
      expect(screen.getByTestId("job-form-summary-scope-lines")).toHaveTextContent("tech")
    })
  })

  it("shows localized remediation for structured watchlists validation errors", async () => {
    const messageErrorSpy = vi
      .spyOn(message, "error")
      .mockImplementation(() => mockMessageHandle())
    servicesMock.createWatchlistJob.mockRejectedValueOnce(
      Object.assign(new Error("Request failed"), {
        status: 422,
        details: {
          detail: {
            code: "watchlists_validation_error",
            rule: "schedule_too_frequent",
            message_key: "watchlists:jobs.form.scheduleTooFrequent",
            message: "Schedule is too frequent. Minimum interval is every 5 minutes.",
            remediation_key: "watchlists:schedule.tooFrequentRemediation",
            remediation: "Increase schedule interval to meet the minimum cadence.",
            meta: {
              minimum_minutes: 7
            }
          }
        }
      })
    )

    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.change(screen.getByPlaceholderText("e.g., Daily Tech News"), {
      target: { value: "Morning Brief" }
    })
    fireEvent.click(screen.getByTestId("scope-setter"))
    fireEvent.click(screen.getByRole("button", { name: "Create" }))

    await waitFor(() => {
      expect(servicesMock.createWatchlistJob).toHaveBeenCalledTimes(1)
      expect(messageErrorSpy).toHaveBeenCalled()
    })

    const renderedError = String(messageErrorSpy.mock.calls.at(-1)?.[0] || "")
    expect(renderedError).toContain("every 7 minutes")
    expect(renderedError).toContain("Increase schedule interval to meet the minimum cadence.")
    expect(telemetryMock.trackWatchlistsPreventionTelemetry).toHaveBeenCalledWith(
      expect.objectContaining({
        type: "watchlists_validation_blocked",
        surface: "job_form",
        rule: "schedule_too_frequent"
      })
    )

    messageErrorSpy.mockRestore()
  })

  it("shows mapped remediation copy for non-validation save failures", async () => {
    const messageErrorSpy = vi
      .spyOn(message, "error")
      .mockImplementation(() => mockMessageHandle())

    servicesMock.createWatchlistJob.mockRejectedValueOnce(
      Object.assign(new Error("upstream unavailable"), {
        status: 503
      })
    )

    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.change(screen.getByPlaceholderText("e.g., Daily Tech News"), {
      target: { value: "Morning Brief" }
    })
    fireEvent.click(screen.getByTestId("scope-setter"))
    fireEvent.click(screen.getByRole("button", { name: "Create" }))

    await waitFor(() => {
      expect(servicesMock.createWatchlistJob).toHaveBeenCalledTimes(1)
      expect(messageErrorSpy).toHaveBeenCalled()
    })

    const renderedError = String(messageErrorSpy.mock.calls.at(-1)?.[0] || "")
    expect(renderedError).toContain("Could not save monitor.")
    expect(renderedError).toContain("Retry in a moment")

    messageErrorSpy.mockRestore()
  })

  it("includes audio defaults in create payload when audio briefing is enabled", async () => {
    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.change(screen.getByPlaceholderText("e.g., Daily Tech News"), {
      target: { value: "Audio Morning Brief" }
    })
    fireEvent.click(screen.getByTestId("scope-setter"))
    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.click(screen.getByTestId("job-form-audio-enabled-switch"))
    fireEvent.click(screen.getByRole("button", { name: "Create" }))

    await waitFor(() => {
      expect(servicesMock.createWatchlistJob).toHaveBeenCalledTimes(1)
    })

    const payload = servicesMock.createWatchlistJob.mock.calls[0][0]
    expect(payload.output_prefs.briefing_pipeline.audio).toEqual(
      expect.objectContaining({
        enabled: true,
        voice: "alloy",
        target_minutes: 8
      })
    )
    expect(payload.output_prefs.briefing_pipeline.audio).not.toHaveProperty("speed")
  }, 15_000)

  it("saves the same canonical contract as the shared builder for equivalent intent", async () => {
    const expectedContract = buildBriefingPipelineContract({
      monitorName: "Canonical parity monitor",
      scope: { sources: [1] },
      active: true,
      scheduleExpr: "0 9 * * *",
      timezone: "UTC",
      templateName: "briefing_markdown",
      templateFormat: "md",
      audioEnabled: true,
      audioVoice: "alloy",
      targetAudioMinutes: 8,
      emailEnabled: true,
      emailRecipients: ["ops@example.com"]
    })
    const savedContract = await saveCanonicalContract({
      id: 90,
      name: "Canonical parity monitor",
      contract: expectedContract
    })

    expect(savedContract).toEqual(expectedContract)
  }, 15_000)

  it("preserves explicitly configured canonical extension fields on save", async () => {
    const baseContract = buildBriefingPipelineContract({
      monitorName: "Extended canonical monitor",
      scope: { sources: [1] },
      active: true,
      scheduleExpr: "0 9 * * *",
      timezone: "UTC",
      templateName: "briefing_markdown",
      templateFormat: "html",
      audioEnabled: true,
      audioVoice: "nova",
      targetAudioMinutes: 12,
      emailEnabled: true,
      emailRecipients: ["ops@example.com"]
    })
    const extendedContract = {
      ...baseContract,
      audio: { ...baseContract.audio, speed: 1.25 },
      delivery: {
        ...baseContract.delivery,
        email: {
          ...baseContract.delivery.email,
          attach_file: false,
          body_format: "html"
        }
      }
    } as unknown as typeof baseContract
    const savedContract = await saveCanonicalContract({
      id: 92,
      name: "Extended canonical monitor",
      contract: extendedContract
    })

    expect(savedContract).toEqual(extendedContract)
  }, 15_000)

  it.each([
    {
      label: "sportscast briefing without show notes",
      programFormat: "sportscast",
      outcomeNoun: "briefing",
      showNotes: false
    },
    {
      label: "concise briefing with show notes",
      programFormat: "concise_briefing",
      outcomeNoun: "briefing",
      showNotes: true
    }
  ] as const)("retains hidden canonical intent when saving a $label", async ({
    programFormat,
    outcomeNoun,
    showNotes
  }) => {
    const preservedContract = buildBriefingPipelineContract({
      monitorName: "Hidden intent monitor",
      scope: { sources: [1] },
      active: true,
      scheduleExpr: "0 9 * * *",
      timezone: "UTC",
      templateName: "briefing_markdown",
      templateFormat: "md",
      programFormat,
      outcomeNoun,
      showNotes,
      audioEnabled: false
    })
    const savedContract = await saveCanonicalContract({
      id: 91,
      name: "Hidden intent monitor",
      contract: preservedContract
    })

    expect(savedContract.editorial).toMatchObject({
      program_format: programFormat,
      outcome_noun: outcomeNoun
    })
    expect(savedContract.text.show_notes).toBe(showNotes)
  }, 15_000)

  it("keeps Reports required separately from optional delivery and audio", async () => {
    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.change(screen.getByPlaceholderText("e.g., Daily Tech News"), {
      target: { value: "Scheduled Audio Brief" }
    })
    fireEvent.click(screen.getByTestId("scope-setter"))
    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    const collapseHeaders = Array.from(document.querySelectorAll(".ant-collapse-header"))
    fireEvent.click(collapseHeaders[1] as Element)
    fireEvent.click(screen.getByTestId("schedule-setter"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.click(screen.getByTestId("job-form-audio-enabled-switch"))

    expect(screen.getByTestId("job-form-summary-output")).toHaveTextContent(
      "Save a text report after each scheduled run"
    )
    expect(screen.getByTestId("job-form-summary-delivery")).toHaveTextContent(
      "Reports (required)"
    )
    expect(screen.getByTestId("job-form-summary-audio")).toHaveTextContent(
      "Audio briefing targeting 8 minutes"
    )

    fireEvent.click(screen.getByRole("button", { name: "Create" }))

    await waitFor(() => {
      expect(servicesMock.createWatchlistJob).toHaveBeenCalledTimes(1)
    })

    const payload = servicesMock.createWatchlistJob.mock.calls[0][0]
    expect(payload.output_prefs).toEqual(
      expect.objectContaining({
        briefing_pipeline: expect.objectContaining({
          text: expect.objectContaining({ enabled: true }),
          audio: expect.objectContaining({ enabled: true }),
          delivery: expect.objectContaining({ reports: { enabled: true } })
        })
      })
    )
    expect(payload.output_prefs).not.toHaveProperty("auto_output")
  }, 15_000)

  it("names report, delivery, and audio switches with their consequences", async () => {
    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
    })
    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))

    expect(screen.getByRole("switch", { name: "Reports storage" }))
      .toHaveAttribute("aria-describedby", "job-form-report-output-description")
    expect(screen.getByRole("switch", { name: "Email delivery" }))
      .toHaveAttribute("aria-describedby", "job-form-email-delivery-description")
    expect(screen.getByRole("switch", { name: "Attach output file" })).toBeInTheDocument()
    expect(screen.getByRole("switch", { name: "Chatbook delivery" }))
      .toHaveAttribute("aria-describedby", "job-form-chatbook-delivery-description")
    expect(screen.getByRole("switch", { name: "Audio briefing" }))
      .toHaveAttribute("aria-describedby", "job-form-audio-description")
  }, 15_000)

  it("keeps required scheduled reports enabled in the canonical contract", async () => {
    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.change(screen.getByPlaceholderText("e.g., Daily Tech News"), {
      target: { value: "Scheduled Audio Brief" }
    })
    fireEvent.click(screen.getByTestId("scope-setter"))
    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    const collapseHeaders = Array.from(document.querySelectorAll(".ant-collapse-header"))
    fireEvent.click(collapseHeaders[1] as Element)
    fireEvent.click(screen.getByTestId("schedule-setter"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    expect(screen.getByTestId("job-form-create-scheduled-output-switch")).toBeDisabled()
    fireEvent.click(screen.getByTestId("job-form-audio-enabled-switch"))

    expect(screen.getByTestId("job-form-summary-output")).toHaveTextContent(
      "Save a text report after each scheduled run"
    )

    fireEvent.click(screen.getByRole("button", { name: "Create" }))

    await waitFor(() => {
      expect(servicesMock.createWatchlistJob).toHaveBeenCalledTimes(1)
    })

    expect(servicesMock.createWatchlistJob).toHaveBeenCalledWith(
      expect.objectContaining({
        output_prefs: expect.objectContaining({
          briefing_pipeline: expect.objectContaining({
            text: expect.objectContaining({
              enabled: true,
              type: "briefing_markdown"
            }),
            audio: expect.objectContaining({ enabled: true }),
            delivery: expect.objectContaining({ reports: { enabled: true } })
          })
        })
      })
    )
  }, 15_000)

  it("saves the current output, delivery, and audio setup as a server-backed preset", async () => {
    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistOutputPresets).toHaveBeenCalled()
    })

    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.click(screen.getByTestId("job-form-audio-enabled-switch"))
    fireEvent.change(screen.getByTestId("job-form-output-preset-name-input"), {
      target: { value: "Narrated newsletter" }
    })
    fireEvent.click(screen.getByTestId("job-form-output-preset-save-button"))

    await waitFor(() => {
      expect(servicesMock.createWatchlistOutputPreset).toHaveBeenCalledTimes(1)
    })

    const presetPayload = servicesMock.createWatchlistOutputPreset.mock.calls[0][0]
    expect(presetPayload).toEqual(
      expect.objectContaining({
        name: "Narrated newsletter",
        output_prefs: expect.objectContaining({
          briefing_pipeline: expect.objectContaining({
            audio: expect.objectContaining({
              enabled: true,
              voice: "alloy",
              target_minutes: 8
            })
          })
        })
      })
    )
    expect(presetPayload.output_prefs.briefing_pipeline.audio).not.toHaveProperty("speed")
  }, 15_000)

  it("applies server-backed presets without losing unknown output prefs on save", async () => {
    servicesMock.fetchWatchlistOutputPresets.mockResolvedValueOnce({
      items: [
        {
          id: 12,
          name: "Podcast preset",
          description: "Narrated digest",
          output_prefs: {
            template: { default_name: "podcast_script", default_format: "md" },
            generate_audio: true,
            audio_voice: "nova"
          },
          is_default: false,
          created_at: "2026-01-15T00:00:00Z",
          updated_at: "2026-01-15T00:00:00Z"
        }
      ]
    })
    servicesMock.applyWatchlistOutputPreset.mockResolvedValueOnce({
      output_prefs: {
        template: {
          default_name: "podcast_script",
          default_format: "md",
          experimental_renderer: "keep"
        },
        deliveries: {
          email: { enabled: true, recipients: ["ops@example.com"] },
          webhook: { url: "https://hooks.example.com/watchlists" }
        },
        generate_audio: true,
        audio_voice: "nova",
        raw_advanced: { preserve: true }
      }
    })
    servicesMock.updateWatchlistJob.mockResolvedValueOnce({ id: 78 })

    render(
      <JobFormModal
        open
        onClose={vi.fn()}
        onSuccess={vi.fn()}
        initialValues={{
          id: 78,
          name: "Existing raw prefs monitor",
          description: "existing",
          scope: { sources: [1] },
          schedule_expr: "0 9 * * *",
          timezone: "UTC",
          active: true,
          output_prefs: {
            template: { default_name: "old", experimental_renderer: "keep" },
            deliveries: {
              webhook: { url: "https://hooks.example.com/watchlists" }
            },
            raw_advanced: { preserve: true }
          },
          job_filters: null,
          created_at: "2026-01-15T00:00:00Z"
        }}
      />
    )

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistOutputPresets).toHaveBeenCalled()
    })

    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.mouseDown(screen.getByTestId("job-form-output-preset-select"))
    fireEvent.click(await screen.findByText("Podcast preset"))
    fireEvent.click(screen.getByTestId("job-form-output-preset-apply-button"))

    await waitFor(() => {
      expect(servicesMock.applyWatchlistOutputPreset).toHaveBeenCalledWith(12, {
        base_output_prefs: expect.objectContaining({
          raw_advanced: { preserve: true }
        })
      })
    })

    fireEvent.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() => {
      expect(servicesMock.updateWatchlistJob).toHaveBeenCalledTimes(1)
    })

    const [, payload] = servicesMock.updateWatchlistJob.mock.calls[0]
    expect(payload.output_prefs).toEqual(
      expect.objectContaining({
        briefing_pipeline: expect.objectContaining({
          text: expect.objectContaining({
            template_name: "podcast_script",
            format: "md",
            experimental_renderer: "keep"
          }),
          delivery: expect.objectContaining({
            reports: { enabled: true },
            email: expect.objectContaining({
              enabled: true,
              recipients: ["ops@example.com"]
            }),
            webhook: { url: "https://hooks.example.com/watchlists" }
          }),
          audio: expect.objectContaining({ enabled: true, voice: "nova" })
        }),
        raw_advanced: { preserve: true }
      })
    )
  }, 15_000)

  it("loads legacy briefing preferences and saves one canonical contract", async () => {
    servicesMock.updateWatchlistJob.mockResolvedValueOnce({ id: 79 })

    render(
      <JobFormModal
        open
        onClose={vi.fn()}
        onSuccess={vi.fn()}
        initialValues={{
          id: 79,
          name: "Legacy audio monitor",
          description: "existing",
          scope: { sources: [1] },
          schedule_expr: "0 9 * * *",
          timezone: "America/Los_Angeles",
          active: true,
          output_prefs: {
            auto_output: {
              enabled: true,
              type: "briefing_markdown",
              template_name: "briefing_markdown"
            },
            generate_audio: true,
            audio_voice: "nova",
            target_audio_minutes: 12,
            custom_future_key: { keep: true }
          },
          job_filters: null,
          created_at: "2026-01-15T00:00:00Z"
        }}
      />
    )

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() => {
      expect(servicesMock.updateWatchlistJob).toHaveBeenCalledTimes(1)
    })

    const [, payload] = servicesMock.updateWatchlistJob.mock.calls[0]
    expect(payload.output_prefs).toMatchObject({
      custom_future_key: { keep: true },
      briefing_pipeline: {
        version: 1,
        text: { enabled: true, template_name: "briefing_markdown" },
        audio: { enabled: true, voice: "nova", target_minutes: 12 },
        delivery: { reports: { enabled: true } },
        test: { external_delivery: false, audio_sample_seconds: 60 }
      }
    })
    expect(payload.output_prefs).not.toHaveProperty("auto_output")
    expect(payload.output_prefs).not.toHaveProperty("generate_audio")
    expect(payload.output_prefs).not.toHaveProperty("audio_voice")
    expect(payload.output_prefs).not.toHaveProperty("target_audio_minutes")
  }, 15_000)

  it("updates and deletes selected server-backed output presets", async () => {
    const preset = {
      id: 34,
      name: "Reusable newsletter",
      description: null,
      output_prefs: { template: { default_name: "newsletter_html" } },
      is_default: false,
      created_at: "2026-01-15T00:00:00Z",
      updated_at: "2026-01-15T00:00:00Z"
    }
    servicesMock.fetchWatchlistOutputPresets
      .mockResolvedValueOnce({ items: [preset] })
      .mockResolvedValueOnce({ items: [preset] })

    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistOutputPresets).toHaveBeenCalled()
    })

    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.mouseDown(screen.getByTestId("job-form-output-preset-select"))
    fireEvent.click(await screen.findByText("Reusable newsletter"))
    fireEvent.click(screen.getByTestId("job-form-audio-enabled-switch"))
    fireEvent.click(screen.getByTestId("job-form-output-preset-update-button"))

    await waitFor(() => {
      expect(servicesMock.updateWatchlistOutputPreset).toHaveBeenCalledTimes(1)
    })

    expect(servicesMock.updateWatchlistOutputPreset).toHaveBeenCalledWith(
      34,
      expect.objectContaining({
        name: "Reusable newsletter",
        output_prefs: expect.objectContaining({
          briefing_pipeline: expect.objectContaining({
            audio: expect.objectContaining({ enabled: true })
          })
        })
      })
    )

    vi.mocked(Modal.confirm).mockClear()
    await waitFor(() => expect(screen.getByTestId("job-form-output-preset-delete-button")).toBeEnabled())
    fireEvent.click(screen.getByTestId("job-form-output-preset-delete-button"))
    expect(Modal.confirm).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "Delete output preset?"
      })
    )
    await waitFor(() => {
      expect(servicesMock.deleteWatchlistOutputPreset).toHaveBeenCalledWith(34)
    })
  }, 15_000)

  it("reviews template lookup and changes the saved include policy without dropping rules", async () => {
    const filters = [{ type: "keyword" as const, action: "include" as const, value: { keywords: ["ai"] } }]
    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} initialValues={{
      id: 78,
      name: "Policy test",
      scope: { sources: [1] },
      schedule_expr: "0 9 * * *",
      timezone: "UTC",
      active: true,
      job_filters: { filters, require_include: false },
      created_at: "2026-01-15T00:00:00Z"
    }} />)
    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByRole("button", { name: /Filters/ }))
    const policy = screen.getByRole("button", { name: "Require include match" })
    expect(policy).toHaveAttribute("aria-pressed", "false")
    fireEvent.click(policy)
    fireEvent.click(screen.getByText("Output & Delivery"))
    expect(screen.getByText(/Scheduled reports load the template by name/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(servicesMock.updateWatchlistJob).toHaveBeenCalledWith(
      78, expect.objectContaining({ job_filters: { filters, require_include: true } })
    ))
  })

  it("normalizes legacy scheduled reports to required canonical text", async () => {
    servicesMock.updateWatchlistJob.mockResolvedValueOnce({ id: 78 })

    render(
      <JobFormModal
        open
        onClose={vi.fn()}
        onSuccess={vi.fn()}
        initialValues={{
          id: 78,
          name: "Existing scheduled reports monitor",
          description: "existing",
          scope: { sources: [1] },
          schedule_expr: "0 9 * * *",
          timezone: "UTC",
          active: true,
          output_prefs: {
            template: { default_name: "briefing_markdown" },
            auto_output: {
              enabled: true,
              type: "briefing_markdown",
              template_name: "briefing_markdown"
            }
          },
          job_filters: null,
          created_at: "2026-01-15T00:00:00Z"
        }}
      />
    )

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.click(screen.getByText("Output & Delivery"))
    const scheduledReportsSwitch = screen.getByTestId("job-form-create-scheduled-output-switch")
    expect(scheduledReportsSwitch).toHaveAttribute("aria-checked", "true")
    expect(scheduledReportsSwitch).toBeDisabled()

    fireEvent.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() => {
      expect(servicesMock.updateWatchlistJob).toHaveBeenCalledTimes(1)
    })

    const [, payload] = servicesMock.updateWatchlistJob.mock.calls[0]
    expect(payload.output_prefs).toEqual(
      expect.objectContaining({
        briefing_pipeline: expect.objectContaining({
          text: expect.objectContaining({
            enabled: true,
            type: "briefing_markdown",
            template_name: "briefing_markdown"
          }),
          delivery: expect.objectContaining({ reports: { enabled: true } })
        })
      })
    )
    expect(payload.output_prefs).not.toHaveProperty("auto_output")
  }, 15_000)

  it("shows practical audio setup guidance in monitor form", async () => {
    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))

    expect(screen.getByTestId("job-form-audio-practical-hint")).toHaveTextContent(
      "Practical default: Alloy voice at 1.0 speed and 8-minute target, then tune after your first run."
    )
  })

  it("tests audio settings and renders a playable sample when generation succeeds", async () => {
    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.click(screen.getByTestId("job-form-audio-enabled-switch"))
    fireEvent.click(screen.getByTestId("job-form-audio-test-button"))

    await waitFor(() => {
      expect(servicesMock.testWatchlistAudioSettings).toHaveBeenCalledWith(
        expect.objectContaining({
          voice: "alloy",
          speed: 1,
          response_format: "mp3"
        })
      )
    })

    expect(await screen.findByTestId("job-form-audio-test-player")).toBeInTheDocument()
    expect(screen.getByTestId("job-form-audio-test-success")).toHaveTextContent(
      "Sample ready. Listen before saving."
    )
  })

  it("shows loading feedback while an audio sample is being generated", async () => {
    let resolveAudioSample: ((value: ArrayBuffer) => void) | undefined
    servicesMock.testWatchlistAudioSettings.mockReturnValueOnce(
      new Promise<ArrayBuffer>((resolve) => {
        resolveAudioSample = resolve
      })
    )

    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.click(screen.getByTestId("job-form-audio-enabled-switch"))

    const testButton = screen.getByTestId("job-form-audio-test-button")
    fireEvent.click(testButton)

    expect(testButton).toBeDisabled()
    expect(screen.getByTestId("job-form-audio-test-loading")).toHaveTextContent(
      "Generating sample audio..."
    )

    resolveAudioSample?.(new Uint8Array([9, 8, 7, 6]).buffer)

    await waitFor(() => {
      expect(screen.getByTestId("job-form-audio-test-player")).toBeInTheDocument()
    })
  })

  it("shows an inline error when audio sample generation fails", async () => {
    servicesMock.testWatchlistAudioSettings.mockRejectedValueOnce(
      Object.assign(new Error("audio backend unavailable"), { status: 503 })
    )

    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.click(screen.getByTestId("job-form-audio-enabled-switch"))
    fireEvent.click(screen.getByTestId("job-form-audio-test-button"))

    await waitFor(() => {
      expect(screen.getByTestId("job-form-audio-test-error")).toHaveTextContent(
        "Could not generate audio sample"
      )
    })
    expect(screen.queryByTestId("job-form-audio-test-player")).not.toBeInTheDocument()
  })

  it("blocks audio sample tests when advanced background URI is invalid", async () => {
    const messageErrorSpy = vi
      .spyOn(message, "error")
      .mockImplementation(() => mockMessageHandle())

    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.click(screen.getByTestId("job-form-audio-enabled-switch"))
    fireEvent.click(screen.getByRole("button", { name: "Show advanced audio options" }))
    fireEvent.change(screen.getByPlaceholderText("file:///path/to/bed.mp3"), {
      target: { value: "not-a-valid-uri" }
    })
    fireEvent.click(screen.getByTestId("job-form-audio-test-button"))

    await waitFor(() => {
      expect(messageErrorSpy).toHaveBeenCalledWith(
        "Background track must start with https://, http://, or file://."
      )
    })
    expect(servicesMock.testWatchlistAudioSettings).not.toHaveBeenCalled()

    messageErrorSpy.mockRestore()
  }, 15_000)

  it("guides basic mode through scope, inline optional filters, and optional manual schedule before review step", async () => {
    const messageErrorSpy = vi
      .spyOn(message, "error")
      .mockImplementation(() => mockMessageHandle())

    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    expect(screen.getByTestId("job-form-basic-stepper")).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("job-form-basic-next"))

    expect(messageErrorSpy).toHaveBeenCalledWith(
      "Please select at least one feed, group, or tag"
    )

    // Inline optional filters disclosure is available directly inside Basic mode
    expect(screen.queryByTestId("job-form-basic-filters-panel")).not.toBeInTheDocument()
    fireEvent.click(screen.getByTestId("job-form-basic-filters-toggle"))
    expect(screen.getByTestId("job-form-basic-filters-panel")).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("filters-setter"))

    fireEvent.click(screen.getByTestId("scope-setter"))
    fireEvent.click(screen.getByTestId("job-form-basic-next"))
    expect(screen.getByTestId("job-form-basic-step-schedule")).toBeInTheDocument()

    // Manual-only (unscheduled) monitors can advance past Schedule without being blocked
    fireEvent.click(screen.getByTestId("job-form-basic-next"))
    fireEvent.click(screen.getByTestId("job-form-basic-next"))

    expect(screen.getByTestId("job-form-basic-review")).toBeInTheDocument()
    expect(screen.getByTestId("job-form-basic-review")).toHaveTextContent("1 feed, 1 tag")
    expect(screen.getByTestId("job-form-basic-review")).toHaveTextContent("Not scheduled")

    messageErrorSpy.mockRestore()
  })

  it("blocks submit with actionable guidance when schedule is too frequent", async () => {
    const messageErrorSpy = vi
      .spyOn(message, "error")
      .mockImplementation(() => mockMessageHandle())

    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.change(screen.getByPlaceholderText("e.g., Daily Tech News"), {
      target: { value: "Too Frequent Monitor" }
    })
    fireEvent.click(screen.getByTestId("scope-setter"))
    fireEvent.click(screen.getByTestId("job-form-basic-next"))
    fireEvent.click(screen.getByTestId("schedule-setter-too-frequent"))
    fireEvent.click(screen.getByRole("button", { name: "Create" }))

    await waitFor(() => {
      expect(messageErrorSpy).toHaveBeenCalledWith(
        "Schedule is too frequent. Minimum interval is every 5 minutes."
      )
    })
    expect(servicesMock.createWatchlistJob).not.toHaveBeenCalled()
    expect(telemetryMock.trackWatchlistsPreventionTelemetry).toHaveBeenCalledWith(
      expect.objectContaining({
        type: "watchlists_validation_blocked",
        surface: "job_form",
        rule: "schedule_too_frequent"
      })
    )

    messageErrorSpy.mockRestore()
  })

  it("blocks submit when editing with invalid email recipients", async () => {
    const messageErrorSpy = vi
      .spyOn(message, "error")
      .mockImplementation(() => mockMessageHandle())

    render(
      <JobFormModal
        open
        onClose={vi.fn()}
        onSuccess={vi.fn()}
        initialValues={{
          id: 88,
          name: "Invalid Email Monitor",
          description: "existing",
          scope: { sources: [1] },
          schedule_expr: "0 9 * * *",
          timezone: "UTC",
          active: true,
          output_prefs: {
            deliveries: {
              email: {
                enabled: true,
                recipients: ["invalid-email"]
              }
            }
          },
          job_filters: null,
          created_at: "2026-01-15T00:00:00Z"
        }}
      />
    )

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() => {
      expect(messageErrorSpy).toHaveBeenCalledWith(
        "Fix invalid email recipients before saving."
      )
    })
    expect(servicesMock.updateWatchlistJob).not.toHaveBeenCalled()
    expect(telemetryMock.trackWatchlistsPreventionTelemetry).toHaveBeenCalledWith(
      expect.objectContaining({
        type: "watchlists_validation_blocked",
        surface: "job_form",
        rule: "invalid_email_recipients"
      })
    )

    messageErrorSpy.mockRestore()
  })

  it("hydrates audio preferences for edits and clears audio fields when disabled", async () => {
    servicesMock.updateWatchlistJob.mockResolvedValueOnce({
      id: 77
    })

    render(
      <JobFormModal
        open
        onClose={vi.fn()}
        onSuccess={vi.fn()}
        initialValues={{
          id: 77,
          name: "Existing audio monitor",
          description: "existing",
          scope: { sources: [1] },
          schedule_expr: "0 9 * * *",
          timezone: "UTC",
          active: true,
          output_prefs: {
            template: { default_name: "briefing_markdown" },
            generate_audio: true,
            audio_voice: "nova",
            audio_speed: 1.25,
            target_audio_minutes: 12
          },
          job_filters: null,
          created_at: "2026-01-15T00:00:00Z"
        }}
      />
    )

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
      expect(servicesMock.previewWatchlistJob).toHaveBeenCalledWith(77, {
        limit: 60,
        per_source: 12
      }, expect.any(AbortSignal))
    })

    fireEvent.click(screen.getByText("Output & Delivery"))

    const audioSwitch = screen.getByTestId("job-form-audio-enabled-switch")
    expect(audioSwitch).toHaveAttribute("aria-checked", "true")
    expect(screen.getByTestId("audio-provider-notice")).toHaveAttribute(
      "data-preserve-context",
      "true"
    )
    expect(screen.getByDisplayValue("1.25")).toBeInTheDocument()
    expect(screen.getByDisplayValue("12")).toBeInTheDocument()
    fireEvent.click(audioSwitch)

    fireEvent.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() => {
      expect(servicesMock.updateWatchlistJob).toHaveBeenCalledTimes(1)
    })

    const [, payload] = servicesMock.updateWatchlistJob.mock.calls[0]
    expect(payload.output_prefs).toEqual(
      expect.objectContaining({
        briefing_pipeline: expect.objectContaining({
          text: expect.objectContaining({ template_name: "briefing_markdown" }),
          audio: expect.objectContaining({ enabled: false })
        })
      })
    )
    expect(payload.output_prefs.briefing_pipeline.audio).not.toHaveProperty("voice")
    expect(payload.output_prefs.briefing_pipeline.audio).not.toHaveProperty("speed")
    expect(payload.output_prefs.briefing_pipeline.audio).not.toHaveProperty("target_minutes")
  })

  it("persists advanced audio settings when provided", async () => {
    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.change(screen.getByPlaceholderText("e.g., Daily Tech News"), {
      target: { value: "Advanced Audio Brief" }
    })
    fireEvent.click(screen.getByTestId("scope-setter"))
    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.click(screen.getByTestId("job-form-audio-enabled-switch"))
    fireEvent.click(screen.getByRole("button", { name: "Show advanced audio options" }))
    fireEvent.change(screen.getByPlaceholderText("file:///path/to/bed.mp3"), {
      target: { value: "file:///tmp/news-bed.mp3" }
    })
    fireEvent.change(
      screen.getByPlaceholderText('{ "HOST": "af_heart", "REPORTER": "am_adam" }'),
      { target: { value: '{ "HOST": "af_heart", "REPORTER": "am_adam" }' } }
    )

    fireEvent.click(screen.getByRole("button", { name: "Create" }))

    await waitFor(() => {
      expect(servicesMock.createWatchlistJob).toHaveBeenCalledTimes(1)
    })

    expect(servicesMock.createWatchlistJob).toHaveBeenCalledWith(
      expect.objectContaining({
        output_prefs: expect.objectContaining({
          briefing_pipeline: expect.objectContaining({
            audio: expect.objectContaining({
              enabled: true,
              background_audio_uri: "file:///tmp/news-bed.mp3",
              voice_map: {
                HOST: "af_heart",
                REPORTER: "am_adam"
              }
            })
          })
        })
      })
    )
  }, 10000)

  it("blocks save when advanced audio voice map JSON is invalid", async () => {
    const messageErrorSpy = vi
      .spyOn(message, "error")
      .mockImplementation(() => mockMessageHandle())

    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.change(screen.getByPlaceholderText("e.g., Daily Tech News"), {
      target: { value: "Invalid Audio Map" }
    })
    fireEvent.click(screen.getByTestId("scope-setter"))
    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.click(screen.getByTestId("job-form-audio-enabled-switch"))
    fireEvent.click(screen.getByRole("button", { name: "Show advanced audio options" }))
    fireEvent.change(
      screen.getByPlaceholderText('{ "HOST": "af_heart", "REPORTER": "am_adam" }'),
      { target: { value: "{invalid json}" } }
    )

    fireEvent.click(screen.getByRole("button", { name: "Create" }))

    await waitFor(() => {
      expect(messageErrorSpy).toHaveBeenCalledWith(
        "Voice map must be valid JSON with marker-to-voice string pairs."
      )
    })
    expect(servicesMock.createWatchlistJob).not.toHaveBeenCalled()

    messageErrorSpy.mockRestore()
  }, 10000)

  it("blocks save when advanced audio background URI is invalid", async () => {
    const messageErrorSpy = vi
      .spyOn(message, "error")
      .mockImplementation(() => mockMessageHandle())

    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.change(screen.getByPlaceholderText("e.g., Daily Tech News"), {
      target: { value: "Invalid Audio URI" }
    })
    fireEvent.click(screen.getByTestId("scope-setter"))
    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.click(screen.getByTestId("job-form-audio-enabled-switch"))
    fireEvent.click(screen.getByRole("button", { name: "Show advanced audio options" }))
    fireEvent.change(screen.getByPlaceholderText("file:///path/to/bed.mp3"), {
      target: { value: "background-track" }
    })

    fireEvent.click(screen.getByRole("button", { name: "Create" }))

    await waitFor(() => {
      expect(messageErrorSpy).toHaveBeenCalledWith(
        "Background track must start with https://, http://, or file://."
      )
    })
    expect(servicesMock.createWatchlistJob).not.toHaveBeenCalled()

    messageErrorSpy.mockRestore()
  }, 10000)

  it("preserves advanced settings when switching back to basic mode", async () => {
    const messageInfoSpy = vi
      .spyOn(message, "info")
      .mockImplementation(() => mockMessageHandle())

    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.change(screen.getByPlaceholderText("e.g., Daily Tech News"), {
      target: { value: "Mode Preservation Monitor" }
    })
    fireEvent.click(screen.getByTestId("scope-setter"))
    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.change(screen.getByPlaceholderText("Defaults to output title"), {
      target: { value: "Ops Digest" }
    })
    fireEvent.click(screen.getByTestId("job-form-mode-basic"))
    fireEvent.click(screen.getByRole("button", { name: "Create" }))

    await waitFor(() => {
      expect(servicesMock.createWatchlistJob).toHaveBeenCalledTimes(1)
    })
    expect(messageInfoSpy).toHaveBeenCalledWith(
      "Advanced settings are preserved and will still apply, but they are hidden in Basic mode."
    )
    expect(servicesMock.createWatchlistJob).toHaveBeenCalledWith(
      expect.objectContaining({
        output_prefs: expect.objectContaining({
          briefing_pipeline: expect.objectContaining({
            delivery: expect.objectContaining({
              email: expect.objectContaining({
                subject: "Ops Digest"
              })
            })
          })
        })
      })
    )

    messageInfoSpy.mockRestore()
  })

  it("shows confidence risks until required setup is complete", async () => {
    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    expect(screen.getByTestId("job-form-confidence-panel")).toBeInTheDocument()
    expect(screen.getByTestId("job-form-confidence-status")).toHaveTextContent("Needs attention")
    expect(screen.getByTestId("job-form-confidence-risk-scope")).toHaveTextContent(
      "Select at least one feed, group, or tag."
    )

    fireEvent.change(screen.getByPlaceholderText("e.g., Daily Tech News"), {
      target: { value: "Confidence Monitor" }
    })
    fireEvent.click(screen.getByTestId("scope-setter"))

    await waitFor(() => {
      expect(screen.getByTestId("job-form-confidence-status")).toHaveTextContent("Ready to save")
    })
    expect(screen.queryByTestId("job-form-confidence-risk-scope")).not.toBeInTheDocument()
  })

  it("flags preserved hidden advanced settings as confidence risk in basic mode", async () => {
    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.change(screen.getByPlaceholderText("e.g., Daily Tech News"), {
      target: { value: "Hidden Advanced Confidence Monitor" }
    })
    fireEvent.click(screen.getByTestId("scope-setter"))
    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.change(screen.getByPlaceholderText("Defaults to output title"), {
      target: { value: "Ops Digest" }
    })
    fireEvent.click(screen.getByTestId("job-form-mode-basic"))

    expect(screen.getByTestId("job-form-confidence-risk-hidden-advanced")).toHaveTextContent(
      "Advanced settings are preserved and hidden in Basic mode."
    )
  })

  it("surfaces delivery and hidden-advanced consequences in live summary", async () => {
    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    expect(screen.getByTestId("job-form-summary-delivery")).toHaveTextContent("Reports (required)")
    expect(screen.getByTestId("job-form-summary-audio")).toHaveTextContent("Text report only")

    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.click(screen.getByTestId("job-form-audio-enabled-switch"))
    fireEvent.change(screen.getByPlaceholderText("Defaults to output title"), {
      target: { value: "Ops Digest" }
    })

    expect(screen.getByTestId("job-form-summary-audio")).toHaveTextContent(
      "Audio briefing targeting 8 minutes (alloy)"
    )
    fireEvent.click(screen.getByTestId("job-form-mode-basic"))

    expect(screen.getByTestId("job-form-summary-hidden-advanced")).toHaveTextContent(
      "Advanced settings are active and hidden in Basic mode."
    )
  })

  it("requires explicit confirmation for recurring delivery settings", async () => {
    const confirmSpy = vi.spyOn(Modal, "confirm").mockImplementationOnce((config: ConfirmConfig) => {
      config?.onCancel?.()
      return {
        destroy: vi.fn(),
        update: vi.fn()
      } as ConfirmResult
    })

    render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    fireEvent.change(screen.getByPlaceholderText("e.g., Daily Tech News"), {
      target: { value: "Recurring Delivery Confirmation" }
    })
    fireEvent.click(screen.getByTestId("scope-setter"))
    fireEvent.click(screen.getByTestId("job-form-mode-advanced"))
    fireEvent.click(screen.getByText("Output & Delivery"))
    fireEvent.click(screen.getByTestId("job-form-audio-enabled-switch"))
    fireEvent.click(screen.getByRole("button", { name: "Create" }))

    await waitFor(() => {
      expect(confirmSpy).toHaveBeenCalledTimes(1)
    })
    const confirmConfig = confirmSpy.mock.calls[0][0]
    expect(confirmConfig.title).toBe("Confirm recurring delivery settings")
    expect(servicesMock.createWatchlistJob).not.toHaveBeenCalled()
  })

  it("prompts to discard unsaved changes when non-Form monitor config is edited", async () => {
    const onClose = vi.fn()
    const confirmSpy = vi.spyOn(Modal, "confirm").mockImplementationOnce((config: ConfirmConfig) => {
      config?.onOk?.()
      return {
        destroy: vi.fn(),
        update: vi.fn()
      } as ConfirmResult
    })

    render(<JobFormModal open onClose={onClose} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    // Modify scope (React state outside AntD <Form>) without touching name/description
    fireEvent.click(screen.getByTestId("scope-setter"))
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))

    expect(confirmSpy).toHaveBeenCalledTimes(1)
    const confirmConfig = confirmSpy.mock.calls[0][0]
    expect(confirmConfig.title).toBe("Discard unsaved changes?")
    expect(confirmConfig.rootClassName).toBe("watchlists-portal")
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it("restores focus to the launch control after modal close", async () => {
    const trigger = document.createElement("button")
    trigger.type = "button"
    trigger.textContent = "Open monitor form"
    document.body.appendChild(trigger)
    trigger.focus()

    const { rerender } = render(<JobFormModal open onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(servicesMock.fetchWatchlistSources).toHaveBeenCalled()
      expect(servicesMock.fetchWatchlistGroups).toHaveBeenCalled()
    })

    const monitorNameInput = screen.getByPlaceholderText("e.g., Daily Tech News")
    monitorNameInput.focus()
    expect(monitorNameInput).toHaveFocus()

    rerender(<JobFormModal open={false} onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(trigger).toHaveFocus()
    })

    trigger.remove()
  })

  it("defaults new monitors in a Watchlist to all_watchlist_sources and passes scope validation", async () => {
    servicesMock.createWatchlistJob.mockResolvedValueOnce({ id: 201 })
    render(<JobFormModal open watchlistId={42} onClose={vi.fn()} onSuccess={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByTestId("job-form-summary-scope")).toHaveTextContent(
        "All feeds in this Watchlist"
      )
    })

    fireEvent.change(screen.getByPlaceholderText("e.g., Daily Tech News"), {
      target: { value: "Dynamic Watchlist Monitor" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Create" }))

    await waitFor(() => {
      expect(servicesMock.createWatchlistJob).toHaveBeenCalledWith(
        expect.objectContaining({
          name: "Dynamic Watchlist Monitor",
          watchlist_id: 42,
          scope: { all_watchlist_sources: true }
        })
      )
    })
  })

  it("shows an inline banner to switch explicit-ID monitors with unmonitored active feeds to all feeds", async () => {
    servicesMock.fetchWatchlistSources.mockResolvedValue({
      items: [
        {
          id: 1,
          name: "Source One",
          url: "https://example.com/1.xml",
          source_type: "rss",
          active: true,
          tags: [],
          created_at: "2026-01-15T00:00:00Z",
          updated_at: "2026-01-15T00:00:00Z",
          last_scraped_at: null,
          status: "healthy"
        },
        {
          id: 2,
          name: "Source Two",
          url: "https://example.com/2.xml",
          source_type: "rss",
          active: true,
          tags: [],
          created_at: "2026-01-15T00:00:00Z",
          updated_at: "2026-01-15T00:00:00Z",
          last_scraped_at: null,
          status: "healthy"
        }
      ],
      total: 2,
      page: 1,
      size: 200,
      has_more: false
    })
    servicesMock.updateWatchlistJob.mockResolvedValueOnce({ id: 95 })

    render(
      <JobFormModal
        open
        watchlistId={42}
        onClose={vi.fn()}
        onSuccess={vi.fn()}
        initialValues={{
          id: 95,
          name: "Partial Monitor",
          description: null,
          watchlist_id: 42,
          scope: { sources: [1] },
          schedule_expr: "0 8 * * *",
          timezone: "UTC",
          active: true,
          created_at: "2026-01-15T00:00:00Z"
        }}
      />
    )

    const banner = await screen.findByTestId("job-form-unmonitored-feeds-banner")
    expect(banner).toHaveTextContent("1 active feed(s)")

    fireEvent.click(screen.getByTestId("job-form-switch-to-all-feeds"))
    await waitFor(() => {
      expect(screen.queryByTestId("job-form-unmonitored-feeds-banner")).not.toBeInTheDocument()
      expect(screen.getByTestId("job-form-summary-scope")).toHaveTextContent(
        "All feeds in this Watchlist"
      )
    })

    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() => {
      expect(servicesMock.updateWatchlistJob).toHaveBeenCalledWith(
        95,
        expect.objectContaining({
          scope: { all_watchlist_sources: true }
        })
      )
    })
  })
})
