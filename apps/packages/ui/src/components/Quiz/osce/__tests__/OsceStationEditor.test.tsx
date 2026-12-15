import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { useState, type ReactElement } from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import { OsceStationEditor } from "../OsceStationEditor"
import { createOsceStation, getOsceStation, updateOsceStation } from "@/services/osce"
import { expectInsideDesignSystemAlert, expectInsideDesignSystemAlertAsync } from "@/test-utils/designSystemAlert"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, value?: string | { defaultValue?: string }) =>
      typeof value === "string" ? value : value?.defaultValue ?? _key
  })
}))

vi.mock("@/services/osce", async () => {
  const actual = await vi.importActual<typeof import("@/services/osce")>("@/services/osce")
  return {
    ...actual,
    createOsceStation: vi.fn(),
    getOsceStation: vi.fn(),
    updateOsceStation: vi.fn()
  }
})

const station = {
  id: 9,
  quiz_id: 7,
  content: {
    schema_version: "osce.station.v1" as const,
    title: "Anticoagulant counselling",
    candidate_instructions: "Speak with a simulated patient.",
    candidate_task: "Explain safe medicine use.",
    patient_context: { text: "A fictional adult recently started treatment.", citations: [] },
    recommended_duration_seconds: 480,
    checklist_items: [
      { id: "11111111-1111-4111-8111-111111111111", label: "Explain purpose", rationale: "Supports adherence.", citations: [] },
      { id: "22222222-2222-4222-8222-222222222222", label: "Discuss monitoring", rationale: "Supports safety.", citations: [] }
    ],
    rubric_domains: [{
      id: "33333333-3333-4333-8333-333333333333",
      label: "Communication",
      levels: [
        { id: "44444444-4444-4444-8444-444444444444", label: "Needs development", description: "Incomplete." },
        { id: "55555555-5555-4555-8555-555555555555", label: "Effective", description: "Clear." }
      ]
    }],
    expected_key_points: [{ id: "66666666-6666-4666-8666-666666666666", text: "Discuss warning signs.", citations: [] }]
  },
  order_index: 0,
  version: 4,
  origin: "manual" as const,
  provenance: null,
  source_bundle: [],
  verification_state: "manually_authored" as const,
  verification_timestamp: null,
  verification_summary: null,
  deleted: false,
  created_at: "2026-09-11T00:00:00Z",
  updated_at: "2026-09-11T00:00:00Z"
}

const renderWithQueryClient = (ui: ReactElement) => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(ui, {
    wrapper: ({ children }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )
  })
}

const renderEditor = (onDirtyStateChange = vi.fn()) => {
  renderWithQueryClient(
    <OsceStationEditor quizId={7} station={station} onDirtyStateChange={onDirtyStateChange} />
  )
  return onDirtyStateChange
}

describe("OsceStationEditor", () => {
  beforeEach(() => vi.clearAllMocks())

  it("renders the complete inline authoring surface with accessible reorder controls", () => {
    renderEditor()

    expect(screen.getByLabelText("Station title")).toHaveValue("Anticoagulant counselling")
    expect(screen.getByLabelText("Candidate instructions")).toBeInTheDocument()
    expect(screen.getByLabelText("Candidate task")).toBeInTheDocument()
    expect(screen.getByLabelText("Patient context")).toBeInTheDocument()
    expect(screen.getByRole("spinbutton", { name: "Recommended duration in seconds" })).toHaveValue("480")
    expect(screen.getByText("Checklist items")).toBeInTheDocument()
    expect(screen.getByText("Rubric domains")).toBeInTheDocument()
    expect(screen.getByText("Expected key points")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Move checklist item 2 up" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Remove rubric level 1 from domain 1" })).toBeInTheDocument()
    const guidance = expectInsideDesignSystemAlert("Use fictional or deidentified scenarios")
    expect(guidance).toHaveAttribute("role", "alert")
    expect(guidance).toHaveTextContent("Do not enter real patient information. Keep expected answers out of candidate-facing text.")
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
  })

  it("tracks dirty state from the last acknowledged payload and saves explicitly", async () => {
    const onDirty = renderEditor()
    vi.mocked(updateOsceStation).mockResolvedValue({ ...station, version: 5, content: { ...station.content, title: "Updated title" } })

    fireEvent.change(screen.getByLabelText("Station title"), { target: { value: "Updated title" } })
    expect(onDirty).toHaveBeenLastCalledWith(true)
    expect(updateOsceStation).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: "Save station" }))

    await waitFor(() => expect(updateOsceStation).toHaveBeenCalledWith(
      7,
      9,
      expect.objectContaining({ expected_version: 4, content: expect.objectContaining({ title: "Updated title" }) })
    ))
    await waitFor(() => expect(onDirty).toHaveBeenLastCalledWith(false))
  })

  it("allows only one custom create request during rapid double activation", async () => {
    let resolveCreate: ((value: typeof station) => void) | undefined
    const onCreate = vi.fn(() => new Promise<typeof station>((resolve) => {
      resolveCreate = resolve
    }))
    renderWithQueryClient(
      <OsceStationEditor initialContent={station.content} onCreate={onCreate} />
    )
    fireEvent.change(screen.getByLabelText("Station title"), { target: { value: "Local draft" } })
    const saveButton = screen.getByRole("button", { name: "Save station" })

    act(() => {
      saveButton.click()
      saveButton.click()
    })

    expect(onCreate).toHaveBeenCalledTimes(1)
    expect(saveButton).toBeDisabled()
    await act(async () => {
      resolveCreate?.({ ...station, content: { ...station.content, title: "Local draft" } })
    })
  })

  it.each([
    ["missing status", new TypeError("Failed to fetch")],
    ["status zero", Object.assign(new Error("offline"), { status: 0 })],
    ["timeout", Object.assign(new Error("timeout"), { status: 408 })],
    ["server error", Object.assign(new Error("unavailable"), { status: 503 })]
  ])("fails closed after ambiguous direct station creation: %s", async (_label, failure) => {
    vi.mocked(createOsceStation).mockRejectedValue(failure)
    renderWithQueryClient(
      <OsceStationEditor quizId={7} initialContent={station.content} />
    )
    fireEvent.change(screen.getByLabelText("Station title"), { target: { value: "Preserved draft" } })

    fireEvent.click(screen.getByRole("button", { name: "Save station" }))

    const warning = await expectInsideDesignSystemAlertAsync("Station creation status is unknown.")
    expect(warning).toHaveAttribute("role", "alert")
    expect(warning).toHaveTextContent(/inspect Manage or reload the station list/i)
    expect(screen.getByLabelText("Station title")).toHaveValue("Preserved draft")
    expect(screen.getByRole("button", { name: "Save station" })).toBeDisabled()
    fireEvent.click(screen.getByRole("button", { name: "Save station" }))
    expect(createOsceStation).toHaveBeenCalledTimes(1)
  })

  it("notifies the caller of uncertain creation and blocks a second Save", async () => {
    const onUncertain = vi.fn()
    vi.mocked(createOsceStation).mockRejectedValueOnce(Object.assign(new Error("offline"), { status: 0 }))
    const ManagedEditor = () => {
      const [uncertain, setUncertain] = useState(false)
      return (
        <>
          {uncertain && <div data-testid="parent-create-warning" role="alert">Station creation status is unknown.</div>}
          <OsceStationEditor
            quizId={7}
            initialContent={station.content}
            createStatusUncertain={uncertain}
            onCreateStatusUncertainChange={(value) => {
              onUncertain(value)
              setUncertain(value)
            }}
          />
        </>
      )
    }
    renderWithQueryClient(<ManagedEditor />)
    fireEvent.change(screen.getByLabelText("Station title"), { target: { value: "Preserved draft" } })
    const save = screen.getByRole("button", { name: "Save station" })
    fireEvent.click(save)

    const warning = await screen.findByText("Station creation status is unknown.")
    expect(warning).toBe(screen.getByTestId("parent-create-warning"))
    expect(onUncertain).toHaveBeenCalledExactlyOnceWith(true)
    expect(screen.getByLabelText("Station title")).toHaveValue("Preserved draft")
    expect(save).toBeDisabled()
    fireEvent.click(save)
    expect(createOsceStation).toHaveBeenCalledTimes(1)
  })

  it("keeps a definitive direct station rejection retryable", async () => {
    const user = userEvent.setup()
    let rejectCreate: ((error: Error) => void) | undefined
    vi.mocked(createOsceStation)
      .mockImplementationOnce(() => new Promise<never>((_resolve, reject) => {
        rejectCreate = reject
      }))
      .mockResolvedValueOnce({ ...station, content: { ...station.content, title: "Retried draft" } })
    renderWithQueryClient(
      <OsceStationEditor quizId={7} initialContent={station.content} />
    )
    fireEvent.change(screen.getByLabelText("Station title"), { target: { value: "Retried draft" } })
    const saveButton = screen.getByRole("button", { name: "Save station" })

    await user.click(saveButton)
    await waitFor(() => expect(createOsceStation).toHaveBeenCalledTimes(1))
    expect(saveButton).toBeDisabled()
    await act(async () => {
      rejectCreate?.(Object.assign(new Error("invalid station"), { status: 422 }))
    })
    expect(await screen.findByText("invalid station")).toBeInTheDocument()
    await waitFor(() => expect(saveButton).toBeEnabled())
    expect(createOsceStation).toHaveBeenCalledTimes(1)
    await user.click(saveButton)

    await waitFor(() => expect(createOsceStation).toHaveBeenCalledTimes(2))
  })

  it("keeps citation row identity and focus while the source ID is typed", async () => {
    const user = userEvent.setup()
    renderWithQueryClient(
      <OsceStationEditor quizId={7} station={station} />
    )
    await user.click(screen.getAllByRole("button", { name: "Add citation" })[0])
    const sourceId = screen.getByLabelText("Patient context citation 1 source ID")

    await user.type(sourceId, "source-123")

    expect(sourceId).toHaveValue("source-123")
    expect(sourceId).toHaveFocus()
  })

  it("preserves a dirty draft across a same-station refresh until the user reloads the server version", async () => {
    const view = renderWithQueryClient(
      <OsceStationEditor quizId={7} station={station} />
    )
    vi.mocked(updateOsceStation).mockRejectedValue(
      Object.assign(new Error("conflict"), { status: 409 })
    )
    const serverRefresh = {
      ...station,
      version: 5,
      content: { ...station.content, title: "Prop refresh" }
    }
    vi.mocked(getOsceStation).mockResolvedValue({
      ...station,
      version: 6,
      content: { ...station.content, title: "Fetched server version" }
    })
    fireEvent.change(screen.getByLabelText("Station title"), { target: { value: "Local draft" } })

    view.rerender(<OsceStationEditor quizId={7} station={serverRefresh} />)

    expect(screen.getByLabelText("Station title")).toHaveValue("Local draft")
    const save = screen.getByRole("button", { name: "Save station" })
    fireEvent.click(save)
    await waitFor(() => expect(updateOsceStation).toHaveBeenCalledWith(
      7,
      9,
      expect.objectContaining({
        expected_version: 4,
        content: expect.objectContaining({ title: "Local draft" })
      })
    ))
    const conflict = await expectInsideDesignSystemAlertAsync("This station changed on the server.")
    expect(conflict).toHaveAttribute("role", "alert")
    expect(conflict).toHaveTextContent("Server version 6 was loaded for conflict recovery. Your local draft is unchanged.")
    expect(screen.getByLabelText("Station title")).toHaveValue("Local draft")
    expect(save).toBeDisabled()
    fireEvent.click(save)
    expect(updateOsceStation).toHaveBeenCalledTimes(1)

    fireEvent.click(within(conflict).getByRole("button", { name: "Reload server version" }))
    expect(screen.getByLabelText("Station title")).toHaveValue("Fetched server version")
    expect(conflict).not.toBeInTheDocument()
    expect(save).toBeDisabled()
  })

  it("adopts server content when clean or when station identity changes", () => {
    const view = renderWithQueryClient(
      <OsceStationEditor quizId={7} station={station} />
    )
    const cleanRefresh = {
      ...station,
      version: 5,
      content: { ...station.content, title: "Clean server refresh" }
    }
    view.rerender(<OsceStationEditor quizId={7} station={cleanRefresh} />)
    expect(screen.getByLabelText("Station title")).toHaveValue("Clean server refresh")

    fireEvent.change(screen.getByLabelText("Station title"), { target: { value: "Dirty first station" } })
    view.rerender(
      <OsceStationEditor
        quizId={7}
        station={{
          ...cleanRefresh,
          id: 10,
          content: { ...station.content, title: "Different station" }
        }}
      />
    )
    expect(screen.getByLabelText("Station title")).toHaveValue("Different station")
  })

  it("preserves a local draft on 409 and requires confirmation before retrying against the latest version", async () => {
    renderEditor()
    vi.mocked(updateOsceStation)
      .mockRejectedValueOnce(Object.assign(new Error("conflict"), { status: 409 }))
      .mockResolvedValueOnce({ ...station, version: 7, content: { ...station.content, title: "Local draft" } })
    vi.mocked(getOsceStation).mockResolvedValue({ ...station, version: 6, order_index: 3, content: { ...station.content, title: "Server title" } })

    fireEvent.change(screen.getByLabelText("Station title"), { target: { value: "Local draft" } })
    fireEvent.click(screen.getByRole("button", { name: "Save station" }))

    const conflict = await expectInsideDesignSystemAlertAsync("This station changed on the server.")
    expect(screen.getByLabelText("Station title")).toHaveValue("Local draft")
    fireEvent.click(within(conflict).getByRole("button", { name: "Keep local draft" }))
    expect(conflict).not.toBeInTheDocument()

    const save = screen.getByRole("button", { name: "Save station" })
    fireEvent.click(save)
    const confirmation = expectInsideDesignSystemAlert("Save the local draft against server version 6?")
    expect(confirmation).toHaveAttribute("role", "alert")
    fireEvent.click(within(confirmation).getByRole("button", { name: "Cancel" }))
    expect(confirmation).not.toBeInTheDocument()
    expect(screen.getByLabelText("Station title")).toHaveValue("Local draft")
    expect(updateOsceStation).toHaveBeenCalledTimes(1)

    fireEvent.click(save)
    const retryConfirmation = expectInsideDesignSystemAlert("Save the local draft against server version 6?")
    fireEvent.click(within(retryConfirmation).getByRole("button", { name: "Confirm overwrite" }))

    await waitFor(() => expect(updateOsceStation).toHaveBeenLastCalledWith(
      7,
      9,
      expect.objectContaining({
        expected_version: 6,
        order_index: 3,
        content: expect.objectContaining({ title: "Local draft" })
      })
    ))
  })

  it("requires absolute HTTP(S) citation URLs", () => {
    renderWithQueryClient(
      <OsceStationEditor
        quizId={7}
        initialContent={{
          ...station.content,
          patient_context: {
            ...station.content.patient_context,
            citations: [{ source_type: "url", source_id: "source-1", source_url: "/relative" }]
          },
        }}
      />
    )

    fireEvent.change(screen.getByLabelText("Station title"), { target: { value: "Changed title" } })

    expect(screen.getByText("URL citations require an absolute HTTP(S) URL.")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Save station" })).toBeDisabled()
  })

  it("submits Python-casefold-equivalent rubric labels and displays the server 422", async () => {
    const onCreate = vi.fn().mockRejectedValue(
      Object.assign(new Error("duplicate rubric level label"), { status: 422 })
    )
    renderWithQueryClient(
      <OsceStationEditor
        onCreate={onCreate}
        initialContent={{
          ...station.content,
          rubric_domains: [{
            ...station.content.rubric_domains[0],
            levels: [
              { ...station.content.rubric_domains[0].levels[0], label: "ß" },
              { ...station.content.rubric_domains[0].levels[1], label: "ẞ" }
            ]
          }]
        }}
      />
    )

    fireEvent.change(screen.getByLabelText("Station title"), { target: { value: "Changed title" } })
    fireEvent.click(screen.getByRole("button", { name: "Save station" }))

    await waitFor(() => expect(onCreate).toHaveBeenCalledWith(
      expect.objectContaining({
        rubric_domains: [expect.objectContaining({
          levels: [expect.objectContaining({ label: "ß" }), expect.objectContaining({ label: "ẞ" })]
        })]
      }),
      0
    ))
    expect(await screen.findByText("duplicate rubric level label")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Save station" })).toBeEnabled()
  })

  it("submits Unicode labels that upper-then-lower normalization conflates", async () => {
    const content = {
      ...station.content,
      rubric_domains: [{
        ...station.content.rubric_domains[0],
        levels: [
          { ...station.content.rubric_domains[0].levels[0], label: "i" },
          { ...station.content.rubric_domains[0].levels[1], label: "ı" }
        ]
      }]
    }
    const onCreate = vi.fn().mockResolvedValue({ ...station, content })
    renderWithQueryClient(
      <OsceStationEditor onCreate={onCreate} initialContent={content} />
    )

    fireEvent.change(screen.getByLabelText("Station title"), { target: { value: "Changed title" } })
    fireEvent.click(screen.getByRole("button", { name: "Save station" }))

    await waitFor(() => expect(onCreate).toHaveBeenCalledWith(
      expect.objectContaining({
        rubric_domains: [expect.objectContaining({
          levels: [expect.objectContaining({ label: "i" }), expect.objectContaining({ label: "ı" })]
        })]
      }),
      0
    ))
  })

  it("rejects fractional duration and document page values before submission", () => {
    const onCreate = vi.fn()
    renderWithQueryClient(
      <OsceStationEditor
        onCreate={onCreate}
        initialContent={{
          ...station.content,
          recommended_duration_seconds: 480.5,
          patient_context: {
            ...station.content.patient_context,
            citations: [{
              source_type: "document",
              source_id: "document-1",
              chunk_id: "chunk-1",
              page_number: 2.5
            }]
          }
        }}
      />
    )

    fireEvent.change(screen.getByLabelText("Station title"), { target: { value: "Changed title" } })

    const validation = expectInsideDesignSystemAlert("Complete required station fields")
    expect(validation).toHaveAttribute("role", "alert")
    const errors = within(validation).getByRole("list")
    expect(errors).toHaveTextContent("Recommended duration must be a whole number of seconds.")
    expect(errors).toHaveTextContent("Document citation page numbers must be whole numbers.")
    expect(screen.getByRole("spinbutton", { name: "Recommended duration in seconds" })).toHaveAttribute("step", "30")
    expect(screen.getByRole("spinbutton", { name: "Patient context citation 1 page number" })).toHaveAttribute("step", "1")
    expect(screen.getByRole("button", { name: "Save station" })).toBeDisabled()
    expect(onCreate).not.toHaveBeenCalled()
  })
})
