import "@testing-library/jest-dom/vitest"
import { fireEvent, render, screen } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import type { GenerationConfig, GenerationUsage } from "@/services/tldw/rpg"
import { GenerationSettings } from "../GenerationSettings"

const config: GenerationConfig = {
  budget_cents: 250,
  extraction_model: "oracle",
  image_backend: "local",
  speech_model: "kokoro",
  transcription_model: "",
  rates: { narration: 2, extraction: 1, imagery: 100, voice: 0 }
}

const usage: GenerationUsage = {
  narration: { requests: 3, estimated_cents: 15, last_model: "storyteller" },
  imagery: { requests: 1, estimated_cents: 120, last_model: "paint" }
}

function open(readOnly = false) {
  const save = vi
    .fn<(next: GenerationConfig) => Promise<void>>()
    .mockResolvedValue(undefined)
  const props = { config, usage, readOnly, save }
  const { rerender } = render(<GenerationSettings {...props} />)
  fireEvent.click(screen.getByText("Generation settings"))
  return { props, rerender }
}

const change = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } })
const submit = () =>
  fireEvent.click(
    screen.getByRole("button", { name: "Save generation settings" })
  )

it("starts collapsed and uses cumulative reservations, even after rates change", () => {
  render(
    <GenerationSettings
      config={config}
      usage={usage}
      readOnly={false}
      save={vi.fn()}
    />
  )
  const summary = screen.getByText("Generation settings")
  expect(summary.closest("details")).not.toHaveAttribute("open")
  fireEvent.click(summary)
  expect(screen.getByText(/\$1\.35 estimated/)).toHaveTextContent(
    "$1.15 remaining"
  )
  expect(screen.getByText(/3 requests.*\$0\.15.*storyteller/)).toBeVisible()
  expect(screen.getByText(/1 request.*\$1\.20.*paint/)).toBeVisible()
  expect(screen.getAllByText(/0 requests.*\$0\.00/)).toHaveLength(2)
})

it("saves model defaults and whole-cent estimates without changing narration's model", async () => {
  const { props } = open()
  change("Default extraction model", " sage ")
  change("Default image backend", " generate ")
  change("Default speech model", " reader ")
  change("Default transcription model", " listen ")
  change("Narration (cents per request)", "0")
  change("Extraction (cents per request)", "10")
  change("Imagery (cents per request)", "1000000")
  change("Voice (cents per request)", "35")
  change("Campaign budget (USD cents)", "1000000000")
  submit()
  expect(await screen.findByRole("status")).toHaveTextContent(/saved/i)
  expect(props.save).toHaveBeenCalledWith({
    budget_cents: 1000000000,
    extraction_model: "sage",
    image_backend: "generate",
    speech_model: "reader",
    transcription_model: "listen",
    rates: { narration: 0, extraction: 10, imagery: 1000000, voice: 35 }
  })
})

it.each([
  ["", null],
  ["0", 0]
] as const)(
  'saves a budget of "%s" as %s cents and allows optional models to be cleared',
  async (value, expected) => {
    const { props } = open()
    change("Campaign budget (USD cents)", value)
    change("Default extraction model", "")
    change("Default image backend", "")
    change("Default speech model", "a".repeat(200))
    submit()
    await screen.findByRole("status")
    expect(props.save).toHaveBeenCalledWith({
      ...config,
      budget_cents: expected,
      extraction_model: "",
      image_backend: "",
      speech_model: "a".repeat(200)
    })
  }
)

it.each([
  ["Default speech model", "  "],
  ["Default transcription model", "a".repeat(201)],
  ["Default image backend", "b".repeat(201)],
  ["Default extraction model", "c".repeat(201)],
  ["Campaign budget (USD cents)", "-1"],
  ["Campaign budget (USD cents)", "3.5"],
  ["Campaign budget (USD cents)", "1000000001"],
  ["Narration (cents per request)", "-1"],
  ["Extraction (cents per request)", ""],
  ["Imagery (cents per request)", "1000001"],
  ["Voice (cents per request)", "0.2"]
])("blocks an invalid %s", (label, value) => {
  const { props } = open()
  change(label, value)
  submit()
  expect(props.save).not.toHaveBeenCalled()
})

it("shows usage with exhausted and disabled budgets in read-only mode", () => {
  const { props, rerender } = open(true)
  rerender(
    <GenerationSettings {...props} config={{ ...config, budget_cents: 50 }} />
  )
  expect(screen.getByText(/\$0\.00 remaining/)).toBeVisible()
  expect(screen.getByLabelText("Default extraction model")).toBeDisabled()
  expect(screen.queryByRole("button", { name: /save/i })).toBeNull()
  rerender(
    <GenerationSettings {...props} config={{ ...config, budget_cents: null }} />
  )
  expect(screen.getByText(/no budget limit/i)).toBeVisible()
})

it("keeps draft choices when usage refreshes and replaces stale settings on config refresh", () => {
  const { props, rerender } = open()
  change("Default extraction model", "draft")
  rerender(<GenerationSettings {...props} usage={{}} config={{ ...config }} />)
  expect(screen.getByLabelText("Default extraction model")).toHaveValue("draft")
  expect(screen.getByText(/\$2\.50 remaining/)).toBeVisible()
  rerender(
    <GenerationSettings
      {...props}
      config={{ ...config, extraction_model: "new" }}
    />
  )
  expect(screen.getByLabelText("Default extraction model")).toHaveValue("new")
})

it("prevents overlapping writes and reports save failures without discarding the draft", async () => {
  const { props } = open()
  props.save.mockRejectedValueOnce(new Error("conflict"))
  change("Default extraction model", "new model")
  submit()
  expect(screen.getByLabelText("Default extraction model")).toBeDisabled()
  expect(await screen.findByRole("alert")).toHaveTextContent(/refresh/i)
  expect(screen.getByLabelText("Default extraction model")).toHaveValue(
    "new model"
  )
  submit()
  expect(await screen.findByRole("status")).toHaveTextContent(/saved/i)
  expect(screen.queryByRole("alert")).toBeNull()
})
