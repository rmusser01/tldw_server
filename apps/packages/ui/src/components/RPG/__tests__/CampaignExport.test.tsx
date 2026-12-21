import "@testing-library/jest-dom/vitest"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { CampaignExport } from "../CampaignExport"
import type { EditionRow } from "../edition"

const api = vi.hoisted(() => ({
  preview: vi.fn(),
  narrate: vi.fn(),
  check: vi.fn(),
  download: vi.fn()
}))
vi.mock("../edition", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../edition")>()),
  previewEdition: api.preview,
  narrateEdition: api.narrate
}))
vi.mock("../publication", () => ({ assertCurrent: api.check }))
vi.mock("@/utils/download-blob", () => ({ downloadBlob: api.download }))

const session = {
  id: 2,
  campaign_id: 9,
  title: "Private title",
  adapter_key: "fate",
  status: "active",
  version: 4,
  last_event_sequence: 207,
  current_snapshot_version: 3,
  linked_chat_id: null,
  pending_proposal_count: 0
}
const state = { scene: { title: "Private scene" } }
const rows: EditionRow[] = [
  {
    sequence: 3,
    kind: "Scene",
    attribution: "Source 2 · line 4",
    text: "At the gate"
  },
  {
    sequence: 5,
    kind: "Milestone",
    attribution: "Session 2 · event 5",
    text: "Found a <key>"
  }
]
const wav = new Blob(["recording"], { type: "audio/wav" })
beforeEach(() => {
  vi.resetAllMocks()
  api.preview.mockResolvedValue(rows)
  api.narrate.mockResolvedValue(wav)
})

const button = (name: string) => screen.getByRole("button", { name })
const click = (name: string) => fireEvent.click(button(name))
const change = (name: string, value: string) =>
  fireEvent.change(screen.getByLabelText(name), { target: { value } })

function mount() {
  const view = render(<CampaignExport state={state} session={session} />)
  click("Campaign export")
  return view
}

async function openAudio() {
  const view = mount()
  change("Export format", "audio")
  click("Preview export")
  await screen.findByLabelText("Export preview")
  return view
}

it.each([
  ["journal", "txt", "text/plain", "Event 3 · Source 2 · line 4 · Scene"],
  ["book", "txt", "text/plain", "Chapter 1. Scene."],
  ["archive", "json", "application/json", '"sequence": 3']
])(
  "downloads exactly the attributed %s preview for an inclusive range",
  async (format, extension, type, content) => {
    const { container } = mount()
    expect(api.preview).not.toHaveBeenCalled()
    change("First event", "3")
    change("Last event", "5")
    click("Preview export")
    const preview = await screen.findByLabelText("Export preview")
    expect(api.preview).toHaveBeenCalledWith(
      session,
      state,
      3,
      5,
      expect.any(AbortSignal)
    )
    change("Export format", format)
    expect(preview).toHaveTextContent("Source 2 · line 4")
    expect(preview).toHaveTextContent("Found a <key>")
    expect(preview.textContent).toContain(content)
    expect(container.textContent).not.toContain("Private")
    click("Download " + format)
    await waitFor(() => expect(api.download).toHaveBeenCalledOnce())
    expect(api.check).toHaveBeenCalledWith(session, expect.any(AbortSignal))
    expect(api.narrate).not.toHaveBeenCalled()
    const [blob, name] = api.download.mock.calls[0]
    expect(name.endsWith("." + extension)).toBe(true)
    expect(blob.type).toContain(type)
    const contents = await new Promise((resolve, reject) => {
      const reader = new FileReader()
      reader.onload = () => resolve(reader.result)
      reader.onerror = reject
      reader.readAsText(blob)
    })
    expect(contents).toBe(preview.textContent)
  }
)

it("validates event boundaries, accepts a single event and handles empty selections", async () => {
  mount()
  change("First event", "3")
  for (const end of ["", "0", "2", "3.5", "208"]) {
    change("Last event", end)
    expect(button("Preview export")).toBeDisabled()
  }
  change("Last event", "3")
  api.preview.mockResolvedValueOnce([])
  click("Preview export")
  expect(await screen.findByText(/no .*entries/i)).toBeVisible()
  expect(api.preview).toHaveBeenCalledWith(
    session,
    state,
    3,
    3,
    expect.any(AbortSignal)
  )
  expect(screen.queryByRole("button", { name: /download/i })).toBeNull()
})

it("discards a late preview after a range change and allows retry on a read error", async () => {
  let finish!: (data: EditionRow[]) => void
  api.preview
    .mockReturnValueOnce(
      new Promise((resolve) => {
        finish = resolve
      })
    )
    .mockRejectedValueOnce(new Error("Private error"))
  mount()
  click("Preview export")
  change("First event", "3")
  expect(api.preview.mock.calls[0][4].aborted).toBe(true)
  await act(async () => finish(rows))
  expect(screen.queryByLabelText("Export preview")).toBeNull()
  click("Preview export")
  expect(await screen.findByRole("alert")).not.toHaveTextContent("Private")
  expect(screen.getByLabelText("First event")).toHaveValue(3)
  click("Preview export")
  expect(await screen.findByLabelText("Export preview")).toBeVisible()
})

it("discloses the request count and sends the selected script only on explicit generation", async () => {
  await openAudio()
  expect(api.preview).toHaveBeenCalledWith(
    session,
    state,
    1,
    207,
    expect.any(AbortSignal)
  )
  expect(screen.getByLabelText("Export preview").textContent).toBe(
    "Chapter 1. Scene.\n\nAt the gate\n\nChapter 2. Milestone.\n\nFound a <key>"
  )
  expect(screen.getByText(/Event 3 · Source 2 · line 4/)).toBeVisible()
  expect(screen.getByText(/2 requests/)).toBeVisible()
  expect(api.narrate).not.toHaveBeenCalled()
  change("Narration voice", "af_heart")
  click("Generate and download WAV")
  await waitFor(() =>
    expect(api.download).toHaveBeenCalledWith(
      wav,
      expect.stringMatching(/\.wav$/)
    )
  )
  expect(api.narrate).toHaveBeenCalledWith(
    session,
    rows,
    { model: "kokoro", voice: "af_heart" },
    expect.any(AbortSignal)
  )
  expect(api.check).toHaveBeenCalledWith(session, expect.any(AbortSignal))
  expect(api.check.mock.invocationCallOrder.at(-1)).toBeGreaterThan(
    api.narrate.mock.invocationCallOrder[0]
  )
})

it.each(["cancel", "range", "format", "close", "unmount"])(
  "aborts narration and rejects late audio on %s",
  async (action) => {
    let finish!: (result: Blob) => void
    api.narrate.mockReturnValueOnce(
      new Promise((resolve) => {
        finish = resolve
      })
    )
    const { unmount } = await openAudio()
    click("Generate and download WAV")
    await waitFor(() => expect(api.narrate).toHaveBeenCalledOnce())
    if (action === "cancel") click("Cancel narration")
    if (action === "range") change("Last event", "5")
    if (action === "format") change("Export format", "book")
    if (action === "close") click("Campaign export")
    if (action === "unmount") unmount()
    expect(api.narrate.mock.calls[0][3].aborted).toBe(true)
    await act(async () => finish(wav))
    expect(api.download).not.toHaveBeenCalled()
    if (action === "cancel")
      expect(button("Generate and download WAV")).toBeEnabled()
    if (action === "range")
      expect(screen.queryByLabelText("Export preview")).toBeNull()
  }
)

it("retains the script and narration choices after failure for a manual retry", async () => {
  api.narrate.mockRejectedValueOnce(new Error("Private provider error"))
  await openAudio()
  change("Narration model", "alternate")
  change("Narration voice", "reader")
  click("Generate and download WAV")
  expect(await screen.findByRole("alert")).not.toHaveTextContent("Private")
  expect(screen.getByLabelText("Export preview")).toHaveTextContent(
    "At the gate"
  )
  expect(screen.getByLabelText("Narration voice")).toHaveValue("reader")
  expect(screen.getByLabelText("Narration model")).toHaveValue("alternate")
  expect(api.download).not.toHaveBeenCalled()
  click("Generate and download WAV")
  await waitFor(() => expect(api.download).toHaveBeenCalledOnce())
  expect(api.preview).toHaveBeenCalledOnce()
})

it("blocks saving a stale edition and ignores canceled validation", async () => {
  mount()
  click("Preview export")
  await screen.findByLabelText("Export preview")
  api.check.mockRejectedValueOnce(new Error("Private details"))
  click("Download journal")
  expect(await screen.findByRole("alert")).not.toHaveTextContent("Private")
  expect(api.download).not.toHaveBeenCalled()
  let finish!: () => void
  api.check.mockReturnValueOnce(
    new Promise<void>((resolve) => {
      finish = resolve
    })
  )
  click("Download journal")
  change("First event", "3")
  await act(async () => finish())
  expect(api.download).not.toHaveBeenCalled()
})
