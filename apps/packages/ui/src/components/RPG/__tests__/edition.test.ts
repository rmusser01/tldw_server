import { beforeEach, expect, it, vi } from "vitest"
import type { RpgSession } from "@/services/tldw/rpg"
import {
  previewEdition,
  renderEdition,
  narrateEdition,
  type EditionRow
} from "../edition"

const api = vi.hoisted(() => ({
  session: vi.fn(),
  events: vi.fn(),
  speak: vi.fn(),
  concat: vi.fn(),
  scope: vi.fn(),
  release: vi.fn()
}))
vi.mock("@/services/tldw/rpg", () => ({ rpg: api }))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { synthesizeSpeech: api.speak }
}))
vi.mock("@/services/service-prompts", () => ({
  loadServicePromptSnapshot: api.scope
}))
vi.mock("@/utils/audio-concat", () => ({
  concatenateAudioChapters: api.concat
}))
const head = {
  id: 8,
  campaign_id: 1,
  version: 6,
  current_snapshot_version: 4,
  last_event_sequence: 6
} as RpgSession
const milestone = {
  entry_id: "m",
  kind: "Milestone",
  text: "Returned",
  publication: true,
  resolved: false,
  source_session_id: 8,
  sequence_number: 5
}
const scene = {
  kind: "scene",
  visibility: "table",
  revision: "r1",
  text: "Harbor",
  media_id: 1,
  index: 0,
  line: 4
}
const sections = {
  "1-0": scene,
  "1-1": { ...scene, index: 1, text: "SECRET", visibility: "players" }
}
const state = { journal: { m: milestone }, adventure: sections }
const entry = (
  sequence_number: number,
  event_type: string,
  event_payload: unknown
) => ({ sequence_number, event_type, event_payload, source_type: "user" })
const events = [
  entry(1, "note.added", { text: "SECRET" }),
  entry(2, "adventure.published", { source_id: "1", sections }),
  entry(3, "journal.upserted", {
    ...milestone,
    text: "SECRET",
    sequence_number: 3
  }),
  entry(4, "table.message", { text: "SECRET" }),
  entry(5, "journal.upserted", { ...milestone, extra: "SECRET" }),
  entry(6, "npc.upserted", { secret: "SECRET" })
]
let signal: AbortSignal, account: AbortController
beforeEach(() => {
  vi.resetAllMocks()
  signal = new AbortController().signal
  account = new AbortController()
  api.scope.mockResolvedValue({
    requestScope: { userId: 3 },
    scopeSignal: account.signal,
    release: api.release
  })
  api.session.mockResolvedValue(head)
  api.events.mockImplementation((_: number, after: number, n: number) => ({
    items: events.slice(after, after + n)
  }))
  api.speak.mockResolvedValue(new ArrayBuffer(36))
  api.concat.mockResolvedValue({ blob: new Blob(["combined"]) })
})
const rows: EditionRow[] = [
  {
    sequence: 2,
    kind: "Scene",
    text: "Harbor",
    attribution: "Source 1 · line 4"
  },
  {
    sequence: 5,
    kind: "Milestone",
    text: "Returned",
    attribution: "Session 8 · event 5"
  }
]
it("previews only approved revisions and strips arbitrary fields across formats", async () => {
  const preview = await previewEdition(head, state, 2, 5, signal)
  expect(preview).toEqual(rows)
  expect(await previewEdition(head, state, 3, 4, signal)).toEqual([])
  for (const format of ["journal", "book", "archive", "audio"] as const) {
    const text = renderEdition(preview, format)
    expect(text).toContain("Harbor")
    expect(text).toContain("Returned")
    expect(text).not.toContain("SECRET")
  }
  expect(renderEdition(rows, "book")).toContain("Chapter 2")
  expect(renderEdition(rows, "journal")).toContain("Source 1")
  expect(JSON.parse(renderEdition(rows, "archive")).entries).toEqual(rows)
})
it("attributes later disclosures only to their release event, never earlier editions", async () => {
  api.events.mockImplementation((_: number, after: number, n: number) => ({
    items: [
      ...events.slice(0, -1),
      entry(6, "adventure.visibility", {
        section_id: "1-0",
        visibility: "table"
      })
    ].slice(after, after + n)
  }))
  expect(await previewEdition(head, state, 2, 2, signal)).toEqual([])
  expect(await previewEdition(head, state, 6, 6, signal)).toEqual([
    { ...rows[0], sequence: 6 }
  ])
})
it("omits revised, withdrawn and inherited records and fails closed on gaps or stale state", async () => {
  const hidden = {
    adventure: { "1-0": { ...scene, revision: "new" } },
    journal: { m: { ...milestone, source_session_id: 2 } }
  }
  expect(await previewEdition(head, hidden, 1, 6, signal)).toEqual([])
  expect(
    await previewEdition(
      head,
      { ...hidden, adventure: { "1-0": { ...scene, visibility: "hidden" } } },
      1,
      6,
      signal
    )
  ).toEqual([])
  api.events.mockResolvedValueOnce({ items: [events[4]] })
  await expect(previewEdition(head, state, 1, 6, signal)).rejects.toThrow()
  api.session.mockResolvedValue({ ...head, last_event_sequence: 7 })
  await expect(previewEdition(head, state, 1, 6, signal)).rejects.toThrow()
})
it("pages a long inclusive range in batches of at most 100", async () => {
  const session = { ...head, last_event_sequence: 203 }
  api.session.mockResolvedValue(session)
  api.events.mockImplementation((_: number, after: number, n: number) => ({
    items: Array.from(
      { length: n },
      (_, i) => events[after + i] ?? entry(after + i + 1, "note.added", {})
    )
  }))
  expect(await previewEdition(session, state, 2, 203, signal)).toEqual(rows)
  expect(api.events.mock.calls.every((call) => call[2] <= 100)).toBe(true)
})
const settings = { model: "kokoro", voice: "af_heart" }
it("assembles the exact reviewed script locally using scoped requests", async () => {
  const blob = await narrateEdition(head, rows, settings, signal)
  expect(blob.size).toBe(8)
  expect(api.speak.mock.calls.map((call) => call[0]).join("\n\n")).toBe(
    renderEdition(rows, "audio")
  )
  expect(api.speak.mock.calls[0][1]).toMatchObject({
    ...settings,
    requestScope: { userId: 3 },
    responseFormat: "wav",
    stream: false
  })
  expect(api.concat).toHaveBeenCalledOnce()
  expect(api.release).toHaveBeenCalledOnce()
})
it.each(["cancel", "account", "withdraw"])(
  "discards late audio and stops dispatch on %s",
  async (reason) => {
    const controller = new AbortController()
    api.speak.mockImplementationOnce(() => {
      if (reason === "cancel") controller.abort()
      else if (reason === "account") account.abort()
      else api.session.mockResolvedValue({ ...head, version: 65 })
      return new ArrayBuffer(100)
    })
    await expect(
      narrateEdition(head, rows, settings, controller.signal)
    ).rejects.toThrow()
    expect(api.speak).toHaveBeenCalledOnce()
    expect(api.concat).not.toHaveBeenCalled()
    expect(api.release).toHaveBeenCalledOnce()
  }
)

it.each([0, 64 * 1024 * 1024 + 1])(
  "releases the account and never assembles invalid chapter sizes (%i bytes)",
  async (byteLength) => {
    api.speak.mockResolvedValueOnce({ byteLength })
    await expect(narrateEdition(head, rows, settings, signal)).rejects.toThrow(
      /empty or too large/
    )
    expect(api.speak).toHaveBeenCalledOnce()
    expect(api.concat).not.toHaveBeenCalled()
    expect(api.release).toHaveBeenCalledOnce()
  }
)
it("discards a completed recording when consent changes during local assembly", async () => {
  api.concat.mockImplementationOnce(() => {
    api.session.mockResolvedValue({ ...head, current_snapshot_version: 9 })
    return { blob: new Blob(["withdrawn"]) }
  })
  await expect(narrateEdition(head, rows, settings, signal)).rejects.toThrow(
    /session changed/
  )
  expect(api.release).toHaveBeenCalledOnce()
})
it("rejects ranges outside committed history without reading the event log", async () => {
  for (const [first, last] of [
    [0, 4],
    [2, 1],
    [1, 7],
    [1.1, 3]
  ]) {
    await expect(
      previewEdition(head, state, first, last, signal)
    ).rejects.toThrow()
  }
  expect(api.events).not.toHaveBeenCalled()
})

it("restores numeric chapter order when storage sorts keys as strings", async () => {
  const stored = {
    "1-10": { ...scene, index: 10, line: 44, text: "Later" },
    "1-2": { ...scene, index: 2, line: 12, text: "Earlier" }
  }
  const session = { ...head, last_event_sequence: 1 }
  api.session.mockResolvedValue(session)
  api.events.mockResolvedValue({
    items: [
      entry(1, "adventure.published", { source_id: "1", sections: stored })
    ]
  })
  const selected = await previewEdition(
    session,
    { adventure: stored },
    1,
    1,
    signal
  )
  expect(selected.map((row) => row.text)).toEqual(["Earlier", "Later"])
  expect(renderEdition(selected, "audio")).toMatch(/Earlier[\s\S]*Later/)
})

it("reserves each chapter separately and stops before the first over-budget call", async () => {
  const reserve = vi
    .fn()
    .mockResolvedValueOnce(undefined)
    .mockRejectedValue(new Error("budget"))
  await expect(
    narrateEdition(head, rows, { ...settings, reserve }, signal)
  ).rejects.toThrow("budget")
  expect(reserve).toHaveBeenCalledTimes(2)
  expect(reserve).toHaveBeenCalledWith(
    "voice",
    settings.model.trim(),
    expect.any(AbortSignal)
  )
  expect(api.speak).toHaveBeenCalledOnce()
})

it("checks disclosure after reserving each chapter", async () => {
  const reserve = async () => {
    api.session.mockResolvedValue({ ...head, last_event_sequence: 17 })
  }
  await expect(
    narrateEdition(head, rows, { ...settings, reserve }, signal)
  ).rejects.toThrow(/session changed/i)
  expect(api.speak).not.toHaveBeenCalled()
})
