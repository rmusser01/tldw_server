import { expect, it, vi } from "vitest"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
import { assertCurrent, cardSources } from "../publication"

vi.mock("@/services/tldw/rpg", () => ({ rpg: { session: vi.fn() } }))
const scene = {
  kind: "scene",
  text: "The northern stair.",
  line: 4,
  index: 0,
  media_id: 2,
  revision: "abc",
  visibility: "table"
}
const milestone = {
  entry_id: "b",
  kind: "Milestone",
  text: "The bell rang.",
  resolved: false,
  source_session_id: 3,
  sequence_number: 8,
  publication: true
}
it("only discloses table scenes and expressly released milestones with attribution", () => {
  const state = {
    adventure: {
      "2-0": scene,
      "3-0": { ...scene, media_id: 3, kind: "npc", text: "Secret" }
    },
    journal: {
      b: milestone,
      c: { ...milestone, entry_id: "c", kind: "Rumor", text: "Secret" }
    },
    notes: [{ text: "Secret" }],
    scene: { summary: "Secret" }
  }
  const rows = cardSources(state)
  expect(rows.map((x) => x.text)).toEqual([scene.text, milestone.text])
  expect(rows[0].attribution).toContain("4")
  expect(rows[1].attribution).toContain("8")
  expect(JSON.stringify(rows)).not.toContain("Secret")
  for (const visibility of ["private", "hidden", "players", undefined]) {
    expect(
      cardSources({
        adventure: { "2-0": { ...scene, visibility } },
        journal: { b: { ...milestone, publication: undefined } }
      })
    ).toEqual([])
  }
  expect(
    cardSources({
      journal: { b: { ...milestone, publication: "true" } },
      adventure: { "2-0": { ...scene, line: -1 } }
    })
  ).toEqual([])
})
it("rechecks owner state before release and fails closed on stale state or cancellation", async () => {
  const session = {
    id: 3,
    campaign_id: 2,
    version: 4,
    current_snapshot_version: 5,
    last_event_sequence: 8
  } as RpgSession
  const signal = new AbortController()
  vi.mocked(rpg.session).mockResolvedValue(session)
  await assertCurrent(session, signal.signal)
  for (const key of [
    "id",
    "campaign_id",
    "version",
    "current_snapshot_version",
    "last_event_sequence"
  ]) {
    vi.mocked(rpg.session).mockResolvedValue({ ...session, [key]: 92 })
    await expect(assertCurrent(session, signal.signal)).rejects.toThrow()
  }
  vi.mocked(rpg.session).mockResolvedValue(session)
  signal.abort()
  await expect(assertCurrent(session, signal.signal)).rejects.toThrow()
})
