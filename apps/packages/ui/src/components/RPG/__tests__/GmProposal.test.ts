import { gmInput, parseGmReply } from "../gm-turn"
import { expect, it, vi } from "vitest"
import { rpg, type RpgSession } from "@/services/tldw/rpg"

const request = vi.hoisted(() => vi.fn())
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: {} }))

it("queues a saved GM interpretation with its original message and session sequence", async () => {
  const session = { id: 7, last_event_sequence: 5 } as RpgSession
  const events = [
    {
      event_type: "quest.upserted",
      event_payload: { quest_id: "bell", title: "Find the bell" }
    }
  ]
  await rpg.propose("key", session, "chat", "reply", events)
  expect(request).toHaveBeenCalledWith({
    path: "/api/v1/rpg/sessions/7/chat/proposals",
    method: "POST",
    headers: { "Content-Type": "application/json", "Idempotency-Key": "key" },
    body: {
      chat_id: "chat",
      assistant_message_id: "reply",
      expected_last_event_sequence: 5,
      events
    }
  })
})

it("accepts a large pool target only for a custom system", () => {
  const payload = JSON.stringify({
    narration: "Roll to cross",
    check: { check_label: "Fly", dc: 1000, modifier: 0 }
  })
  expect(parseGmReply(payload, "custom", false)).toBeTruthy()
  expect(parseGmReply(payload, "dnd5e_srd", false)).toBeNull()
})

it.each([undefined, { total: 3 }])(
  "shows a complete, parseable no-change outcome after the proposal examples with recorded check %j",
  (roll) => {
    const prompt = gmInput("Listen at the buoy", "fate", [], roll)
    const example = prompt.split("\n").at(-1)!
    const outcome = parseGmReply(example, "fate", Boolean(roll))
    expect(outcome).toEqual({ narration: expect.any(String), events: [] })
  }
)

it("requires an explicit empty array even when there are no proposals", () => {
  expect(
    parseGmReply('{"narration":"A bell rings."}', "fate", false)
  ).toBeNull()
})

const reply = { narration: "The tide brings a bottle.", events: [] }
const fenced = ["```json", JSON.stringify(reply), "```"].join("\n")

it("reads a complete fenced JSON narration from a local GM", () => {
  expect(parseGmReply(fenced, "fate", false)).toEqual(reply)
  expect(parseGmReply(fenced.replaceAll("\n", "\r\n"), "fate", false)).toEqual(
    reply
  )
})

it.each([
  "A preface\n" + fenced,
  fenced + "\nAfterword",
  fenced + "\n" + fenced,
  fenced.replace("json", "js"),
  fenced.slice(0, -3),
  fenced.replace("[]", '[{"event_type":"roll.recorded","event_payload":{}}]'),
  fenced.replace("[]", "[bad]"),
  " ".repeat(12000) + fenced
])("rejects an ambiguous or invalid fenced GM response %#", (raw) => {
  expect(parseGmReply(raw, "fate", false)).toBeNull()
})
it("accepts optional text choices on outcomes only", () => {
  const final = { narration: "Now?", events: [] }
  const read = (choices: unknown) =>
    parseGmReply(JSON.stringify({ ...final, choices }), "fate", false)
  expect(read(["Go", "Speak"])).toMatchObject({ choices: ["Go", "Speak"] })
  for (const bad of [
    [" "],
    ["x".repeat(241)],
    Array(5).fill("x"),
    [{ event_type: "attack" }]
  ])
    expect(read(bad)).toBeNull()
})
