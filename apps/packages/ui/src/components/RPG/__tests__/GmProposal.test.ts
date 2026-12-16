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
