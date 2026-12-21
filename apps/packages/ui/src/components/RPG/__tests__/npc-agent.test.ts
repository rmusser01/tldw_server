import { beforeEach, expect, it, vi } from "vitest"
import { generateIntent } from "../npc-agent"
import type { RpgSession } from "@/services/tldw/rpg"

const api = vi.hoisted(() => ({
  complete: vi.fn(),
  head: vi.fn(),
  scope: vi.fn(),
  release: vi.fn()
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { createChatCompletion: api.complete }
}))
vi.mock("@/services/service-prompts", () => ({
  loadServicePromptSnapshot: api.scope
}))
vi.mock("../publication", () => ({ assertCurrent: api.head }))
const session = { id: 1, campaign_id: 4 } as RpgSession
const profile = {
  npc_id: "n",
  goal: "Guide",
  voice: "Quiet",
  memory: "First ferry",
  actions: ["speak"],
  max_tokens: 80
}
const state = {
  npcs: {
    n: { name: "Ada", description: "SECRET" },
    h: { name: "SECRET", discovered: false }
  },
  npc_profiles: {
    n: profile,
    h: { ...profile, npc_id: "h", memory: "SECRET" }
  },
  notes: ["SECRET"],
  journal: { secret: { text: "SECRET" } }
}
const options = {
  npcId: "n",
  model: "local",
  provider: "custom",
  direction: "Who is here?"
}
let account: AbortController
function response(content: string) {
  return { json: async () => ({ choices: [{ message: { content } }] }) }
}
beforeEach(() => {
  vi.resetAllMocks()
  account = new AbortController()
  api.scope.mockResolvedValue({
    requestScope: { userId: 9 },
    scopeSignal: account.signal,
    release: api.release
  })
  api.complete.mockResolvedValue(
    response('{"action":"speak","text":"Welcome"}')
  )
})
it("uses only the selected NPC's explicit knowledge, one bounded request and no chat history", async () => {
  const result = await generateIntent(
    session,
    state,
    options,
    new AbortController().signal
  )
  expect(result).toEqual({
    event_type: "npc.intent",
    event_payload: { npc_id: "n", action: "speak", text: "Welcome" }
  })
  expect(api.complete).toHaveBeenCalledOnce()
  const [req, scope] = api.complete.mock.calls[0]
  expect(req).toMatchObject({
    model: "local",
    api_provider: "custom",
    max_tokens: 80,
    stream: false,
    isolated_prompt: true,
    save_to_db: false
  })
  expect(req).not.toHaveProperty("tools")
  expect(req).not.toHaveProperty("tool_choice")
  expect(scope.requestScope).toEqual({ userId: 9 })
  expect(JSON.stringify(req.messages)).toContain("First ferry")
  expect(JSON.stringify(req.messages)).not.toContain("SECRET")
  expect(api.release).toHaveBeenCalledOnce()
})
it.each([
  "{}",
  "invalid",
  '{"action":"act","text":"Move"}',
  '{"action":"speak","npc_id":"h","text":"Hi"}',
  '{"action":"speak","text":"Hi","events":[]}'
])("rejects %s without retry", async (content) => {
  api.complete.mockResolvedValue(response(content))
  await expect(
    generateIntent(session, state, options, new AbortController().signal)
  ).rejects.toThrow()
  expect(api.complete).toHaveBeenCalledOnce()
})
it("rejects hidden actors, stale state and excess input before calling a model", async () => {
  for (const change of [
    { npcId: "h" },
    { npcId: "x" },
    { direction: "x".repeat(501) },
    { model: "" }
  ])
    await expect(
      generateIntent(
        session,
        state,
        { ...options, ...change },
        new AbortController().signal
      )
    ).rejects.toThrow()
  api.head.mockRejectedValueOnce(new Error("stale"))
  await expect(
    generateIntent(session, state, options, new AbortController().signal)
  ).rejects.toThrow()
  expect(api.complete).not.toHaveBeenCalled()
})
it("discards a late response on account change", async () => {
  api.complete.mockImplementationOnce(() => {
    account.abort()
    return response('{"action":"speak","text":"Welcome"}')
  })
  await expect(
    generateIntent(session, state, options, new AbortController().signal)
  ).rejects.toThrow()
  expect(api.release).toHaveBeenCalledOnce()
})

it("checks extraction capacity before sending any private facts", async () => {
  const reserve = vi.fn().mockRejectedValue(new Error("budget"))
  await expect(
    generateIntent(
      session,
      state,
      { ...options, reserve },
      new AbortController().signal
    )
  ).rejects.toThrow("budget")
  expect(reserve).toHaveBeenCalledWith(
    "extraction",
    "local",
    expect.any(AbortSignal)
  )
  expect(api.complete).not.toHaveBeenCalled()
})

it("rechecks the NPC profile before dispatch after a slow reservation", async () => {
  const reserve = async () => {
    api.head.mockRejectedValueOnce(new Error("edited"))
  }
  await expect(
    generateIntent(
      session,
      state,
      { ...options, reserve },
      new AbortController().signal
    )
  ).rejects.toThrow("edited")
  expect(api.complete).not.toHaveBeenCalled()
})
