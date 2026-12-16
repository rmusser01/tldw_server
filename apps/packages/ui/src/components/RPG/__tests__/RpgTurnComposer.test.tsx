import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { RpgTurnComposer } from "../RpgTurnComposer"

const api = vi.hoisted(() => ({
  session: vi.fn(),
  lookup: vi.fn(),
  roll: vi.fn(),
  propose: vi.fn(),
  getChat: vi.fn(),
  appendRoleplayResumeInput: vi.fn(),
  completeCharacterChatTurn: vi.fn()
}))
vi.mock("@/services/tldw/rpg", () => ({ rpg: api }))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: api }))
vi.mock("@/services/service-prompts", () => ({
  loadServicePromptSnapshot: async (
    _ids: string[],
    { signal }: { signal: AbortSignal }
  ) => ({
    requestScope: {},
    scopeSignal: signal,
    scopeKey: owner,
    release: vi.fn()
  })
}))
vi.mock("@/services/tldw/server-capabilities", () => ({
  getServerCapabilities: async () => ({ hasRoleplayResumeV1: true })
}))

const session = {
  id: 12,
  linked_chat_id: "chat",
  status: "active",
  adapter_key: "dnd5e_srd",
  last_event_sequence: 7
}
const check = {
  narration: "The water rises.",
  check: { check_label: "Swim", modifier: 2, dc: 12 }
}
const result = {
  check_label: "Swim",
  roll: { total: 17, values: [15], modifier: 2 },
  target: 12,
  success: true
}
const events = [
  {
    event_type: "note.added",
    event_payload: { note_id: "crossing", text: "Reached shore" }
  }
]
const final = { narration: "You reach the shore.", events }
let owner: string
let replies: string[]
describe("linked RPG actions", () => {
  beforeEach(() => {
    vi.resetAllMocks()
    owner = "owner"
    replies = []
    api.session.mockResolvedValue(session)
    api.lookup.mockResolvedValue({
      results: [
        {
          citation: { source_title: "River rules", snippet_id: "swim-1" },
          text: "Crossing costs effort."
        }
      ]
    })
    api.roll.mockResolvedValue({ result, event_id: 33 })
    api.getChat.mockResolvedValue({
      id: "chat",
      scope_type: "global",
      workspace_id: null,
      resume_eligible: true,
      resume_ineligible_reason: null,
      settings_version: 1,
      history_version: 1,
      behavior_snapshot: {
        status: "valid",
        schema_version: 1,
        digest: "sha256:" + "b".repeat(64)
      },
      tail: { message_id: null, message_version: null }
    })
    api.appendRoleplayResumeInput.mockImplementation(async (_, input) => ({
      conversation_id: "chat",
      version: 1,
      message_id: input.message_id,
      message_version: 1,
      parent_message_id: input.expected.tail.message_id,
      fence: {
        ...input.expected,
        history_version: input.expected.history_version + 1,
        tail: { message_id: input.message_id, message_version: 1 }
      }
    }))
    api.completeCharacterChatTurn.mockImplementation(
      async (_, { tldw_roleplay_resume_v1: req }) => ({
        chat_id: "chat",
        character_id: 4,
        saved: true,
        provider: "local",
        model: "test",
        user_message_id: req.input_message_id,
        assistant_message_id: req.assistant_message_id,
        assistant_content: replies.shift() ?? "The bell rings.",
        tldw_roleplay_resume_v1: {
          version: 1,
          input_message_id: req.input_message_id,
          input_message_version: 1,
          assistant_message_id: req.assistant_message_id,
          assistant_message_version: 1,
          expected: req.expected,
          unsaved_reason: null,
          fence: {
            ...req.expected,
            history_version: req.expected.history_version + 1,
            tail: { message_id: req.assistant_message_id, message_version: 1 }
          }
        }
      })
    )
  })
  const send = (gm = false) => {
    const view = render(
      <RpgTurnComposer sessionId={12} chatId="chat" onRefresh={vi.fn()} />
    )
    if (gm) fireEvent.click(screen.getByRole("checkbox", { name: /AI GM/ }))
    fireEvent.change(screen.getByRole("textbox"), {
      target: { value: "Wait for the boat" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send action" }))
    return view
  }
  it("sends the explicit RPG session with the saved action and reuses the same turn on retry", async () => {
    api.completeCharacterChatTurn.mockRejectedValueOnce(new Error("offline"))
    send()
    fireEvent.click(await screen.findByRole("button", { name: "Retry turn" }))
    expect(await screen.findByText("The bell rings.")).toBeTruthy()
    expect(api.appendRoleplayResumeInput).toHaveBeenCalledTimes(1)
    const [first, retry] = api.completeCharacterChatTurn.mock.calls
    expect(api.lookup).not.toHaveBeenCalled()
    expect(api.appendRoleplayResumeInput.mock.calls[0][1].content).toBe(
      "Wait for the boat"
    )
    expect(first[1].tldw_roleplay_resume_v1.rpg_session_id).toBe(12)
    expect(retry[1]).toEqual(first[1])
  })
  it("does not append to a previously linked chat after another tab unlinks it", async () => {
    api.session.mockResolvedValue({ linked_chat_id: null, status: "active" })
    send()
    await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy())
    expect(api.appendRoleplayResumeInput).not.toHaveBeenCalled()
  })
  it("stops before append when the saved conversation is unavailable", async () => {
    api.getChat.mockResolvedValue(null)
    send()
    await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy())
    expect(api.appendRoleplayResumeInput).not.toHaveBeenCalled()
  })
  function slowGM() {
    const initial = api.getChat.getMockImplementation()!
    let state: "waiting" | "saved" | "changed" = "waiting"
    api.completeCharacterChatTurn.mockImplementationOnce(
      () =>
        new Promise((_, reject) =>
          setTimeout(
            () =>
              reject(
                Object.assign(new Error("Request timed out."), {
                  code: "REQUEST_TIMEOUT",
                  status: 0
                })
              ),
            10_000
          )
        )
    )
    api.getChat.mockImplementation(async () => {
      const summary = await initial()
      const request =
        api.completeCharacterChatTurn.mock.calls[0]?.[1]
          ?.tldw_roleplay_resume_v1
      if (!request) return summary
      const fence = request.expected
      return {
        ...summary,
        history_version: fence.history_version + Number(state !== "waiting"),
        tail:
          state === "waiting"
            ? fence.tail
            : {
                message_id:
                  state === "saved"
                    ? request.assistant_message_id
                    : "another-turn",
                message_version: 1
              }
      }
    })
    return (next: typeof state) => {
      state = next
    }
  }

  const tick = (ms: number) =>
    act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })

  it("waits past ten seconds and replays only a confirmed saved GM turn", async () => {
    vi.useFakeTimers()
    try {
      const advance = slowGM()
      replies = [JSON.stringify(final)]
      send(true)
      await tick(15_000)
      expect(screen.getByRole("status")).toHaveTextContent(
        /checking.*saved reply/i
      )
      expect(screen.queryByRole("button", { name: "Retry turn" })).toBeNull()
      expect(api.completeCharacterChatTurn).toHaveBeenCalledTimes(1)
      expect(api.getChat.mock.calls.length).toBeGreaterThan(1)
      advance("saved")
      await tick(5000)
      const calls = api.completeCharacterChatTurn.mock.calls
      expect(calls).toHaveLength(2)
      expect(calls[1][1]).toEqual(calls[0][1])
      expect(calls[1][2].requestScope).toBe(calls[0][2].requestScope)
      expect(api.appendRoleplayResumeInput).toHaveBeenCalledTimes(1)
      expect(screen.getAllByText(final.narration)).toHaveLength(1)
      expect(
        screen.getByRole("button", { name: "Queue for review" })
      ).toBeEnabled()
      expect(api.propose).not.toHaveBeenCalled()
      expect(api.roll).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })

  it("never resends a timed out completion when another message advances history", async () => {
    vi.useFakeTimers()
    try {
      const advance = slowGM()
      send(true)
      await tick(11_000)
      advance("changed")
      await tick(5000)
      expect(screen.getByRole("alert")).toHaveTextContent(/changed/i)
      expect(api.completeCharacterChatTurn).toHaveBeenCalledTimes(1)
      expect(api.propose).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })

  it("bounds polling and checks again without generating when no receipt appears", async () => {
    vi.useFakeTimers()
    try {
      slowGM()
      send(true)
      await tick(330_000)
      expect(screen.getByRole("alert")).toHaveTextContent(/no saved reply/i)
      fireEvent.click(screen.getByRole("button", { name: "Check for reply" }))
      await tick(5000)
      expect(api.completeCharacterChatTurn).toHaveBeenCalledTimes(1)
      expect(api.appendRoleplayResumeInput).toHaveBeenCalledTimes(1)
      expect(api.getChat.mock.calls.length).toBeLessThan(100)
    } finally {
      vi.useRealTimers()
    }
  })

  it("stops watching when the composer leaves its account or linked chat", async () => {
    vi.useFakeTimers()
    try {
      const advance = slowGM()
      const view = send(true)
      await tick(15_000)
      const reads = api.getChat.mock.calls.length
      expect(reads).toBeGreaterThan(1)
      view.unmount()
      advance("saved")
      await tick(10_000)
      expect(api.getChat).toHaveBeenCalledTimes(reads)
      expect(api.completeCharacterChatTurn).toHaveBeenCalledTimes(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it("reports an explicit provider failure without polling", async () => {
    api.completeCharacterChatTurn.mockRejectedValueOnce({ status: 502 })
    send(true)
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /GM request failed/i
    )
    expect(api.getChat).toHaveBeenCalledTimes(1)
    expect(api.completeCharacterChatTurn).toHaveBeenCalledTimes(1)
  })

  const click = async (name: string) =>
    fireEvent.click(await screen.findByRole("button", { name }))

  it("asks before rolling and proposes only the saved follow-up against the post-roll session", async () => {
    replies = [JSON.stringify(check), JSON.stringify(final)]
    send(true)
    expect(await screen.findByText("The water rises.")).toBeTruthy()
    expect(screen.getByText(/River rules.*swim-1/)).toBeTruthy()
    expect(screen.getByText("Crossing costs effort.")).toBeTruthy()
    expect(api.lookup).toHaveBeenCalledWith(
      12,
      "Wait for the boat",
      expect.anything()
    )
    expect(api.appendRoleplayResumeInput.mock.calls[0][1].content).toContain(
      "swim-1"
    )
    expect(api.roll).not.toHaveBeenCalled()
    const after = { ...session, last_event_sequence: 8 }
    api.roll.mockImplementationOnce(async () => {
      api.session.mockResolvedValue(after)
      return { result, event_id: 33 }
    })
    await click("Roll check")
    expect(await screen.findByText(final.narration)).toBeTruthy()
    expect(api.roll).toHaveBeenCalledWith(
      expect.any(String),
      session,
      check.check
    )
    expect(screen.getByText("17")).toBeTruthy()
    expect(api.appendRoleplayResumeInput.mock.calls[1][1].content).toContain(
      '"total":17'
    )
    const request =
      api.completeCharacterChatTurn.mock.calls[1][1].tldw_roleplay_resume_v1
    expect(request.rpg_session_id).toBe(12)
    expect(api.propose).not.toHaveBeenCalled()
    api.propose.mockRejectedValueOnce(new Error("timeout"))
    await click("Queue for review")
    await click("Retry proposal")
    expect(await screen.findByText(/Queued for review/)).toBeTruthy()
    expect(api.propose).toHaveBeenCalledWith(
      expect.any(String),
      after,
      "chat",
      request.assistant_message_id,
      events
    )
    expect(api.propose.mock.calls[1]).toEqual(api.propose.mock.calls[0])
  })

  it("retains the roll key and resumes the same narration after an uncertain completion", async () => {
    replies = [JSON.stringify(check), JSON.stringify(final)]
    send(true)
    api.roll.mockRejectedValueOnce(new Error("timeout"))
    await click("Roll check")
    api.roll.mockImplementationOnce(async () => {
      api.session.mockResolvedValue({ ...session, last_event_sequence: 8 })
      return { result, event_id: 33 }
    })
    api.completeCharacterChatTurn.mockRejectedValueOnce(new Error("timeout"))
    await click("Retry check")
    await click("Retry turn")
    expect(await screen.findByText(final.narration)).toBeTruthy()
    expect(api.roll).toHaveBeenCalledTimes(2)
    expect(api.roll.mock.calls[1]).toEqual(api.roll.mock.calls[0])
    expect(api.appendRoleplayResumeInput).toHaveBeenCalledTimes(2)
    expect(api.completeCharacterChatTurn.mock.calls[2][1]).toEqual(
      api.completeCharacterChatTurn.mock.calls[1][1]
    )
    await click("Dismiss")
    expect(api.propose).not.toHaveBeenCalled()
    expect(screen.getByRole("textbox")).toHaveProperty("readOnly", false)
  })

  it.each([
    "bad json",
    JSON.stringify({ ...final, events: Array(6).fill(events[0]) }),
    JSON.stringify({ ...final, narration: "x".repeat(4001) }),
    JSON.stringify({ ...check, events }),
    JSON.stringify({
      ...check,
      check: { check_label: "Swim", skill_bonus: 2, ladder_target: 1 }
    }),
    JSON.stringify({
      ...final,
      events: [
        { event_type: "roll.recorded", event_payload: { roll_id: "fake" } }
      ]
    }),
    JSON.stringify({
      ...final,
      events: [
        {
          ...events[0],
          event_payload: { ...events[0].event_payload, source_type: "user" }
        }
      ]
    })
  ])(
    "refuses malformed, mixed, or unauthorized GM output %#",
    async (invalid) => {
      replies = [invalid]
      send(true)
      expect(await screen.findByRole("alert")).toHaveTextContent(
        /invalid GM reply/i
      )
      expect(api.roll).not.toHaveBeenCalled()
      expect(
        screen.queryByRole("button", { name: "Queue for review" })
      ).toBeNull()
    }
  )

  it("prevents a stale decision from becoming a check", async () => {
    replies = [JSON.stringify(check)]
    send(true)
    await screen.findByText(check.narration)
    api.session.mockResolvedValue({ ...session, last_event_sequence: 8 })
    await click("Roll check")
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /session.*changed/i
    )
    expect(api.roll).not.toHaveBeenCalled()
  })

  it("keeps rejected changes out of the next turn", async () => {
    replies = [
      JSON.stringify(final),
      JSON.stringify({ narration: "A boat arrives.", events: [] })
    ]
    send(true)
    await click("Dismiss")
    fireEvent.change(screen.getByRole("textbox"), {
      target: { value: "Wait here" }
    })
    await click("Send action")
    expect(await screen.findByText("A boat arrives.")).toBeTruthy()
    expect(api.propose).not.toHaveBeenCalled()
    expect(api.lookup).toHaveBeenCalledTimes(2)
    expect(
      api.appendRoleplayResumeInput.mock.calls[1][1].content
    ).not.toContain("Reached shore")
  })
  it("keeps a recorded roll when the GM incorrectly requests another check", async () => {
    replies = [
      JSON.stringify(check),
      JSON.stringify(check),
      JSON.stringify(final)
    ]
    api.roll.mockImplementationOnce(async () => {
      api.session.mockResolvedValue({ ...session, last_event_sequence: 8 })
      return { result }
    })
    send(true)
    await click("Roll check")
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /invalid GM reply/i
    )
    await click("Retry turn")
    expect(await screen.findByText(final.narration)).toBeTruthy()
    expect(api.roll).toHaveBeenCalledTimes(1)
    expect(api.appendRoleplayResumeInput.mock.calls[2][1].content).toContain(
      '"total":17'
    )
  })

  it("does not propose unsaved GM suggestions", async () => {
    const complete = api.completeCharacterChatTurn.getMockImplementation()!
    api.completeCharacterChatTurn.mockImplementationOnce(async (...args) => {
      const receipt = await complete(...args)
      return {
        ...receipt,
        saved: false,
        assistant_message_id: null,
        tldw_roleplay_resume_v1: {
          ...receipt.tldw_roleplay_resume_v1,
          assistant_message_version: null,
          fence: null,
          unsaved_reason: "conflict"
        }
      }
    })
    replies = [JSON.stringify(final)]
    send(true)
    expect(await screen.findByRole("alert")).toHaveTextContent(/not saved/i)
    expect(
      screen.queryByRole("button", { name: "Queue for review" })
    ).toBeNull()
  })

  it("refuses a proposal on another account", async () => {
    replies = [JSON.stringify(final)]
    send(true)
    await screen.findByText(final.narration)
    owner = "other"
    await click("Queue for review")
    expect(await screen.findByRole("alert")).toHaveTextContent(/changed/i)
    expect(api.propose).not.toHaveBeenCalled()
  })

  it("aborts evidence retrieval on unmount without appending a turn", async () => {
    let finish!: () => void
    api.lookup.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finish = () => resolve({ results: [] })
        })
    )
    const view = send(true)
    await waitFor(() => expect(api.lookup).toHaveBeenCalled())
    view.unmount()
    expect(api.lookup.mock.calls[0][2].aborted).toBe(true)
    finish()
    await api.lookup.mock.results[0].value
    expect(api.appendRoleplayResumeInput).not.toHaveBeenCalled()
  })

  it("uses a bounded set of rule excerpts with an adapter-specific sheet request", async () => {
    api.session.mockResolvedValue({ ...session, adapter_key: "fate" })
    api.lookup.mockResolvedValue({
      results: Array.from({ length: 4 }, (_, index) => ({
        citation: { source_title: "Guide", snippet_id: "rule-" + index },
        text: "x".repeat(600) + "hidden"
      }))
    })
    replies = [
      JSON.stringify({
        ...check,
        check: {
          check_label: "Cross",
          ladder_target: 1,
          actor_id: "rook",
          attribute: "Athletics"
        }
      })
    ]
    send(true)
    expect(await screen.findByText(/rook.*Athletics.*Target 1/)).toBeTruthy()
    const content = api.appendRoleplayResumeInput.mock.calls[0][1].content
    expect(content).toContain("rule-2")
    expect(content).not.toContain("rule-3")
    expect(content).not.toContain("hidden")
    expect(content).toContain("ladder_target")
  })

  it("explains a rejection without suggesting that the exact request be retried", async () => {
    replies = [JSON.stringify(final)]
    api.propose.mockRejectedValueOnce({ status: 403 })
    send(true)
    await click("Queue for review")
    expect(await screen.findByRole("alert")).toHaveTextContent(/permission/i)
    expect(screen.queryByRole("button", { name: "Retry proposal" })).toBeNull()
    expect(api.propose).toHaveBeenCalledTimes(1)
  })
})
