import { afterEach, expect, it, vi } from "vitest"
import {
  beginCharacterVisualTurn,
  retireCharacterVisualTurn,
  shareableCharacterStates,
  subscribeVisualHosts,
  subscribeCharacterVisualHost
} from "../character-visual-state"

const target = { ownerKey: "owner", conversationId: "chat", characterId: "9" }
const host = () => ({
  ...target,
  accepts: vi.fn((state: string) => ["sad-smile", "joy"].includes(state)),
  clear: vi.fn(),
  present: vi.fn()
})
const attempt = (attemptId = "turn", stop = new AbortController()) =>
  beginCharacterVisualTurn({ ...target, attemptId, signal: stop.signal })

afterEach(retireCharacterVisualTurn)

it("releases the latest eligible ordinal once, preserving repeats at the same offset", () => {
  const buddy = host()
  const unsubscribe = subscribeCharacterVisualHost(buddy)
  try {
    const turn = attempt()
    const states = ["joy", "sad-smile", "joy", "speaking", "unknown", "sad-smile"]
    states.forEach((state, ordinal) => turn.event({ state, at_char: 0 }, ordinal))
    turn.event({ state: "sad-smile", at_char: 0 }, 1)
    expect(buddy.present).not.toHaveBeenCalled()
    turn.settle(() => true)
    turn.settle(() => true)
    expect(buddy.present).toHaveBeenCalledExactlyOnceWith("joy", expect.any(Function))
    expect(buddy.accepts).not.toHaveBeenCalledWith("speaking")
    expect(buddy.accepts.mock.calls.map(([state]) => state)).toEqual(["joy", "sad-smile", "joy", "unknown"])
  } finally {
    unsubscribe()
  }
})

it.each(["ownerKey", "conversationId", "characterId"] as const)(
  "never sends events to a different %s", (field) => {
    const buddy = host()
    const unsubscribe = subscribeCharacterVisualHost({ ...buddy, [field]: "foreign" })
    try {
      const turn = attempt()
      turn.event({ state: "joy", at_char: 0 }, 0)
      turn.settle(() => true)
      expect(buddy.accepts).not.toHaveBeenCalled()
      expect(buddy.present).not.toHaveBeenCalled()
    } finally {
      unsubscribe()
    }
  }
)

it("does not transfer candidates to a replacement subscription with identical IDs", () => {
  const buddy = host()
  const unsubscribe = subscribeCharacterVisualHost(buddy)
  const turn = attempt()
  turn.event({ state: "joy", at_char: 0 }, 0)
  unsubscribe()
  const remove = subscribeCharacterVisualHost(buddy)
  try {
    turn.event({ state: "sad-smile", at_char: 2 }, 1)
    turn.settle(() => true)
    expect(buddy.present).not.toHaveBeenCalled()
  } finally {
    remove()
  }
})

it("retires on stop, lost authority, and supersession even after a successful receipt", () => {
  const buddy = host()
  const remove = subscribeCharacterVisualHost(buddy)
  try {
    const stop = new AbortController()
    const stopped = attempt("one", stop)
    stopped.event({ state: "joy", at_char: 0 }, 0)
    stop.abort()
    stopped.settle(() => true)
    const stale = attempt("two")
    stale.event({ state: "joy", at_char: 0 }, 0)
    stale.settle(() => false)
    const replaced = attempt("three")
    replaced.event({ state: "joy", at_char: 0 }, 0)
    const live = attempt("four")
    replaced.settle(() => true)
    expect(buddy.present).not.toHaveBeenCalled()
    live.event({ state: "joy", at_char: 0 }, 0)
    live.settle(() => true)
    const current = buddy.present.mock.calls[0][1]
    expect(current()).toBe(true)
    attempt("five")
    expect(current()).toBe(false)
    expect(buddy.clear).toHaveBeenCalled()
  } finally {
    remove()
  }
})

it("isolates failed artwork from settlement and the next turn", () => {
  const buddy = host()
  const remove = subscribeCharacterVisualHost(buddy)
  const fail = () => { throw new Error("renderer failed") }
  const broken = subscribeCharacterVisualHost({
    ...buddy, accepts: fail, clear: fail, present: fail
  })
  try {
    const turn = attempt()
    turn.event({ state: "joy", at_char: 0 }, 0)
    turn.settle(() => true)
    expect(buddy.present).toHaveBeenCalledOnce()
    expect(() => attempt("next")).not.toThrow()
  } finally {
    remove()
    broken()
  }
})

const attemptId = "57a29a5e-7f4a-4a8f-8451-3f24b22802b0"
const toolTurn = (allowSharing = () => true) => beginCharacterVisualTurn({
  ...target, attemptId, signal: new AbortController().signal, allowSharing
})
const ack = { tldw_visual_mode_v1: { attempt_id: attemptId, mode: "tool" } }
const toolEvent = (state: string, call_id: string) => ({
  tldw_visual_state_v1: { attempt_id: attemptId, call_id, state }
})
const artwork = () => ({
  ...host(),
  shareableStates: () => ["joyful", "curious", "thinking", "secret", "broken", "curious"],
  accepts: (state: string) => state !== "broken"
})

it("offers only exact, safe, opted-in states and never crosses hosts", () => {
  const buddy = artwork()
  const other = { ...artwork(), shareableStates: () => ["joyful"] }
  const remove = subscribeCharacterVisualHost(buddy)
  const detach = subscribeCharacterVisualHost(other)
  try {
    expect(shareableCharacterStates("owner", "chat", "9").sort()).toEqual(["curious", "joyful"])
    expect(shareableCharacterStates("owner", "chat", "snapshot:chat")).toEqual([])
    expect(attempt().offer).toBeUndefined()
    expect(toolTurn(() => false).offer).toBeUndefined()
    const turn = toolTurn()
    expect(JSON.parse(turn.offer!)).toEqual({
      version: 1, attempt_id: attemptId, surface: "playground", states: expect.arrayContaining(["joyful", "curious"])
    })
    turn.frame(ack, false)
    turn.event({ state: "joyful", at_char: 0 }, 0)
    turn.frame(toolEvent("curious", "a"), true)
    turn.frame(toolEvent("joyful", "a"), true)
    expect(turn.liveState).toBe("curious")
    turn.settle(() => true)
    expect(buddy.present).toHaveBeenCalledExactlyOnceWith("curious", expect.any(Function))
    expect(other.present).not.toHaveBeenCalled()
  } finally {
    remove()
    detach()
  }
})

it("bounds offers and counts only valid admitted calls against the turn budget", () => {
  const buddy = { ...artwork(), shareableStates: () => Array.from({ length: 25 }, (_, i) => "s" + i) }
  const remove = subscribeCharacterVisualHost(buddy)
  try {
    const turn = toolTurn()
    const states: string[] = JSON.parse(turn.offer!).states
    expect(states).toHaveLength(16)
    expect(turn.offer!.length).toBeLessThanOrEqual(2048)
    turn.frame(ack, false)
    turn.frame(toolEvent(states[0], "early"), false)
    turn.frame(toolEvent("unknown", "a"), true)
    turn.frame(toolEvent(states[0], "bad id"), true)
    turn.frame({ ...toolEvent(states[0], "x"), choices: [] }, true)
    turn.frame({ tldw_visual_state_v1: { attempt_id: "other", state: states[0], call_id: "z" } }, true)
    expect(turn.liveState).toBeNull()
    states.forEach((state, i) => turn.frame(toolEvent(state, String(i)), true))
    expect(turn.liveState).toBe(states[4])
    turn.settle(() => true)
    expect(buddy.present).toHaveBeenCalledExactlyOnceWith(states[4], expect.any(Function))
  } finally {
    remove()
  }
})

it.each([
  { choices: [{ delta: { content: "Hi" } }] },
  { tldw_visual_mode_v1: { attempt_id: attemptId, mode: "text" } },
  { tldw_visual_mode_v1: { attempt_id: "stale", mode: "tool" } }
])("keeps text mode when a valid acknowledgement did not precede content", (first) => {
  const buddy = artwork()
  const remove = subscribeCharacterVisualHost(buddy)
  try {
    const turn = toolTurn()
    turn.frame(first, true)
    turn.frame(ack, true)
    turn.frame(toolEvent("curious", "a"), true)
    turn.event({ state: "joyful", at_char: 0 }, 0)
    expect(turn.liveState).toBeUndefined()
    turn.settle(() => true)
    expect(buddy.present).toHaveBeenCalledExactlyOnceWith("joyful", expect.any(Function))
  } finally {
    remove()
  }
})

it("does not transfer accepted calls to an identical replacement host or fall back to text", () => {
  const buddy = artwork()
  const remove = subscribeCharacterVisualHost(buddy)
  const turn = toolTurn()
  turn.frame(ack, false)
  turn.frame(toolEvent("curious", "a"), true)
  remove()
  const detach = subscribeCharacterVisualHost(buddy)
  try {
    turn.frame(toolEvent("curious", "b"), true)
    turn.event({ state: "joyful", at_char: 0 }, 0)
    expect(turn.liveState).toBeNull()
    turn.settle(() => true)
    expect(buddy.present).not.toHaveBeenCalled()
  } finally {
    detach()
  }
})

it("notifies permission controls only on mount and unmount", () => {
  const change = vi.fn()
  const stop = subscribeVisualHosts(change)
  try {
    const remove = subscribeCharacterVisualHost(artwork())
    toolTurn()
    remove()
    expect(change).toHaveBeenCalledTimes(2)
  } finally {
    stop()
  }
})

it("retires a negotiated attempt even when a replacement grant has the same states", () => {
  const buddy = artwork()
  const remove = subscribeCharacterVisualHost(buddy)
  let replaced = () => {}
  try {
    const turn = beginCharacterVisualTurn({
      ...target, attemptId, signal: new AbortController().signal, allowSharing: () => true,
      watchSharing: changed => { replaced = changed; return () => {} }
    })
    turn.frame(ack, true)
    turn.frame(toolEvent("curious", "a"), true)
    expect(turn.liveState).toBe("curious")
    replaced()
    turn.frame(toolEvent("joyful", "b"), true)
    expect(turn.liveState).toBeNull()
    turn.settle(() => true)
    expect(buddy.present).not.toHaveBeenCalled()
  } finally {
    remove()
  }
})

it("retains another bound host's own candidate after the latest recipient unmounts", () => {
  const first = { ...artwork(), shareableStates: () => ["curious"] }
  const last = { ...artwork(), shareableStates: () => ["joyful"] }
  const remove = subscribeCharacterVisualHost(first)
  const detach = subscribeCharacterVisualHost(last)
  try {
    const turn = toolTurn()
    turn.frame(ack, true)
    turn.frame(toolEvent("curious", "a"), true)
    turn.frame(toolEvent("joyful", "b"), true)
    detach()
    expect(turn.liveState).toBeNull()
    turn.settle(() => true)
    expect(first.present).toHaveBeenCalledExactlyOnceWith("curious", expect.any(Function))
    expect(last.present).not.toHaveBeenCalled()
  } finally {
    remove()
    detach()
  }
})
