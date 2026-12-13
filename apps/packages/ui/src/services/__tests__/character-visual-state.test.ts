import { afterEach, expect, it, vi } from "vitest"
import {
  beginCharacterVisualTurn,
  retireCharacterVisualTurn,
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
