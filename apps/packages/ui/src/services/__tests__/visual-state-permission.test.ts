import { describe, expect, it, vi } from "vitest"
import {
  permitVisualStates,
  canShareVisualStates,
  subscribeVisualStatePermission,
  wantsVisualStream
} from "../visual-state-permission"

describe("visual tool permission", () => {
  it("binds one owner, actor, model and exact approved names and forgets on revocation", () => {
    const current = vi.fn(() => true)
    const target = {
      ownerKey: "owner",
      conversationId: "chat",
      characterId: "12",
      isCurrent: current
    }
    const changed = vi.fn()
    const stop = subscribeVisualStatePermission(changed)
    const names = ["joyful", "curious"]
    const valid = () =>
      canShareVisualStates(
        "owner",
        "chat",
        "12",
        ["curious", "joyful"],
        "gpt-4o-mini"
      )
    expect(valid()).toBe(false)
    const revoke = permitVisualStates(target, names, "gpt-4o-mini")
    names.push("private")
    expect(valid()).toBe(true)
    expect(wantsVisualStream("owner", "chat", "12")).toBe(true)
    expect(canShareVisualStates("other", "chat", "12", names)).toBe(false)
    expect(canShareVisualStates("owner", "chat", "12", names)).toBe(false)
    expect(
      canShareVisualStates(
        "owner",
        "chat",
        "12",
        ["joyful", "curious"],
        "gpt-4o"
      )
    ).toBe(false)
    expect(wantsVisualStream("owner", "other", "12")).toBe(false)
    expect(wantsVisualStream("owner", "chat", "13")).toBe(false)
    current.mockReturnValue(false)
    expect(valid()).toBe(false)
    revoke()
    expect(changed).toHaveBeenCalledTimes(2)
    stop()
  })
})
