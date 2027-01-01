import { beforeEach, describe, expect, it } from "vitest"
import { createACPSessionsStore } from "../acp-sessions"
import { SESSION_CONFIG } from "@/services/acp/constants"

const owner = (name: string) => createACPSessionsStore(name, () => true)

describe("owner-scoped ACP session persistence", () => {
  beforeEach(() => localStorage.clear())

  it("does not claim legacy rows or recover them under a new owner's empty server list", () => {
    const legacy = JSON.stringify({ state: { activeSessionId: "collision", sessions: { collision: {
      id: "collision", name: "Unowned history", updates: [], pendingPermissions: [], updatedAt: new Date()
    } } }, version: 1 })
    localStorage.setItem("tldw-acp-sessions", legacy)
    const first = owner("profile-one").getState()
    const id = first.createSession({ name: "Private local session", cwd: "/fixture/one" })
    first.replaceSessionId(id, "collision")
    first.addUpdate("collision", { type: "agent_message", data: { text: "Private local text" } })
    const second = owner("profile-two").getState()
    second.upsertSessionsFromServerList([])
    expect(second.getSessions()).toEqual([])
    expect(owner("profile-two").getState().activeSessionId).toBeNull()
    expect(owner("profile-one").getState().getSession("collision")?.updates[0].data.text).toBe("Private local text")
    expect(localStorage.getItem("tldw-acp-sessions")).toBe(legacy)
  })

  it("retains only the latest 50 updates, redacts transient fields, and expires an old selection on reload", () => {
    const state = owner("profile").getState()
    const id = state.createSession({ name: "Offline session", cwd: "/fixture" })
    state.updateSessionMetadata(id, { sshUser: "ephemeral", sandboxRunId: "run" })
    for (let turn = 0; turn < 55; turn++) {
      state.addUpdate(id, { type: "agent_message", data: { turn } })
    }
    const resumed = owner("profile").getState()
    const retained = resumed.getSession(id)!
    expect(resumed.activeSessionId).toBe(id)
    expect(retained.updates.map(update => update.data.turn)).toEqual(Array.from({ length: 50 }, (_, i) => i + 5))
    expect(retained).toMatchObject({ sshUser: null, sandboxRunId: null, pendingPermissions: [], state: "disconnected" })
    const key = localStorage.key(0)!
    const serialized = JSON.parse(localStorage.getItem(key)!)
    serialized.state.sessions[id].updatedAt = new Date(Date.now() - SESSION_CONFIG.SESSION_EXPIRY_MS - 10_000).toISOString()
    localStorage.setItem(key, JSON.stringify(serialized))
    const expired = owner("profile").getState()
    expect(expired.activeSessionId).toBeNull()
    expect(expired.getSession(id)).toBeUndefined()
  })

  it("ignores writes from a retired instance after the same owner opens again", () => {
    let current = true
    const original = createACPSessionsStore("profile", () => current).getState()
    const id = original.createSession({ name: "Saved", cwd: "/fixture" })
    current = false
    const next = owner("profile").getState()
    next.addUpdate(id, { type: "agent_message", data: { text: "Current turn" } })
    original.addUpdate(id, { type: "agent_message", data: { text: "Late turn" } })
    expect(owner("profile").getState().getSession(id)?.updates.map(update => update.data.text)).toEqual(["Current turn"])
  })
})
