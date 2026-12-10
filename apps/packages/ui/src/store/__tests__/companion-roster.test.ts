import { beforeEach, describe, expect, it } from "vitest"

import {
  loadCompanionRosterConfig,
  resolveOrderedCompanionRoster,
  saveCompanionRosterConfig,
  setGlobalDefaultPersona,
  togglePinnedPersona
} from "../companion-roster"

describe("companion-roster store", () => {
  beforeEach(() => {
    localStorage.clear()
  })

  it("persists global default and pinned personas per account scope", () => {
    let config = loadCompanionRosterConfig("acct:1")
    config = setGlobalDefaultPersona(config, "persona-archivist")
    config = togglePinnedPersona(config, "persona-tutor", "Study")
    config = togglePinnedPersona(config, "persona-ops", "Ops")
    saveCompanionRosterConfig("acct:1", config)

    const loaded = loadCompanionRosterConfig("acct:1")
    const otherScope = loadCompanionRosterConfig("acct:2")

    expect(loaded.globalDefaultPersonaId).toBe("persona-archivist")
    expect(loaded.pinnedPersonas).toEqual([
      { personaId: "persona-tutor", roleLabel: "Study" },
      { personaId: "persona-ops", roleLabel: "Ops" }
    ])
    expect(otherScope.globalDefaultPersonaId).toBeNull()
    expect(otherScope.pinnedPersonas).toEqual([])
  })

  it("orders Global Default, active Floating Buddy, Pinned, and Workspace-bound Personas and caps visible rows at 4", () => {
    const catalog = [
      { id: "p-alpha", name: "Alpha" },
      { id: "p-beta", name: "Beta" },
      { id: "p-gamma", name: "Gamma" },
      { id: "p-delta", name: "Delta" },
      { id: "p-epsilon", name: "Epsilon" }
    ]

    const roster = resolveOrderedCompanionRoster({
      catalog,
      workspaceBindings: [
        { workspaceId: "ws-1", workspaceName: "Research", personaId: "p-delta" }
      ],
      config: {
        globalDefaultPersonaId: "p-epsilon",
        pinnedPersonas: [{ personaId: "p-gamma", roleLabel: "Study" }]
      },
      activeFloatingBuddyPersonaId: "p-beta",
      nudgeCountsByPersonaId: { "p-gamma": 2 }
    })

    expect(roster.totalCount).toBe(5)
    expect(roster.visibleEntries).toHaveLength(4)
    expect(roster.overflowCount).toBe(1)
    expect(roster.visibleEntries.map((e) => e.id)).toEqual([
      "p-epsilon", // Global Default
      "p-beta",    // Active Floating Buddy
      "p-gamma",   // Pinned
      "p-delta"    // Workspace-bound
    ])
    expect(roster.visibleEntries[0].isGlobalDefault).toBe(true)
    expect(roster.visibleEntries[1].isFloatingBuddy).toBe(true)
    expect(roster.visibleEntries[2].nudgeCount).toBe(2)
    expect(roster.visibleEntries[3].boundWorkspaces).toEqual([
      { id: "ws-1", name: "Research" }
    ])
  })
})
