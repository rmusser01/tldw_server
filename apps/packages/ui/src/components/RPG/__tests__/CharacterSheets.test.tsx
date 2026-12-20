import "@testing-library/jest-dom/vitest"
import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { CharacterSheets } from "../CharacterSheets"

const request = vi.hoisted(() => vi.fn())
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: {} }))

const session = {
  id: 2,
  campaign_id: 9,
  title: "Southbound",
  adapter_key: "dnd5e_srd",
  status: "active",
  version: 4,
  last_event_sequence: 7,
  current_snapshot_version: 3,
  linked_chat_id: null,
  pending_proposal_count: 0
}
const scores = { str: 10, dex: 16, con: 10, int: 10, wis: 10, cha: 10 }
const hero = {
  name: "Morgan",
  actor_id: "a",
  sheet: {
    system: "dnd5e_srd",
    attributes: scores,
    resources: { hp: { current: 4, maximum: 9 } },
    level: 2,
    abilities: ["Scout"]
  }
}
const fate = {
  ...hero,
  sheet: {
    system: "fate",
    attributes: { Notice: 3, Lore: 2 },
    resources: { fate_points: { current: 1, maximum: 3 } },
    level: 0,
    abilities: []
  }
}
function mount(
  actors: unknown,
  adapter_key = session.adapter_key,
  readOnly = false
) {
  const client = new QueryClient()
  const view = (last_event_sequence: number) => (
    <QueryClientProvider client={client}>
      <CharacterSheets
        actors={actors}
        session={{ ...session, adapter_key, last_event_sequence }}
        readOnly={readOnly}
      />
    </QueryClientProvider>
  )
  const { rerender } = render(view(7))
  return () => rerender(view(8))
}

function click(name: string) {
  const control = screen.getByText(name, { selector: "button" })
  expect(control).toHaveAccessibleName(name)
  fireEvent.click(control)
}
const set = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } })
const expand = () => fireEvent.click(screen.getByText("Morgan"))
async function saved(payload: object) {
  await waitFor(() => expect(request).toHaveBeenCalledTimes(1))
  expect(request.mock.calls[0][0]).toMatchObject({
    path: "/api/v1/rpg/sessions/2/events",
    method: "POST",
    headers: { "Idempotency-Key": expect.any(String) },
    body: {
      expected_last_event_sequence: 7,
      events: [{ event_type: "actor.upserted", event_payload: payload }]
    }
  })
}

beforeEach(() => {
  request.mockReset().mockResolvedValue({ committed_events: [] })
})

describe("Character sheets", () => {
  it.each([
    ["dnd5e_srd", "dex", 15, "hp", 10],
    ["pf2e", "dex", 3, "hp", 18],
    ["fate", "Notice", 3, "fate_points", 3]
  ] as const)(
    "previews and commits a guided %s hero and gear as one command",
    async (system, key, score, pool, maximum) => {
      mount({}, system)
      click("Guided creation")
      expect(
        screen.getByRole("button", { name: "Review character" })
      ).toBeDisabled()
      set("Adventurer name", "Jun")
      set("Origin", "Courier")
      click("Review character")
      expect(request).not.toHaveBeenCalled()
      expect(screen.getByText(/Travel satchel/)).toBeVisible()
      click("Create character")
      await waitFor(() => expect(request).toHaveBeenCalledOnce())
      const events = request.mock.calls[0][0].body.events
      expect(events[0].event_payload).toMatchObject({
        name: "Jun",
        origin: "Courier",
        sheet: {
          system,
          attributes: { [key]: score },
          resources: { [pool]: { current: maximum, maximum } }
        }
      })
      expect(events[1]).toMatchObject({
        event_type: "inventory.item.upserted",
        event_payload: {
          name: "Travel satchel",
          actor_id: events[0].event_payload.actor_id,
          quantity: 1
        }
      })
    }
  )
  it("previews advancement without healing old damage or replacing the rest of the sheet", async () => {
    mount({ a: hero })
    expand()
    click("Advance level")
    set("New ability", "Trail craft")
    click("Confirm advancement")
    await saved({
      actor_id: "a",
      sheet: {
        ...hero.sheet,
        level: 3,
        resources: { hp: { current: 10, maximum: 15 } },
        abilities: ["Scout", "Trail craft"]
      }
    })
  })
  it("keeps advancement pinned to the reviewed snapshot", () => {
    const advance = mount({ a: fate }, "fate")
    expand()
    click("Advance milestone")
    advance()
    expect(
      screen.getByRole("button", { name: "Confirm advancement" })
    ).toBeDisabled()
    expect(request).not.toHaveBeenCalled()
  })

  it("creates a 5e actor with scores, resources, and one ability per line", async () => {
    mount(undefined)
    click("New character")
    set("Character name", " Morgan ")
    set("DEX", "16")
    set("Maximum 1", "9")
    set("Current 1", "4")
    set("Level", "2")
    set("Abilities", " Scout \n\nSneak attack ")
    click("Save sheet")
    await saved({
      ...hero,
      actor_id: expect.stringMatching(/.+/),
      sheet: { ...hero.sheet, abilities: ["Scout", "Sneak attack"] }
    })
  })
  it("upgrades a legacy actor in place with Pathfinder modifiers", async () => {
    mount({ a: { name: "Morgan", kind: "Scout" } }, "pf2e")
    expand()
    expect(screen.getByText("Scout")).toBeVisible()
    click("Add sheet")
    set("STR", "-3")
    click("Save sheet")
    await saved({
      actor_id: "a",
      name: "Morgan",
      sheet: {
        system: "pf2e",
        level: 1,
        attributes: { str: -3, dex: 0, con: 0, int: 0, wis: 0, cha: 0 }
      }
    })
  })
  it("advances a Fate actor and edits skills and resources without losing other fields", async () => {
    mount({ a: fate }, "fate")
    expand()
    click("Edit sheet")
    set("Milestones", "1")
    click("Add skill")
    set("Skill 3", "Rapport")
    set("Rating 3", "-1")
    set("Current 1", "2")
    click("Add resource")
    set("Resource 2", "Stress")
    set("Maximum 2", "4")
    set("Current 2", "2")
    click("Save sheet")
    await saved({
      ...fate,
      sheet: {
        ...fate.sheet,
        level: 1,
        attributes: { Notice: 3, Lore: 2, Rapport: -1 },
        resources: {
          fate_points: { current: 2, maximum: 3 },
          Stress: { current: 2, maximum: 4 }
        }
      }
    })
  })
  it("blocks overdrawn or duplicate resources, then allows correction", async () => {
    mount({ a: hero })
    expand()
    click("Edit sheet")
    set("Current 1", "10")
    click("Save sheet")
    expect(screen.getByRole("alert")).toHaveTextContent(/maximum/i)
    set("Current 1", "0")
    click("Add resource")
    set("Resource 2", "hp")
    click("Save sheet")
    expect(screen.getByRole("alert")).toHaveTextContent(/unique/i)
    expect(request).not.toHaveBeenCalled()
    click("Remove resource 2")
    click("Save sheet")
    await saved({
      ...hero,
      sheet: { ...hero.sheet, resources: { hp: { current: 0, maximum: 9 } } }
    })
  })
  it("keeps a stale draft visible but prevents overwriting a newer session", () => {
    const advance = mount({ a: hero })
    expand()
    click("Edit sheet")
    set("Level", "3")
    advance()
    expect(screen.getByLabelText("Level")).toHaveValue(3)
    expect(screen.getByRole("alert")).toHaveTextContent(/changed/i)
    expect(screen.getByRole("button", { name: "Save sheet" })).toBeDisabled()
    click("Cancel")
    click("Edit sheet")
    expect(screen.getByLabelText("Level")).toHaveValue(2)
  })
  it("shows saved data without edit or check controls in archived sessions", () => {
    mount({ a: hero }, "dnd5e_srd", true)
    expand()
    expect(screen.getByText("Scout")).toBeVisible()
    expect(screen.getByText(/4 \/ 9/)).toBeVisible()
    expect(screen.queryByRole("button")).toBeNull()
  })
  it("limits a Fate character to 50 skills", () => {
    const attributes = Object.fromEntries(
      Array.from({ length: 50 }, (_, i) => ["Skill " + i, 1])
    )
    mount({ a: { ...fate, sheet: { ...fate.sheet, attributes } } }, "fate")
    expand()
    click("Edit sheet")
    expect(screen.getByText("Add skill")).toBeDisabled()
  })

  it("does not replace an incompatible sheet with defaults", () => {
    mount({ a: fate })
    expand()
    expect(screen.getByRole("alert")).toHaveTextContent(/incompatible/i)
    expect(
      screen.queryByRole("button", { name: /Edit sheet|Add sheet|Roll check/ })
    ).toBeNull()
  })

  it.each([
    [hero, "dex", { dc: 10 }],
    [fate, "Lore", { ladder_target: 2 }]
  ] as const)(
    "resolves $1 from saved sheet fields without submitting a manual bonus",
    async (actor, attribute, target) => {
      request.mockResolvedValueOnce({
        result: { check_label: "Climb", success: true, roll: { total: 17 } }
      })
      mount({ a: actor }, actor.sheet.system)
      expand()
      set("Sheet attribute", attribute)
      set("Check label", "Climb")
      click("Roll check")
      expect(await screen.findByText(/Success/)).toBeVisible()
      const input = request.mock.calls[0][0]
      expect(input.path).toBe("/api/v1/rpg/sessions/2/checks")
      expect(input.body).toEqual({
        actor_id: "a",
        attribute,
        check_label: "Climb",
        ...target,
        expected_last_event_sequence: 7
      })
    }
  )
})
