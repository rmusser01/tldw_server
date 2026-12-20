import "@testing-library/jest-dom/vitest"
import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { CustomParty, CustomRules } from "../CustomRules"

const request = vi.hoisted(() => vi.fn())
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: {} }))

const rules = {
  name: "Tides",
  version: 3,
  dice: "2d6",
  comparison: "at_most" as const,
  attributes: ["Grit", "Sea lore"]
}
const campaign = {
  id: 9,
  title: "Away",
  default_adapter_key: "fate",
  version: 4,
  status: "active"
}
const session = {
  id: 2,
  campaign_id: 9,
  title: "Shore",
  adapter_key: "fate",
  status: "active",
  version: 4,
  last_event_sequence: 7,
  current_snapshot_version: 3,
  linked_chat_id: null,
  pending_proposal_count: 0
}
const hero = {
  actor_id: "a",
  name: "Morgan",
  sheet: {
    system: "custom",
    attributes: { Grit: 0, "Sea lore": -2 },
    resources: { points: { current: 4, maximum: 9 } },
    level: 0,
    abilities: []
  }
}
function mount(view: (revision: number) => React.ReactNode) {
  const client = new QueryClient()
  const ui = (revision: number) => (
    <QueryClientProvider client={client}>{view(revision)}</QueryClientProvider>
  )
  const { rerender } = render(ui(0))
  return () => rerender(ui(1))
}
const click = (name: string) =>
  fireEvent.click(screen.getByRole("button", { name }))
const set = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } })
function editor(configured = false) {
  const advance = mount((revision) => (
    <CustomRules
      campaign={{
        ...campaign,
        version: 4 + revision,
        custom_rules: configured ? rules : null
      }}
      readOnly={false}
    />
  ))
  fireEvent.click(screen.getByText(/Custom rules/))
  return advance
}
function party(actors: unknown, readOnly = false) {
  return mount((revision) => (
    <CustomParty
      session={{ ...session, last_event_sequence: 7 + revision }}
      actors={actors}
      rules={rules}
      readOnly={readOnly}
    />
  ))
}
async function sent(path: string, body: object, method = "POST") {
  await waitFor(() => expect(request).toHaveBeenCalledTimes(1))
  expect(request.mock.calls[0][0]).toMatchObject({
    path: "/api/v1/rpg/" + path,
    method,
    headers: { "Idempotency-Key": expect.any(String) }
  })
  expect(request.mock.calls[0][0].body).toEqual(body)
}
beforeEach(() => {
  request.mockReset().mockResolvedValue({ committed_events: [] })
})

describe("Custom campaign rules", () => {
  it("validates names and dice before selecting a version for future sessions", async () => {
    editor()
    set("Game name", " Tides ")
    set("Version", "3")
    set("Dice", "21d6")
    set("Success", "at_most")
    set("Attributes", "Grit\n Grit ")
    click("Save rules")
    expect(screen.getByRole("alert")).toBeVisible()
    set("Dice", "2d6")
    click("Save rules")
    expect(screen.getByRole("alert")).toHaveTextContent(/distinct|unique/i)
    set("Attributes", "Grit\n Sea lore ")
    for (const dice of ["1d1", "1d101", "2d6+1", "21d6"]) {
      set("Dice", dice)
      click("Save rules")
      expect(screen.getByRole("alert")).toHaveTextContent(/dice/i)
    }
    set("Dice", "2d6")
    click("Save rules")
    await sent(
      "campaigns/9",
      { expected_version: 4, custom_rules: rules },
      "PATCH"
    )
  })
  it("blocks replacing the current version and allows returning to bundled rules", async () => {
    editor(true)
    set("Version", "3")
    set("Dice", "3d6")
    click("Save rules")
    expect(screen.getByRole("alert")).toHaveTextContent(/version/i)
    click("Use bundled rules")
    await sent(
      "campaigns/9",
      { expected_version: 4, custom_rules: null },
      "PATCH"
    )
  })
  it("protects a pending draft after a campaign refresh", () => {
    const advance = editor(true)
    set("Game name", "Sunset")
    advance()
    expect(screen.getByLabelText("Game name")).toHaveValue("Sunset")
    expect(screen.getByRole("button", { name: "Save rules" })).toBeDisabled()
    click("Discard draft")
    expect(screen.getByLabelText("Game name")).toHaveValue("Tides")
  })
  it("shows the current game in an archived campaign without write controls", () => {
    mount(() => (
      <CustomRules campaign={{ ...campaign, custom_rules: rules }} readOnly />
    ))
    expect(screen.getByText(/Tides v3/)).toBeVisible()
    expect(screen.queryByRole("button")).toBeNull()
  })
})

describe("Custom party", () => {
  it("creates a character using this session's exact attributes and validates points", async () => {
    party(undefined)
    click("New character")
    set("Character name", " Morgan ")
    set("Sea lore", "-2")
    set("Level", "0")
    set("Current points", "4")
    set("Maximum points", "3")
    click("Save sheet")
    expect(screen.getByRole("alert")).toHaveTextContent(/maximum/i)
    set("Maximum points", "9")
    click("Save sheet")
    await sent("sessions/2/events", {
      expected_last_event_sequence: 7,
      events: [
        {
          event_type: "actor.upserted",
          event_payload: { ...hero, actor_id: expect.any(String) }
        }
      ]
    })
  })
  it("prevents stale edits, then updates an existing actor in place", async () => {
    const advance = party({ a: hero })
    fireEvent.click(screen.getByText("Morgan"))
    click("Edit sheet")
    set("Level", "5")
    advance()
    expect(screen.getByRole("button", { name: "Save sheet" })).toBeDisabled()
    expect(screen.getByLabelText("Level")).toHaveValue(5)
    click("Cancel")
    click("Edit sheet")
    set("Level", "1")
    click("Save sheet")
    await sent("sessions/2/events", {
      expected_last_event_sequence: 8,
      events: [
        {
          event_type: "actor.upserted",
          event_payload: { ...hero, sheet: { ...hero.sheet, level: 1 } }
        }
      ]
    })
  })
  it("preserves abilities and extra pools when editing points", async () => {
    const sheet = {
      ...hero.sheet,
      abilities: ["Scout"],
      resources: { ...hero.sheet.resources, morale: { current: 2, maximum: 3 } }
    }
    party({ a: { ...hero, sheet } })
    fireEvent.click(screen.getByText("Morgan"))
    click("Edit sheet")
    set("Current points", "0")
    click("Save sheet")
    await sent("sessions/2/events", {
      expected_last_event_sequence: 7,
      events: [
        {
          event_type: "actor.upserted",
          event_payload: {
            ...hero,
            sheet: {
              ...sheet,
              resources: {
                ...sheet.resources,
                points: { current: 0, maximum: 9 }
              }
            }
          }
        }
      ]
    })
  })
  it("checks the stored modifier and shows the server's result", async () => {
    request.mockResolvedValueOnce({
      result: { success: true, check_label: "Find reef", roll: { total: 5 } }
    })
    party({ a: hero })
    fireEvent.click(screen.getByText("Morgan"))
    set("Sheet attribute", "Sea lore")
    expect(screen.getByLabelText("Target")).toHaveAttribute("max", "2100")
    set("Target", "6")
    set("Check label", "Find reef")
    click("Roll check")
    expect(await screen.findByText(/Find reef · Success/)).toBeVisible()
    await sent("sessions/2/checks", {
      expected_last_event_sequence: 7,
      actor_id: "a",
      attribute: "Sea lore",
      dc: 6,
      check_label: "Find reef"
    })
  })
  it("keeps the pinned rules and points visible after archiving", () => {
    party({ a: hero }, true)
    expect(screen.getByText(/Tides v3/)).toBeVisible()
    fireEvent.click(screen.getByText("Morgan"))
    expect(screen.getByText(/4 \/ 9/)).toBeVisible()
    expect(screen.getByText("Sea lore")).toBeVisible()
    expect(screen.queryByRole("button")).toBeNull()
  })
  it("cannot overwrite an incompatible sheet", () => {
    party({ a: { name: "Morgan", sheet: { system: "fate" } } })
    fireEvent.click(screen.getByText("Morgan"))
    expect(screen.getByRole("alert")).toHaveTextContent(/incompatible/i)
    expect(screen.queryByText("Edit sheet")).toBeNull()
  })
})

it("can supply homebrew ammunition without modifying points", async () => {
  party({ a: hero })
  fireEvent.click(screen.getByText("Morgan"))
  click("Edit sheet")
  set("Current ammo", "3")
  set("Maximum ammo", "2")
  click("Save sheet")
  expect(screen.getByRole("alert")).toHaveTextContent(/ammo/i)
  set("Maximum ammo", "8")
  click("Save sheet")
  await sent("sessions/2/events", {
    expected_last_event_sequence: 7,
    events: [
      {
        event_type: "actor.upserted",
        event_payload: {
          ...hero,
          sheet: {
            ...hero.sheet,
            resources: {
              ...hero.sheet.resources,
              ammo: { current: 3, maximum: 8 }
            }
          }
        }
      }
    ]
  })
})
