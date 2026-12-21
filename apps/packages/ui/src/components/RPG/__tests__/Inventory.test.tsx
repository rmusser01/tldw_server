import "@testing-library/jest-dom/vitest"
import React from "react"
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within
} from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { MemoryRouter } from "react-router-dom"
import { beforeEach, expect, it, vi } from "vitest"
import { RpgWorkspace } from "../RpgWorkspace"
import { Inventory } from "../Inventory"
import type { CustomDefinition } from "@/services/tldw/rpg"

const request = vi.hoisted(() => vi.fn())
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { listChatsWithMeta: async () => ({ chats: [], total: 0 }) }
}))

const session = {
  id: 2,
  campaign_id: 9,
  title: "Harbor",
  adapter_key: "fate",
  status: "active",
  version: 4,
  last_event_sequence: 7,
  current_snapshot_version: 3,
  linked_chat_id: null,
  pending_proposal_count: 0
}
const sheet = {
  system: "fate",
  level: 0,
  attributes: { Fight: 3, Notice: 2 },
  resources: { fate_points: { current: 1, maximum: 3 } },
  abilities: []
}
const actors = {
  a: { name: "Ada", sheet },
  b: { name: "Bee", sheet },
  c: { name: "Crow" }
}
const starter = { actor_id: "a", name: "Field journal", quantity: 1 }

beforeEach(() => {
  request.mockReset().mockResolvedValue({ committed_events: [] })
})

it("shows starter gear in the owner's inventory and hides spent items", async () => {
  const campaign = {
    id: 9,
    title: "Paper Sea",
    default_adapter_key: "fate",
    status: "active",
    version: 1
  }
  const inventory = {
    kit: starter,
    used: { actor_id: "a", name: "Flask", quantity: 0 }
  }
  request.mockImplementation(async ({ path }) => {
    switch (path.split("?")[0]) {
      case "/api/v1/rpg/campaigns":
        return { items: [campaign], total_count: 1 }
      case "/api/v1/rpg/campaigns/9/sessions":
        return { items: [session], total_count: 1 }
      case "/api/v1/rpg/sessions/2":
        return session
      case "/api/v1/rpg/sessions/2/snapshot":
        return {
          snapshot: { actors, inventory },
          snapshot_version: 3,
          last_event_sequence: 7
        }
      case "/api/v1/rpg/sessions/2/events":
        return { items: [] }
      default:
        throw new Error("Unexpected request " + path)
    }
  })
  render(
    <MemoryRouter>
      <QueryClientProvider client={new QueryClient()}>
        <RpgWorkspace />
      </QueryClientProvider>
    </MemoryRouter>
  )
  const panel = within(
    await screen.findByRole("region", { name: "Inventory" }, { timeout: 5000 })
  )
  expect(panel.getByText(/Field journal/)).toBeVisible()
  expect(panel.queryByText(/Flask/)).toBeNull()
})

const tonic = {
  actor_id: "a",
  name: "Tonic",
  quantity: 3,
  resource: "fate_points",
  restore: 2
}
const uuid = expect.stringMatching(/^[0-9a-f-]{36}$/i)

function mount(
  inventory: object = {},
  managed_items?: Record<string, string>,
  party: object = actors,
  adapter = "fate",
  custom_rules?: CustomDefinition
) {
  const client = new QueryClient()
  const view = (sequence: number, readOnly: boolean) => (
    <QueryClientProvider client={client}>
      <Inventory
        state={{ actors: party, inventory, managed_items }}
        session={{
          ...session,
          adapter_key: adapter,
          custom_rules,
          last_event_sequence: sequence
        }}
        readOnly={readOnly}
      />
    </QueryClientProvider>
  )
  const { rerender } = render(view(7, false))
  return (sequence: number, readOnly = false) =>
    rerender(view(sequence, readOnly))
}
const set = (name: string, value: string) =>
  fireEvent.change(screen.getByLabelText(name), { target: { value } })
const click = (name: string) =>
  fireEvent.click(screen.getByRole("button", { name }))
const open = (text: RegExp) =>
  fireEvent.click(screen.getByText(text, { selector: "summary" }))

async function recorded(event_type: string, event_payload: object) {
  await waitFor(() => expect(request).toHaveBeenCalledOnce())
  const [call] = request.mock.calls[0]
  expect(call.path).toBe("/api/v1/rpg/sessions/2/events")
  expect(call.body).toEqual({
    expected_last_event_sequence: 7,
    events: [{ event_type, event_payload }]
  })
}

it("requires a sheet before giving gear", () => {
  mount({}, undefined, { c: actors.c })
  expect(screen.getByText(/character sheet/i)).toBeVisible()
  expect(screen.queryByText("Add item")).toBeNull()
})

it.each([
  { option: "", effect: {} },
  { option: "Bonus to Notice", effect: { attribute: "Notice", bonus: 2 } },
  {
    option: "Restore fate points",
    effect: { resource: "fate_points", restore: 2 }
  }
])(
  "adds a named stack with only the selected effect $option",
  async ({ option, effect }) => {
    mount()
    set("Inventory for", "b")
    expect(screen.getByText(/No items/)).toBeVisible()
    open(/Add item/)
    set("Item name", "  Lantern  ")
    set("Quantity", "3")
    if (option) {
      const choice = screen.getByRole<HTMLOptionElement>("option", {
        name: option
      })
      set("Item effect", choice.value)
      set("Amount", "2")
    }
    click("Save item")
    await recorded("inventory.acquired", {
      actor_id: "b",
      item_id: uuid,
      name: "Lantern",
      quantity: 3,
      ...effect
    })
  }
)

it("blocks an empty name, out-of-range quantities and invalid bonuses", async () => {
  mount()
  open(/Add item/)
  set("Item name", "   ")
  click("Save item")
  set("Item name", "Lens")
  for (const quantity of ["0", "1.5", "10000"]) {
    set("Quantity", quantity)
    click("Save item")
  }
  set("Quantity", "1")
  set(
    "Item effect",
    screen.getByRole<HTMLOptionElement>("option", { name: "Bonus to Notice" })
      .value
  )
  set("Amount", "4")
  click("Save item")
  set("Amount", "3")
  click("Save item")
  await recorded("inventory.acquired", {
    actor_id: "a",
    item_id: uuid,
    name: "Lens",
    quantity: 1,
    attribute: "Notice",
    bonus: 3
  })
})

it("equips starter gear only in an open slot supported by the system", async () => {
  mount(
    {
      kit: starter,
      wand: {
        ...starter,
        name: "Wand",
        slot: "hand",
        attribute: "Fight",
        bonus: 1
      }
    },
    { wand: "fate" }
  )
  open(/Field journal/)
  expect(
    screen.queryByRole("button", { name: /hand|body|consume/i })
  ).toBeNull()
  click("Equip as charm")
  await recorded("inventory.equipped", {
    actor_id: "a",
    item_id: "kit",
    slot: "charm"
  })
})

it.each(["pf2e", "dnd5e_srd"])("supports the %s body slot", async (system) => {
  const adventurer = {
    system,
    level: 1,
    attributes: { str: 10, dex: 10, con: 10, int: 10, wis: 10, cha: 10 },
    resources: { hp: { current: 9, maximum: 9 } },
    abilities: []
  }
  mount(
    { kit: starter },
    undefined,
    { a: { name: "Ada", sheet: adventurer } },
    system
  )
  open(/Field journal/)
  click("Equip on body")
  await recorded("inventory.equipped", {
    actor_id: "a",
    item_id: "kit",
    slot: "body"
  })
})

it("requires unequipping before transfer", async () => {
  mount(
    {
      kit: {
        ...starter,
        slot: "hand",
        attribute: "Notice",
        bonus: 2
      }
    },
    { kit: "fate" }
  )
  open(/Field journal.*hand.*Notice.*\+2/)
  expect(screen.queryByLabelText("Transfer to")).toBeNull()
  click("Unequip")
  await recorded("inventory.unequipped", { actor_id: "a", item_id: "kit" })
})

it("uses custom sheets, roll-under bonuses and slots even on a d20 base adapter", async () => {
  mount(
    { kit: { ...starter, attribute: "Grit", bonus: 1 } },
    { kit: "custom" },
    {
      a: {
        name: "Ada",
        sheet: {
          ...sheet,
          system: "custom",
          attributes: { Grit: 2 },
          resources: { points: { current: 2, maximum: 4 } }
        }
      }
    },
    "pf2e",
    {
      name: "Tides",
      version: 1,
      dice: "2d6",
      comparison: "at_most",
      attributes: ["Grit"]
    }
  )
  open(/Field journal.*Grit.*−1/)
  expect(screen.queryByRole("button", { name: "Equip on body" })).toBeNull()
  click("Equip in hand")
  await recorded("inventory.equipped", {
    actor_id: "a",
    item_id: "kit",
    slot: "hand"
  })
})

it("keeps gear visible without applying an effect missing from the edited sheet", () => {
  mount(
    {
      kit: { ...starter, attribute: "Drive", bonus: 1 }
    },
    { kit: "fate" }
  )
  open(/Field journal/)
  expect(screen.getByText(/missing.*Drive/i)).toBeVisible()
  expect(screen.queryByRole("button", { name: /equip/i })).toBeNull()
})

it("consumes one compatible item without sending a resource update", async () => {
  mount({ brew: tonic }, { brew: "fate" })
  open(/Tonic.*3/)
  expect(screen.queryByRole("button", { name: /equip/i })).toBeNull()
  click("Consume one")
  await recorded("inventory.consumed", { actor_id: "a", item_id: "brew" })
})

it.each([
  ["absent", undefined],
  ["different system", { " kit ": "pf2e" }],
  ["different ID", { kit: "fate" }],
  ["inherited", Object.create({ " kit ": "fate" })]
] as const)(
  "ignores historical bonuses and slots when the marker is %s",
  async (_, markers) => {
    mount(
      {
        " kit ": {
          ...starter,
          gear_system: "fate",
          slot: "hand",
          attribute: "Fight",
          bonus: 3
        }
      },
      markers
    )
    open(/^Field journal$/)
    expect(screen.queryByRole("button", { name: /unequip/i })).toBeNull()
    click("Equip in hand")
    await recorded("inventory.equipped", {
      actor_id: "a",
      item_id: " kit ",
      slot: "hand"
    })
  }
)

it("does not consume an unmarked historical item with a fake gear system", () => {
  mount({ brew: { ...tonic, gear_system: "fate" } }, { other: "fate" })
  open(/Tonic/)
  expect(screen.queryByRole("button", { name: "Consume one" })).toBeNull()
})

it("prevents waste at capacity and omits incompatible recipients", () => {
  mount(
    { brew: { ...tonic, resource: "stamina", quantity: 1 } },
    { brew: "fate" },
    {
      a: {
        name: "Ada",
        sheet: {
          ...sheet,
          resources: { ...sheet.resources, stamina: { current: 3, maximum: 3 } }
        }
      },
      b: actors.b,
      c: actors.c
    }
  )
  open(/Tonic/)
  expect(screen.getByRole("button", { name: "Consume one" })).toBeDisabled()
  expect(screen.queryByRole("button", { name: /equip/i })).toBeNull()
  expect(screen.queryByLabelText("Transfer to")).toBeNull()
})

it("moves an entire stack under its existing ID", async () => {
  mount({ brew: tonic }, { brew: "fate" })
  open(/Tonic/)
  set("Transfer to", "b")
  set("Transfer quantity", "4")
  click("Transfer")
  set("Transfer quantity", "3")
  click("Transfer")
  await recorded("inventory.transferred", {
    actor_id: "a",
    item_id: "brew",
    to_actor_id: "b",
    quantity: 3
  })
})

it("retries an unconfirmed split with the original cursor, key and new stack ID", async () => {
  request.mockRejectedValueOnce(new Error("offline"))
  const refresh = mount({ brew: tonic }, { brew: "fate" })
  open(/Tonic/)
  set("Transfer to", "b")
  set("Transfer quantity", "2")
  click("Transfer")
  await screen.findByRole("button", { name: "Retry save" })
  await recorded("inventory.transferred", {
    actor_id: "a",
    item_id: "brew",
    to_actor_id: "b",
    quantity: 2,
    new_item_id: uuid
  })
  refresh(8)
  click("Retry save")
  await waitFor(() => expect(request).toHaveBeenCalledTimes(2))
  expect(request.mock.calls[1][0]).toEqual(request.mock.calls[0][0])
})

it("drops unfinished edits on character and event changes and hides writes when read-only", () => {
  const refresh = mount({ brew: tonic }, { brew: "fate" })
  open(/Tonic/)
  set("Transfer to", "b")
  set("Transfer quantity", "2")
  refresh(8)
  expect(screen.getByLabelText("Transfer to")).toHaveValue("")
  open(/Add item/)
  set("Item name", "Key")
  set("Inventory for", "b")
  expect(screen.getByLabelText("Item name")).toHaveValue("")
  expect(screen.queryByText(/Tonic/)).toBeNull()
  set("Inventory for", "a")
  refresh(9, true)
  expect(screen.getByText(/Tonic/)).toBeVisible()
  expect(screen.queryByText("Add item")).toBeNull()
  expect(screen.queryByLabelText("Transfer to")).toBeNull()
})
