import { TacticalActions } from "../TacticalActions"
import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
const request = vi.hoisted(() => vi.fn())
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: {} }))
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
function mount(children: React.ReactNode) {
  return render(
    <QueryClientProvider client={new QueryClient()}>
      {children}
    </QueryClientProvider>
  )
}
const set = (name: string, value: string) =>
  fireEvent.change(screen.getByLabelText(name), { target: { value } })
const click = (name: string) =>
  fireEvent.click(screen.getByRole("button", { name }))
beforeEach(() => {
  request.mockReset().mockResolvedValue({ committed_events: [] })
})

describe("combat controls", () => {
  it("sends the current actor's attack intent without an outcome", async () => {
    const state = {
      actors: {
        e: { name: "Bandit", sheet: { attributes: { Fight: 3 } } },
        h: { name: "Hero" }
      },
      encounter: {
        active: true,
        current: "e",
        order: ["e", "h"],
        unavailable: []
      },
      board: {
        tokens: [
          { actor_id: "e", x: 0, y: 0 },
          { actor_id: "h", x: 1, y: 0 }
        ]
      }
    }
    mount(<TacticalActions session={session} state={state} readOnly={false} />)
    set("Target", "h")
    click("Strike")
    await waitFor(() => expect(request).toHaveBeenCalled())
    expect(request.mock.calls[0][0]).toMatchObject({
      path: "/api/v1/rpg/sessions/2/combat",
      body: {
        actor_id: "e",
        attribute: "Fight",
        target_id: "h",
        action: "strike",
        expected_last_event_sequence: 7
      }
    })
    expect(request.mock.calls[0][0].body).not.toHaveProperty("success")
  })
})

function combatTable(ammo = 0) {
  const sheet = {
    attributes: { Fight: 2, Magic: 3 },
    resources: { ammo: { current: ammo, maximum: 3 } }
  }
  const actors = {
    a: { name: "Ada", sheet },
    b: { name: "Bee", sheet },
    c: { name: "Crow", sheet },
    d: { name: "Dove", sheet }
  }
  const client = new QueryClient()
  const view = (
    current: string,
    sequence: number,
    encounter_id = "sunrise",
    tactical = false
  ) => (
    <QueryClientProvider client={client}>
      <TacticalActions
        session={{ ...session, last_event_sequence: sequence }}
        readOnly={false}
        state={{
          actors,
          encounter: {
            encounter_id,
            tactical,
            active: true,
            current,
            order: ["a", "b", "c", "d"],
            unavailable: [],
            round: 1
          },
          board: {
            tokens: ["a", "b", "c"].map((actor_id, x) => ({
              actor_id,
              x,
              y: 0
            }))
          }
        }}
      />
    </QueryClientProvider>
  )
  const { rerender } = render(view("a", 7))
  return (actor: string, id = "sunrise", tactical = false) =>
    rerender(view(actor, 8, id, tactical))
}

it("drops the previous actor's target and ability on manual advance", () => {
  const advance = combatTable()
  set("Target", "c")
  set("Attack attribute", "Magic")
  advance("b")
  expect(screen.getByLabelText("Target")).toHaveValue("")
  expect(screen.getByLabelText("Attack attribute")).toHaveValue("Fight")
  expect(screen.getByRole("button", { name: "Strike" })).toBeDisabled()
})

it("keeps the last roll visible if the next actor has no token", async () => {
  request.mockResolvedValueOnce({
    actor_id: "a",
    encounter_id: "sunrise",
    action: "strike",
    result: { check_label: "Strike", roll: { total: 17 }, success: true }
  })
  const advance = combatTable()
  set("Target", "b")
  click("Strike")
  await screen.findByText("17")
  advance("d")
  expect(screen.getByText("17")).toBeVisible()
  expect(screen.getByText(/Place the current combatant/)).toBeVisible()
  advance("b", "nightfall")
  expect(screen.queryByText("17")).toBeNull()
})

it("suggests valid alternatives to editing a locked board", () => {
  const advance = combatTable()
  advance("d", "sunrise", true)
  expect(screen.getByText(/Next turn.*End encounter/)).toBeVisible()
  expect(screen.queryByText(/Place the current combatant/)).toBeNull()
})

it("explains why an actor without ammunition cannot shoot", () => {
  combatTable()
  set("Target", "b")
  expect(screen.getByRole("button", { name: "Shoot" })).toBeDisabled()
  expect(screen.getByRole("button", { name: "Strike" })).toBeEnabled()
  expect(screen.getByText(/add ammo/i)).toBeVisible()
})

it("retries the original shot after a turn change without changing its key", async () => {
  request.mockRejectedValueOnce(new Error("connection closed"))
  const advance = combatTable(1)
  set("Target", "c")
  click("Shoot")
  await screen.findByRole("button", { name: "Retry save" })
  advance("b")
  click("Retry save")
  await waitFor(() => expect(request).toHaveBeenCalledTimes(2))
  const [first, second] = request.mock.calls.map(([call]) => call)
  expect(first.body).toMatchObject({
    actor_id: "a",
    action: "shot",
    target_id: "c",
    expected_last_event_sequence: 7
  })
  expect(second.body).toEqual(first.body)
  expect(second.headers["Idempotency-Key"]).toBe(
    first.headers["Idempotency-Key"]
  )
})
