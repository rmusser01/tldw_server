import "@testing-library/jest-dom/vitest"
import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { EncounterTracker } from "../EncounterTracker"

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
const actors = {
  a: {
    name: "Morgan",
    sheet: {
      resources: {
        hp: { current: 8, maximum: 10 },
        spell_slots: { current: 2, maximum: 4 }
      }
    }
  },
  b: { name: "Rain" },
  c: { name: "Ash" }
}
const active = {
  encounter_id: "forest",
  active: true,
  order: ["a", "b"],
  current: "b",
  round: 2,
  unavailable: [],
  conditions: [{ actor_id: "a", name: "Inspired", expires_round: 4 }]
}

function mount(encounter: unknown, readOnly = false, party: unknown = actors) {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <EncounterTracker
        session={session}
        actors={party}
        encounter={encounter}
        readOnly={readOnly}
      />
    </QueryClientProvider>
  )
}

const button = (name: string) => screen.getByRole("button", { name })
const click = (name: string) => fireEvent.click(button(name))
const set = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } })
async function saved(event_type: string, event_payload: object) {
  await waitFor(() => expect(request).toHaveBeenCalledTimes(1))
  const input = request.mock.calls[0][0]
  expect(input.path).toBe("/api/v1/rpg/sessions/2/events")
  expect(input.headers["Idempotency-Key"]).toBeTruthy()
  expect(input.body).toEqual({
    expected_last_event_sequence: 7,
    events: [{ event_type, event_payload }]
  })
}

beforeEach(() => {
  request.mockReset().mockResolvedValue({ committed_events: [] })
})

describe("Encounter tracker", () => {
  it("starts a new encounter in the edited order, excluding unchecked actors", async () => {
    mount({ ...active, active: false })
    fireEvent.click(screen.getByLabelText("Ash"))
    click("Move Rain up")
    expect(button("Move Rain up")).toBeDisabled()
    click("Start encounter")
    await saved("encounter.started", {
      encounter_id: expect.stringMatching(/^[a-f0-9-]{36}$/),
      order: ["b", "a"]
    })
  })
  it("prevents starting with more than 100 participants", () => {
    mount(
      {},
      false,
      Object.fromEntries(
        Array.from({ length: 101 }, (_, i) => [String(i), { name: String(i) }])
      )
    )
    expect(screen.getByText("Start encounter")).toBeDisabled()
  })
  it("requires at least one participant", () => {
    mount({}, false, { a: actors.a })
    fireEvent.click(screen.getByLabelText("Morgan"))
    expect(button("Start encounter")).toBeDisabled()
  })
  it("resumes the saved turn and conditions with no write controls in read-only mode", () => {
    mount(active, true)
    expect(screen.getByRole("status")).toHaveTextContent(/Round 2.*Rain/)
    expect(screen.getByText(/Inspired.*round 4/)).toBeVisible()
    expect(screen.queryByRole("button")).toBeNull()
    expect(screen.queryByRole("textbox")).toBeNull()
  })
  it.each([
    ["Next turn", "encounter.advanced"],
    ["End encounter", "encounter.ended"]
  ])("records only the encounter identifier on %s", async (control, type) => {
    mount(active)
    click(control)
    await saved(type, { encounter_id: "forest" })
  })
  it("marks a participant unavailable without emitting a separate turn change", async () => {
    mount(active)
    click("Mark Rain unavailable")
    await saved("encounter.availability", {
      encounter_id: "forest",
      actor_id: "b",
      available: false
    })
  })
  it("keeps the final participant available and allows others to return", async () => {
    mount({ ...active, unavailable: ["a"] })
    expect(button("Mark Rain unavailable")).toBeDisabled()
    click("Return Morgan")
    await saved("encounter.availability", {
      encounter_id: "forest",
      actor_id: "a",
      available: true
    })
  })
  it("requires a named condition lasting 1 to 100 full rounds for a selected participant", async () => {
    mount(active)
    expect(screen.getByLabelText("Participant")).toHaveValue("b")
    set("Participant", "a")
    set("Condition", "  ")
    click("Add condition")
    set("Condition", " Alert ")
    for (const value of ["0", "101", "1.5"]) {
      set("Rounds", value)
      click("Add condition")
    }
    set("Rounds", "3")
    click("Add condition")
    await saved("encounter.condition", {
      encounter_id: "forest",
      actor_id: "a",
      name: "Alert",
      rounds: 3
    })
  })
  it("only spends whole available units of the selected sheet resource", async () => {
    mount(active)
    expect(screen.queryByLabelText("Resource")).toBeNull()
    set("Participant", "a")
    set("Resource", "spell_slots")
    for (const value of ["0", "3", "1.5"]) {
      set("Amount", value)
      click("Spend resource")
    }
    set("Amount", "2")
    click("Spend resource")
    await saved("encounter.spend", {
      encounter_id: "forest",
      actor_id: "a",
      resource: "spell_slots",
      amount: 2
    })
  })
  it("clears drafts when switching participants, even if both have resources", () => {
    mount(active, false, { a: actors.a, b: { ...actors.a, name: "Rain" } })
    set("Condition", "Inspired")
    set("Amount", "4")
    set("Participant", "a")
    expect(screen.getByLabelText("Condition")).toHaveValue("")
    expect(screen.getByLabelText("Amount")).toHaveValue(1)
  })
  it("retries an unconfirmed spend with its original idempotency key", async () => {
    request.mockRejectedValueOnce({ status: 503 })
    mount({ ...active, current: "a" })
    click("Spend resource")
    expect(await screen.findByRole("alert")).toHaveTextContent(/unconfirmed/i)
    expect(button("Spend resource")).toBeDisabled()
    click("Retry save")
    await waitFor(() => expect(request).toHaveBeenCalledTimes(2))
    expect(request.mock.calls[1][0]).toEqual(request.mock.calls[0][0])
  })
  it("avoids replacing a malformed active encounter", () => {
    mount({ ...active, order: null })
    expect(screen.getByRole("alert")).toBeVisible()
    expect(screen.queryByRole("button")).toBeNull()
  })
})
