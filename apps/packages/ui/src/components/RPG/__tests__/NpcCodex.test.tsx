import { ContactBook, ContactNames, NpcCodex } from "../NpcCodex"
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

const state = {
  npcs: {
    a: {
      name: "Sella, the last ferryman",
      summary: "Remembers every crossing",
      faction_id: "gold",
      gm_motivation: "Hide the ledger",
      ties: [
        { target: "b", kind: "Owes", known: true },
        { target: "c", kind: "Rival", known: false }
      ]
    },
    b: { name: "Jun" },
    c: { name: "Cy", faction_id: "salt" },
    d: { name: "Phantom", discovered: false }
  },
  factions: { gold: { name: "Guild" }, salt: { name: "Crew" } }
}
function openBook() {
  return mount(
    <ContactBook state={state}>
      <ContactNames text="Sella meets Jun, not Juno." />
      <NpcCodex state={state} session={session} readOnly={false} />
    </ContactBook>
  )
}
describe("Contacts", () => {
  it("links names in narration, shows incoming debts and filters known ties by faction", () => {
    const { container } = openBook()
    fireEvent.click(screen.getByRole("link", { name: "Jun" }))
    expect(screen.getByLabelText("Filter by person")).toHaveValue("b")
    expect(screen.getByText("Owes", { selector: "span" })).toBeVisible()
    expect(container.textContent).not.toMatch(/Hide the ledger|Phantom/)
    expect(screen.queryByRole("link", { name: "Juno" })).toBeNull()
    set("Filter by faction", "salt")
    expect(screen.queryByText("Owes", { selector: "span" })).toBeNull()
    set("Filter by faction", "gold")
    expect(screen.getByText("Remembers every crossing")).toBeVisible()
    expect(screen.getByText("Owes", { selector: "span" })).toBeVisible()
  })
  it("changes an existing contact's allegiance without replacing the profile", async () => {
    openBook()
    fireEvent.click(screen.getByText("Manage contacts"))
    set("From contact", "a")
    set("New allegiance", "salt")
    click("Update allegiance")
    await waitFor(() => expect(request).toHaveBeenCalledOnce())
    expect(request.mock.calls[0][0].body.events[0].event_payload).toEqual({
      npc_id: "a",
      faction_id: "salt"
    })
  })
  it("records a tie without erasing the contact's other relationships", async () => {
    openBook()
    fireEvent.click(screen.getByText("Manage contacts"))
    set("From contact", "a")
    set("Related contact", "c")
    set("Relationship", "Ally")
    click("Record relationship")
    await waitFor(() => expect(request).toHaveBeenCalledOnce())
    expect(request.mock.calls[0][0].body).toMatchObject({
      expected_last_event_sequence: 7,
      events: [
        {
          event_type: "npc.upserted",
          event_payload: {
            npc_id: "a",
            ties: [
              ...state.npcs.a.ties,
              { target: "c", kind: "Ally", known: true }
            ]
          }
        }
      ]
    })
  })
})
