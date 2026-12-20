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
