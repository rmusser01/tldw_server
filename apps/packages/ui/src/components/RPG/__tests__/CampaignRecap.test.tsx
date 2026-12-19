import "@testing-library/jest-dom/vitest"
import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { CampaignRecap } from "../CampaignRecap"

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
  last_event_sequence: 107,
  current_snapshot_version: 3,
  linked_chat_id: null,
  pending_proposal_count: 0
}
const draft = {
  source_session_id: 2,
  start: 8,
  end: 107,
  text: "Reached the port.",
  base_event_sequence: 107
}
function mount(memory: unknown = [], readOnly = false, initial = session) {
  const client = new QueryClient()
  const view = (current: typeof session) => (
    <QueryClientProvider client={client}>
      <CampaignRecap session={current} memory={memory} readOnly={readOnly} />
    </QueryClientProvider>
  )
  const { rerender } = render(view(initial))
  fireEvent.click(screen.getByText(/Campaign memory/))
  return (next: typeof session) => rerender(view(next))
}
const button = (name: string) => screen.getByRole("button", { name })
const set = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } })
beforeEach(() => {
  request.mockReset().mockResolvedValue(draft)
})

describe("Campaign recap", () => {
  it("reviews the last 100 entries without saving until the edited draft is accepted", async () => {
    mount()
    fireEvent.click(button("Generate recap"))
    expect(await screen.findByDisplayValue(draft.text)).toBeVisible()
    expect(request).toHaveBeenCalledTimes(1)
    expect(request).toHaveBeenCalledWith({
      method: "GET",
      path: "/api/v1/rpg/sessions/2/recap?start=8&end=107",
      abortSignal: expect.any(AbortSignal)
    })
    for (const invalid of ["  ", "a".repeat(2401)]) {
      set("Recap draft", invalid)
      expect(button("Accept recap")).toBeDisabled()
    }
    set("Recap draft", " Crossed the bay. ")
    fireEvent.click(button("Accept recap"))
    await waitFor(() =>
      expect(request).toHaveBeenLastCalledWith({
        method: "POST",
        path: "/api/v1/rpg/sessions/2/events",
        headers: expect.objectContaining({
          "Idempotency-Key": expect.any(String)
        }),
        body: {
          expected_last_event_sequence: 107,
          events: [
            {
              event_type: "recap.accepted",
              event_payload: {
                recap_id: expect.stringMatching(/^[a-f0-9-]{36}$/),
                source_session_id: 2,
                start: 8,
                end: 107,
                text: "Crossed the bay."
              }
            }
          ]
        }
      })
    )
    expect(screen.queryByLabelText("Recap draft")).toBeNull()
  })

  it("validates inclusive bounds and prevents saving an earlier range", async () => {
    mount()
    for (const [start, end] of [
      ["0", "1"],
      ["7", "107"],
      ["4", "3"],
      ["3.5", "4"],
      ["100", "108"]
    ]) {
      set("First event", start)
      set("Last event", end)
      expect(button("Generate recap")).toBeDisabled()
    }
    set("First event", "3")
    set("Last event", "3")
    request.mockResolvedValueOnce({ ...draft, start: 3, end: 3 })
    fireEvent.click(button("Generate recap"))
    await screen.findByDisplayValue(draft.text)
    expect(request).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/rpg/sessions/2/recap?start=3&end=3"
      })
    )
    set("Last event", "4")
    expect(button("Accept recap")).toBeDisabled()
  })

  it("requires regeneration after a session update", async () => {
    const update = mount()
    fireEvent.click(button("Generate recap"))
    await screen.findByDisplayValue(draft.text)
    update({ ...session, last_event_sequence: 108 })
    expect(button("Accept recap")).toBeDisabled()
    request.mockResolvedValueOnce({
      ...draft,
      base_event_sequence: 108,
      text: "Docked at dawn."
    })
    fireEvent.click(button("Regenerate recap"))
    await screen.findByDisplayValue("Docked at dawn.")
    expect(button("Accept recap")).toBeEnabled()
    expect(request.mock.calls.map(([input]) => input.method)).toEqual([
      "GET",
      "GET"
    ])
  })

  it("keeps the edited draft if generation fails", async () => {
    mount()
    fireEvent.click(button("Generate recap"))
    await screen.findByDisplayValue(draft.text)
    set("Recap draft", "Edited.")
    request.mockRejectedValueOnce(new Error("Unavailable"))
    fireEvent.click(button("Regenerate recap"))
    expect(await screen.findByRole("alert")).toBeVisible()
    expect(screen.getByDisplayValue("Edited.")).toBeVisible()
  })

  it("shows inherited accepted memory in read-only sessions", () => {
    mount(
      [
        null,
        {
          recap_id: "a",
          source_session_id: 1,
          start: 3,
          end: 4,
          text: "We set sail."
        }
      ],
      true
    )
    expect(screen.getByText("We set sail.")).toBeVisible()
    expect(screen.getByText(/Session 1.*3.*4/)).toBeVisible()
    expect(screen.queryByRole("button")).toBeNull()
  })

  it("does not offer generation before the first event", () => {
    mount(undefined, false, { ...session, last_event_sequence: 0 })
    expect(screen.getByText(/No accepted recaps/)).toBeVisible()
    expect(screen.queryByRole("button")).toBeNull()
  })
})
