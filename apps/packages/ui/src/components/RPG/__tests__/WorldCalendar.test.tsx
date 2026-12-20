import { WorldCalendar } from "../WorldCalendar"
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
  calendar: {
    day: 5,
    months: ["Wind", "Rain"],
    month_length: 5,
    schedule: {
      a: { day: 6, title: "Festival", known: true },
      b: { day: 6, title: "Buried ambush", known: false },
      c: { day: 7, title: "Bring the bell", known: true, quest_id: "q" }
    }
  },
  quests: { q: { title: "Toll", status: "active" } }
}
describe("World calendar", () => {
  it("previews a month boundary and visible consequences before advancing", async () => {
    const view = mount(
      <WorldCalendar session={session} state={state} readOnly={false} />
    )
    set("Days elapsed", "2")
    expect(view.container.textContent).toContain("Rain 2")
    expect(view.container.textContent).not.toContain("Buried ambush")
    expect(screen.getByText(/will fail/)).toBeVisible()
    expect(request).not.toHaveBeenCalled()
    click("Advance time")
    await waitFor(() => expect(request).toHaveBeenCalledOnce())
    expect(request.mock.calls[0][0].body).toMatchObject({
      expected_last_event_sequence: 7,
      events: [
        {
          event_type: "calendar.advanced",
          event_payload: { from_day: 5, days: 2, reason: "Travel" }
        }
      ]
    })
  })
  it("schedules a deadline without accepting past dates", async () => {
    mount(<WorldCalendar session={session} state={state} readOnly={false} />)
    fireEvent.click(screen.getByText("Schedule an event"))
    set("Scheduled event", "Bell tolls")
    set("Due on day", "4")
    expect(screen.getByRole("button", { name: "Schedule" })).toBeDisabled()
    set("Due on day", "10")
    set("Quest deadline", "q")
    click("Schedule")
    await waitFor(() => expect(request).toHaveBeenCalledOnce())
    expect(request.mock.calls[0][0].body.events[0].event_payload).toMatchObject(
      { day: 10, title: "Bell tolls", quest_id: "q" }
    )
  })
})
