import { QuestTracker } from "../QuestTracker"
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
  factions: { g: { name: "Guild", reputation: 1 } },
  quests: {
    a: { title: "Cross", status: "active" },
    b: { title: "Land", status: "active" }
  },
  quest_plans: {
    a: {
      steps: ["Find boat", "Row"],
      completed: 1,
      reward: 3,
      faction_id: "g"
    },
    b: { steps: ["Dock"], completed: 0, requires: "a" }
  }
}
describe("Objective tracker", () => {
  it("explains the prerequisite, previews the reward and submits only the next step", async () => {
    mount(<QuestTracker state={state} session={session} readOnly={false} />)
    expect(screen.getByText(/Requires Cross/)).toBeVisible()
    expect(screen.getByText(/Guild · \+3/)).toBeVisible()
    expect(screen.queryByRole("button", { name: "Complete Dock" })).toBeNull()
    click("Complete Row")
    await waitFor(() => expect(request).toHaveBeenCalledOnce())
    expect(request.mock.calls[0][0].body).toEqual({
      expected_last_event_sequence: 7,
      events: [
        {
          event_type: "quest.step.completed",
          event_payload: { quest_id: "a", step: 1 }
        }
      ]
    })
  })
  it("marks the reward as forfeited once a deadline fails the quest", () => {
    const expired = {
      ...state,
      quests: { ...state.quests, a: { title: "Cross", status: "failed" } }
    }
    mount(<QuestTracker state={expired} session={session} readOnly={false} />)
    expect(screen.getByText("Forfeited · Guild · +3 reputation")).toBeVisible()
    expect(screen.queryByRole("button", { name: "Complete Row" })).toBeNull()
    expect(screen.getByText("Standing · 1")).toBeVisible()
  })
  it("adds an ordered plan to an existing quest without creating a duplicate", async () => {
    mount(
      <QuestTracker
        state={{ ...state, quest_plans: {} }}
        session={session}
        readOnly={false}
      />
    )
    fireEvent.click(screen.getByText("Plan a quest"))
    set("Quest to plan", "a")
    set("Objectives, one per line", "Find boat\nRow")
    set("Reward faction", "g")
    set("Reputation reward", "3")
    click("Save objectives")
    await waitFor(() => expect(request).toHaveBeenCalledOnce())
    expect(request.mock.calls[0][0].body.events[0]).toEqual({
      event_type: "quest.planned",
      event_payload: {
        quest_id: "a",
        title: "Cross",
        steps: ["Find boat", "Row"],
        faction_id: "g",
        reward: 3
      }
    })
  })
})
