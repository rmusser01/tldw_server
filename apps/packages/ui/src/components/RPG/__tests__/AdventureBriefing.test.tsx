import React from "react"
import "@testing-library/jest-dom/vitest"
import { render, screen, fireEvent } from "@testing-library/react"
import { QueryClientProvider, QueryClient } from "@tanstack/react-query"
import { expect, it, vi } from "vitest"
import { AdventureBriefing } from "../AdventureBriefing"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
vi.mock("@/services/tldw/rpg", () => ({
  rpg: {
    events: vi.fn(async () => ({
      items: [
        {
          sequence_number: 7,
          event_type: "calendar.scheduled",
          event_payload: { title: "Buried ambush", known: false }
        },
        {
          sequence_number: 8,
          event_type: "note.added",
          event_payload: { text: "Bell recovered" }
        }
      ]
    }))
  }
}))
function view(state: Record<string, unknown>, cursor = 0) {
  return render(
    <QueryClientProvider client={new QueryClient()}>
      <AdventureBriefing
        state={state}
        session={{ id: 7, last_event_sequence: cursor } as RpgSession}
      />
    </QueryClientProvider>
  )
}
const world = {
  scene: { title: "The shore" },
  actors: { hero: { name: "Ira", hp: 8 } },
  quests: { find: { title: "Follow Ada" } },
  journal: {
    p: {
      entry_id: "p",
      kind: "Promise",
      text: "Return the bell",
      resolved: false,
      source_session_id: 2,
      sequence_number: 3
    }
  },
  memory: [{ text: "Storm passed" }],
  proposals: [{ text: "Draft" }]
}
it("skips an empty start and briefs a continuation at cursor zero without a request", () => {
  const { unmount } = view({})
  expect(screen.queryByText("Resume adventure")).toBeNull()
  unmount()
  view(world)
  const briefing = screen.getByRole("region", { name: "Adventure briefing" })
  for (const text of [
    "The shore",
    "Ira",
    "HP 8",
    "Follow Ada",
    "Return the bell",
    "Storm passed"
  ])
    expect(briefing).toHaveTextContent(text)
  expect(briefing).not.toHaveTextContent("Draft")
  expect(rpg.events).not.toHaveBeenCalled()
  expect(screen.getByRole("link", { name: "Review journal" })).toHaveAttribute(
    "href",
    "#rpg-journal"
  )
})
it("uses the latest committed session history and collapses on continuing", async () => {
  view(world, 8)
  expect(await screen.findByText(/Bell recovered/)).toBeVisible()
  expect(screen.queryByText(/Buried ambush/)).toBeNull()
  fireEvent.click(screen.getByRole("link", { name: "Continue playing" }))
  expect(screen.queryByText(/Bell recovered/)).not.toBeInTheDocument()
})
