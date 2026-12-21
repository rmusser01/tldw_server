import React from "react"
import "@testing-library/jest-dom/vitest"
import { render, screen, fireEvent, waitFor } from "@testing-library/react"
import { QueryClientProvider, QueryClient } from "@tanstack/react-query"
import { expect, it, vi } from "vitest"
import { CampaignJournal } from "../CampaignJournal"
import { rpg, type RpgSession } from "@/services/tldw/rpg"
vi.mock("@/services/tldw/rpg", () => ({
  rpg: {
    record: vi.fn(),
    events: vi.fn(async () => ({
      items: [
        {
          sequence_number: 3,
          event_type: "journal.upserted",
          event_payload: { text: "Pay Ada" }
        }
      ]
    }))
  }
}))
it("searches accepted world state and inspects source events without accepting drafts", async () => {
  const session = { id: 7, pending_proposal_count: 1 } as RpgSession
  const state = {
    npcs: { a: { name: "Nils" } },
    journal: {
      p: {
        entry_id: "p",
        kind: "Promise",
        text: "Pay Ada",
        resolved: false,
        source_session_id: 2,
        sequence_number: 3
      }
    },
    proposals: [{ text: "unreviewed" }]
  }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <CampaignJournal state={state} session={session} readOnly={false} />
    </QueryClientProvider>
  )
  expect(screen.queryByText("unreviewed")).toBeNull()
  expect(screen.getByText(/Nils/)).toBeInTheDocument()
  fireEvent.change(screen.getByLabelText("Search journal"), {
    target: { value: "Ada" }
  })
  expect(screen.queryByText(/Nils/)).toBeNull()
  fireEvent.click(screen.getByRole("button", { name: "Session 2 · Event 3" }))
  await waitFor(() =>
    expect(rpg.events).toHaveBeenCalledWith(2, 2, 1, expect.anything())
  )
  fireEvent.click(screen.getByRole("button", { name: "Resolve" }))
  await waitFor(() =>
    expect(rpg.record).toHaveBeenCalledWith(expect.any(String), session, {
      event_type: "journal.upserted",
      event_payload: {
        entry_id: "p",
        kind: "Promise",
        text: "Pay Ada",
        resolved: true
      }
    })
  )
})

it.each([true, false])(
  "explicitly sets the milestone publication decision to %s",
  async (publication) => {
    const session = { id: 2, pending_proposal_count: 0 } as RpgSession
    const row = {
      entry_id: "e",
      kind: "Milestone",
      text: "Victory",
      source_session_id: 2,
      sequence_number: 1,
      resolved: false,
      publication: !publication
    }
    render(
      <QueryClientProvider client={new QueryClient()}>
        <CampaignJournal
          state={{ journal: { e: row } }}
          session={session}
          readOnly={false}
        />
      </QueryClientProvider>
    )
    fireEvent.click(
      screen.getByRole("button", {
        name: publication
          ? "Allow cards and exports"
          : "Withdraw from cards and exports"
      })
    )
    await waitFor(() =>
      expect(rpg.record).toHaveBeenCalledWith(expect.any(String), session, {
        event_type: "journal.upserted",
        event_payload: {
          entry_id: "e",
          kind: "Milestone",
          text: "Victory",
          resolved: false,
          publication
        }
      })
    )
  }
)
