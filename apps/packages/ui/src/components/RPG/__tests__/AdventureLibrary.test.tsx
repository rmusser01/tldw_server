import { AdventureLibrary, SharedExcerpts } from "../AdventureLibrary"
import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { beforeEach, expect, it, vi } from "vitest"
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

it("requires a disclosure decision before publishing a cited excerpt", async () => {
  request.mockResolvedValueOnce({
    media_id: 7,
    revision: "v",
    sections: [{ kind: "npc", line: 4, text: "Jem", index: 0 }]
  })
  mount(<AdventureLibrary session={session} state={{}} readOnly={false} />)
  set("Media ID", "7")
  click("Preview adventure")
  expect(await screen.findByText("Jem")).toBeVisible()
  expect(
    screen.getByRole("button", { name: "Publish reviewed sections" })
  ).toBeDisabled()
  set("Visibility for section 1", "private")
  click("Publish reviewed sections")
  await waitFor(() => expect(request).toHaveBeenCalledTimes(2))
  expect(request.mock.calls[1][0].body).toMatchObject({
    media_id: 7,
    revision: "v",
    sections: [{ index: 0, visibility: "private" }]
  })
})

it("searches only the current projection and drops stale results when demoted", () => {
  const article = { kind: "npc", line: 7, text: "Ferryman" }
  const { rerender } = render(
    <SharedExcerpts sections={[article, { ...article, text: "Pilot" }]} />
  )
  set("Search known passages", "pilot")
  expect(screen.getByText("Pilot")).toBeVisible()
  expect(screen.queryByText("Ferryman")).toBeNull()
  rerender(<SharedExcerpts sections={[article]} />)
  expect(screen.queryByText("Pilot")).toBeNull()
})
