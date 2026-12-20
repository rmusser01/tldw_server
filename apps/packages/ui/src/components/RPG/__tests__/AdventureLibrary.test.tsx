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
  await waitFor(() => expect(screen.queryByText("Jem")).toBeNull())
  expect(request.mock.calls.map(([call]) => call.path)).toEqual([
    "/api/v1/rpg/sessions/2/adventure/preview?media_id=7",
    "/api/v1/rpg/sessions/2/adventure"
  ])
  expect(request.mock.calls[1][0].body).toMatchObject({
    media_id: 7,
    revision: "v",
    sections: [{ index: 0, visibility: "private" }]
  })
})

it("allows the owner to re-read a changed source and requires a new decision", async () => {
  const response = (revision: string, text: string) => ({
    media_id: 7,
    revision,
    sections: [{ kind: "scene", line: 1, text, index: 0 }]
  })
  request
    .mockResolvedValueOnce(response("v1", "At the quay"))
    .mockResolvedValueOnce(response("v2", "At the mill"))
  mount(<AdventureLibrary session={session} state={{}} readOnly={false} />)
  set("Media ID", "7")
  click("Preview adventure")
  await screen.findByText("At the quay")
  set("Visibility for section 1", "table")
  click("Preview adventure")
  expect(await screen.findByText("At the mill")).toBeVisible()
  expect(
    screen.getByRole("button", { name: "Publish reviewed sections" })
  ).toBeDisabled()
  expect(request).toHaveBeenCalledTimes(2)
})

it("does not reload a source preview when saving a disclosure", async () => {
  const edition = {
    revision: "v",
    sections: [{ kind: "npc", line: 1, text: "New excerpt", index: 0 }]
  }
  request.mockImplementation(async ({ method }) =>
    method === "POST" ? { committed_events: [] } : edition
  )
  const state = {
    adventure: {
      old: {
        text: "Older excerpt",
        kind: "scene",
        line: 5,
        media_id: 1,
        visibility: "hidden"
      }
    }
  }
  mount(<AdventureLibrary session={session} state={state} readOnly={false} />)
  set("Media ID", "7")
  click("Preview adventure")
  await screen.findByText("New excerpt")
  set("Visibility for section 1", "private")
  fireEvent.click(screen.getByText(/scene · Media/))
  set("Visible to", "table")
  await waitFor(() =>
    expect(request.mock.calls.some(([call]) => call.method === "POST")).toBe(
      true
    )
  )
  await waitFor(() => expect(screen.getByLabelText("Visible to")).toBeEnabled())
  expect(
    request.mock.calls.filter(([call]) => call.path.includes("/preview"))
  ).toHaveLength(1)
  expect(screen.getByLabelText("Visibility for section 1")).toHaveValue(
    "private"
  )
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

it("requires fresh review when a different tab changes the session", async () => {
  const client = new QueryClient()
  const view = (sequence: number) => (
    <QueryClientProvider client={client}>
      <AdventureLibrary
        session={{ ...session, last_event_sequence: sequence }}
        readOnly={false}
        state={{}}
      />
    </QueryClientProvider>
  )
  const source = {
    media_id: 7,
    revision: "v",
    sections: [{ index: 0, kind: "map", text: "Reef", line: 1 }]
  }
  request.mockResolvedValue(source)
  const { rerender } = render(view(7))
  set("Media ID", "7")
  click("Preview adventure")
  await screen.findByText("Reef")
  set("Visibility for section 1", "table")
  rerender(view(8))
  expect(
    screen.getByRole("button", { name: "Publish reviewed sections" })
  ).toBeDisabled()
  click("Preview adventure")
  await screen.findByText("Reef")
  expect(screen.getByLabelText("Visibility for section 1")).toHaveValue("")
})

it("measures the UTF-8 event budget and lets the owner omit oversized passages", async () => {
  request.mockResolvedValueOnce({
    media_id: 7,
    revision: "v".repeat(64),
    sections: Array.from({ length: 16 }, (_, index) => ({
      index,
      line: index + 1,
      kind: "scene",
      text: "海".repeat(1500)
    }))
  })
  mount(<AdventureLibrary session={session} state={{}} readOnly={false} />)
  set("Media ID", "7")
  click("Preview adventure")
  await screen.findByLabelText("Visibility for section 1")
  for (let i = 1; i <= 16; i++) set("Visibility for section " + i, "table")
  const button = screen.getByRole("button", {
    name: "Publish reviewed sections"
  })
  expect(button).toBeDisabled()
  expect(screen.getByRole("alert")).toHaveTextContent(/64 KiB/)
  for (let i = 1; i <= 3; i++) set("Visibility for section " + i, "skip")
  expect(button).toBeEnabled()
  expect(screen.queryByRole("alert")).toBeNull()
})
