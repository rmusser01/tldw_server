import { WorldAtlas } from "../WorldAtlas"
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

const atlas = {
  atlas_id: "Isles",
  terrain: [".^", "#~"],
  position: { x: 0, y: 0 },
  marks: {},
  cost: 0,
  route: []
}
describe("regional travel", () => {
  it("previews cost and sends only the ordered route", async () => {
    mount(<WorldAtlas session={session} state={{ atlas }} readOnly={false} />)
    click("2, 1 hills")
    expect(screen.getByText(/Route cost 2/)).toBeVisible()
    click("Travel")
    await waitFor(() => expect(request).toHaveBeenCalled())
    expect(JSON.stringify(request.mock.calls)).toContain(
      '"route":[{"x":1,"y":0}]'
    )
  })
  it("creates a rectangular atlas without a tactical board", async () => {
    mount(<WorldAtlas session={session} state={{}} readOnly={false} />)
    fireEvent.click(screen.getByText("Create an overworld"))
    set("Region name", "Grove")
    set("Terrain", ".^\n##")
    click("Create atlas")
    await waitFor(() => expect(request).toHaveBeenCalled())
    expect(JSON.stringify(request.mock.calls)).toContain("Grove")
  })
})

it("cannot restore a withdrawn waypoint by saving an older draft", () => {
  const client = new QueryClient()
  const view = (sequence: number, visible: boolean) => (
    <QueryClientProvider client={client}>
      <WorldAtlas
        session={{ ...session, last_event_sequence: sequence }}
        readOnly={false}
        state={{
          atlas: {
            ...atlas,
            marks: {
              "0,0": {
                x: 0,
                y: 0,
                label: "Jetty",
                public: visible,
                note: "Dock"
              }
            }
          }
        }}
      />
    </QueryClientProvider>
  )
  const { rerender } = render(view(7, true))
  click("Edit waypoints")
  click("1, 1 plain")
  set("Waypoint", "Fishing pier")
  rerender(view(8, false))
  expect(screen.getByRole("button", { name: "Save waypoint" })).toBeDisabled()
  click("Cancel waypoint")
  click("Edit waypoints")
  click("1, 1 plain")
  expect(screen.getByLabelText("Show once explored")).not.toBeChecked()
})
