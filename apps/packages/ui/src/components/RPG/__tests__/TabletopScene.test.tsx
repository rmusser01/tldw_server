import "@testing-library/jest-dom/vitest"
import React from "react"
import userEvent from "@testing-library/user-event"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { PartyView } from "@/services/tldw/rpg"
import { TabletopScene } from "../TabletopScene"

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
  last_event_sequence: 17,
  current_snapshot_version: 3,
  linked_chat_id: null,
  pending_proposal_count: 0
}
const actors = { a: { name: "Alba" }, b: { name: "Bao" }, c: { name: "Cy" } }
const board = {
  board_id: "river",
  name: "Crossing",
  width: 3,
  height: 3,
  terrain: [".~.", ".^.", "..#"],
  tokens: [
    { actor_id: "a", label: "Alba", x: 0, y: 0, hidden: false },
    { actor_id: "b", label: "Bao", x: 0, y: 0, hidden: false },
    { actor_id: "c", label: "Spy", x: 2, y: 2, hidden: true }
  ]
}
const gm = {
  session,
  actors,
  board,
  encounter: { active: true, current: "b" },
  readOnly: false
}
const view: PartyView = {
  owner_id: 10,
  session_id: 2,
  actors,
  board,
  messages: [],
  role: "player",
  actor_ids: ["b", "c"],
  last_event_sequence: 17,
  current: "b",
  round: 2
}

function mount(props: React.ComponentProps<typeof TabletopScene>) {
  const client = new QueryClient()
  return render(<TabletopScene {...props} />, {
    wrapper: ({ children }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )
  })
}
function button(name: string) {
  const control =
    screen.queryByText(name, { selector: "button" }) ??
    screen.getByLabelText(name, { selector: "button" })
  expect(control).toHaveAccessibleName(name)
  return control
}
const click = (name: string) => fireEvent.click(button(name))
const change = (name: string, value: string) =>
  fireEvent.change(screen.getByLabelText(name), { target: { value } })
const cell = (name: RegExp) =>
  screen.getByLabelText(name, { selector: '[role="gridcell"]' })
async function saved(event_type: string, event_payload: object) {
  await waitFor(() =>
    expect(request).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/rpg/sessions/2/events",
        body: {
          expected_last_event_sequence: 17,
          events: [{ event_type, event_payload }]
        }
      })
    )
  )
}
beforeEach(() => {
  request.mockReset().mockResolvedValue({})
})

describe("Tabletop", () => {
  it("creates and paints a named grid with a secret token", async () => {
    mount({ ...gm, board: {} })
    click("Create map")
    change("Map name", "  ")
    expect(button("Save map")).toBeDisabled()
    change("Map name", "Harbor")
    change("Columns", "4")
    change("Rows", "3")
    click("Water")
    fireEvent.click(cell(/^C2/))
    change("Place token", "a")
    fireEvent.click(cell(/^D1/))
    click("Hide Alba")
    click("Save map")
    await saved("board.set", {
      board_id: expect.any(String),
      name: "Harbor",
      width: 4,
      height: 3,
      terrain: ["....", "..~.", "...."],
      tokens: [{ actor_id: "a", label: "Alba", x: 3, y: 0, hidden: true }]
    })
  })
  it("edits stacked tokens without duplicating an actor or changing the original snapshot", async () => {
    mount(gm)
    click("Edit map")
    click("Remove Alba")
    click("Reveal Spy")
    change("Place token", "c")
    fireEvent.click(cell(/^A1/))
    click("Save map")
    await saved("board.set", {
      ...board,
      tokens: [
        board.tokens[1],
        { ...board.tokens[2], x: 0, y: 0, hidden: false }
      ]
    })
    expect(board.tokens[2]).toMatchObject({ hidden: true, x: 2, y: 2 })
  })
  it("uses a move event for a GM moving a hidden token", async () => {
    mount(gm)
    click("Move Spy")
    fireEvent.click(cell(/^A2/))
    await saved("board.moved", { board_id: "river", actor_id: "c", x: 0, y: 1 })
  })
  it("blocks saving a draft over newer token positions", () => {
    const { rerender } = mount(gm)
    click("Edit map")
    change("Map name", "Draft")
    rerender(
      <TabletopScene
        {...gm}
        session={{ ...session, last_event_sequence: 18 }}
        board={{ ...board, tokens: [] }}
      />
    )
    expect(button("Save map")).toBeDisabled()
    expect(screen.getByRole("alert")).toBeVisible()
    click("Discard draft")
    expect(cell(/^A1/)).not.toHaveAccessibleName(/Alba/)
  })
  it("reads a saved map without offering edits in archived sessions", () => {
    mount({ ...gm, readOnly: true })
    expect(cell(/^A1.*Alba.*Bao.*current turn/i)).toBeVisible()
    expect(screen.queryByRole("button")).toBeNull()
  })
  it("fails closed for invalid terrain", () => {
    mount({ ...gm, board: { ...board, terrain: ["???"] } })
    expect(screen.getByRole("alert")).toBeVisible()
    expect(screen.queryByRole("grid")).toBeNull()
  })
  it("moves only an assigned visible token on turn with arrow navigation", async () => {
    mount({ view, refresh: vi.fn() })
    expect(
      screen.queryByRole("button", { name: /Move Alba|Edit map/ })
    ).toBeNull()
    expect(screen.queryByText(/Spy/)).toBeNull()
    expect(cell(/^C3/)).not.toHaveAccessibleName(/Spy/)
    click("Move Bao")
    const user = userEvent.setup()
    cell(/^A1/).focus()
    await user.keyboard("{ArrowRight}")
    expect(cell(/^B1.*water/i)).toHaveFocus()
    await user.keyboard("{ArrowDown}")
    expect(cell(/^B2.*mountain/i)).toHaveFocus()
    await user.keyboard("{Enter}")
    await waitFor(() =>
      expect(request).toHaveBeenCalledWith(
        expect.objectContaining({
          path: "/api/v1/rpg/shared/10/sessions/2/moves",
          method: "POST",
          body: {
            board_id: "river",
            actor_id: "b",
            x: 1,
            y: 1,
            expected_last_event_sequence: 17
          }
        })
      )
    )
  })
  it.each([
    { role: "spectator" as const },
    { current: "a" },
    { current: null },
    { actor_ids: ["c"], round: null }
  ])("disallows movement when access changes to %j", (changed) => {
    const { rerender } = mount({ view, refresh: vi.fn() })
    click("Move Bao")
    rerender(<TabletopScene view={{ ...view, ...changed }} refresh={vi.fn()} />)
    fireEvent.click(cell(/^A3/))
    expect(screen.queryByRole("button")).toBeNull()
    expect(request).not.toHaveBeenCalled()
  })
  it("refreshes the guest projection when access is revoked during a move", async () => {
    request.mockRejectedValueOnce({ status: 403 })
    const refresh = vi.fn()
    mount({ view, refresh })
    click("Move Bao")
    fireEvent.click(cell(/^C3/))
    expect(await screen.findByRole("alert")).toBeVisible()
    expect(refresh).toHaveBeenCalledOnce()
  })
  it("uses the refreshed cursor after a move conflict outside of an encounter", async () => {
    request.mockRejectedValueOnce({ status: 409 })
    const free = { ...view, current: null, round: null }
    const { rerender } = mount({ view: free, refresh: vi.fn() })
    click("Move Bao")
    fireEvent.click(cell(/^A3/))
    expect(await screen.findByRole("alert")).toBeVisible()
    rerender(
      <TabletopScene
        view={{ ...free, last_event_sequence: 18 }}
        refresh={vi.fn()}
      />
    )
    click("Move Bao")
    fireEvent.click(cell(/^B3/))
    await waitFor(() => expect(request).toHaveBeenCalledTimes(2))
    expect(request.mock.calls[1][0].body).toMatchObject({
      expected_last_event_sequence: 18,
      x: 1,
      y: 2
    })
  })
})

describe("optional tabletop depth", () => {
  function support(available = true) {
    vi.stubGlobal("CSS", { ...globalThis.CSS, supports: () => available })
  }
  afterEach(() => vi.unstubAllGlobals())

  it("keeps one visible grid and the same guest move when changing views", async () => {
    support()
    mount({ view, refresh: vi.fn() })
    const start = cell(/^A1/)
    expect(button("3D view")).toHaveAttribute("aria-pressed", "false")
    click("Move Bao")
    click("3D view")
    expect(button("3D view")).toHaveAttribute("aria-pressed", "true")
    expect(screen.getAllByRole("grid")).toHaveLength(1)
    expect(cell(/^A1/)).toBe(start)
    expect(start).toHaveAttribute("aria-selected", "true")
    expect(cell(/^C3/)).not.toHaveAccessibleName(/Spy/)
    change("Viewing angle", "45")
    expect(screen.getByRole("grid").style.transform).toContain("rotateX(45deg)")
    click("3D view")
    expect(screen.getByRole("grid").style.transform).toBe("")
    click("3D view")
    expect(request).not.toHaveBeenCalled()
    start.focus()
    await userEvent.setup().keyboard("{ArrowRight}{ArrowDown}{Enter}")
    await waitFor(() =>
      expect(request).toHaveBeenCalledWith(
        expect.objectContaining({
          path: "/api/v1/rpg/shared/10/sessions/2/moves",
          body: {
            board_id: "river",
            actor_id: "b",
            x: 1,
            y: 1,
            expected_last_event_sequence: 17
          }
        })
      )
    )
  })

  it("retains the owner projection and server movement rules in depth", async () => {
    support()
    mount(gm)
    click("3D view")
    expect(cell(/^C3/)).toHaveAccessibleName(/Spy.*hidden/)
    click("Move Alba")
    fireEvent.click(cell(/^B1/))
    await saved("board.moved", { board_id: "river", actor_id: "a", x: 1, y: 0 })
  })

  it("keeps spectators read-only with either view", () => {
    support()
    mount({ view: { ...view, role: "spectator" }, refresh: vi.fn() })
    click("3D view")
    expect(screen.getByRole("grid")).toHaveAttribute("aria-readonly", "true")
    fireEvent.click(cell(/^A1/))
    fireEvent.click(cell(/^B1/))
    expect(request).not.toHaveBeenCalled()
  })

  it("uses the flat map on unsupported devices or beyond the size cap", () => {
    support(false)
    const first = mount(gm)
    expect(screen.queryByText("3D view")).toBeNull()
    expect(cell(/^B1/)).toBeVisible()
    first.unmount()
    support()
    const { rerender } = mount(gm)
    click("3D view")
    rerender(
      <TabletopScene
        {...gm}
        board={{ ...board, width: 13, terrain: Array(3).fill(".".repeat(13)) }}
      />
    )
    expect(screen.queryByText("3D view")).toBeNull()
    expect(screen.getByRole("grid").style.transform).toBe("")
    expect(cell(/^M2/)).toBeVisible()
  })
})
