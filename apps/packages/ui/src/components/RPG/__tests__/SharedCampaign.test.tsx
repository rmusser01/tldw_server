import "@testing-library/jest-dom/vitest"
import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { TabletopScene } from "../TabletopScene"
import { HostConversation } from "../TableConversation"
import { PartyManager, SharedCampaign } from "../SharedCampaign"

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
const roster = {
  owner_id: 10,
  session_id: 2,
  version: 4,
  members: [{ user_id: 42, role: "player", actor_ids: ["b"] }]
}
const shared = {
  owner_id: 10,
  session_id: 2,
  role: "player",
  actor_ids: ["a", "c"],
  actors,
  last_event_sequence: 17,
  current: "b",
  round: 2,
  messages: [
    { actor_id: "GM", message_id: "first", text: "You reach the bridge." }
  ]
}
const path = "/api/v1/rpg/shared/10/sessions/2"
const party = "/api/v1/rpg/sessions/2/party"

function mount(child: React.ReactNode) {
  const client = new QueryClient()
  render(<QueryClientProvider client={client}>{child}</QueryClientProvider>)
  return client
}
const button = (name: string) => screen.getByRole("button", { name })
const change = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } })
const posts = () =>
  request.mock.calls
    .map(([input]) => input)
    .filter((input) => input.method === "POST")
async function manage() {
  request.mockResolvedValue(roster)
  mount(<PartyManager session={session} actors={actors} readOnly={false} />)
  expect(request).not.toHaveBeenCalled()
  fireEvent.click(screen.getByText("Manage party"))
  await screen.findByText("10/2")
}

async function join(withBoard = false) {
  const client = mount(
    <SharedCampaign
      renderBoard={(view, refresh, action) =>
        withBoard ? (
          <TabletopScene view={view} refresh={refresh} action={action} />
        ) : (
          <button onClick={refresh}>Board {view.last_event_sequence}</button>
        )
      }
    />
  )
  await screen.findByLabelText("Join code")
  change("Join code", "10/2")
  fireEvent.click(button("Join"))
  await screen.findByText("You reach the bridge.")
  return client
}

beforeEach(() => {
  request.mockReset().mockResolvedValue(shared)
})

describe("GM party access", () => {
  it("assigns only selected characters to a valid player with roster version checks", async () => {
    await manage()
    change("Role", "player")
    change("User ID", "7")
    expect(button("Save access")).toBeDisabled()
    fireEvent.click(screen.getByLabelText(/Alba/))
    for (const id of ["10", "-1", "0", "1.5", "1e2", "9007199254740992"]) {
      change("User ID", id)
      expect(button("Save access")).toBeDisabled()
    }
    change("User ID", "7")
    fireEvent.click(button("Save access"))
    await waitFor(() =>
      expect(posts()[0]).toMatchObject({
        path: party,
        body: {
          expected_version: 4,
          user_id: 7,
          role: "player",
          actor_ids: ["a"]
        }
      })
    )
    await waitFor(() =>
      expect(screen.getByLabelText("User ID")).toHaveValue("")
    )
  })

  it("sends no character rights when changing to spectator or revoking access", async () => {
    await manage()
    change("User ID", "7")
    change("Role", "player")
    fireEvent.click(screen.getByLabelText(/Cy/))
    change("Role", "spectator")
    fireEvent.click(button("Save access"))
    await waitFor(() =>
      expect(button("Revoke access for user 42")).toBeEnabled()
    )
    fireEvent.click(button("Revoke access for user 42"))
    await waitFor(() =>
      expect(posts().map((input) => input.body)).toEqual([
        { expected_version: 4, user_id: 7, role: "spectator", actor_ids: [] },
        { expected_version: 4, user_id: 42, role: "revoke", actor_ids: [] }
      ])
    )
  })

  it("previews just the current scene title without posting or replacing a DM draft", () => {
    mount(
      <HostConversation
        session={session}
        state={{ actors, scene: { title: "Greywake", summary: "Hidden clue" } }}
        readOnly={false}
        stale={false}
      />
    )
    fireEvent.click(button("Insert scene title"))
    expect(screen.getByLabelText("Public message")).toHaveValue("Greywake")
    expect(posts()).toHaveLength(0)
    change("Public message", "At the docks")
    expect(button("Insert scene title")).toBeDisabled()
    expect(screen.getByLabelText("Public message")).toHaveValue("At the docks")
  })

  it("records a public message only when explicitly sent by the GM", async () => {
    mount(
      <HostConversation
        session={session}
        state={{ actors }}
        readOnly={false}
        stale={false}
      />
    )
    expect(button("Send message")).toBeDisabled()
    request.mockRejectedValueOnce({ status: 503 })
    change("Public message", " Hello everyone. ")
    fireEvent.click(button("Send message"))
    await waitFor(() =>
      expect(posts()[0]).toMatchObject({
        path: "/api/v1/rpg/sessions/2/events",
        body: {
          expected_last_event_sequence: 17,
          events: [
            {
              event_type: "table.message",
              event_payload: {
                message_id: expect.any(String),
                actor_id: "GM",
                text: "Hello everyone."
              }
            }
          ]
        }
      })
    )
    const first = posts()[0]
    expect(first.body.events[0].event_payload.message_id).not.toBe(
      first.headers["Idempotency-Key"]
    )
    fireEvent.click(await screen.findByText("Retry save"))
    await waitFor(() => expect(posts()[1]).toEqual(first))
  })

  it("offers no party edits for a read-only session", () => {
    mount(<PartyManager session={session} actors={actors} readOnly />)
    expect(screen.queryByText("Manage party")).toBeNull()
    expect(request).not.toHaveBeenCalled()
  })
})

describe("Shared session", () => {
  const board = {
    board_id: "river",
    name: "River",
    width: 3,
    height: 3,
    terrain: ["...", "...", "..."],
    tokens: [{ actor_id: "a", label: "Alba", x: 0, y: 0, hidden: false }]
  }

  it.each([401, 403, 404])(
    "hides the old projection after a %i move until a fresh read succeeds",
    async (status) => {
      const view = { ...shared, current: "a", board }
      request.mockResolvedValueOnce(view)
      await join(true)
      request
        .mockRejectedValueOnce({ status })
        .mockRejectedValueOnce({ status: 503 })
      fireEvent.click(button("Move Alba"))
      fireEvent.click(screen.getByRole("gridcell", { name: /^B1/ }))
      await screen.findByText(/Could not load shared session/)
      expect(screen.queryByText("You reach the bridge.")).toBeNull()
      expect(screen.queryByLabelText("Visible characters")).toBeNull()
      expect(screen.queryByLabelText("Public action")).toBeNull()
      expect(screen.queryByRole("grid")).toBeNull()

      request.mockResolvedValueOnce({ ...view, messages: [] })
      fireEvent.click(button("Retry"))
      await screen.findByRole("button", { name: "Move Alba" })
      expect(screen.queryByText("You reach the bridge.")).toBeNull()
    }
  )

  it.each(["pending", "committed", "rejected", "abandoned"])(
    "coordinates movement with a %s action while the shared read is delayed",
    async (state) => {
      request.mockResolvedValueOnce({ ...shared, current: "a", board })
      await join(true)
      let confirm!: () => void
      const receipt = new Promise((resolve, reject) => {
        confirm = () =>
          state === "rejected"
            ? reject({ status: 409 })
            : resolve({ sequence_number: 18 })
      })
      request.mockImplementation(({ method, path }) => {
        if (method === "GET") return new Promise(() => {})
        if (path.endsWith("/actions")) return receipt
        return Promise.resolve({ sequence_number: 19 })
      })
      change("Public action", "Cross the river.")
      fireEvent.click(button("Send action"))
      await waitFor(() => expect(posts()).toHaveLength(1))
      if (state === "committed") {
        await act(async () => confirm())
        await waitFor(() =>
          expect(screen.getByLabelText("Public action")).toHaveValue("")
        )
      }
      fireEvent.click(button("Move Alba"))
      fireEvent.click(screen.getByRole("gridcell", { name: /^B1/ }))
      await act(async () => {})
      if (state !== "committed") {
        expect(posts()).toHaveLength(1)
        if (state === "abandoned") fireEvent.click(button("Leave"))
        await act(async () => confirm())
        if (state === "abandoned") {
          expect(posts()).toHaveLength(1)
          expect(screen.queryByLabelText("Public action")).toBeNull()
          return
        }
      }
      if (state === "rejected") {
        expect(
          await screen.findByDisplayValue("Cross the river.")
        ).toBeVisible()
        expect(posts()).toHaveLength(1)
        return
      }
      await waitFor(() => expect(posts()).toHaveLength(2))
      expect(posts()[1]).toMatchObject({
        path: path + "/moves",
        body: {
          actor_id: "a",
          board_id: "river",
          x: 1,
          y: 0,
          expected_last_event_sequence: 18
        }
      })
    }
  )

  it("rejects malformed codes and unsafe IDs before requesting a session", async () => {
    mount(<SharedCampaign />)
    await screen.findByLabelText("Join code")
    for (const code of [
      "10/0",
      "3.4/1",
      "-3/4",
      "10/2/3",
      "9007199254740992/3"
    ]) {
      change("Join code", code)
      expect(button("Join")).toBeDisabled()
    }
    expect(request).not.toHaveBeenCalled()
  })

  it("lets spectators see the board, turn and public messages without action controls", async () => {
    request.mockResolvedValue({ ...shared, role: "spectator" })
    await join()
    expect(screen.getByText(/Round 2.*Bao/)).toBeVisible()
    expect(screen.queryByLabelText("Public action")).toBeNull()
    expect(request).toHaveBeenCalledWith({
      method: "GET",
      path,
      abortSignal: expect.any(AbortSignal)
    })
    fireEvent.click(button("Board 17"))
    await waitFor(() => expect(request).toHaveBeenCalledTimes(2))
  })

  it.each(["old data", "network error", "revoked", "left"])(
    "keeps a poll pending across a player action and handles %s",
    async (outcome) => {
      vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] })
      try {
        await join()
        let finish!: () => void
        request.mockImplementationOnce(
          () =>
            new Promise((resolve, reject) => {
              finish = () => {
                if (outcome === "revoked") reject({ status: 404 })
                else if (outcome === "network error")
                  reject(new Error("offline"))
                else resolve(shared)
              }
            })
        )
        await act(async () => {
          await vi.advanceTimersByTimeAsync(5000)
        })
        const poll = request.mock.calls[1][0].abortSignal as AbortSignal
        request
          .mockResolvedValueOnce({ sequence_number: 18 })
          .mockResolvedValue({ ...shared, last_event_sequence: 18 })
        change("Public action", "Cross the bridge.")
        fireEvent.click(button("Send action"))
        await waitFor(() =>
          expect(screen.getByLabelText("Public action")).toHaveValue("")
        )
        expect(poll.aborted).toBe(false)
        expect(request).toHaveBeenCalledTimes(3)
        if (outcome === "left") fireEvent.click(button("Leave"))
        await act(async () => finish())
        if (outcome === "left" || outcome === "revoked") {
          if (outcome === "left") expect(poll.aborted).toBe(true)
          else await screen.findByText(/This session is unavailable/)
          expect(screen.queryByText("You reach the bridge.")).toBeNull()
          expect(request).toHaveBeenCalledTimes(3)
        } else {
          expect(await screen.findByText("Board 18")).toBeVisible()
          expect(request).toHaveBeenCalledTimes(4)
        }
      } finally {
        vi.useRealTimers()
      }
    }
  )

  it("queues a manual table refresh behind a player poll", async () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] })
    try {
      await join()
      let finish!: () => void
      request.mockReturnValueOnce(
        new Promise((resolve) => {
          finish = () => resolve(shared)
        })
      )
      await act(async () => {
        await vi.advanceTimersByTimeAsync(5000)
      })
      const poll = request.mock.calls[1][0].abortSignal as AbortSignal
      request.mockResolvedValue({ ...shared, last_event_sequence: 18 })
      fireEvent.click(button("Refresh table"))
      expect(poll.aborted).toBe(false)
      expect(request).toHaveBeenCalledTimes(2)
      await act(async () => finish())
      expect(await screen.findByText("Board 18")).toBeVisible()
      expect(request).toHaveBeenCalledTimes(3)
    } finally {
      vi.useRealTimers()
    }
  })

  it("polls during play and stops on leaving the session", async () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] })
    try {
      await join()
      change("Public action", "Draft")
      request.mockResolvedValue({ ...shared, last_event_sequence: 18 })
      await act(async () => {
        await vi.advanceTimersByTimeAsync(5000)
      })
      await screen.findByText("Board 18")
      fireEvent.click(button("Leave"))
      expect(screen.queryByDisplayValue("Draft")).toBeNull()
      await act(async () => {
        await vi.advanceTimersByTimeAsync(5000)
      })
      expect(request).toHaveBeenCalledTimes(2)
    } finally {
      vi.useRealTimers()
    }
  })

  it("limits selection to assigned characters and retries the original uncertain action after a poll", async () => {
    await join()
    expect(screen.queryByRole("option", { name: "Bao" })).toBeNull()
    change("Act as", "c")
    for (const text of [" ", "a".repeat(1001)]) {
      change("Public action", text)
      expect(button("Send action")).toBeDisabled()
    }
    change("Public action", " Cross the bridge. ")
    request.mockRejectedValueOnce(new Error("Timeout"))
    fireEvent.click(button("Send action"))
    await screen.findByText("Retry save")
    request.mockResolvedValue({ ...shared, last_event_sequence: 18 })
    fireEvent.click(button("Board 17"))
    await screen.findByText("Board 18")
    fireEvent.click(button("Retry save"))
    await waitFor(() =>
      expect(screen.getByLabelText("Public action")).toHaveValue("")
    )
    expect(posts()[0]).toMatchObject({
      path: path + "/actions",
      headers: { "Idempotency-Key": expect.any(String) },
      body: {
        expected_last_event_sequence: 17,
        actor_id: "c",
        text: "Cross the bridge."
      }
    })
    expect(posts()[1]).toEqual(posts()[0])
  })

  it("refreshes after a stale action and preserves the draft for review until rights change", async () => {
    await join()
    change("Public action", "Wait.")
    request
      .mockRejectedValueOnce({ status: 409 })
      .mockResolvedValue({ ...shared, last_event_sequence: 18 })
    fireEvent.click(button("Send action"))
    await screen.findByText("Board 18")
    expect(screen.getByDisplayValue("Wait.")).toBeVisible()
    expect(posts()).toHaveLength(1)
    request.mockResolvedValue({ ...shared, actor_ids: ["c"] })
    fireEvent.click(button("Board 18"))
    await waitFor(() =>
      expect(screen.getByLabelText("Act as")).toHaveValue("c")
    )
    expect(screen.getByLabelText("Public action")).toHaveValue("")
  })

  it.each([403, 404])(
    "hides previous session content when refresh returns %i",
    async (status) => {
      const client = await join()
      change("Public action", "Draft")
      request.mockRejectedValueOnce({ status })
      await act(async () => {
        await client.invalidateQueries()
      })
      await screen.findByRole("alert")
      expect(screen.queryByText("You reach the bridge.")).toBeNull()
      expect(screen.queryByText("Board 17")).toBeNull()
      expect(screen.queryByDisplayValue("Draft")).toBeNull()
      request.mockRejectedValueOnce({ status: 503 })
      await act(async () => {
        await client.invalidateQueries()
      })
      expect(screen.queryByText("You reach the bridge.")).toBeNull()
    }
  )

  it("keeps the table readable when the player lacks permission to write", async () => {
    await join()
    change("Public action", "Wait.")
    request.mockRejectedValueOnce({ status: 403 })
    fireEvent.click(button("Send action"))
    expect(await screen.findByRole("alert")).toHaveTextContent("permission")
    expect(screen.getByText("You reach the bridge.")).toBeVisible()
  })

  it("clears shared content immediately when action access is revoked", async () => {
    await join()
    change("Public action", "Wait.")
    request.mockRejectedValueOnce({ status: 404 })
    fireEvent.click(button("Send action"))
    await screen.findByRole("alert")
    expect(screen.queryByText("You reach the bridge.")).toBeNull()
    expect(screen.queryByLabelText("Public action")).toBeNull()
  })
})
