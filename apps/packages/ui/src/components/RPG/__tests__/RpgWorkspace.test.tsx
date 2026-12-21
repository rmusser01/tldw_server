import "@testing-library/jest-dom/vitest"
import React from "react"
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within
} from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import {
  defaultScheduler,
  notifyManager,
  QueryClient,
  QueryClientProvider
} from "@tanstack/react-query"
import { MemoryRouter } from "react-router-dom"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { RpgWorkspace } from "../RpgWorkspace"

const { request, chats, getChat } = vi.hoisted(() => ({
  request: vi.fn(),
  chats: vi.fn(),
  getChat: vi.fn()
}))
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    listChatsWithMeta: chats,
    listChatMessages: async () => [],
    getChat
  }
}))
vi.mock("@/services/chat-account-boundary", () => ({
  watchChatAccountChanges: (changed: (value: boolean) => void) => {
    const listener = () => changed(true)
    window.addEventListener("tldw:auth-principal-changed", listener)
    return () =>
      window.removeEventListener("tldw:auth-principal-changed", listener)
  }
}))
vi.mock("../RpgTurnComposer", () => ({
  RpgTurnComposer: ({ onRefresh }: { onRefresh: () => void }) => (
    <button onClick={onRefresh}>GM reply saved</button>
  )
}))

const campaign = {
  id: 9,
  title: "Paper Sea",
  default_adapter_key: "fate",
  status: "active",
  version: 6
}
const session = {
  id: 2,
  campaign_id: 9,
  title: "Southbound",
  adapter_key: "fate",
  status: "active",
  version: 11,
  last_event_sequence: 4,
  current_snapshot_version: 3,
  linked_chat_id: null as string | null,
  pending_proposal_count: 1
}
const proposal = {
  id: 5,
  base_event_sequence: 4,
  source_type: "model",
  rationale: "Arrived at port",
  proposed_events: [
    {
      event_type: "scene.updated",
      event_payload: { scene_id: "pier", title: "Pier" }
    }
  ]
}
const results = (items: unknown[]) => ({
  items,
  limit: 50,
  offset: 0,
  total_count: items.length
})

function untilAborted(signal: AbortSignal) {
  return new Promise<never>((_, reject) => {
    signal.addEventListener("abort", () => reject(signal.reason))
  })
}

function setup({ empty = false, adapter = "fate" } = {}) {
  let campaigns = empty ? [] : [campaign]
  let sessions = empty ? [] : [{ ...session, adapter_key: adapter }]
  let proposals = [proposal]
  let replacement: typeof proposal | undefined
  let currentSnapshot = 3
  const failures = new Map<string, Error>()
  const writes: Array<{
    path: string
    body: Record<string, unknown>
    key: string
  }> = []
  request.mockImplementation(async ({ path, method, body, headers }) => {
    const url = new URL(path, "https://example.org")
    const target = url.pathname.replace(/^\/api\/v1\/rpg/, "")
    // A background GET must not consume the failure intended for a write.
    const route = `${method} ${target}`
    const failure = failures.get(route)
    if (failure) {
      failures.delete(route)
      throw failure
    }
    const active = sessions.find((s) => s.id === 2)
    if (method !== "GET") {
      writes.push({ path: target, body, key: headers?.["Idempotency-Key"] })
      switch (target) {
        case "/campaigns":
          campaigns = [{ ...campaign, title: body.title }]
          return campaigns[0]
        case "/campaigns/9":
          campaigns = [{ ...campaigns[0], ...body }]
          return campaigns[0]
        case "/campaigns/9/sessions":
          sessions = [{ ...session, title: body.title }]
          return sessions[0]
        case "/sessions/2":
          sessions = [{ ...active, ...body, version: active!.version + 1 }]
          return sessions[0]
        case "/sessions/2/proposals/5/apply":
        case "/sessions/2/proposals/5/reject":
          proposals = replacement ? [replacement] : []
          sessions = [{ ...active!, pending_proposal_count: proposals.length }]
          return {}
        case "/sessions/2/checks":
        case "/sessions/2/rolls":
          return {
            result: { expression: "4dF", values: [1, 1, 0, 1], total: 3 }
          }
        case "/sessions/2/events":
          return { committed_events: body.events }
        case "/sessions/2/rules/lookup":
          return {
            results: [
              {
                text: "Ladder",
                citation: {
                  source_title: "Fate Core",
                  snippet_id: "1",
                  source_url: "javascript:alert(0)"
                }
              }
            ]
          }
      }
    }
    switch (target) {
      case "/rules/adapters":
        return {
          adapters: [{ adapter_key: "fate", display_name: "Fate Core" }]
        }
      case "/campaigns":
        return results(campaigns)
      case "/campaigns/9/sessions":
        return results(sessions)
      case "/campaigns/99/sessions":
        return results([])
      case "/sessions/33":
        return {
          ...session,
          id: 33,
          title: "New arrival",
          last_event_sequence: 0,
          pending_proposal_count: 0
        }
      case "/sessions/2":
        return { ...active, current_snapshot_version: currentSnapshot }
      case "/sessions/2/proposals":
        return results(proposals)
      case "/shared/15/sessions/2":
        return {
          owner_id: 15,
          session_id: 2,
          role: "player",
          actor_ids: ["r"],
          actors: { r: { name: "Rowan" } },
          messages: [
            { message_id: "hello", actor_id: "GM", text: "Welcome aboard" }
          ],
          round: 2,
          current: "r",
          last_event_sequence: 17
        }
      case "/sessions/2/snapshot":
        return {
          diagnostics: {
            branched_from: {
              session_id: 18,
              snapshot_version: 2,
              last_event_sequence: 9,
              linked_chat_id_at_checkpoint: "chat-before",
              linked_chat_id_at_branch: "chat-after"
            }
          },
          snapshot_version: 3,
          last_event_sequence: 4,
          snapshot: {
            scene: { title: "Foggy harbor" },
            table_messages: [
              {
                actor_id: "a",
                text: "Can you see the ship?",
                message_id: "m1"
              }
            ],
            actors: { a: { name: "Morgan", hp: 9 } }
          }
        }
      case "/sessions/2/events":
        return {
          items: [
            {
              id: 4,
              sequence_number: 4,
              event_type: "note.added",
              source_type: "user",
              event_payload: { text: "Follow the tide" }
            }
          ]
        }
      default:
        throw new Error("Unexpected request " + path)
    }
  })
  getChat.mockResolvedValue({
    id: "chat/A",
    title: "Tides",
    character_name: "Navigator",
    resume_eligible: true
  })
  chats.mockResolvedValue({
    chats: [
      {
        id: "chat/A",
        title: "Tides",
        character_id: 4,
        character_name: "Navigator"
      }
    ],
    total: 1
  })
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } }
  })
  const mount = () =>
    act(async () =>
      render(
        <MemoryRouter>
          <QueryClientProvider client={client}>
            <RpgWorkspace />
          </QueryClientProvider>
        </MemoryRouter>
      )
    )
  return {
    replaceOnReview: (next: typeof proposal) => {
      replacement = next
    },
    failNext: (route: string, error: Error) => failures.set(route, error),
    reorder: (label: string) => {
      if (label === "Campaign")
        campaigns = [
          { ...campaign, id: 99, title: "New arrival" },
          ...campaigns
        ]
      else
        sessions = [{ ...session, id: 33, title: "New arrival" }, ...sessions]
    },
    advance: () => {
      currentSnapshot++
    },
    mount,
    writes,
    user: userEvent.setup()
  }
}

const changeField = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } })

// During cascading query renders, compute the name only for the matching button.
async function button(name: string) {
  const control = await screen.findByText(name, { selector: "button" })
  expect(control).toHaveAccessibleName(name)
  return control
}

// Flush the dependent campaign, session and snapshot notifications inside act.
// Polling intervals and deferred requests still run under each test's control.
beforeEach(() => {
  vi.resetAllMocks()
  notifyManager.setScheduler(queueMicrotask)
})
afterEach(() => notifyManager.setScheduler(defaultScheduler))

describe("RPG session workspace", () => {
  it("keeps raw adventure data out of the sidebar and journal", async () => {
    const { mount } = setup()
    const respond = request.getMockImplementation()!
    const sections = {
      "7-0": {
        line: 1,
        text: "GM private clue",
        kind: "npc",
        visibility: "private",
        media_id: 7,
        revision: "opaque-revision"
      }
    }
    const atlas = {
      terrain: ["..", ".."],
      cost: 0,
      position: { x: 0, y: 0 },
      atlas_id: "Lost Coast",
      marks: {},
      route: []
    }
    request.mockImplementation(async (input) => {
      if (input.path.includes("/snapshot?"))
        return {
          snapshot_version: 3,
          last_event_sequence: 4,
          snapshot: {
            adventure: sections,
            atlas,
            quests: { q: { title: "Look for the ferry" } }
          }
        }
      if (input.path.includes("/events?"))
        return {
          items: [
            {
              sequence_number: 4,
              id: 4,
              source_type: "user",
              event_type: "adventure.published",
              event_payload: { source_id: "7", sections }
            }
          ]
        }
      return respond(input)
    })
    await mount()
    await screen.findByText(/npc · Media/)
    expect(screen.getByText("GM private clue")).not.toBeVisible()
    expect(screen.queryByText(/opaque-revision/)).toBeNull()
    expect(
      within(screen.getByLabelText("Session tools")).getByText(
        "Look for the ferry"
      )
    ).toBeVisible()
    expect(screen.getByText("Lost Coast")).toBeVisible()
    expect(
      await screen.findByText("Adventure published · 1 section")
    ).toBeVisible()
  })

  it("fetches only the new history after saving a note", async () => {
    const { mount, user } = setup()
    const respond = request.getMockImplementation()!
    let saved = false
    request.mockImplementation(async (input) => {
      const { path, method, abortSignal } = input
      if (method === "POST" && path.endsWith("/events")) saved = true
      if (method === "GET" && saved && path.endsWith("/sessions/2"))
        return {
          ...session,
          last_event_sequence: 5,
          current_snapshot_version: 4
        }
      if (method === "GET" && path.includes("/events?")) {
        if (saved && path.endsWith("limit=4")) {
          // The old page would still be in flight when the session advances.
          return untilAborted(abortSignal)
        }
        if (path.endsWith("limit=5"))
          return {
            items: [
              {
                sequence_number: 5,
                event_type: "note.added",
                source_type: "user",
                event_payload: { text: "At anchor" }
              }
            ]
          }
      }
      return respond(input)
    })
    await mount()
    await screen.findByText("Follow the tide", {}, { timeout: 5000 })
    await user.type(screen.getByLabelText("Session note"), "At anchor")
    await user.click(await button("Save note"))
    await screen.findByText("At anchor")
    const paths = request.mock.calls.map(([input]) => input.path)
    expect(paths.filter((path) => path.includes("/events?"))).toEqual([
      "/api/v1/rpg/sessions/2/events?after_sequence=0&limit=4",
      "/api/v1/rpg/sessions/2/events?after_sequence=0&limit=5"
    ])
    expect(paths.filter((path) => path.includes("/snapshot?"))).toEqual([
      "/api/v1/rpg/sessions/2/snapshot?version=3",
      "/api/v1/rpg/sessions/2/snapshot?version=4"
    ])
  })

  it("retries an unavailable journal on workspace refresh", async () => {
    const { mount, user } = setup()
    const respond = request.getMockImplementation()!
    let failed = false
    request.mockImplementation(async (input) => {
      if (!failed && input.path.includes("/events?")) {
        failed = true
        throw new Error("offline")
      }
      return respond(input)
    })
    await mount()
    await screen.findByText(
      "Could not load journal entries.",
      {},
      { timeout: 5000 }
    )
    await user.click(screen.getByRole("button", { name: "Refresh workspace" }))
    expect(await screen.findByText("Follow the tide")).toBeVisible()
  })

  it("cancels a pending journal read when leaving the workspace", async () => {
    const { mount } = setup()
    const respond = request.getMockImplementation()!
    let signal: AbortSignal | undefined
    request.mockImplementation((input) => {
      if (input.path.includes("/events?")) {
        signal = input.abortSignal
        return untilAborted(input.abortSignal)
      }
      return respond(input)
    })
    const { unmount } = await mount()
    await waitFor(() => expect(signal?.aborted).toBe(false), { timeout: 5000 })
    unmount()
    expect(signal?.aborted).toBe(true)
  })

  it("finishes an owner poll then refreshes once for GM updates during that poll", async () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] })
    try {
      const { mount, advance } = setup()
      const respond = request.getMockImplementation()!
      const reads: AbortSignal[] = []
      let finish!: () => void
      request.mockImplementation(async (input) => {
        if (input.method !== "GET" || !input.path.endsWith("/sessions/2"))
          return respond(input)
        reads.push(input.abortSignal)
        const result = { ...(await respond(input)), linked_chat_id: "chat/A" }
        if (reads.length === 2) {
          await new Promise<void>((resolve) => {
            finish = resolve
          })
        }
        return result
      })
      await mount()
      await screen.findByText(/Snapshot 3/, {}, { timeout: 5000 })
      const receipt = await button("GM reply saved")
      await act(async () => {
        await vi.advanceTimersByTimeAsync(5000)
      })
      expect(reads).toHaveLength(2)
      advance()
      fireEvent.click(receipt)
      fireEvent.click(receipt)
      expect(reads[1].aborted).toBe(false)
      expect(reads).toHaveLength(2)
      await act(async () => finish())
      expect(await screen.findByText(/Snapshot 4/)).toBeVisible()
      expect(reads).toHaveLength(3)
    } finally {
      vi.useRealTimers()
    }
  })

  it("opens Solo with the saved scene and gameplay tools and no public composer", async () => {
    const { mount } = setup()
    await mount()
    expect(await button("Play Solo")).toHaveAttribute("aria-pressed", "true")
    const heading = await screen.findByText("Foggy harbor", { selector: "h2" })
    expect(heading).toHaveAccessibleName("Foggy harbor")
    expect(await button("Link chat")).toBeEnabled()
    expect(await button("Create map")).toBeEnabled()
    expect(screen.queryByLabelText("Public message")).toBeNull()
    expect(screen.queryByText("Manage party")).toBeNull()
    expect(screen.queryByText("Can you see the ship?")).toBeNull()
  })
  it("hosts from the active campaign and only publishes explicit narration", async () => {
    const { mount, user, writes } = setup()
    await mount()
    await user.click(await button("Host a Game"))
    const feed = await screen.findByRole("list", { name: "Table messages" })
    expect(within(feed).getByText("Can you see the ship?")).toBeVisible()
    expect(within(feed).getByText("Morgan")).toBeVisible()
    expect(within(feed).queryByText("Follow the tide")).toBeNull()
    expect(screen.queryByRole("button", { name: "Link chat" })).toBeNull()
    expect(screen.getByText("Manage party")).toBeVisible()
    fireEvent.change(screen.getByLabelText("Public message"), {
      target: { value: "All aboard" }
    })
    await user.click(await button("Send message"))
    await waitFor(() => expect(writes).toHaveLength(1))
    expect(writes[0]).toMatchObject({
      path: "/sessions/2/events",
      body: {
        expected_last_event_sequence: 4,
        events: [
          {
            event_type: "table.message",
            event_payload: { actor_id: "GM", text: "All aboard" }
          }
        ]
      }
    })
  })
  it("removes public narration and party editing after archiving a hosted session", async () => {
    const { mount, user } = setup()
    await mount()
    await user.click(await button("Host a Game"))
    await screen.findByLabelText("Public message")
    await user.click(await button("Archive session"))
    await button("Restore session")
    expect(screen.queryByLabelText("Public message")).toBeNull()
    expect(screen.queryByText("Manage party")).toBeNull()
  })
  it("retires the pending solo campaign read when joining a shared table", async () => {
    const { mount, user } = setup()
    request.mockReturnValueOnce(new Promise(() => {}))
    await mount()
    const campaigns = request.mock.calls[0][0].abortSignal as AbortSignal
    expect(campaigns.aborted).toBe(false)
    await user.click(await button("Join a Game"))
    expect(campaigns.aborted).toBe(true)
    changeField("Join code", "15/2")
    await user.click(await button("Join"))
    expect(await screen.findByText("Welcome aboard")).toBeVisible()
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("replaces all owner tools with the invited player's table and drops it on leave", async () => {
    const { mount, user, writes } = setup()
    await mount()
    await screen.findByText("Follow the tide")
    await user.click(await button("Join a Game"))
    expect(screen.queryByLabelText("Campaign")).toBeNull()
    expect(screen.queryByText("Follow the tide")).toBeNull()
    expect(screen.queryByLabelText("Session note")).toBeNull()
    fireEvent.change(screen.getByLabelText("Join code"), {
      target: { value: "15/2" }
    })
    await user.click(await button("Join"))
    await screen.findByText("Welcome aboard")
    expect(screen.getByLabelText("Act as")).toHaveValue("r")
    fireEvent.change(screen.getByLabelText("Public action"), {
      target: { value: "On deck" }
    })
    await user.click(await button("Send action"))
    await waitFor(() =>
      expect(writes[0]).toMatchObject({
        path: "/shared/15/sessions/2/actions",
        body: {
          expected_last_event_sequence: 17,
          actor_id: "r",
          text: "On deck"
        }
      })
    )
    await user.click(await button("Leave"))
    expect(screen.queryByText("Welcome aboard")).toBeNull()
    expect(screen.queryByLabelText("Public action")).toBeNull()
  })

  it("receives a newer snapshot while the GM is watching the map", async () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] })
    try {
      const { mount, advance, writes } = setup()
      await mount()
      await screen.findByText(/Snapshot 3/)
      expect(await button("Create map")).toBeEnabled()
      advance()
      await act(async () => {
        await vi.advanceTimersByTimeAsync(5000)
      })
      await screen.findByText(/Snapshot 4/)
      expect(writes).toHaveLength(0)
    } finally {
      vi.useRealTimers()
    }
  })

  it("previews an original starter and saves its scene, contact and choices", async () => {
    const { mount, user, writes } = setup({ empty: true })
    await mount()
    const pick = await screen.findByLabelText("Starter adventure")
    for (const genre of ["Fantasy", "Science fiction", "Mystery", "Horror"])
      expect(
        within(pick).getByRole("option", { name: new RegExp(genre) })
      ).toBeInTheDocument()
    await user.selectOptions(pick, "Horror")
    expect(screen.getByText(/A voice from the linen chute/)).toBeVisible()
    await user.click(await button("Start adventure"))
    await screen.findByText("Follow the tide")
    expect(writes[2].body).toMatchObject({
      events: expect.arrayContaining([
        expect.objectContaining({
          event_type: "scene.updated",
          event_payload: expect.objectContaining({
            summary: expect.stringContaining("linen chute"),
            opening_choices: expect.arrayContaining([
              expect.stringMatching(/chute/)
            ])
          })
        }),
        expect.objectContaining({
          event_type: "npc.upserted",
          event_payload: expect.objectContaining({
            name: expect.stringContaining("Oren")
          })
        })
      ])
    })
  })
  it("starts a solo adventure in one batch without contacting a model", async () => {
    const { mount, user, writes } = setup({ empty: true })
    await mount()
    await user.click(await button("Start adventure"))
    expect(await screen.findByText("Follow the tide")).toBeVisible()
    expect(writes.map((w) => w.path)).toEqual([
      "/campaigns",
      "/campaigns/9/sessions",
      "/sessions/2/events"
    ])
    expect(writes[2].body).toMatchObject({
      events: expect.arrayContaining([
        expect.objectContaining({ event_type: "scene.updated" })
      ])
    })
    expect(
      request.mock.calls.filter(([input]) =>
        input.path.endsWith("/rules/adapters")
      )
    ).toHaveLength(1)
    expect(getChat).not.toHaveBeenCalled()
  })
  it("starts a new campaign and fresh session using only the keyboard", async () => {
    const { mount, writes, user } = setup({ empty: true })
    await mount()
    const title = await screen.findByLabelText("Campaign title")
    title.focus()
    await user.keyboard("Paper Sea")
    await user.selectOptions(screen.getByLabelText("Rules system"), "fate")
    await user.tab()
    await user.keyboard("{Enter}")
    const next = await screen.findByLabelText("Session title")
    next.focus()
    await user.keyboard("Southbound{Enter}")
    expect(await screen.findByText("Follow the tide")).toBeVisible()
    expect(
      request.mock.calls.filter(([input]) =>
        input.path.endsWith("/rules/adapters")
      )
    ).toHaveLength(1)
    expect(writes.map((w) => w.body)).toEqual([
      { title: "Paper Sea", default_adapter_key: "fate" },
      { title: "Southbound", adapter_key: "fate" }
    ])
    expect(writes.every((w) => w.key?.length > 0)).toBe(true)
    expect(writes[0].key).not.toBe(writes[1].key)
  })

  it.each(["campaign", "session"])(
    "never reopens the prior %s while the new list is still in flight",
    async (kind) => {
      const { mount, user } = setup()
      const respond = request.getMockImplementation()!
      const reads: string[] = []
      let created = false
      request.mockImplementation(async (input) => {
        const { path, method, abortSignal } = input
        if (
          method === "POST" &&
          path.endsWith(
            kind === "campaign" ? "/campaigns" : "/campaigns/9/sessions"
          )
        ) {
          created = true
          return kind === "campaign"
            ? { ...campaign, id: 99, title: "New arrival" }
            : {
                ...session,
                id: 33,
                title: "New arrival",
                last_event_sequence: 0
              }
        }
        if (created && method === "GET") {
          reads.push(path)
          if (
            path.includes(
              kind === "campaign" ? "/campaigns?" : "/campaigns/9/sessions?"
            )
          )
            return untilAborted(abortSignal)
          if (path.includes("/sessions/33/snapshot"))
            return { snapshot_version: 3, last_event_sequence: 0, snapshot: {} }
        }
        return respond(input)
      })
      await mount()
      await screen.findByText("Follow the tide")
      await user.click(
        await button(
          kind === "campaign" ? "New campaign" : "Continue in new session"
        )
      )
      await user.type(
        await screen.findByLabelText(
          kind === "campaign" ? "Campaign title" : "Session title"
        ),
        "New arrival{Enter}"
      )
      await waitFor(() =>
        expect(
          reads.some((path) =>
            path.includes(
              kind === "campaign" ? "/campaigns?" : "/campaigns/9/sessions?"
            )
          )
        ).toBe(true)
      )
      expect(reads.filter((path) => path.includes("/sessions/2"))).toEqual([])
      await waitFor(() =>
        expect(
          reads.some((path) =>
            path.includes(
              kind === "campaign" ? "/campaigns/99/sessions" : "/sessions/33"
            )
          )
        ).toBe(true)
      )
      expect(screen.queryByText("Follow the tide")).toBeNull()
    }
  )
  it("resets adventure controls on a session switch without sibling key collisions", async () => {
    const { mount, user } = setup()
    const respond = request.getMockImplementation()!
    request.mockImplementation(async (input) => {
      if (input.path.includes("/campaigns/9/sessions?"))
        return results([session, { ...session, id: 33, title: "New arrival" }])
      if (input.path.includes("/sessions/33/snapshot"))
        return { snapshot_version: 3, last_event_sequence: 0, snapshot: {} }
      return respond(input)
    })
    const errors = vi.spyOn(console, "error")
    try {
      await mount()
      await user.type(await screen.findByLabelText("Media ID"), "420")
      await user.selectOptions(screen.getByLabelText("Session"), "33")
      await waitFor(() =>
        expect(screen.getByLabelText("Media ID")).toHaveValue(null)
      )
      expect(
        errors.mock.calls.some(([message]) =>
          String(message).includes("same key")
        )
      ).toBe(false)
    } finally {
      errors.mockRestore()
    }
  })

  it("reads original checkpoint provenance only when requested", async () => {
    const { mount, user } = setup()
    await mount()
    await user.click(await button("Session origin"))
    expect(
      await screen.findByText(/session 18 · snapshot 2 · event 9/i)
    ).toBeVisible()
    expect(screen.getByText(/chat-before/)).toBeVisible()
    expect(screen.getByText(/chat-after/)).toBeVisible()
  })

  it("opts into a historical branch without continuing at the head", async () => {
    const { mount, writes, user } = setup()
    await mount()
    await user.click(await button("Continue in new session"))
    await user.click(await screen.findByLabelText("Branch from a checkpoint"))
    const version = await screen.findByLabelText("Checkpoint version")
    await user.clear(version)
    await user.type(version, "1")
    await user.type(
      await screen.findByLabelText("Session title"),
      "Other path{Enter}"
    )
    await waitFor(() =>
      expect(writes[0]?.body).toEqual({
        title: "Other path",
        adapter_key: "fate",
        branch_from: { session_id: 2, expected_snapshot_version: 1 }
      })
    )
  })

  it("continues from the displayed snapshot version, independently of the event cursor", async () => {
    const { mount, writes, user } = setup()
    await mount()
    await user.click(await button("Continue in new session"))
    await user.type(
      await screen.findByLabelText("Session title"),
      "At sea{Enter}"
    )
    await waitFor(() =>
      expect(writes[0]?.body).toEqual({
        title: "At sea",
        adapter_key: "fate",
        continue_from: { session_id: 2, expected_snapshot_version: 3 }
      })
    )
  })

  it("archives and restores with the current session version, and archives a campaign separately", async () => {
    const { mount, writes, user } = setup()
    await mount()
    await user.click(await button("Archive session"))
    const restore = await button("Restore session")
    expect(screen.queryByLabelText("Session note")).toBeNull()
    await user.click(restore)
    await screen.findByLabelText("Session note")
    await user.click(await button("Archive campaign"))
    await button("Restore campaign")
    expect(writes.map((w) => w.body)).toEqual([
      { expected_version: 11, status: "archived" },
      { expected_version: 12, status: "active" },
      { expected_version: 6, status: "archived" }
    ])
  })

  it("retains unsaved text after a stale write and sends the displayed event sequence", async () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] })
    const { mount, failNext } = setup()
    await mount()
    const note = screen.getByLabelText("Session note")
    changeField("Session note", "Leave by dawn")
    failNext(
      "POST /sessions/2/events",
      Object.assign(new Error("conflict"), { status: 409 })
    )
    // A session poll can finish while the user is still editing.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000)
    })
    const sessionReads = request.mock.calls.filter(
      ([input]) =>
        input.method === "GET" && input.path === "/api/v1/rpg/sessions/2"
    )
    expect(sessionReads).toHaveLength(2)
    fireEvent.click(screen.getByRole("button", { name: "Save note" }))
    expect(await screen.findByRole("alert")).toHaveTextContent(/changed/i)
    expect(note).toHaveValue("Leave by dawn")
    expect(request).toHaveBeenCalledWith(
      expect.objectContaining({
        method: "POST",
        path: "/api/v1/rpg/sessions/2/events",
        body: {
          expected_last_event_sequence: 4,
          events: [
            {
              event_type: "note.added",
              event_payload: {
                note_id: expect.any(String),
                text: "Leave by dawn"
              }
            }
          ]
        }
      })
    )
  })

  it("reloads the queue when a concurrent proposal replaces the one reviewed", async () => {
    const { mount, replaceOnReview } = setup()
    replaceOnReview({ ...proposal, id: 6, rationale: "The ferry arrived" })
    await mount()
    fireEvent.click(await button("Reject"))
    expect(await screen.findByText("The ferry arrived")).toBeVisible()
    expect(screen.getByText(/Proposal #6/)).toBeVisible()
    expect(screen.queryByText(/Proposal #5/)).toBeNull()
  })

  it.each(["Apply", "Reject"])(
    "lets the owner inspect and %s a pending change",
    async (action) => {
      const { mount, writes } = setup()
      await mount()
      expect(screen.getByText("Pier")).toBeVisible()
      fireEvent.click(screen.getByRole("button", { name: action }))
      await waitFor(() => expect(screen.queryByText("Pier")).toBeNull())
      expect(
        request.mock.calls.filter(([input]) =>
          input.path.includes("/sessions/2/proposals?")
        )
      ).toHaveLength(1)
      expect(writes[0]).toMatchObject({
        path: "/sessions/2/proposals/5/" + action.toLowerCase(),
        body: action === "Apply" ? { expected_last_event_sequence: 4 } : {}
      })
    }
  )

  it.each([
    ["fate", { skill_bonus: 1, ladder_target: 2 }],
    ["pf2e", { modifier: 1, dc: 2 }]
  ])("uses %s mechanics for checks", async (adapter, fields) => {
    const { mount, writes } = setup({ adapter })
    await mount()
    fireEvent.click(screen.getByRole("button", { name: "Check" }))
    changeField("Check name", "Climb")
    changeField("Bonus", "1")
    changeField("Target", "2")
    fireEvent.click(screen.getByRole("button", { name: "Resolve check" }))
    await waitFor(() =>
      expect(writes[0]?.body).toEqual({
        expected_last_event_sequence: 4,
        check_label: "Climb",
        ...fields
      })
    )
  })

  it("records dice, shows state and searches without trusting returned citation links", async () => {
    const { mount, user, writes } = setup()
    await mount()
    expect(
      screen.getByText("Morgan", { selector: "summary span" })
    ).toBeVisible()
    fireEvent.click(screen.getByRole("button", { name: "Roll" }))
    await waitFor(() =>
      expect(writes[0]?.body).toEqual({
        expected_last_event_sequence: 4,
        expression: "4dF"
      })
    )
    changeField("Find a rule", "skills")
    screen.getByLabelText("Find a rule").focus()
    await user.keyboard("{Enter}")
    expect(await screen.findByText("Ladder")).toBeVisible()
    expect(screen.queryByRole("link", { name: "Fate Core" })).toBeNull()
  })

  it("links the selected character chat and unlinks it with the new session version", async () => {
    const { mount, user, writes } = setup()
    await mount()
    await user.click(await button("Link chat"))
    const picker = await screen.findByLabelText("Character chat")
    await within(picker).findByRole("option", { name: /Navigator/ })
    await user.selectOptions(picker, "chat/A")
    const link = await button("Link to session")
    await waitFor(() => expect(link).toBeEnabled())
    await user.click(link)
    expect(
      await screen.findByRole("link", { name: "Open chat" })
    ).toHaveAttribute("href", "/chat?chat=chat%2FA")
    fireEvent.click(screen.getByRole("button", { name: "Unlink chat" }))
    await button("Link chat")
    expect(writes.map((w) => w.body)).toEqual([
      { expected_version: 11, linked_chat_id: "chat/A" },
      { expected_version: 12, linked_chat_id: null }
    ])
  })

  it("removes the previous account's drafts and state on a principal change, then offers retry", async () => {
    const { mount, user, failNext } = setup()
    await mount()
    await user.type(
      await screen.findByLabelText("Session note"),
      "private draft"
    )
    failNext("GET /campaigns", new Error("offline"))
    act(() => {
      window.dispatchEvent(new CustomEvent("tldw:auth-principal-changed"))
    })
    expect(screen.queryByDisplayValue("private draft")).toBeNull()
    expect(screen.queryByText("Follow the tide")).toBeNull()
    await user.click(await button("Retry"))
    expect(await screen.findByLabelText("Session note")).toHaveValue("")
  })

  it("replaces an old scene summary and title together in one durable event", async () => {
    const { mount, user, writes } = setup()
    await mount()
    await user.click(
      await screen.findByRole("checkbox", { name: "Set the current scene" })
    )
    await user.type(screen.getByLabelText("Scene title"), "  Lighthouse  ")
    await user.click(await button("Save scene"))
    await waitFor(() =>
      expect(writes[0]?.body).toEqual({
        expected_last_event_sequence: 4,
        events: [
          {
            event_type: "scene.updated",
            event_payload: {
              scene_id: expect.any(String),
              title: "Lighthouse",
              summary: "Lighthouse"
            }
          }
        ]
      })
    )
    expect(await screen.findByLabelText("Session note")).toHaveValue("")
  })

  it("uses the same idempotency key and body on an unconfirmed roll retry", async () => {
    const { mount, user, failNext } = setup()
    await mount()
    const roll = await button("Roll")
    failNext("POST /sessions/2/rolls", new Error("disconnected"))
    await user.click(roll)
    await user.click(await button("Retry save"))
    const dice = within(roll.closest("form")!)
    expect(await dice.findByText("3")).toBeVisible()
    expect(dice.getByRole("status")).toHaveTextContent("4dF")
    const attempted = request.mock.calls.filter(([input]) =>
      input.path.endsWith("/rolls")
    )
    expect(attempted).toHaveLength(2)
    expect(attempted[0][0].headers["Idempotency-Key"]).toBeTruthy()
    expect(attempted[1][0]).toEqual(attempted[0][0])
  })

  it("checks the selected chat before allowing an ineligible link", async () => {
    const { mount, user, writes } = setup()
    getChat.mockResolvedValue({
      id: "chat/A",
      title: "Tides",
      resume_eligible: false
    })
    await mount()
    await user.click(await button("Link chat"))
    await screen.findByRole("option", { name: /Navigator/ })
    await user.selectOptions(screen.getByLabelText("Character chat"), "chat/A")
    await screen.findByText(/can’t be resumed/)
    expect(await button("Link to session")).toBeDisabled()
    expect(writes).toEqual([])
  })

  it("retries an unconfirmed continuation with its original checkpoint and key", async () => {
    const { advance, mount, user, writes, failNext } = setup()
    await mount()
    await user.click(await button("Continue in new session"))
    await user.type(await screen.findByLabelText("Session title"), "Westward")
    failNext("POST /campaigns/9/sessions", new Error("lost response"))
    await user.click(await button("Create session"))
    await button("Retry save")
    const original = request.mock.calls.find(
      ([input]) =>
        input.method === "POST" && input.path.endsWith("/campaigns/9/sessions")
    )![0]
    advance()
    await user.click(screen.getByLabelText("Refresh workspace"))
    expect(screen.queryByText("Use latest snapshot")).toBeNull()
    await user.click(await button("Refresh"))
    expect(screen.queryByText("Use latest snapshot")).toBeNull()
    await user.click(await button("Retry save"))
    expect(writes[0]?.key).toBe(original.headers["Idempotency-Key"])
    expect(writes[0]?.body).toEqual(original.body)
    expect(writes[0]?.body.continue_from).toEqual({
      session_id: 2,
      expected_snapshot_version: 3
    })
  })

  it("refreshes a stale checkpoint only when the player confirms the newer version", async () => {
    const { advance, mount, user, writes, failNext } = setup()
    await mount()
    await user.click(await button("Continue in new session"))
    await user.type(await screen.findByLabelText("Session title"), "Westward")
    advance()
    failNext(
      "POST /campaigns/9/sessions",
      Object.assign(new Error("conflict"), { status: 409 })
    )
    await user.click(await button("Create session"))
    await button("Use latest snapshot")
    expect(await button("Create session")).toBeDisabled()
    await user.click(await button("Use latest snapshot"))
    await user.click(await button("Create session"))
    expect(writes[0]?.body).toMatchObject({
      title: "Westward",
      continue_from: { session_id: 2, expected_snapshot_version: 4 }
    })
  })

  it.each(["Campaign", "Session"])(
    "keeps unsaved notes and the initial %s selection when the list reorders",
    async (label) => {
      const { mount, user, reorder } = setup()
      await mount()
      const note = await screen.findByLabelText("Session note")
      await user.type(note, "Meet at dusk")
      reorder(label)
      await user.click(screen.getByLabelText("Refresh workspace"))
      await screen.findByRole("option", { name: "New arrival" })
      expect(screen.getByLabelText("Campaign")).toHaveValue("9")
      expect(screen.getByLabelText("Session")).toHaveValue("2")
      expect(screen.getByLabelText("Session note")).toHaveValue("Meet at dusk")
    }
  )
})
