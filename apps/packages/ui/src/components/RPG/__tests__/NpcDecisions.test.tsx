import { GenerationBlocked } from "../generation"
import "@testing-library/jest-dom/vitest"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { MemoryRouter } from "react-router-dom"
import { beforeEach, expect, it, vi } from "vitest"
import { RpgWorkspace } from "../RpgWorkspace"
import { NpcDecisions } from "../NpcDecisions"

const { request, generateIntent } = vi.hoisted(() => ({
  request: vi.fn(),
  generateIntent: vi.fn()
}))
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { listChatsWithMeta: async () => ({ chats: [], total: 0 }) }
}))
vi.mock("../npc-agent", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../npc-agent")>()),
  generateIntent
}))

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
const profile = {
  npc_id: "a",
  goal: "Guard the gate",
  voice: "Curt",
  memory: "A visitor arrived.",
  actions: ["speak", "wait"],
  max_tokens: 128,
  last_intent: { action: "wait", text: "Watch the ferry." }
}
const state = {
  npcs: {
    a: { name: "Jun", gm_motivation: "Hidden plan" },
    b: { name: "Sella", discovered: true },
    c: { name: "Secret", discovered: false },
    d: { name: "Undisclosed", discovered: "yes" },
    e: { name: "  " },
    f: { name: 100 },
    g: { title: "No name" }
  },
  npc_profiles: { a: profile }
}
const intent = {
  event_type: "npc.intent",
  event_payload: { npc_id: "a", action: "speak", text: "Who goes there?" }
}
beforeEach(() => {
  vi.resetAllMocks()
  generateIntent.mockResolvedValue(intent)
  request.mockResolvedValue({})
})

function mockWorkspace(readSession: () => Promise<typeof session>) {
  request.mockImplementation(async ({ path }) => {
    switch (path.split("?")[0]) {
      case "/api/v1/rpg/campaigns":
        return {
          items: [
            {
              id: 9,
              title: "Coast",
              status: "active",
              version: 1,
              default_adapter_key: "fate"
            }
          ],
          total_count: 1
        }
      case "/api/v1/rpg/campaigns/9/sessions":
        return { items: [session], total_count: 1 }
      case "/api/v1/rpg/sessions/2":
        return readSession()
      case "/api/v1/rpg/sessions/2/snapshot":
        return { snapshot: state, snapshot_version: 3, last_event_sequence: 7 }
      case "/api/v1/rpg/sessions/2/events":
        return { items: [] }
      default:
        throw new Error("Unexpected request " + path)
    }
  })
}

it("blocks profile edits until a contact save has refreshed the session", async () => {
  let resume!: (next: typeof session) => void
  const refresh = new Promise<typeof session>((resolve) => {
    resume = resolve
  })
  const read = vi.fn().mockResolvedValueOnce(session).mockReturnValue(refresh)
  mockWorkspace(read)
  render(
    <MemoryRouter>
      <QueryClientProvider client={new QueryClient()}>
        <RpgWorkspace />
      </QueryClientProvider>
    </MemoryRouter>
  )
  const decisions = await screen.findByText("NPC decisions", {
    selector: "button"
  })
  fireEvent.click(screen.getByText("Manage contacts"))
  change("Contact name", "Kestrel")
  fireEvent.click(screen.getByText("Add contact", { selector: "button" }))
  await waitFor(() => expect(read).toHaveBeenCalledTimes(2))
  await waitFor(() => expect(decisions).toBeDisabled())
  await act(async () => resume(session))
  await waitFor(() => expect(decisions).toBeEnabled())
})

it("cancels work when the owner session changes", async () => {
  let version = 4
  mockWorkspace(async () => ({ ...session, version }))
  generateIntent.mockReturnValueOnce(new Promise(() => {}))
  render(
    <MemoryRouter>
      <QueryClientProvider client={new QueryClient()}>
        <RpgWorkspace />
      </QueryClientProvider>
    </MemoryRouter>
  )
  fireEvent.click(
    await screen.findByText("NPC decisions", { selector: "button" })
  )
  start()
  const signal = generateIntent.mock.calls[0][3]
  version++
  click("Refresh workspace")
  await waitFor(() => expect(signal.aborted).toBe(true))
})

const button = (name: string) => screen.getByRole("button", { name })
const click = (name: string) => fireEvent.click(button(name))
const change = (name: string, value: string) =>
  fireEvent.change(screen.getByLabelText(name), { target: { value } })
function start() {
  change("Direction", "Receive visitor")
  change("Decision model", "oracle")
  click("Draft decision")
}

function mount(snapshot: Record<string, unknown> = state) {
  const view = render(
    <QueryClientProvider client={new QueryClient()}>
      <NpcDecisions state={snapshot} session={session} />
    </QueryClientProvider>
  )
  click("NPC decisions")
  return view
}

it("offers named, discovered NPCs only and saves just the bounded profile", async () => {
  const { container } = mount()
  expect(screen.getAllByRole("option").map((row) => row.textContent)).toEqual([
    "Jun",
    "Sella"
  ])
  expect(container.textContent).not.toContain("Hidden plan")
  expect(screen.getByText(/Watch the ferry/)).toBeVisible()
  change("NPC", "b")
  expect(screen.queryByText(/Watch the ferry/)).toBeNull()
  expect(button("Save profile")).toBeDisabled()
  change("Goal", "  Find allies  ")
  change("Speaking style", "Kind")
  change("Memory", "Came from the forest")
  for (const input of screen.queryAllByRole("checkbox", { checked: true }))
    fireEvent.click(input)
  expect(button("Save profile")).toBeDisabled()
  fireEvent.click(screen.getByLabelText("Act"))
  for (const value of ["63", "512.5", "513"]) {
    change("Max tokens", value)
    expect(button("Save profile")).toBeDisabled()
  }
  change("Max tokens", "512")
  expect(button("Draft decision")).toBeDisabled()
  expect(screen.getByLabelText("Direction")).toBeDisabled()
  expect(screen.getByLabelText("Decision model")).toBeDisabled()
  click("Save profile")
  await waitFor(() => expect(request).toHaveBeenCalledOnce())
  expect(request.mock.calls[0][0].body).toEqual({
    expected_last_event_sequence: 7,
    events: [
      {
        event_type: "npc.configured",
        event_payload: {
          npc_id: "b",
          goal: "Find allies",
          voice: "Kind",
          memory: "Came from the forest",
          actions: ["act"],
          max_tokens: 512
        }
      }
    ]
  })
  expect(generateIntent).not.toHaveBeenCalled()
})

it("requires a saved profile, owner direction and model, then queues only the reviewed draft", async () => {
  mount()
  expect(button("Draft decision")).toBeDisabled()
  change("Decision model", "oracle")
  change("Direction", "  ")
  expect(button("Draft decision")).toBeDisabled()
  change("Direction", "Receive visitor")
  change("Decision model", " ")
  expect(button("Draft decision")).toBeDisabled()
  change("Provider (optional)", " custom ")
  start()
  expect(await screen.findByText(/Who goes there/)).toBeVisible()
  expect(generateIntent).toHaveBeenCalledOnce()
  expect(generateIntent).toHaveBeenCalledWith(
    session,
    state,
    {
      npcId: "a",
      direction: "Receive visitor",
      model: "oracle",
      provider: "custom"
    },
    expect.any(AbortSignal)
  )
  expect(request).not.toHaveBeenCalled()
  click("Queue for GM review")
  expect(await screen.findByText(/Queued for GM review/i)).toBeVisible()
  expect(
    screen.queryByRole("button", { name: "Queue for GM review" })
  ).toBeNull()
  expect(request).toHaveBeenCalledOnce()
  expect(request.mock.calls[0][0]).toMatchObject({
    path: "/api/v1/rpg/sessions/2/events",
    method: "POST",
    body: { expected_last_event_sequence: 7, events: [intent] }
  })
})

it.each([
  ["Goal", 301],
  ["Speaking style", 121],
  ["Memory", 701],
  ["Direction", 501]
] as const)("blocks overlong %s", (name, length) => {
  mount()
  change("Direction", "Receive visitor")
  change("Decision model", "oracle")
  change(name, "x".repeat(length))
  expect(button("Draft decision")).toBeDisabled()
  if (name !== "Direction") expect(button("Save profile")).toBeDisabled()
})

it("discards a completed draft and blocks generation with edits to the saved profile", async () => {
  mount()
  start()
  await screen.findByText(/Who goes there/)
  change("Goal", "Keep watch")
  expect(button("Draft decision")).toBeDisabled()
  expect(screen.queryByText("Queue for GM review")).toBeNull()
  expect(request).not.toHaveBeenCalled()
})

it("never uses a profile belonging to a different contact", () => {
  mount({ ...state, npc_profiles: { a: { ...profile, npc_id: "b" } } })
  expect(screen.getByLabelText("Goal")).toHaveValue("")
  expect(screen.queryByText(/Watch the ferry/)).toBeNull()
  start()
  expect(generateIntent).not.toHaveBeenCalled()
})

it.each([
  "cancel",
  "Direction",
  "Decision model",
  "Provider (optional)",
  "Memory",
  "NPC",
  "close",
  "unmount"
])(
  "cancels the request and ignores a late decision after %s",
  async (action) => {
    let resolve!: (value: typeof intent) => void
    generateIntent.mockReturnValueOnce(
      new Promise((done) => {
        resolve = done
      })
    )
    const { unmount } = mount()
    start()
    expect(generateIntent).toHaveBeenCalledOnce()
    expect(generateIntent.mock.calls[0][2].provider).toBeFalsy()
    if (action === "cancel") click("Cancel draft")
    else if (action === "close") click("NPC decisions")
    else if (action === "unmount") unmount()
    else change(action, "b")
    expect(generateIntent.mock.calls[0][3].aborted).toBe(true)
    await act(async () => resolve(intent))
    expect(screen.queryByText("Queue for GM review")).toBeNull()
    expect(request).not.toHaveBeenCalled()
  }
)

it("leaves a budget block to the campaign notice and allows retry", async () => {
  generateIntent.mockRejectedValueOnce(new GenerationBlocked("Over budget"))
  mount()
  start()
  await waitFor(() => expect(button("Draft decision")).toBeEnabled())
  expect(screen.queryByRole("alert")).toBeNull()
  click("Draft decision")
  expect(await screen.findByText(/Who goes there/)).toBeVisible()
})

it("keeps the inputs for a manual retry after a failed provider response", async () => {
  generateIntent.mockRejectedValueOnce(new Error("Private details"))
  mount()
  start()
  expect(await screen.findByRole("alert")).not.toHaveTextContent(
    "Private details"
  )
  expect(generateIntent).toHaveBeenCalledOnce()
  expect(screen.queryByText("Queue for GM review")).toBeNull()
  click("Draft decision")
  expect(await screen.findByText(/Who goes there/)).toBeVisible()
  expect(request).not.toHaveBeenCalled()
})

it("retries an unconfirmed queue write with the same key and no further generation", async () => {
  request.mockRejectedValueOnce(new Error("No connection"))
  mount()
  start()
  fireEvent.click(await screen.findByText("Queue for GM review"))
  await screen.findByRole("alert")
  expect(button("Queue for GM review")).toBeDisabled()
  click("Retry save")
  await screen.findByText("Queued for GM review.")
  expect(generateIntent).toHaveBeenCalledOnce()
  expect(request).toHaveBeenCalledTimes(2)
  expect(request.mock.calls[1][0]).toEqual(request.mock.calls[0][0])
})
