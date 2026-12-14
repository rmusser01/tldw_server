import React from "react"
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor
} from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import {
  IndependentBuddyHost,
  IndependentBuddySession
} from "../IndependentBuddyHost"
import type { BuddyInteraction } from "../BuddyInteraction"
import type { BuddyManagementModal } from "../BuddyManagementModal"
import { useBuddyManagementStore } from "@/store/buddy-management"
import { usePersonaBuddyShellStore } from "@/store/persona-buddy-shell"
import { useGuideSlot } from "../guide-slot"
const mocks = vi.hoisted(() => ({
  demoEnabled: false,
  verifiedConnection: { phase: "connected", isConnected: true, mode: "normal", offlineBypass: false },
  connection: {
    serverUrl: "https://server.invalid",
    accessToken: "token",
    authMode: "multi-user",
    authSource: "browser",
    orgId: 1
  },
  listBuddies: vi.fn(),
  getBuddy: vi.fn(),
  getBuddyAttachment: vi.fn(),
  listBuddyConversations: vi.fn(),
  readBuddyConversation: vi.fn(),
  detachBuddy: vi.fn(),
  updateBuddy: vi.fn(),
  buddyAssets: vi.fn((_profile: unknown) => ({})),
  renderArtwork: vi.fn()
}))
vi.mock("@/services/buddies", () => ({
  ...mocks,
  BUDDY_PAGE_SIZE: 100
}))
vi.mock("../SpriteFrameRenderer", () => ({
  SpriteFrameRenderer: (props: unknown) => {
    mocks.renderArtwork(props)
    return <span>Duck artwork</span>
  }
}))
vi.mock("../BuddyInteraction", () => ({
  BuddyInteraction: ({
    conversation,
    draftState
  }: React.ComponentProps<typeof BuddyInteraction>) => (
    <div>
      Reply to {conversation?.title}
      <input
        aria-label="Draft reply"
        value={draftState?.drafts[conversation?.id ?? ""] ?? ""}
        onChange={(e) => {
          if (!conversation) return
          draftState?.setDrafts((previous) => ({
            ...previous,
            [conversation.id]: e.target.value
          }))
        }}
      />
    </div>
  )
}))
vi.mock("../BuddyManagementModal", () => ({
  BuddyManagementModal: ({
    profiles,
    hasMoreProfiles,
    onLoadMoreProfiles,
    onApplied
  }: React.ComponentProps<typeof BuddyManagementModal>) => (
    <div>
      Manage {profiles.map((p) => p.name).join(",")}
      {hasMoreProfiles ? (
        <button onClick={onLoadMoreProfiles}>More avatars</button>
      ) : null}
      <button onClick={onApplied}>Refresh collections</button>
    </div>
  )
}))
vi.mock("@/context/demo-mode", () => ({
  useSafeDemoMode: () => ({ demoEnabled: mocks.demoEnabled })
}))
vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionState: () => mocks.verifiedConnection
}))
vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: () => ({
    loading: false,
    config: mocks.connection
  })
}))
beforeEach(() => {
  vi.clearAllMocks()
  mocks.demoEnabled = false
  mocks.verifiedConnection = { phase: "connected", isConnected: true, mode: "normal", offlineBypass: false }
  mocks.connection = {
    serverUrl: "https://server.invalid",
    accessToken: "token",
    authMode: "multi-user",
    authSource: "browser",
    orgId: 1
  }
  useBuddyManagementStore.getState().close()
  useBuddyManagementStore.getState().setAttached(false)
  usePersonaBuddyShellStore
    .getState()
    .setPosition("web-desktop", { x: 30, y: 40 })
  usePersonaBuddyShellStore
    .getState()
    .setPosition("sidepanel-desktop", { x: 70, y: 80 })
  mocks.listBuddies.mockResolvedValue({
    buddies: [
      {
        id: "duck",
        name: "Duck",
        manifest: {},
        assets: [],
        display_mode: "static"
      }
    ]
  })
  mocks.getBuddyAttachment.mockResolvedValue({
    version: 1,
    attachment: {
      buddy_id: "duck",
      scope_type: "conversation",
      scope_id: "chat"
    },
    target: { title: "Research" }
  })
  mocks.listBuddyConversations.mockResolvedValue({
    conversations: [{ id: "chat", title: "Research" }]
  })
})
it("lends just the artwork to the tour and restores the saved dock", async () => {
  render(<IndependentBuddySession />)
  await screen.findByRole("button", { name: "Open Duck — Research" })
  const slot = document.createElement("span")
  try {
    act(() => useGuideSlot.setState({ slot }))
    expect(slot).toHaveTextContent("Duck artwork")
    expect(slot.querySelector("button")).toBeNull()
    expect(screen.getByTestId("independent-buddy")).not.toBeVisible()
  } finally {
    act(() => useGuideSlot.setState({ slot: null }))
  }
  expect(screen.getByTestId("independent-buddy")).toBeVisible()
  expect(screen.getByTestId("independent-buddy")).toHaveStyle({ left: "30px", top: "40px" })
  expect(slot).toBeEmptyDOMElement()
})

it("loads an attached Buddy directly when it is outside the first page", async () => {
  mocks.listBuddies.mockResolvedValue({ buddies: [] })
  mocks.getBuddy.mockResolvedValue({
    id: "duck",
    name: "Duck",
    manifest: {},
    assets: [],
    display_mode: "static"
  })
  render(<IndependentBuddySession />)
  await screen.findByRole("button", { name: "Open Duck — Research" })
  expect(mocks.getBuddy).toHaveBeenCalledWith("duck", { suppressBackendUnavailableEvent: true })
})
it("keeps passive collection and attachment refreshes out of the global offline dialog", async () => {
  render(<IndependentBuddySession />)
  await screen.findByRole("button", { name: "Open Duck — Research" })
  const quiet = { suppressBackendUnavailableEvent: true }
  expect(mocks.listBuddies).toHaveBeenCalledWith({ limit: 100, offset: 0 }, quiet)
  expect(mocks.getBuddyAttachment).toHaveBeenCalledWith(quiet)
  expect(mocks.listBuddyConversations).toHaveBeenCalledWith({ limit: 100, offset: 0 }, quiet)
})
it("distinguishes long same-titled workspace choices before selecting their stable IDs", async () => {
  const title = "Research with a long generated conversation title ".repeat(4)
  const conversations = [
    { id: "first-chat", title, created_at: "2026-09-09T05:10:00Z" },
    { id: "second-chat", title, created_at: "2026-09-09T05:12:00Z" }
  ]
  mocks.getBuddyAttachment.mockResolvedValue({
    version: 1,
    attachment: { buddy_id: "duck", scope_type: "workspace", scope_id: "ws" },
    target: { title: "Workspace" }
  })
  mocks.listBuddyConversations.mockResolvedValue({ conversations })
  render(<IndependentBuddySession />)
  fireEvent.click(
    await screen.findByRole("button", { name: "Open Duck — Workspace" })
  )
  const select = screen.getByRole("combobox", { name: "Reply to conversation" })
  const options = Array.from(select.querySelectorAll("option")).filter(
    (option) => option.value
  )
  expect(new Set(options.map((option) => option.textContent)).size).toBe(2)
  expect(
    options.every((option) => !option.textContent?.startsWith(title))
  ).toBe(true)
  fireEvent.change(select, { target: { value: "second-chat" } })
  expect(select).toHaveValue("second-chat")
  expect(
    conversations.every((conversation) => conversation.title === title)
  ).toBe(true)
})
it("exposes an initial failure and retries the collections", async () => {
  mocks.listBuddies.mockRejectedValueOnce(new Error("Cannot load avatars"))
  useBuddyManagementStore.getState().show()
  render(<IndependentBuddySession />)
  await screen.findByText("Cannot load avatars")
  fireEvent.click(screen.getByRole("button", { name: "Retry" }))
  await screen.findByText("Manage Duck")
})
it("retains conversation drafts when the attached artwork changes", async () => {
  mocks.listBuddies.mockResolvedValue({
    buddies: [
      {
        id: "duck",
        name: "Duck",
        manifest: {},
        assets: [],
        display_mode: "static"
      },
      {
        id: "cat",
        name: "Cat",
        manifest: {},
        assets: [],
        display_mode: "static"
      }
    ]
  })
  render(<IndependentBuddySession />)
  fireEvent.click(
    await screen.findByRole("button", { name: "Open Duck — Research" })
  )
  fireEvent.change(screen.getByLabelText("Draft reply"), {
    target: { value: "Keep this unsent draft" }
  })
  mocks.getBuddyAttachment.mockResolvedValue({
    version: 2,
    attachment: {
      buddy_id: "cat",
      scope_type: "conversation",
      scope_id: "chat"
    },
    target: { title: "Research" }
  })
  fireEvent.click(
    screen.getByRole("button", { name: "Manage avatar" })
  )
  fireEvent.click(
    await screen.findByRole("button", { name: "Refresh collections" })
  )
  fireEvent.click(
    await screen.findByRole("button", { name: "Open Cat — Research" })
  )
  expect(screen.getByLabelText("Draft reply")).toHaveValue(
    "Keep this unsent draft"
  )
})
it("keeps fetched profile pages through periodic refresh", async () => {
  const firstPage = Array.from({ length: 100 }, (_, i) => ({
    id: `b${i}`,
    name: `Buddy${i}`,
    manifest: {},
    assets: [],
    display_mode: "static"
  }))
  mocks.listBuddies.mockImplementation(
    async ({ offset }: { offset?: number }) => ({
      buddies:
        offset === 100
          ? [
              {
                id: "duck",
                name: "Duck",
                manifest: {},
                assets: [],
                display_mode: "static"
              }
            ]
          : firstPage
    })
  )
  mocks.getBuddy.mockResolvedValue({
    id: "duck",
    name: "Duck",
    manifest: {},
    assets: [],
    display_mode: "static"
  })
  useBuddyManagementStore.getState().show()
  render(<IndependentBuddySession />)
  fireEvent.click(await screen.findByRole("button", { name: "More avatars" }))
  await waitFor(() =>
    expect(mocks.listBuddies).toHaveBeenCalledWith({ limit: 100, offset: 100 }, { suppressBackendUnavailableEvent: true })
  )
  fireEvent.click(screen.getByRole("button", { name: "Refresh collections" }))
  await waitFor(() =>
    expect(
      mocks.listBuddies.mock.calls.filter(([page]) => page.offset === 100)
    ).toHaveLength(2)
  )
})
it("uses the sidepanel bucket for pointer and keyboard movement", async () => {
  vi.stubGlobal("PointerEvent", MouseEvent)
  render(<IndependentBuddySession root="sidepanel" />)
  const move = await screen.findByRole("button", {
    name: "Move avatar with arrow keys"
  })
  fireEvent.keyDown(move, { key: "ArrowRight" })
  expect(
    usePersonaBuddyShellStore.getState().positions["sidepanel-desktop"]
  ).toEqual({ x: 80, y: 80 })
  fireEvent.pointerDown(move, { clientX: 10, clientY: 10, button: 0 })
  fireEvent.pointerMove(move, { clientX: 40, clientY: 50 })
  fireEvent.pointerUp(move)
  expect(
    usePersonaBuddyShellStore.getState().positions["sidepanel-desktop"]
  ).toEqual({ x: 110, y: 120 })
  expect(usePersonaBuddyShellStore.getState().positions["web-desktop"]).toEqual(
    { x: 30, y: 40 }
  )
  vi.unstubAllGlobals()
  vi.useRealTimers()
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})
it("keeps one attached Buddy and named reply target as page content changes", async () => {
  const { rerender } = render(
    <>
      <main>Console</main>
      <IndependentBuddySession />
    </>
  )
  await screen.findByRole("button", { name: "Open Duck — Research" })
  rerender(
    <>
      <main>Watchlists</main>
      <IndependentBuddySession />
    </>
  )
  fireEvent.click(screen.getByRole("button", { name: "Open Duck — Research" }))
  await screen.findByText("Reply to Research")
  expect(screen.getAllByText("Duck artwork")).toHaveLength(1)
  expect(mocks.detachBuddy).not.toHaveBeenCalled()
})
it("detaching removes the attachment without invoking turn cancellation", async () => {
  mocks.detachBuddy.mockResolvedValue({ version: 2, attachment: null })
  render(<IndependentBuddySession />)
  fireEvent.click(
    await screen.findByRole("button", { name: "Open Duck — Research" })
  )
  fireEvent.click(screen.getByRole("button", { name: "Detach avatar" }))
  await waitFor(() => expect(mocks.detachBuddy).toHaveBeenCalledWith(1))
})

it.each([
  ["authMode", "single-user"],
  ["authSource", "managed"],
  ["orgId", 2]
])(
  "clears private drafts when %s changes with the same credentials",
  async (field, value) => {
    const { rerender } = render(<IndependentBuddyHost />)
    fireEvent.click(
      await screen.findByRole("button", { name: "Open Duck — Research" })
    )
    fireEvent.change(screen.getByLabelText("Draft reply"), {
      target: { value: "Private draft" }
    })
    mocks.connection = { ...mocks.connection, [field]: value }
    rerender(<IndependentBuddyHost />)
    fireEvent.click(
      await screen.findByRole("button", { name: "Open Duck — Research" })
    )
    expect(screen.getByLabelText("Draft reply")).toHaveValue("")
  }
)
it("offers repair and suppresses the legacy shell when the attached profile cannot load", async () => {
  mocks.listBuddies.mockResolvedValue({ buddies: [] })
  mocks.getBuddy.mockRejectedValue(new Error("Attached artwork is unavailable"))
  render(<IndependentBuddySession />)
  fireEvent.click(
    await screen.findByRole("button", {
      name: "Avatar attachment needs attention"
    })
  )
  await screen.findByText("Attached artwork is unavailable")
  expect(useBuddyManagementStore.getState().attached).toBe(true)
  expect(screen.queryByTestId("independent-buddy")).not.toBeInTheDocument()
  mocks.getBuddy.mockResolvedValue({
    id: "duck",
    name: "Duck",
    manifest: {},
    assets: [],
    display_mode: "static"
  })
  fireEvent.click(screen.getByRole("button", { name: "Retry" }))
  await screen.findByRole("button", { name: "Open Duck — Research" })
})
it("keeps later workspace conversation choices and drafts through refresh and artwork changes", async () => {
  // Hold the periodic Buddy poll so a slow run cannot add a conversation read
  // before the refresh this test counts.
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] })
  const firstPage = Array.from({ length: 100 }, (_, i) => ({
    id: `c${i}`,
    title: `Conversation ${i}`
  }))
  mocks.listBuddyConversations.mockImplementation(
    async ({ offset }: { offset?: number }) => ({
      conversations:
        offset === 100
          ? [{ id: "later", title: "Later conversation" }]
          : firstPage
    })
  )
  mocks.listBuddies.mockResolvedValue({
    buddies: [
      {
        id: "duck",
        name: "Duck",
        manifest: {},
        assets: [],
        display_mode: "static"
      },
      {
        id: "cat",
        name: "Cat",
        manifest: {},
        assets: [],
        display_mode: "static"
      }
    ]
  })
  mocks.getBuddyAttachment.mockResolvedValue({
    version: 1,
    attachment: {
      buddy_id: "duck",
      scope_type: "workspace",
      scope_id: "research"
    },
    target: { title: "Research" }
  })
  render(<IndependentBuddySession />)
  fireEvent.click(
    await screen.findByRole("button", { name: "Open Duck — Research" })
  )
  fireEvent.click(
    screen.getByRole("button", { name: "Load more conversations" })
  )
  await screen.findByRole("option", { name: "Later conversation" })
  fireEvent.change(
    screen.getByLabelText("Reply to conversation", { exact: true }),
    { target: { value: "later" } }
  )
  fireEvent.change(screen.getByLabelText("Draft reply"), {
    target: { value: "Later draft" }
  })
  mocks.getBuddyAttachment.mockResolvedValue({
    version: 2,
    attachment: {
      buddy_id: "cat",
      scope_type: "workspace",
      scope_id: "research"
    },
    target: { title: "Research" }
  })
  fireEvent.click(
    screen.getByRole("button", { name: "Manage avatar" })
  )
  fireEvent.click(
    await screen.findByRole("button", { name: "Refresh collections" })
  )
  fireEvent.click(
    await screen.findByRole("button", { name: "Open Cat — Research" })
  )
  expect(
    screen.getByLabelText("Reply to conversation", { exact: true })
  ).toHaveValue("later")
  expect(screen.getByLabelText("Draft reply")).toHaveValue("Later draft")
  expect(screen.getByLabelText("Expressions", { exact: true })).toHaveValue(
    "static"
  )
  expect(
    mocks.listBuddyConversations.mock.calls.filter(
      ([page]) => page.offset === 100
    )
  ).toHaveLength(2)
})

it("preserves animation props through unchanged polls and observes profile updates", async () => {
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] })
  // WP-39: the fast cadence only applies while the panel is open.
  useBuddyManagementStore.setState({ open: true })
  let version = 1
  let optionalPersonaAvailable = true
  mocks.listBuddies.mockImplementation(async () => ({
    buddies: [
      {
        id: "duck",
        name: "Duck",
        version,
        optional_persona_available: optionalPersonaAvailable,
        manifest: { animations: {} },
        assets: [],
        display_mode: "dynamic"
      }
    ]
  }))
  render(<IndependentBuddySession />)
  await screen.findByRole("button", { name: "Open Duck — Research" })
  const before = mocks.renderArtwork.mock.calls.at(-1)![0]
  const initialReads = mocks.listBuddies.mock.calls.length
  await act(async () => {
    await vi.advanceTimersByTimeAsync(5000)
  })
  expect(mocks.listBuddies.mock.calls.length).toBeGreaterThan(initialReads)
  const unchanged = mocks.renderArtwork.mock.calls.at(-1)![0]
  expect(unchanged.manifest).toBe(before.manifest)
  expect(unchanged.assets).toBe(before.assets)
  version = 2
  // An unchanged read doubles the wait before the next one (XP-16).
  await act(async () => {
    await vi.advanceTimersByTimeAsync(10_000)
  })
  const updated = mocks.renderArtwork.mock.calls.at(-1)![0]
  expect(updated.manifest).not.toBe(before.manifest)
  expect(updated.assets).not.toBe(before.assets)
  expect(mocks.buddyAssets.mock.calls.at(-1)![0]).toMatchObject({
    version: 2,
    optional_persona_available: true
  })
  optionalPersonaAvailable = false
  await act(async () => {
    await vi.advanceTimersByTimeAsync(5000)
  })
  expect(mocks.buddyAssets.mock.calls.at(-1)![0]).toMatchObject({
    version: 2,
    optional_persona_available: false
  })
})

it.each(["demo", "disconnected"])("clears private Buddy state while %s", async (state) => {
  const { rerender } = render(<IndependentBuddyHost />)
  fireEvent.click(
    await screen.findByRole("button", { name: "Open Duck — Research" })
  )
  fireEvent.change(screen.getByLabelText("Draft reply"), {
    target: { value: "Private draft" }
  })
  if (state === "demo") mocks.demoEnabled = true
  else mocks.verifiedConnection.isConnected = false
  rerender(<IndependentBuddyHost />)
  expect(screen.queryByTestId("independent-buddy")).not.toBeInTheDocument()
  mocks.demoEnabled = false
  mocks.verifiedConnection.isConnected = true
  rerender(<IndependentBuddyHost />)
  fireEvent.click(
    await screen.findByRole("button", { name: "Open Duck — Research" })
  )
  expect(screen.getByLabelText("Draft reply")).toHaveValue("")
})

it.each([
  { phase: "unconfigured", isConnected: false },
  { phase: "searching", isConnected: false },
  { phase: "error", isConnected: false },
  { offlineBypass: true },
  { mode: "demo" }
])("does not poll private Buddy data without a verified connection: %j", async (state) => {
  mocks.verifiedConnection = { ...mocks.verifiedConnection, ...state }
  render(<IndependentBuddyHost />)
  await act(async () => Promise.resolve())
  expect(mocks.listBuddies).not.toHaveBeenCalled()
  expect(mocks.getBuddyAttachment).not.toHaveBeenCalled()
})

it("stops Buddy polls on disconnect and discards late data before verified reconnect", async () => {
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] })
  let resolveAttachment: ((value: unknown) => void) | undefined
  mocks.getBuddyAttachment.mockImplementationOnce(
    () => new Promise((resolve) => { resolveAttachment = resolve })
  )
  const view = render(<IndependentBuddyHost />)
  await act(async () => Promise.resolve())
  expect(mocks.getBuddyAttachment).toHaveBeenCalledTimes(1)

  mocks.verifiedConnection = { ...mocks.verifiedConnection, phase: "unconfigured", isConnected: false }
  view.rerender(<IndependentBuddyHost />)
  await act(async () => resolveAttachment?.({
    version: 1,
    attachment: { buddy_id: "duck", scope_type: "conversation", scope_id: "old-private-chat" }
  }))
  await act(async () => vi.advanceTimersByTimeAsync(15_000))
  expect(mocks.getBuddyAttachment).toHaveBeenCalledTimes(1)
  expect(mocks.listBuddies).toHaveBeenCalledTimes(1)
  expect(mocks.listBuddyConversations).not.toHaveBeenCalled()
  expect(useBuddyManagementStore.getState().attached).toBe(false)
  expect(screen.queryByTestId("independent-buddy")).not.toBeInTheDocument()

  mocks.verifiedConnection = { ...mocks.verifiedConnection, phase: "searching" }
  view.rerender(<IndependentBuddyHost />)
  await act(async () => vi.advanceTimersByTimeAsync(5_000))
  expect(mocks.listBuddies).toHaveBeenCalledTimes(1)

  mocks.verifiedConnection = { ...mocks.verifiedConnection, phase: "connected", isConnected: true }
  view.rerender(<IndependentBuddyHost />)
  await screen.findByRole("button", { name: "Open Duck — Research" })
  const countAfterReconnect = mocks.listBuddies.mock.calls.length
  // WP-39: with the panel closed the closed-panel backoff is once a minute.
  await act(async () => vi.advanceTimersByTimeAsync(60_000))
  expect(mocks.listBuddies).toHaveBeenCalledTimes(countAfterReconnect + 1)
  expect(mocks.getBuddyAttachment).toHaveBeenCalledTimes(countAfterReconnect + 1)
  view.unmount()
  vi.useRealTimers()
})

// XP-16: the host used to re-read Buddies and the attachment every 5 s on
// every page, forever, even in a background tab.
const setPageVisibility = (state: DocumentVisibilityState) => {
  vi.spyOn(document, "visibilityState", "get").mockReturnValue(state)
  document.dispatchEvent(new Event("visibilitychange"))
}

it("does not poll Buddies while the page is hidden and re-reads when it is shown (XP-16)", async () => {
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] })
  try {
    render(<IndependentBuddySession />)
    await screen.findByRole("button", { name: "Open Duck — Research" })
    const reads = mocks.getBuddyAttachment.mock.calls.length
    await act(async () => setPageVisibility("hidden"))
    await act(async () => vi.advanceTimersByTimeAsync(60_000))
    expect(mocks.getBuddyAttachment).toHaveBeenCalledTimes(reads)
    expect(mocks.listBuddies).toHaveBeenCalledTimes(reads)

    await act(async () => setPageVisibility("visible"))
    await waitFor(() =>
      expect(mocks.getBuddyAttachment).toHaveBeenCalledTimes(reads + 1)
    )
  } finally {
    vi.restoreAllMocks()
  }
})

it("waits for a hidden page to be shown before the first Buddy read (XP-16)", async () => {
  vi.spyOn(document, "visibilityState", "get").mockReturnValue("hidden")
  try {
    render(<IndependentBuddySession />)
    await act(async () => Promise.resolve())
    expect(mocks.getBuddyAttachment).not.toHaveBeenCalled()
    await act(async () => setPageVisibility("visible"))
    await screen.findByRole("button", { name: "Open Duck — Research" })
  } finally {
    vi.restoreAllMocks()
  }
})

it("slows Buddy polling while nothing changes and speeds up again after a change (XP-16)", async () => {
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] })
  render(<IndependentBuddySession />)
  await screen.findByRole("button", { name: "Open Duck — Research" })
  const reads = () => mocks.getBuddyAttachment.mock.calls.length
  const initial = reads()
  await act(async () => vi.advanceTimersByTimeAsync(120_000))
  // Every 5 s would be 24 reads; backing off to once a minute is far fewer.
  const idleReads = reads() - initial
  expect(idleReads).toBeGreaterThan(0)
  expect(idleReads).toBeLessThanOrEqual(6)

  mocks.getBuddyAttachment.mockResolvedValue({
    version: 2,
    attachment: { buddy_id: "duck", scope_type: "conversation", scope_id: "chat" },
    target: { title: "Renamed research" }
  })
  const renamed = { name: "Open Duck — Renamed research" }
  // WP-39: with the panel closed the cadence is once a minute.
  for (let tick = 0; tick < 13 && !screen.queryByRole("button", renamed); tick += 1) {
    await act(async () => vi.advanceTimersByTimeAsync(5_000))
  }
  expect(screen.getByRole("button", renamed)).toBeInTheDocument()
  const afterChange = reads()
  await act(async () => vi.advanceTimersByTimeAsync(60_000))
  expect(reads()).toBe(afterChange + 1)
})

it("backs off Buddy reads that keep failing the same way (XP-16)", async () => {
  // Buddies disabled or forbidden: every read fails with the same error.
  mocks.listBuddies.mockRejectedValue(new Error("Avatars are disabled"))
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] })
  render(<IndependentBuddySession />)
  await waitFor(() => expect(mocks.getBuddyAttachment).toHaveBeenCalledTimes(1))
  const reads = () => mocks.getBuddyAttachment.mock.calls.length
  const initial = reads()
  await act(async () => vi.advanceTimersByTimeAsync(120_000))
  // Every 5 s would be 24 failed reads; backing off to once a minute is far fewer.
  const failedReads = reads() - initial
  expect(failedReads).toBeGreaterThan(0)
  expect(failedReads).toBeLessThanOrEqual(6)
})

it("preserves Buddy session and unsent draft across same-user JWT accessToken refresh (R03)", async () => {
  const makeJwt = (sub: string, exp: number) =>
    `eyJhbGciOiJIUzI1NiJ9.${btoa(JSON.stringify({ sub, exp }))}.sig`
  mocks.connection = {
    ...mocks.connection,
    accessToken: makeJwt("alice", 1000)
  }
  const view = render(<IndependentBuddyHost />)
  const openBtn = await screen.findByRole("button", { name: "Open Duck — Research" })
  fireEvent.click(openBtn)
  const input = await screen.findByLabelText("Draft reply")
  fireEvent.change(input, { target: { value: "Keep this unsent draft" } })
  expect((input as HTMLInputElement).value).toBe("Keep this unsent draft")

  // Refresh JWT for the SAME user -> MUST NOT remount or lose draft!
  mocks.connection = {
    ...mocks.connection,
    accessToken: makeJwt("alice", 2000)
  }
  view.rerender(<IndependentBuddyHost />)
  expect((screen.getByLabelText("Draft reply") as HTMLInputElement).value).toBe(
    "Keep this unsent draft"
  )
})

it("isolates distinct JWTs with empty or whitespace-only sub claims via opaque token fingerprint", async () => {
  const makeJwt = (sub: string, nonce: string) =>
    `eyJhbGciOiJIUzI1NiJ9.${btoa(JSON.stringify({ sub, nonce }))}.sig`
  mocks.connection = {
    ...mocks.connection,
    accessToken: makeJwt("   ", "token-a")
  }
  const view = render(<IndependentBuddyHost />)
  const openBtn = await screen.findByRole("button", { name: "Open Duck — Research" })
  fireEvent.click(openBtn)
  const input = await screen.findByLabelText("Draft reply")
  fireEvent.change(input, { target: { value: "Private draft A" } })
  expect((input as HTMLInputElement).value).toBe("Private draft A")

  // Different token with whitespace-only sub MUST remount and clear draft!
  mocks.connection = {
    ...mocks.connection,
    accessToken: makeJwt("   ", "token-b")
  }
  view.rerender(<IndependentBuddyHost />)
  const openBtn2 = await screen.findByRole("button", { name: "Open Duck — Research" })
  fireEvent.click(openBtn2)
  const input2 = await screen.findByLabelText("Draft reply")
  expect((input2 as HTMLInputElement).value).toBe("")
})
it("marks the avatar host ready only while a session runs", async () => {
  const { unmount } = render(<IndependentBuddyHost />)
  await waitFor(() => expect(useBuddyManagementStore.getState().hostReady).toBe(true))
  unmount()
  expect(useBuddyManagementStore.getState().hostReady).toBe(false)
})
it("keeps the host not ready offline and in demo mode", async () => {
  mocks.demoEnabled = true
  const demo = render(<IndependentBuddyHost />)
  await act(async () => {})
  expect(useBuddyManagementStore.getState().hostReady).toBe(false)
  demo.unmount()
  mocks.demoEnabled = false
  mocks.verifiedConnection = { phase: "disconnected", isConnected: false, mode: "normal", offlineBypass: false }
  render(<IndependentBuddyHost />)
  await act(async () => {})
  expect(useBuddyManagementStore.getState().hostReady).toBe(false)
})
it("publishes the attached avatar's name", async () => {
  const { unmount } = render(<IndependentBuddySession />)
  await screen.findByRole("button", { name: "Open Duck — Research" })
  expect(useBuddyManagementStore.getState().currentName).toBe("Duck")
  unmount()
  expect(useBuddyManagementStore.getState().currentName).toBeNull()
})
