// @vitest-environment jsdom
/**
 * G18 follow-ups (#3119): the chat address under a slow router.
 *
 * The WebUI's router (the Next.js shim of react-router-dom) lands a
 * navigation a little later, and a navigation started meanwhile cancels the
 * one still on its way. The stand-in router below does the same, so these
 * tests see the history entries the browser would record.
 */
import {
  act,
  clickHeaderNewChat,
  createFakeTldwServer,
  HARNESS_WAIT,
  HeaderNewChatButton,
  openSavedServerChat,
  renderPlayground,
  resetPlaygroundHarness,
  screen,
  SidebarServerChatButton,
  waitFor
} from "./harness/playground-harness"
import { useLocation, useNavigate, type NavigateOptions, type To } from "react-router-dom"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useStoreMessageOption } from "@/store/option"

/** Lets a test lose the next navigation, as a cancelled one is lost. */
const router = vi.hoisted(() => ({ dropNext: false, urlKeys: false, landed: vi.fn() }))

vi.mock("react-router-dom", async (importOriginal) => {
  const actual = await importOriginal<typeof import("react-router-dom")>()
  const React = await import("react")
  let inFlight: ReturnType<typeof setTimeout> | null = null
  return {
    ...actual,
    useLocation: () => {
      const location = actual.useLocation()
      return router.urlKeys ? { ...location, key: location.pathname + location.search } : location
    },
    useNavigate: () => {
      const navigate = actual.useNavigate()
      return React.useCallback(
        (to: To | number, options?: NavigateOptions) => {
          if (typeof to === "number") {
            navigate(to)
            return
          }
          // A new navigation cancels the one still on its way, as Next.js does.
          if (inFlight !== null) clearTimeout(inFlight)
          if (router.dropNext) {
            router.dropNext = false
            return
          }
          inFlight = setTimeout(() => {
            inFlight = null
            navigate(to, options)
            router.landed(to)
          }, 20)
        },
        [navigate]
      )
    }
  }
})

/** Shows the router's address and offers the browser's Back button. */
const BrowserChrome = () => {
  const location = useLocation()
  const navigate = useNavigate()
  return (
    <>
      <output data-testid="harness-address">{`${location.pathname}${location.search}`}</output>
      <button type="button" onClick={() => navigate(-1)}>Harness browser: Back</button>
      <button type="button" onClick={() => navigate(1)}>Harness browser: Forward</button>
      <button type="button" onClick={() => navigate("/chat")}>Harness browser: Chat link</button>
    </>
  )
}

const address = () => screen.getByTestId("harness-address").textContent

const seedChat = () => {
  const server = createFakeTldwServer()
  server.seedChat({
    id: "chat-a",
    title: "Alpha topic",
    turns: [
      { role: "user", content: "Alpha question" },
      { role: "assistant", content: "Alpha answer" }
    ]
  })
  server.seedChat({
    id: "chat-b",
    title: "Beta topic",
    turns: [
      { role: "user", content: "Beta question" },
      { role: "assistant", content: "Beta answer" }
    ]
  })
  return server
}

const chrome = (
  <>
    <BrowserChrome />
    <HeaderNewChatButton />
    <SidebarServerChatButton chatId="chat-a" title="Alpha topic" />
    <SidebarServerChatButton chatId="chat-b" title="Beta topic" />
  </>
)

describe("Playground chat history entries under a slow router (#3119)", { timeout: 60_000 }, () => {
  beforeEach(async () => {
    router.dropNext = false
    router.urlKeys = false
    await resetPlaygroundHarness()
  })
  afterEach(() => {
    window.history.replaceState(null, "", "/")
  })

  it("Back after New chat returns to the chat that was open and Forward restores New chat", async () => {
    const view = await renderPlayground({ server: seedChat(), extras: chrome })
    await openSavedServerChat(view, { title: "Alpha topic", lastMessage: "Alpha answer" })
    await waitFor(() => expect(address()).toBe("/chat?chat=chat-a"), HARNESS_WAIT)

    await clickHeaderNewChat(view)
    await waitFor(() => expect(address()).toBe("/chat"), HARNESS_WAIT)
    expect(screen.queryByText("Alpha answer")).not.toBeInTheDocument()

    await view.user.click(screen.getByRole("button", { name: "Harness browser: Back" }))

    await waitFor(() => {
      expect(address()).toBe("/chat?chat=chat-a")
      expect(useStoreMessageOption.getState().serverChatId).toBe("chat-a")
      expect(screen.getByText("Alpha answer")).toBeInTheDocument()
    }, HARNESS_WAIT)

    await view.user.click(screen.getByRole("button", { name: "Harness browser: Forward" }))
    await waitFor(() => {
      expect(address()).toBe("/chat")
      expect(useStoreMessageOption.getState().serverChatId).toBeNull()
      expect(screen.queryByText("Alpha answer")).not.toBeInTheDocument()
    }, HARNESS_WAIT)
  })

  it("does not clear a saved chat on an unrelated bare link with the same WebUI URL key", async () => {
    router.urlKeys = true
    const view = await renderPlayground({ server: seedChat(), extras: chrome })
    await openSavedServerChat(view, { title: "Alpha topic", lastMessage: "Alpha answer" })
    await waitFor(() => expect(address()).toBe("/chat?chat=chat-a"), HARNESS_WAIT)
    window.history.replaceState({ __N: true, as: "/chat", key: "new" }, "", "/chat")
    await clickHeaderNewChat(view)
    await waitFor(() => expect(address()).toBe("/chat"), HARNESS_WAIT)
    await view.user.click(screen.getByRole("button", { name: "Harness browser: Back" }))
    await screen.findByText("Alpha answer", {}, HARNESS_WAIT)
    window.history.replaceState({ __N: true, as: "/chat", key: "link" }, "", "/chat")
    router.landed.mockClear()
    await view.user.click(screen.getByRole("button", { name: "Harness browser: Chat link" }))
    await waitFor(() => expect(router.landed).toHaveBeenCalledWith("/chat"), HARNESS_WAIT)
    expect(useStoreMessageOption.getState().serverChatId).toBe("chat-a")
    await waitFor(() => expect(address()).toBe("/chat?chat=chat-a"), HARNESS_WAIT)
  })

  it("recognizes the same WebUI New chat entry after remounting on the saved chat", async () => {
    router.urlKeys = true
    const server = seedChat()
    const view = await renderPlayground({ server, extras: chrome })
    await openSavedServerChat(view, { title: "Alpha topic", lastMessage: "Alpha answer" })
    await waitFor(() => expect(address()).toBe("/chat?chat=chat-a"), HARNESS_WAIT)
    window.history.replaceState({ __N: true, as: "/chat", key: "new-entry" }, "", "/chat")
    await clickHeaderNewChat(view)
    await waitFor(() => expect(address()).toBe("/chat"), HARNESS_WAIT)
    await view.user.click(screen.getByRole("button", { name: "Harness browser: Back" }))
    await screen.findByText("Alpha answer", {}, HARNESS_WAIT)
    view.unmount()
    const restored = await renderPlayground({
      server, extras: chrome, initialPath: "/chat?chat=chat-a", keepBrowserState: true
    })
    await screen.findByText("Alpha answer", {}, HARNESS_WAIT)
    // Revisit the original Next history key in the remounted router.
    await restored.user.click(screen.getByRole("button", { name: "Harness browser: Chat link" }))
    await waitFor(() => expect(useStoreMessageOption.getState().serverChatId).toBeNull(), HARNESS_WAIT)
    expect(address()).toBe("/chat")
  })

  it("a planned chat navigation that never lands does not hold the address for good", async () => {
    const view = await renderPlayground({ server: seedChat(), extras: chrome })
    await openSavedServerChat(view, { title: "Alpha topic", lastMessage: "Alpha answer" })
    await waitFor(() => expect(address()).toBe("/chat?chat=chat-a"), HARNESS_WAIT)

    // Opening Beta plans a navigation to its address; the router loses it.
    router.dropNext = true
    await openSavedServerChat(view, { title: "Beta topic", lastMessage: "Beta answer" })

    await waitFor(() => expect(address()).toBe("/chat?chat=chat-b"), HARNESS_WAIT)
  })

  it("a history handoff link that fails to load does not stop later address writes", async () => {
    const handoff = `/chat?historySelection=${encodeURIComponent(JSON.stringify({
      profile_id: "profile-gone",
      client_session_id: "session-gone",
      owner_key: "owner-gone",
      conversation_id: "chat-gone",
      owner_kind: "native"
    }))}`
    // The browser address carries the link until the Playground consumes it.
    window.history.replaceState(null, "", handoff)
    await renderPlayground({ server: seedChat(), extras: chrome, initialPath: handoff })
    await screen.findByText("Selected history unavailable", {}, HARNESS_WAIT)

    // The open chat then changes without a navigation (as a restored session
    // or a new chat's first save does); the address must follow it.
    act(() => {
      useStoreMessageOption.getState().setServerChatId("chat-a")
    })

    await waitFor(() => expect(address()).toBe("/chat?chat=chat-a"), HARNESS_WAIT)
  })
})
