// @vitest-environment jsdom
import React from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { createEvent, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { MemoryRouter, useLocation } from "react-router-dom"

import { useSidebarDrawerKind } from "../../Layouts/useSidebarDrawerKind"
import { ChatSidebar } from "../ChatSidebar"
import { useChatSurfaceCoordinatorStore } from "@/store/chat-surface-coordinator"

const trial = vi.hoisted(() => ({ enabled: false, clear: vi.fn(() => true) }))
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, fallback: unknown) => [key === "ff_workspaceNewMenu" ? trial.enabled : fallback, vi.fn()]
}))

function Address() {
  const { pathname, search } = useLocation()
  return <output>{pathname + search}</output>
}

const useSettingMock = vi.hoisted(() => vi.fn())
const useServerChatHistoryMock = vi.hoisted(() => vi.fn(() => ({ data: [], total: 0 })))
const verifiedOwner = vi.hoisted(() => ({
  ownerKey: "coordinator-owner",
  verificationState: "ready",
  isCurrent: () => true,
  requestScope: { config: { serverUrl: "https://chat.test", authMode: "multi-user" as const }, userId: 7 },
  retryVerification: vi.fn()
}))

vi.mock("@/hooks/useChatDraftOwner", () => ({ useChatDraftOwner: () => verifiedOwner }))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValue?: string) => defaultValue || key
  })
}))

vi.mock("@/hooks/useSetting", () => ({
  useSetting: (...args: unknown[]) => {
    const result = useSettingMock(...args)
    const [value, setValue] = React.useState(result[0])
    const setting = args[0] as { key?: string }
    return setting?.key === "tldw:sidebar:recentCollapsed"
      ? [value, setValue]
      : result
  }
}))

vi.mock("@/hooks/useDebounce", () => ({
  useDebounce: <T,>(value: T) => value
}))

vi.mock("@/hooks/useServerChatHistory", () => ({
  SERVER_CHAT_HISTORY_OVERVIEW_PAGE_SIZE: 25,
  useServerChatHistory: useServerChatHistoryMock
}))

vi.mock("@/hooks/chat/useClearChat", () => ({
  useClearChat: () => trial.clear
}))

vi.mock("@/store/option", () => ({
  useStoreMessageOption: (selector?: (state: { temporaryChat: boolean }) => unknown) =>
    typeof selector === "function" ? selector({ temporaryChat: false }) : { temporaryChat: false }
}))

vi.mock("@/store/folder", () => ({
  useFolderStore: (selector?: (state: { conversationKeywordLinks: never[] }) => unknown) =>
    typeof selector === "function"
      ? selector({ conversationKeywordLinks: [] })
      : { conversationKeywordLinks: [] }
}))

vi.mock("@/store/route-transition", () => ({
  useRouteTransitionStore: (selector?: (state: {
    start: ReturnType<typeof vi.fn>
  }) => unknown) =>
    typeof selector === "function"
      ? selector({ start: vi.fn() })
      : { start: vi.fn() }
}))

vi.mock("../ChatSidebar/ServerChatList", () => ({
  ServerChatList: () => <div data-testid="server-chat-list" />
}))

vi.mock("../ChatSidebar/FolderChatList", () => ({
  FolderChatList: () => <div data-testid="folder-chat-list" />
}))

vi.mock("../QuickChatHelper", () => ({
  QuickChatHelperButton: () => null
}))

vi.mock("../NotesDock", () => ({
  NotesDockButton: () => null
}))

vi.mock("@/components/Sidepanel/Chat/ModeToggle", () => ({
  ModeToggle: () => null
}))

describe("ChatSidebar coordinator integration", () => {
  beforeEach(() => {
    trial.enabled = false
    trial.clear.mockClear()
    useSettingMock.mockReset()
    const setCurrentTab = vi.fn()
    const setShortcutsCollapsed = vi.fn()
    const setShortcutSelection = vi.fn()
    useSettingMock.mockImplementation((setting: { key?: string } | string) => {
      const key = typeof setting === "string" ? setting : setting?.key
      if (key === "tldw:sidebar:recentCollapsed") return [true, vi.fn()]
      if (key === "tldw:sidebar:activeTab") {
        return ["server", setCurrentTab]
      }
      if (key === "tldw:sidebar:shortcutsCollapsed") {
        return [false, setShortcutsCollapsed]
      }
      if (key === "tldw:sidebar:shortcutSelection") {
        return [[], setShortcutSelection]
      }
      return [null, vi.fn()]
    })

    useChatSurfaceCoordinatorStore.setState({
      routeId: null,
      surface: null,
      visiblePanels: {
        "server-history": false,
        "mcp-tools": false,
        "audio-health": false,
        "model-catalog": false
      },
      engagedPanels: {
        "server-history": false,
        "mcp-tools": false,
        "audio-health": false,
        "model-catalog": false
      }
    })
  })

  it.each([true, false])("offers Notes first without opening Chat history when collapsed=%s", async collapsed => {
    trial.enabled = true
    const close = vi.fn()
    render(
      <MemoryRouter initialEntries={["/notes?note=42"]}>
        <ChatSidebar collapsed={collapsed} onConversationSelected={close} />
        <Address />
      </MemoryRouter>
    )
    const trigger = screen.getByRole("button", { name: "New…" })
    expect(screen.queryByTestId("chat-sidebar-new-chat")).toBeNull()
    expect(screen.queryByTestId("chat-sidebar-search")).toBeNull()
    trigger.focus()
    fireEvent.keyDown(trigger, { key: "ArrowDown" })
    const note = await screen.findByRole("menuitem", { name: "New note" })
    await waitFor(() => expect(note).toHaveFocus())
    fireEvent.click(note)
    const address = screen.getByRole("status")
    expect(address.textContent).toMatch(/^\/notes\?new=\w+$/)
    const first = address.textContent
    fireEvent.click(trigger)
    fireEvent.click(await screen.findByRole("menuitem", { name: "New note" }))
    expect(address.textContent).not.toBe(first)
    expect(close).toHaveBeenCalledTimes(2)
    expect(trial.clear).not.toHaveBeenCalled()
  })

  it("starts a note once after drawer dismissal and drops a request on route change", () => {
    const setOpen = vi.fn()
    const start = vi.fn()
    const { result, rerender } = renderHook(
      (path: string) => useSidebarDrawerKind(path, true, true, setOpen),
      { initialProps: "/notes" }
    )
    result.current.runAfterDrawerClose(start)
    expect(setOpen).toHaveBeenCalledWith(false)
    expect(start).not.toHaveBeenCalled()
    result.current.afterOpenChange(false)
    result.current.afterOpenChange(false)
    expect(start).toHaveBeenCalledOnce()
    result.current.runAfterDrawerClose(start)
    rerender("/chat")
    result.current.afterOpenChange(false)
    expect(start).toHaveBeenCalledOnce()
  })

  it("waits for the Notes drawer to finish closing before New Chat can open the save prompt", async () => {
    trial.enabled = true
    const setOpen = vi.fn()
    const { result } = renderHook(() => useSidebarDrawerKind("/notes", true, true, setOpen))
    render(
      <MemoryRouter initialEntries={["/notes?note=42"]}>
        <ChatSidebar runAfterDrawerClose={result.current.runAfterDrawerClose} />
      </MemoryRouter>
    )
    fireEvent.click(screen.getByRole("button", { name: "New…" }))
    fireEvent.click(await screen.findByRole("menuitem", { name: "New Chat" }))
    expect(trial.clear).not.toHaveBeenCalled()
    expect(setOpen).toHaveBeenCalledWith(false)
    result.current.afterOpenChange(false)
    result.current.afterOpenChange(false)
    expect(trial.clear).toHaveBeenCalledOnce()
  })

  it("offers Chat first and keeps the drawer open on cancel", async () => {
    trial.enabled = true
    const close = vi.fn()
    const dismiss = vi.fn()
    trial.clear.mockReturnValueOnce(false)
    render(
      <MemoryRouter initialEntries={["/chat"]}>
        <ChatSidebar onConversationSelected={close} onToggleCollapse={dismiss} runAfterDrawerClose={vi.fn()} />
      </MemoryRouter>
    )
    const trigger = screen.getByRole("button", { name: "New…" })
    expect(screen.queryByTestId("chat-sidebar-new-chat")).toBeNull()
    trigger.focus()
    fireEvent.keyDown(trigger, { key: "ArrowDown" })
    const chat = await screen.findByRole("menuitem", { name: "New Chat" })
    await waitFor(() => expect(chat).toHaveFocus())
    fireEvent.click(chat)
    expect(close).not.toHaveBeenCalled()
    fireEvent.keyDown(trigger, { key: "Escape", isComposing: true })
    expect(dismiss).not.toHaveBeenCalled()
    fireEvent.keyDown(trigger, { key: "Escape" })
    expect(dismiss).toHaveBeenCalledOnce()
    fireEvent.click(trigger)
    fireEvent.click(await screen.findByRole("menuitem", { name: "New Chat" }))
    expect(trial.clear).toHaveBeenCalledTimes(2)
    expect(close).toHaveBeenCalledOnce()
  })

  it("returns focus on Escape and starts a note from Chat by keyboard", async () => {
    trial.enabled = true
    const user = userEvent.setup()
    const close = vi.fn()
    render(
      <MemoryRouter initialEntries={["/chat"]}>
        <ChatSidebar onConversationSelected={close} />
        <Address />
      </MemoryRouter>
    )
    const trigger = screen.getByRole("button", { name: "New…" })
    trigger.focus()
    await user.keyboard("{ArrowUp}")
    const note = await screen.findByRole("menuitem", { name: "New note" })
    await waitFor(() => expect(note).toHaveFocus())
    await user.keyboard("{Escape}")
    await waitFor(() => expect(trigger).toHaveFocus())
    expect(close).not.toHaveBeenCalled()
    await user.keyboard("{ArrowUp}")
    await waitFor(() => expect(screen.getByRole("menuitem", { name: "New note" })).toHaveFocus())
    // rc-menu checks the legacy KeyboardEvent.which value on Enter.
    const focusedNote = screen.getByRole("menuitem", { name: "New note" })
    const enter = createEvent.keyDown(focusedNote, { key: "Enter" })
    Object.defineProperty(enter, "keyCode", { value: 13 })
    fireEvent(focusedNote, enter)
    expect(screen.getByRole("status").textContent).toMatch(/^\/notes\?new=\w+$/)
    expect(close).toHaveBeenCalledOnce()
    expect(trial.clear).not.toHaveBeenCalled()
  })

  it.each(["/settings", "/chat?mode=workspace&workspace=ws"])("leaves %s unchanged during the trial", path => {
    trial.enabled = true
    render(<MemoryRouter initialEntries={[path]}><ChatSidebar /></MemoryRouter>)
    expect(screen.queryByRole("button", { name: "New…" })).toBeNull()
  })

  it("marks server history visible only when recent chats are expanded", () => {
    render(
      <MemoryRouter initialEntries={["/chat"]}>
        <ChatSidebar collapsed={false} />
      </MemoryRouter>
    )

    expect(
      useChatSurfaceCoordinatorStore.getState().visiblePanels["server-history"]
    ).toBe(false)

    fireEvent.click(screen.getByRole("button", { name: /Recent chats/i }))

    expect(
      useChatSurfaceCoordinatorStore.getState().visiblePanels["server-history"]
    ).toBe(true)
  })

  // AX-14: screen-reader users find chat history by landmark.
  it.each([true, false])("is a Chat history navigation landmark when collapsed=%s", (collapsed) => {
    render(
      <MemoryRouter initialEntries={["/chat"]}>
        <ChatSidebar collapsed={collapsed} />
      </MemoryRouter>
    )

    const landmark = screen.getByRole("navigation", { name: "Chat history" })
    expect(landmark).toBe(screen.getByTestId("chat-sidebar"))
  })

  // XP-11 (#3101, decision 6): the chat list belongs to /chat. Other routes
  // keep the sidebar's navigation, Settings and tools, without the chat list,
  // its New Chat button or its search.
  it.each([false, true])("leaves the chat list out of a non-chat route when collapsed=%s", (collapsed) => {
    render(
      <MemoryRouter initialEntries={["/notes"]}>
        <ChatSidebar collapsed={collapsed} />
      </MemoryRouter>
    )

    const landmark = screen.getByRole("navigation", { name: "Menu" })
    expect(landmark).toBe(screen.getByTestId("chat-sidebar"))
    expect(screen.queryByRole("navigation", { name: "Chat history" })).not.toBeInTheDocument()
    expect(screen.queryByTestId("chat-sidebar-new-chat")).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Find chats" })).not.toBeInTheDocument()
    expect(screen.queryByTestId("chat-sidebar-search")).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /Recent chats/i })).not.toBeInTheDocument()
    expect(screen.queryByTestId("server-chat-list")).not.toBeInTheDocument()
    expect(screen.getByTestId("chat-sidebar-settings")).toBeInTheDocument()
    expect(screen.getByTestId("chat-sidebar-toggle")).toBeInTheDocument()
  })

  // One name for the region off /chat: its landmark, heading and section toggle.
  it("keeps the expanded sidebar's navigation on a non-chat route, all named Menu", () => {
    render(
      <MemoryRouter initialEntries={["/notes"]}>
        <ChatSidebar collapsed={false} />
      </MemoryRouter>
    )

    expect(screen.getByRole("heading", { level: 2, name: "Menu" })).toBeInTheDocument()
    expect(screen.queryByRole("heading", { name: "Chats" })).not.toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Menu" })).toHaveAttribute("aria-expanded", "true")
    expect(screen.queryByRole("button", { name: "Navigation" })).not.toBeInTheDocument()
  })

  it.each([
    ["/notes", false],
    ["/chat", true]
  ])("reads server chat history only on the chat route: %s", (path, reads) => {
    useSettingMock.mockImplementation((setting: { key?: string } | string) => {
      const key = typeof setting === "string" ? setting : setting?.key
      if (key === "tldw:sidebar:recentCollapsed") return [false, vi.fn()]
      if (key === "tldw:sidebar:activeTab") return ["server", vi.fn()]
      if (key === "tldw:sidebar:shortcutsCollapsed") return [false, vi.fn()]
      if (key === "tldw:sidebar:shortcutSelection") return [[], vi.fn()]
      return [null, vi.fn()]
    })
    useChatSurfaceCoordinatorStore.setState({
      engagedPanels: {
        "server-history": true,
        "mcp-tools": false,
        "audio-health": false,
        "model-catalog": false
      }
    })
    useServerChatHistoryMock.mockClear()

    render(
      <MemoryRouter initialEntries={[path]}>
        <ChatSidebar collapsed={false} />
      </MemoryRouter>
    )

    expect(
      useChatSurfaceCoordinatorStore.getState().visiblePanels["server-history"]
    ).toBe(reads)
    expect(useServerChatHistoryMock).toHaveBeenLastCalledWith(
      "",
      expect.objectContaining({ enabled: reads })
    )
  })

  it("waits for committed search text before expanding collapsed chat history", () => {
    render(
      <MemoryRouter initialEntries={["/chat"]}>
        <ChatSidebar collapsed={false} />
      </MemoryRouter>
    )
    const input = screen.getByTestId("chat-sidebar-search")
    expect(screen.queryByTestId("server-chat-list")).toBeNull()
    fireEvent.compositionStart(input)
    fireEvent.change(input, { target: { value: "とう" } })
    expect(input).toHaveValue("とう")
    expect(screen.queryByTestId("server-chat-list")).toBeNull()
    fireEvent.change(input, { target: { value: "東京" } })
    fireEvent.compositionEnd(input)
    expect(screen.getByTestId("server-chat-list")).toBeInTheDocument()
  })

  it("shows the chat list on the chat route", () => {
    render(
      <MemoryRouter initialEntries={["/chat"]}>
        <ChatSidebar collapsed={false} />
      </MemoryRouter>
    )

    expect(screen.getByRole("heading", { level: 2, name: "Chats" })).toBeInTheDocument()
    expect(screen.getByTestId("chat-sidebar-new-chat")).toBeInTheDocument()
    expect(screen.getByTestId("chat-sidebar-search")).toBeInTheDocument()
  })
})

vi.mock("../ChatSidebar/LocalChatList", () => ({ LocalChatList: () => <div data-testid="local-chat-list" /> }))
