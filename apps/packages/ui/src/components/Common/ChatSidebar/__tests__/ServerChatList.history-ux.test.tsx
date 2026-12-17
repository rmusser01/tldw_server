// @vitest-environment jsdom
import { useWorkspaceListDensity } from "@/components/Common/WorkspaceListDensity"
import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer"
import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import { useChatSurfaceCoordinatorStore } from "@/store/chat-surface-coordinator"

const historyState = vi.hoisted(() => ({
  value: {
    data: [],
    total: 0,
    status: "success",
    isLoading: false,
    sidebarRefreshState: "ready",
    hasUsableData: false,
    isShowingStaleData: false,
    isServerPagedResult: false,
    isFetching: false,
    refetch: vi.fn()
  }
}))

const storeState = vi.hoisted(() => ({
  value: {
    serverChatId: null as string | null,
    setServerChatTitle: vi.fn(),
    setServerChatState: vi.fn(),
    setServerChatVersion: vi.fn(),
    setServerChatTopic: vi.fn()
  }
}))

const antdMessage = vi.hoisted(() => ({
  error: vi.fn(),
  success: vi.fn(),
  warning: vi.fn(),
  loading: vi.fn(),
  destroy: vi.fn()
}))

const mocks = vi.hoisted(() => ({
  invalidateQueries: vi.fn(),
  deleteChat: vi.fn(),
  removeMirror: vi.fn(),
  restoreChat: vi.fn(),
  confirmDanger: vi.fn(),
  clearChat: vi.fn(),
  selectServerChat: vi.fn(),
  setChatTypeFilter: vi.fn(),
  chatTypeFilter: "all",
  setPinnedChatIds: vi.fn(),
  pins: [] as string[],
  realRow: false,
  densityTrial: false,
  chipTrial: false,
  connected: true,
  ownerCurrent: true,
  verificationState: "ready" as "ready" | "pending" | "error",
  retryVerification: vi.fn(),
  exportServerChat: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      _key: string,
      defaultValueOrOptions?:
        | string
        | { defaultValue?: string; id?: string; title?: string; query?: string }
    ) =>
      typeof defaultValueOrOptions === "string"
        ? defaultValueOrOptions
        : (defaultValueOrOptions?.defaultValue || _key).replace(
            /{{(id|title|query)}}/g,
            (_match, key: "id" | "title" | "query") => defaultValueOrOptions?.[key] || ""
          )
  })
}))

vi.mock("@tanstack/react-query", () => ({
  useMutation: () => ({
    mutate: vi.fn(),
    isPending: false
  }),
  useQueryClient: () => ({
    invalidateQueries: mocks.invalidateQueries
  })
}))

vi.mock("antd", async (importOriginal) => ({
  ConfigProvider: (await importOriginal<typeof import("antd")>()).ConfigProvider,
  Tooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  Dropdown: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  Empty: ({ description }: { description?: React.ReactNode }) => (
    <div>{description}</div>
  ),
  Skeleton: () => <div>loading</div>,
  Input: (props: React.InputHTMLAttributes<HTMLInputElement>) => (
    <input {...props} />
  ),
  Modal: ({ open, children, title, onOk, onCancel }: { open?: boolean; children?: React.ReactNode; title?: string; onOk?: () => void; onCancel?: () => void }) => open ? <div role="dialog" aria-label={title}>{children}<button onClick={onOk}>Confirm deletion</button><button onClick={onCancel}>Cancel</button></div> : null,
  Select: ({ id }: { id?: string }) => <select id={id} data-testid="chat-filter-select" />,
  message: antdMessage
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string) => key === "ff_workspaceListDensity"
    ? [mocks.densityTrial, vi.fn()]
    : key === "ff_workspaceFilterChips" ? [mocks.chipTrial, vi.fn()] : [mocks.pins, mocks.setPinnedChatIds]
}))

vi.mock("wxt/browser", () => ({
  browser: {}
}))

vi.mock("@/components/Common/confirm-danger", () => ({
  useConfirmDanger: () => mocks.confirmDanger
}))

vi.mock("@/hooks/useChatDraftOwner", () => {
  const isCurrent = () => mocks.ownerCurrent
  const requestScope = {
    config: { serverUrl: "http://chat.test", authMode: "multi-user" },
    userId: "A"
  }
  return {
    useChatDraftOwner: () => ({
      ownerKey: "A",
      serverScopeKey: "A",
      requestScope,
      isCurrent,
      verificationState: mocks.verificationState,
      retryVerification: mocks.retryVerification
    })
  }
})

vi.mock("@/store/connection", () => ({
  useConnectionStore: Object.assign(() => {}, {
    getState: () => ({ state: { isConnected: mocks.connected } })
  })
}))

vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionState: () => ({
    isConnected: mocks.connected
  })
}))

vi.mock("@/hooks/useServerChatHistory", () => ({
  SERVER_CHAT_HISTORY_OVERVIEW_PAGE_SIZE: 25,
  useServerChatHistory: () => historyState.value
}))

vi.mock("@/hooks/useSetting", () => ({
  useSetting: () => [mocks.chatTypeFilter, mocks.setChatTypeFilter]
}))

vi.mock("@/hooks/chat/useClearChat", () => ({
  useClearChat: () => mocks.clearChat
}))

vi.mock("@/hooks/chat/useSelectServerChat", () => ({
  useSelectServerChat: () => mocks.selectServerChat
}))


vi.mock("@/store/option", () => ({
  useStoreMessageOption: Object.assign(
    (selector?: (state: typeof storeState.value) => unknown) =>
      typeof selector === "function"
        ? selector(storeState.value)
        : storeState.value,
    { getState: () => storeState.value }
  )
}))

vi.mock("@/store/folder", () => ({
  useFolderStore: () => ({
    folderApiAvailable: true
  })
}))

vi.mock("@/store/data-tables", () => ({
  useDataTablesStore: () => ({
    resetWizard: vi.fn(),
    addSource: vi.fn(),
    setWizardStep: vi.fn()
  })
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    deleteChat: (...args: unknown[]) =>
      (mocks.deleteChat as (...args: unknown[]) => unknown)(...args),
    restoreChat: (...args: unknown[]) =>
      (mocks.restoreChat as (...args: unknown[]) => unknown)(...args),
    updateChat: vi.fn()
  }
}))

vi.mock("@/utils/update-page-title", () => ({
  updatePageTitle: vi.fn()
}))

vi.mock("@/utils/data-tables-prefill", () => ({
  queueDataTablesPrefill: vi.fn()
}))

vi.mock("@/utils/data-tables-create-flow", () => ({
  startCreateTableFromChat: vi.fn()
}))

vi.mock("../ServerChatRow", async () => {
  const actual =
    await vi.importActual<typeof import("../ServerChatRow")>("../ServerChatRow")
  const stub = ({
    chat,
    onDeleteChat,
    onSelectChat,
    onExportChat,
    onEditFolders
  }: {
    chat: { id: string; title: string }
    onDeleteChat: (chat: { id: string; title: string }) => void | Promise<void>
    onSelectChat: (chat: { id: string; title: string }) => void
    onExportChat?: (chat: { id: string; title: string }, format: "markdown" | "json") => void
    onEditFolders?: (chat: { id: string; title: string }) => void
  }) => (
    <div>
      <span>{chat.title}</span>
      <button onClick={() => onSelectChat(chat)}>Select {chat.title}</button>
      <button onClick={() => void onDeleteChat(chat)}>delete</button>
      {onExportChat ? <button onClick={() => onExportChat(chat, "markdown")}>export {chat.title}</button> : null}
      {onEditFolders ? <button onClick={() => onEditFolders(chat)}>folders {chat.title}</button> : null}
    </div>
  )
  return {
    ServerChatRow: (
      props: React.ComponentProps<typeof actual.ServerChatRow>
    ) => (mocks.realRow ? <actual.ServerChatRow {...props} /> : stub(props))
  }
})

vi.mock("@/db/dexie/server-chat-mirror", () => ({ removeServerChatMirror: (...args: unknown[]) => mocks.removeMirror(...args) }))
vi.mock("@/services/chat-transcript-export", () => ({
  exportServerChat: (...args: unknown[]) => mocks.exportServerChat(...args),
  ChatExportTooLargeError: class ChatExportTooLargeError extends Error {}
}))
vi.mock("@/components/Sidepanel/Chat/BulkFolderPickerModal", () => ({
  default: ({ open, conversationIds }: { open: boolean; conversationIds: string[] }) =>
    open ? <div data-testid="bulk-folder-picker" data-ids={conversationIds.join(",")} /> : null
}))
vi.mock("@/components/Sidepanel/Chat/FolderPickerModal", () => ({
  default: ({ open, conversationId, operation }: { open: boolean; conversationId: string; operation?: { requestScope: { userId: string } } }) =>
    open ? <div data-testid="folder-picker" data-chat={conversationId} data-user={operation?.requestScope.userId} /> : null
}))
import { ServerChatList } from "../ServerChatList"
import { usePlaygroundSessionStore } from "@/store/playground-session"
beforeEach(() => {
  mocks.realRow = false
  mocks.densityTrial = false
  mocks.chipTrial = false
  mocks.connected = true
  mocks.ownerCurrent = true
  mocks.verificationState = "ready"
  mocks.retryVerification.mockClear()
  historyState.value.refetch?.mockClear()
})

const createChat = (
  overrides: Partial<{ id: string; title: string; version: number }> = {}
) => ({
  id: "chat-1",
  title: "Recovered chat",
  created_at: "2026-03-08T00:00:00.000Z",
  updated_at: "2026-03-08T00:01:00.000Z",
  version: 4,
  createdAtMs: Date.parse("2026-03-08T00:00:00.000Z"),
  updatedAtMs: Date.parse("2026-03-08T00:01:00.000Z"),
  ...overrides
})

const HOUR = 60 * 60 * 1000
const NOW = new Date("2026-10-19T15:00:00")

const chatAt = (id: string, title: string, updatedAtMs: number) =>
  ({
    ...createChat({ id, title }),
    updated_at: new Date(updatedAtMs).toISOString(),
    updatedAtMs
  })

const showHistory = (data: unknown[]) => {
  historyState.value = {
    data,
    total: data.length,
    status: "success",
    isLoading: false,
    sidebarRefreshState: "ready",
    hasUsableData: data.length > 0,
    isShowingStaleData: false,
    isServerPagedResult: false
  } as typeof historyState.value
}


describe("Server chat history list (CS-08, CS-10)", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.chatTypeFilter = "all"
    mocks.pins = []
    storeState.value.serverChatId = null
    mocks.deleteChat.mockResolvedValue(undefined)
    mocks.restoreChat.mockResolvedValue(undefined)
    mocks.confirmDanger.mockResolvedValue(true)
    mocks.removeMirror.mockResolvedValue(true)
    useChatSurfaceCoordinatorStore.setState({
      routeId: "chat",
      surface: "webui",
      visiblePanels: {
        "server-history": true,
        "mcp-tools": false,
        "audio-health": false,
        "model-catalog": false
      },
      engagedPanels: {
        "server-history": true,
        "mcp-tools": false,
        "audio-health": false,
        "model-catalog": false
      }
    })
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it("clears the active type and returns focus without clearing the chat search", () => {
    showHistory([])
    mocks.chatTypeFilter = "archived"
    const clearSearch = vi.fn()
    const panel = <ServerChatList searchQuery="trip" onClearSearch={clearSearch} />
    const { rerender } = render(panel)
    expect(screen.queryByRole("button", { name: "Remove filter Archived" })).toBeNull()
    mocks.chipTrial = true
    rerender(<ServerChatList searchQuery="trip" onClearSearch={clearSearch} />)
    const remove = screen.getByRole("button", { name: "Remove filter Archived" })
    remove.focus()
    fireEvent.click(remove)
    expect(mocks.setChatTypeFilter).toHaveBeenCalledWith("all")
    expect(clearSearch).not.toHaveBeenCalled()
    expect(screen.getByTestId("chat-filter-select")).toHaveFocus()
    mocks.chatTypeFilter = "all"
    showHistory([createChat({ title: "Trip plan" })])
    rerender(panel)
    expect(screen.getByText("Select Trip plan")).toBeInTheDocument()
    expect(screen.getByTestId("chat-filter-select")).toHaveFocus()
    expect(screen.queryByRole("button", { name: /^Remove filter / })).toBeNull()
  })

  it("changes saved chat row spacing without replacing the selected chat", () => {
    function History() {
      const density = useWorkspaceListDensity()
      return <>{density.toggle}<ServerChatList searchQuery="" compact={density.compact} /></>
    }
    mocks.realRow = true
    storeState.value.serverChatId = "chat-1"
    showHistory([createChat({ id: "chat-1", title: "Research plan" })])
    const view = render(<History />)
    expect(screen.queryByRole("button", { name: "Compact rows" })).toBeNull()
    mocks.densityTrial = true
    view.rerender(<History />)
    const toggle = screen.getByRole("button", { name: "Compact rows" })
    const row = screen.getByText("Research plan").closest(".group")
    expect(row).toHaveClass("py-2")
    toggle.focus()
    fireEvent.click(toggle)
    expect(toggle).toHaveFocus()
    expect(toggle).toHaveAttribute("aria-pressed", "true")
    expect(row).toHaveClass("py-1", "bg-surface")
    fireEvent.click(toggle)
    expect(row).toHaveClass("py-2")
  })

  it("exposes the open server chat independently of bulk selection", () => {
    mocks.realRow = true
    showHistory([
      createChat({ id: "chat-1", title: "Field notes" }),
      createChat({ id: "chat-2", title: "Trip plan" })
    ])
    storeState.value.serverChatId = "chat-1"
    const view = render(<ServerChatList searchQuery="" selectionMode />)
    const first = screen.getByText("Field notes").closest("button")
    const second = screen.getByText("Trip plan").closest("button")!
    expect(first).toHaveAttribute("aria-current", "true")
    fireEvent.click(second)
    expect(screen.getByRole("checkbox", { name: /Trip plan/ })).toBeChecked()
    expect(second).not.toHaveAttribute("aria-current")
    expect(first).toHaveAttribute("aria-current", "true")

    storeState.value.serverChatId = "chat-2"
    view.rerender(<ServerChatList searchQuery="" compact />)
    expect(screen.getByText("Field notes").closest("button")).not.toHaveAttribute("aria-current")
    expect(screen.getByText("Trip plan").closest("button")).toHaveAttribute("aria-current", "true")
  })

  it("groups chats under Today, This week and Older (CS-08)", () => {
    vi.useFakeTimers({ toFake: ["Date"] })
    vi.setSystemTime(NOW)
    showHistory([
      chatAt("chat-today", "Morning standup", NOW.getTime() - 2 * HOUR),
      chatAt("chat-week", "Tuesday planning", NOW.getTime() - 3 * 24 * HOUR),
      chatAt("chat-old", "Spring retrospective", NOW.getTime() - 40 * 24 * HOUR)
    ])

    render(<ServerChatList searchQuery="" />)

    const headings = screen.getAllByTestId("server-chat-recency-group")
    expect(headings.map((heading) => heading.textContent)).toEqual([
      "Today",
      "This week",
      "Older"
    ])
    const follows = (a: HTMLElement, b: HTMLElement) =>
      Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING)
    expect(follows(headings[0], screen.getByText("Morning standup"))).toBe(true)
    expect(follows(screen.getByText("Morning standup"), headings[1])).toBe(true)
    expect(follows(headings[1], screen.getByText("Tuesday planning"))).toBe(true)
    expect(follows(headings[2], screen.getByText("Spring retrospective"))).toBe(true)
  })

  // XP-17 and the G07 follow-up (#3101, decision 8): Move to Trash happens at
  // once. Undo sits in the list, takes focus, and has no timer.
  it("moves a chat to Trash without asking and offers Undo inline (CS-10, XP-17)", async () => {
    showHistory([createChat({ id: "chat-1", title: "Recovered chat", version: 4 })])
    render(<ServerChatList searchQuery="" />)

    fireEvent.click(screen.getByRole("button", { name: "delete" }))

    const offer = await screen.findByTestId("server-chat-undo")
    await waitFor(() => expect(offer).toHaveTextContent('Moved "Recovered chat" to Trash.'))
    expect(mocks.confirmDanger).not.toHaveBeenCalled()
    const undo = within(offer).getByRole("button", { name: "Undo" })
    expect(undo).toHaveFocus()
    expect(antdMessage.success).not.toHaveBeenCalled()

    fireEvent.click(undo)
    await waitFor(() => expect(mocks.restoreChat).toHaveBeenCalledWith("chat-1", expect.any(Object)))
    await waitFor(() =>
      expect(antdMessage.success).toHaveBeenLastCalledWith("Chat restored.")
    )
    await waitFor(() =>
      expect(within(offer).queryByRole("button", { name: "Undo" })).not.toBeInTheDocument()
    )
  })

  // XP-17 review: every Move to Trash refetches the list; the offer must
  // survive the refetch, and Undo must keep focus.
  it("keeps the Undo offer and its focus while the list refetches without the trashed chat", async () => {
    showHistory([
      createChat({ id: "chat-1", title: "Recovered chat" }),
      createChat({ id: "chat-2", title: "Other chat" })
    ])
    const view = render(<ServerChatList searchQuery="" />)

    fireEvent.click(screen.getAllByRole("button", { name: "delete" })[0])
    const offer = await screen.findByTestId("server-chat-undo")
    const undo = await within(offer).findByRole("button", { name: "Undo" })
    await waitFor(() => expect(undo).toHaveFocus())

    historyState.value = { ...historyState.value, isFetching: true }
    view.rerender(<ServerChatList searchQuery="" />)
    expect(within(screen.getByTestId("server-chat-undo")).getByRole("button", { name: "Undo" })).toHaveFocus()

    showHistory([createChat({ id: "chat-2", title: "Other chat" })])
    view.rerender(<ServerChatList searchQuery="" />)
    expect(screen.queryByText("Recovered chat")).not.toBeInTheDocument()
    expect(within(screen.getByTestId("server-chat-undo")).getByRole("button", { name: "Undo" })).toHaveFocus()
  })

  it("reopens the chat that was open when it went to Trash after Undo", async () => {
    storeState.value.serverChatId = "chat-1"
    showHistory([createChat({ id: "chat-1", title: "Recovered chat" })])
    render(<ServerChatList searchQuery="" />)

    fireEvent.click(screen.getByRole("button", { name: "delete" }))
    const offer = await screen.findByTestId("server-chat-undo")
    expect(mocks.clearChat).toHaveBeenCalledTimes(1)
    fireEvent.click(await within(offer).findByRole("button", { name: "Undo" }))

    await waitFor(() =>
      expect(mocks.selectServerChat).toHaveBeenCalledWith(expect.objectContaining({ id: "chat-1" }))
    )
    storeState.value.serverChatId = null
  })

  it("does not re-pin or report a restore once the account has changed", async () => {
    mocks.pins = ["chat-1"]
    let finishRestore!: () => void
    mocks.restoreChat.mockImplementationOnce(
      () => new Promise<void>((resolve) => { finishRestore = resolve })
    )
    showHistory([createChat({ id: "chat-1", title: "Recovered chat" })])
    render(<ServerChatList searchQuery="" />)

    fireEvent.click(screen.getByRole("button", { name: "delete" }))
    const offer = await screen.findByTestId("server-chat-undo")
    fireEvent.click(await within(offer).findByRole("button", { name: "Undo" }))
    await waitFor(() => expect(mocks.restoreChat).toHaveBeenCalled())
    mocks.setPinnedChatIds.mockClear()
    mocks.ownerCurrent = false
    await act(async () => finishRestore())

    expect(mocks.setPinnedChatIds).not.toHaveBeenCalled()
    expect(antdMessage.success).not.toHaveBeenCalledWith("Chat restored.")
    expect(within(offer).queryByRole("button", { name: "Undo" })).not.toBeInTheDocument()
  })

  it("explains a refused Trash Undo in the history offer", async () => {
    mocks.restoreChat.mockRejectedValueOnce(createServicePromptScopeChangedError("internal request data"))
    showHistory([createChat()])
    render(<ServerChatList searchQuery="" />)

    fireEvent.click(screen.getByRole("button", { name: "delete" }))
    const offer = await screen.findByTestId("server-chat-undo")
    fireEvent.click(await within(offer).findByRole("button", { name: "Undo" }))

    const status = within(offer).getByRole("status")
    await waitFor(() => expect(status).toHaveTextContent("The active server or account changed. Reopen the page and try again."))
    expect(status).not.toHaveTextContent("internal request data")
    expect(antdMessage.error).not.toHaveBeenCalled()
    expect(within(offer).getByRole("button", { name: "View Trash" })).toBeInTheDocument()
  })

  it("keeps the confirmed count and retries only chats without a confirmed restore", async () => {
    showHistory([
      createChat({ id: "chat-1", title: "First chat" }),
      createChat({ id: "chat-2", title: "Second chat" }),
      createChat({ id: "chat-3", title: "Third chat" })
    ])
    mocks.restoreChat.mockImplementation(async (id: string) => {
      if (id !== "chat-1") throw new Error("HTTP 500")
    })
    render(<ServerChatList searchQuery="" selectionMode />)
    fireEvent.click(screen.getByRole("button", { name: "Select all" }))
    fireEvent.click(screen.getByRole("button", { name: "Move to trash" }))
    const offer = await screen.findByTestId("server-chat-undo")
    await waitFor(() => expect(offer).toHaveTextContent("Moved 3 chats to Trash."))

    fireEvent.click(within(offer).getByRole("button", { name: "Undo" }))

    const status = within(offer).getByRole("status")
    await waitFor(() =>
      expect(status).toHaveTextContent("Restored 1 of 3 chats. Could not confirm the undo. Check what was restored before trying again.")
    )
    expect(status).not.toHaveTextContent("still in Trash")
    mocks.restoreChat.mockReset()
    mocks.restoreChat.mockImplementation(async (id: string) => {
      if (id === "chat-3") throw Object.assign(new Error("private server detail"), { status: 403 })
    })
    fireEvent.click(within(offer).getByRole("button", { name: "Undo" }))
    await waitFor(() =>
      expect(status).toHaveTextContent('Restored 2 of 3 chats. Could not confirm the restore of "Third chat". Your account does not have permission for this action.')
    )
    expect(mocks.restoreChat.mock.calls.map(([id]) => id).sort()).toEqual(["chat-2", "chat-3"])

    mocks.restoreChat.mockReset()
    mocks.restoreChat.mockResolvedValue(undefined)
    fireEvent.click(within(offer).getByRole("button", { name: "Undo" }))
    await waitFor(() => expect(status).toHaveTextContent("Chats restored."))
    expect(mocks.restoreChat.mock.calls.map(([id]) => id)).toEqual(["chat-3"])
  })

  it("keeps a newer Trash offer in control while the previous Undo settles", async () => {
    storeState.value.serverChatId = "chat-1"
    let finishRestore!: () => void
    mocks.restoreChat.mockImplementationOnce(
      () => new Promise<void>((resolve) => { finishRestore = resolve })
    )
    showHistory([createChat(), createChat({ id: "chat-2", title: "Other chat" })])
    render(<ServerChatList searchQuery="" />)

    fireEvent.click(screen.getAllByRole("button", { name: "delete" })[0])
    const offer = await screen.findByTestId("server-chat-undo")
    fireEvent.click(await within(offer).findByRole("button", { name: "Undo" }))
    await waitFor(() => expect(mocks.restoreChat).toHaveBeenCalledTimes(1))
    fireEvent.click(screen.getAllByRole("button", { name: "delete" })[1])
    const status = within(offer).getByRole("status")
    await waitFor(() => expect(status).toHaveTextContent('Moved "Other chat" to Trash.'))

    await act(async () => finishRestore())

    expect(mocks.selectServerChat).not.toHaveBeenCalled()
    expect(antdMessage.success).not.toHaveBeenCalled()
    expect(status).toHaveTextContent('Moved "Other chat" to Trash.')
  })

  it("asks before a permanent bulk delete only", async () => {
    mocks.chatTypeFilter = "trash"
    showHistory([createChat({ id: "chat-1", title: "Old chat" })])
    render(<ServerChatList searchQuery="" selectionMode />)
    fireEvent.click(screen.getByRole("button", { name: "Select all" }))
    fireEvent.click(screen.getByRole("button", { name: "Delete permanently" }))

    const dialog = await screen.findByRole("dialog", { name: "Delete selected chats permanently?" })
    expect(dialog).toHaveTextContent("This will permanently delete the selected chats and cannot be undone.")
  })

  it("opens Trash from the Undo offer's View Trash (CS-10)", async () => {
    showHistory([createChat({ id: "chat-1", title: "Recovered chat", version: 4 })])
    render(<ServerChatList searchQuery="" />)

    fireEvent.click(screen.getByRole("button", { name: "delete" }))
    const offer = await screen.findByTestId("server-chat-undo")
    fireEvent.click(await within(offer).findByRole("button", { name: "View Trash" }))

    expect(mocks.setChatTypeFilter).toHaveBeenCalledWith("trash")
    expect(within(offer).queryByRole("button", { name: "Undo" })).not.toBeInTheDocument()
  })

  it("moves selected chats to Trash without asking, and Undo restores them all (XP-17)", async () => {
    showHistory([
      createChat({ id: "chat-1", title: "First chat" }),
      createChat({ id: "chat-2", title: "Second chat" })
    ])
    render(<ServerChatList searchQuery="" selectionMode />)

    fireEvent.click(screen.getByRole("button", { name: "Select all" }))
    fireEvent.click(screen.getByRole("button", { name: "Move to trash" }))

    const offer = await screen.findByTestId("server-chat-undo")
    await waitFor(() => expect(offer).toHaveTextContent("Moved 2 chats to Trash."))
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    expect(mocks.deleteChat).toHaveBeenCalledTimes(2)

    fireEvent.click(within(offer).getByRole("button", { name: "Undo" }))
    await waitFor(() => expect(mocks.restoreChat).toHaveBeenCalledTimes(2))
    expect(mocks.restoreChat.mock.calls.map(([id]) => id).sort()).toEqual(["chat-1", "chat-2"])
  })

  it("confirms a permanent delete (CS-10)", async () => {
    mocks.chatTypeFilter = "trash"
    showHistory([createChat({ id: "chat-1", title: "Old chat" })])
    render(<LiveAnnouncer><ServerChatList searchQuery="" /></LiveAnnouncer>)

    fireEvent.click(screen.getByRole("button", { name: "delete" }))

    await waitFor(() =>
      expect(antdMessage.success).toHaveBeenCalledWith("Chat permanently deleted.")
    )
    expect(screen.getByTestId("live-announcer-polite")).toHaveTextContent("Chat permanently deleted.")
  })

  it("names the search that found nothing and offers to clear it (CS-10)", () => {
    showHistory([])
    const onClearSearch = vi.fn()
    render(<ServerChatList searchQuery="zebrafinch" onClearSearch={onClearSearch} />)

    expect(screen.getByText("No chats match “zebrafinch”")).toBeInTheDocument()
    // The filter stays reachable above the empty result.
    expect(screen.getByTestId("chat-filter-select")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Clear search" }))
    expect(onClearSearch).toHaveBeenCalledTimes(1)
  })
})

describe("per-chat Export and Move to folder (CS-09)", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.chatTypeFilter = "all"
    mocks.pins = []
    storeState.value.serverChatId = null
  })

  it("exports a row's chat from the server and confirms it", async () => {
    mocks.exportServerChat.mockResolvedValue(undefined)
    showHistory([createChat({ id: "chat-1", title: "Trip plan" })])
    render(<ServerChatList searchQuery="" />)
    fireEvent.click(screen.getByRole("button", { name: "export Trip plan" }))
    await waitFor(() =>
      expect(mocks.exportServerChat).toHaveBeenCalledWith(
        "chat-1",
        "markdown",
        expect.objectContaining({
          title: "Trip plan", requestScope: expect.objectContaining({ userId: "A" }), isCurrent: expect.any(Function)
        })
      )
    )
    await waitFor(() => expect(antdMessage.success).toHaveBeenCalledWith(expect.objectContaining({ content: "Chat exported." })))
  })

  it("says when an export fails", async () => {
    mocks.exportServerChat.mockRejectedValue(new Error("HTTP 503"))
    showHistory([createChat({ id: "chat-1", title: "Trip plan" })])
    render(<ServerChatList searchQuery="" />)
    fireEvent.click(screen.getByRole("button", { name: "export Trip plan" }))
    await waitFor(() => expect(antdMessage.error).toHaveBeenCalledWith(expect.objectContaining({ content: "Could not export this chat. Try again." })))
  })

  it("keeps the export current through a result refresh and retires it when leaving that History view", async () => {
    showHistory([createChat({ id: "chat-1", title: "Trip plan" })])
    let finish!: () => void
    mocks.exportServerChat.mockImplementationOnce(() => new Promise<void>((resolve) => { finish = resolve }))
    const view = render(<ServerChatList searchQuery="" />)
    fireEvent.click(screen.getByRole("button", { name: "export Trip plan" }))
    const { isCurrent } = mocks.exportServerChat.mock.calls[0][2]
    try {
      showHistory([createChat({ id: "chat-1", title: "Updated trip plan" })])
      view.rerender(<ServerChatList searchQuery="" />)
      expect(isCurrent()).toBe(true)
      view.rerender(<ServerChatList searchQuery="different" />)
      expect(isCurrent()).toBe(false)
    } finally {
      await act(async () => finish())
    }
    expect(antdMessage.success).not.toHaveBeenCalled()
  })

  it("edits one chat's folders with the membership picker, for the captured account", async () => {
    showHistory([createChat({ id: "chat-1", title: "Trip plan" }), createChat({ id: "chat-2", title: "Other" })])
    render(<ServerChatList searchQuery="" />)
    fireEvent.click(screen.getByRole("button", { name: "folders Trip plan" }))
    const picker = await screen.findByTestId("folder-picker")
    expect(picker).toHaveAttribute("data-chat", "chat-1")
    expect(picker).toHaveAttribute("data-user", "A")
    expect(screen.queryByTestId("bulk-folder-picker")).toBeNull()
  })
})
