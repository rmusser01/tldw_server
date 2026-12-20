// @vitest-environment jsdom
import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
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
  warning: vi.fn()
}))

const mocks = vi.hoisted(() => ({
  invalidateQueries: vi.fn(),
  deleteChat: vi.fn(),
  removeMirror: vi.fn(),
  restoreChat: vi.fn(),
  updateChat: vi.fn(),
  confirmDanger: vi.fn(),
  clearChat: vi.fn(),
  selectServerChat: vi.fn(),
  setChatTypeFilter: vi.fn(),
  chatTypeFilter: "all",
  setPinnedChatIds: vi.fn(),
  pins: [] as string[],
  realRow: false,
  connected: true,
  ownerCurrent: true,
  verificationState: "ready" as "ready" | "pending" | "error",
  retryVerification: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      _key: string,
      defaultValueOrOptions?:
        | string
        | { defaultValue?: string; id?: string; title?: string; restored?: number; deleted?: number; total?: number; count?: number }
    ) =>
      typeof defaultValueOrOptions === "string"
        ? defaultValueOrOptions
        : (defaultValueOrOptions?.defaultValue || _key).replace(
            /{{(id|title|restored|deleted|total|count)}}/g,
            (_match, key: "id" | "title" | "restored" | "deleted" | "total" | "count") => String(defaultValueOrOptions?.[key] ?? "")
          )
  })
}))

vi.mock("@tanstack/react-query", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@tanstack/react-query")>()
  const client = new actual.QueryClient()
  return {
    ...actual,
    useMutation: (options: Parameters<typeof actual.useMutation>[0]) => actual.useMutation(options, client),
    useQueryClient: () => ({ invalidateQueries: mocks.invalidateQueries })
  }
})

vi.mock("antd", async (importOriginal) => ({
  ConfigProvider: (await importOriginal<typeof import("antd")>()).ConfigProvider,
  Tooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  Dropdown: (await importOriginal<typeof import("antd")>()).Dropdown,
  Empty: ({ description }: { description?: React.ReactNode }) => (
    <div>{description}</div>
  ),
  Skeleton: () => <div>loading</div>,
  Input: (props: React.InputHTMLAttributes<HTMLInputElement>) => (
    <input {...props} />
  ),
  Modal: ({ open, children, title, onOk, onCancel, okButtonProps }: { open?: boolean; children?: React.ReactNode; title?: string; onOk?: () => void; onCancel?: () => void; okButtonProps?: { disabled?: boolean } }) => open ? (
    <div role="dialog" aria-label={title}>
      {children}
      <button onClick={onOk} disabled={okButtonProps?.disabled}>{title?.includes("Delete") ? "Confirm deletion" : "Save"}</button>
      <button onClick={onCancel}>Cancel</button>
    </div>
  ) : null,
  Select: () => <div data-testid="chat-filter-select" />,
  message: antdMessage
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: () => [mocks.pins, mocks.setPinnedChatIds]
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
    updateChat: (...args: unknown[]) => mocks.updateChat(...args)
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
    onSelectChat
  }: {
    chat: { id: string; title: string }
    onDeleteChat: (chat: { id: string; title: string }) => void | Promise<void>
    onSelectChat: (chat: { id: string; title: string }) => void
  }) => (
    <div>
      <span>{chat.title}</span>
      <button onClick={() => onSelectChat(chat)}>Select {chat.title}</button>
      <button onClick={() => void onDeleteChat(chat)}>delete</button>
    </div>
  )
  return {
    ServerChatRow: (
      props: React.ComponentProps<typeof actual.ServerChatRow>
    ) => (mocks.realRow ? <actual.ServerChatRow {...props} /> : stub(props))
  }
})

vi.mock("@/db/dexie/server-chat-mirror", () => ({ removeServerChatMirror: (...args: unknown[]) => mocks.removeMirror(...args) }))
import { ServerChatList } from "../ServerChatList"
import { usePlaygroundSessionStore } from "@/store/playground-session"
beforeEach(() => {
  mocks.realRow = false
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

describe("Chat history metadata recovery", () => {
  const first = createChat()
  const second = createChat({ id: "chat-2", title: "Second chat", version: 7 })

  beforeEach(() => {
    vi.clearAllMocks()
    mocks.realRow = true
    mocks.chatTypeFilter = "all"
    mocks.updateChat.mockReset()
    storeState.value.serverChatId = first.id
    historyState.value = {
      ...historyState.value,
      data: [first, second],
      total: 2,
      status: "success",
      sidebarRefreshState: "ready",
      hasUsableData: true,
      isShowingStaleData: false,
      isServerPagedResult: true,
      isFetching: false
    }
  })

  const openRowMenu = async (title: string) => {
    const trigger = screen.getByRole("button", { name: `More actions: ${title}` })
    fireEvent.click(trigger)
    return waitFor(() => {
      const menu = document.getElementById(trigger.getAttribute("aria-controls") ?? "")
      expect(menu).toHaveAttribute("role", "menu")
      return within(menu!)
    })
  }

  const openEditor = async (title: string, menuItem: string, dialogTitle: string) => {
    const rowMenu = await openRowMenu(title)
    fireEvent.click(rowMenu.getByRole("menuitem", { name: menuItem }))
    return within(screen.getByRole("dialog", { name: dialogTitle }))
  }

  it.each([
    { field: "title", menuItem: "Rename", dialogTitle: "Rename chat", data: { title: "My draft" } },
    { field: "topic", menuItem: "Topic label (optional)", dialogTitle: "Topic label (optional)", data: { topic_label: "My draft" } }
  ])("keeps a failed $field edit through a same-view refresh and retries at the observed version", async ({ field, menuItem, dialogTitle, data }) => {
    mocks.updateChat.mockRejectedValueOnce(Object.assign(new Error("private response detail"), { status: 504 }))
    mocks.updateChat.mockResolvedValueOnce({ ...first, ...data, version: 6 })
    const view = render(<ServerChatList searchQuery="needle" />)
    const editor = await openEditor(first.title, menuItem, dialogTitle)
    fireEvent.change(editor.getByRole("textbox"), { target: { value: "My draft" } })
    fireEvent.click(editor.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(antdMessage.error).toHaveBeenCalledWith(
      `Could not confirm the chat ${field} change. Refresh Chat history and check the saved chat before trying again.`
    ))
    historyState.value = { ...historyState.value, isFetching: true }
    view.rerender(<ServerChatList searchQuery="needle" />)
    expect(editor.getByRole("textbox")).toHaveValue("My draft")
    expect(editor.getByRole("button", { name: "Save" })).toBeDisabled()

    historyState.value = { ...historyState.value, data: [{ ...first, version: 5 }, second], isFetching: false }
    view.rerender(<ServerChatList searchQuery="needle" />)
    fireEvent.click(editor.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(screen.queryByRole("dialog", { name: dialogTitle })).not.toBeInTheDocument())
    expect(mocks.updateChat).toHaveBeenNthCalledWith(1, first.id, data, expect.objectContaining({ expectedVersion: 4, requestScope: expect.objectContaining({ userId: "A" }) }))
    expect(mocks.updateChat).toHaveBeenNthCalledWith(2, first.id, data, expect.objectContaining({ expectedVersion: 5 }))
  })

  it("reports a current status refusal with shared recovery during a refresh", async () => {
    let fail!: (error: Error) => void
    mocks.updateChat.mockImplementationOnce(() => new Promise((_resolve, reject) => { fail = reject }))
    const view = render(<ServerChatList searchQuery="needle" />)
    const rowMenu = await openRowMenu(first.title)
    fireEvent.mouseEnter(rowMenu.getByText("Status"))
    fireEvent.click(await screen.findByRole("menuitem", { name: "resolved" }))
    await waitFor(() => expect(mocks.updateChat).toHaveBeenCalledWith(first.id, { state: "resolved" }, expect.objectContaining({ expectedVersion: 4 })))
    historyState.value = { ...historyState.value, isFetching: true }
    view.rerender(<ServerChatList searchQuery="needle" />)
    await act(async () => fail(createServicePromptScopeChangedError("private account detail")))
    expect(antdMessage.error).toHaveBeenCalledWith(
      "Could not confirm the chat status change. The active server or account changed. Reopen the page and try again."
    )
    expect(storeState.value.setServerChatState).not.toHaveBeenCalled()
  })

  it("keeps a new rename dialog open when a canceled edit is acknowledged", async () => {
    let acknowledge!: (updated: typeof first) => void
    mocks.updateChat.mockImplementationOnce(() => new Promise((resolve) => { acknowledge = resolve }))
    render(<ServerChatList searchQuery="needle" />)
    const oldEditor = await openEditor(first.title, "Rename", "Rename chat")
    fireEvent.change(oldEditor.getByRole("textbox"), { target: { value: "First edit" } })
    fireEvent.click(oldEditor.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(mocks.updateChat).toHaveBeenCalled())
    fireEvent.click(oldEditor.getByRole("button", { name: "Cancel" }))
    const newEditor = await openEditor(second.title, "Rename", "Rename chat")
    await act(async () => acknowledge({ ...first, title: "First edit", version: 5 }))
    expect(screen.getByRole("dialog", { name: "Rename chat" })).toBeInTheDocument()
    expect(newEditor.getByRole("textbox")).toHaveValue(second.title)
  })
})

describe("Chat Trash Restore", () => {
  const first = createChat({ id: "chat-1", title: "First chat" })
  const second = createChat({ id: "chat-2", title: "Second chat", version: 7 })
  const third = createChat({ id: "chat-3", title: "Third chat" })

  beforeEach(() => {
    vi.clearAllMocks()
    mocks.realRow = true
    mocks.chatTypeFilter = "trash"
    mocks.deleteChat.mockReset().mockResolvedValue(undefined)
    mocks.restoreChat.mockReset().mockResolvedValue(undefined)
    mocks.removeMirror.mockReset().mockResolvedValue(true)
    storeState.value.serverChatId = null
    historyState.value = {
      data: [first, second],
      total: 2,
      status: "success",
      isLoading: false,
      sidebarRefreshState: "ready",
      hasUsableData: true,
      isShowingStaleData: false,
      isServerPagedResult: true,
      isFetching: false,
      refetch: vi.fn()
    }
  })

  const chooseRowAction = async (title: string, action: string) => {
    fireEvent.click(screen.getByRole("button", { name: `More actions: ${title}` }))
    fireEvent.click(await screen.findByRole("menuitem", { name: action }))
  }

  it.each([
    {
      cause: "an account change",
      error: createServicePromptScopeChangedError("private expected version detail"),
      expected: 'Could not confirm the restore of "First chat". The active server or account changed. Reopen the page and try again.'
    },
    {
      cause: "insufficient permission",
      error: Object.assign(new Error("private permission detail"), { status: 403 }),
      expected: 'Could not confirm the restore of "First chat". Your account does not have permission for this action.'
    },
    {
      cause: "a version conflict",
      error: Object.assign(new Error("private conflict detail"), { status: 409 }),
      expected: "This chat changed on the server. Refresh and try again."
    },
    {
      cause: "active synchronization",
      error: Object.assign(new Error("private sync detail"), {
        status: 400,
        details: { detail: { error_code: "sync_v2_chat_restore_not_supported" } }
      }),
      expected: "Chat restore is unavailable while synchronization is active on this server."
    }
  ])("explains a single Restore refused due to $cause", async ({ error, expected }) => {
    mocks.restoreChat.mockRejectedValueOnce(error)
    render(<ServerChatList searchQuery="needle" />)

    await chooseRowAction("First chat", "Restore")

    await waitFor(() => expect(antdMessage.error).toHaveBeenCalledWith(expected))
    expect(mocks.restoreChat).toHaveBeenCalledWith(first.id, {
      requestScope: expect.objectContaining({ userId: "A" }),
      scope: { type: "global" },
      expectedVersion: 4
    })
    expect(antdMessage.success).not.toHaveBeenCalled()
  })

  it("keeps the visible unconfirmed chat selected through the partial Restore refresh", async () => {
    mocks.restoreChat.mockResolvedValueOnce(first).mockRejectedValueOnce(new TypeError("Failed to fetch"))
    const view = render(<ServerChatList searchQuery="needle" selectionMode />)
    fireEvent.click(screen.getByRole("button", { name: "Select all" }))
    fireEvent.click(screen.getByRole("button", { name: "Restore" }))
    await waitFor(() => expect(mocks.invalidateQueries).toHaveBeenCalledWith({ queryKey: ["serverChatHistory"] }))

    historyState.value.isFetching = true
    view.rerender(<ServerChatList searchQuery="needle" selectionMode />)
    expect(screen.getByRole("button", { name: "Restore" })).toBeDisabled()

    historyState.value = { ...historyState.value, data: [{ ...second, version: 8 }], total: 1, isFetching: false }
    view.rerender(<ServerChatList searchQuery="needle" selectionMode />)

    expect(screen.getByRole("checkbox", { name: /Second chat/ })).toBeChecked()
    expect(antdMessage.warning).toHaveBeenCalledWith('Restored 1 of 2 chats. Could not confirm the restore of "Second chat". Check what was restored before trying again.')
    mocks.restoreChat.mockClear()
    fireEvent.click(screen.getByRole("button", { name: "Restore" }))
    await waitFor(() => expect(mocks.restoreChat).toHaveBeenCalledTimes(1))
    expect(mocks.restoreChat).toHaveBeenCalledWith(second.id, expect.objectContaining({ expectedVersion: 8 }))
  })

  it("preserves newer selection edits when an in-flight bulk Restore settles", async () => {
    historyState.value = { ...historyState.value, data: [first, second, third], total: 3 }
    let refuse!: (error: Error) => void
    mocks.restoreChat.mockResolvedValueOnce(first).mockImplementationOnce(
      () => new Promise((_resolve, reject) => { refuse = reject })
    )
    render(<ServerChatList searchQuery="needle" selectionMode />)
    fireEvent.click(screen.getByRole("checkbox", { name: /First chat/ }))
    fireEvent.click(screen.getByRole("checkbox", { name: /Second chat/ }))
    fireEvent.click(screen.getByRole("button", { name: "Restore" }))
    await waitFor(() => expect(mocks.restoreChat).toHaveBeenCalledTimes(2))

    fireEvent.click(screen.getByRole("checkbox", { name: /Second chat/ }))
    fireEvent.click(screen.getByRole("checkbox", { name: /Third chat/ }))
    await act(async () => refuse(new TypeError("Failed to fetch")))

    expect(screen.getByRole("checkbox", { name: /First chat/ })).not.toBeChecked()
    expect(screen.getByRole("checkbox", { name: /Second chat/ })).not.toBeChecked()
    expect(screen.getByRole("checkbox", { name: /Third chat/ })).toBeChecked()
  })

  const moveBothToTrash = async () => {
    mocks.chatTypeFilter = "all"
    const view = render(<ServerChatList searchQuery="needle" selectionMode />)
    fireEvent.click(screen.getByRole("button", { name: "Select all" }))
    fireEvent.click(screen.getByRole("button", { name: "Move to trash" }))
    const banner = await screen.findByTestId("server-chat-undo")
    await waitFor(() => expect(banner).toHaveTextContent("Moved 2 chats to Trash."))

    mocks.chatTypeFilter = "trash"
    view.rerender(<ServerChatList searchQuery="needle" />)
    return banner
  }

  it("removes a directly restored chat from the existing bulk Undo offer", async () => {
    const banner = await moveBothToTrash()
    await chooseRowAction("First chat", "Restore")

    await waitFor(() => expect(banner).toHaveTextContent("Restored 1 of 2 chats."))
    mocks.restoreChat.mockClear()
    fireEvent.click(within(banner).getByRole("button", { name: "Undo" }))
    await waitFor(() => expect(banner).toHaveTextContent("Chats restored."))
    expect(mocks.restoreChat.mock.calls.map(([id]) => id)).toEqual([second.id])
  })

  it("settles the remaining offer when a held Undo overlaps a direct Restore", async () => {
    storeState.value.serverChatId = first.id
    const banner = await moveBothToTrash()
    let confirmDirect!: (chat: typeof first) => void
    let confirmUndo!: (chat: typeof second) => void
    mocks.restoreChat
      .mockImplementationOnce(() => new Promise((resolve) => { confirmDirect = resolve }))
      .mockResolvedValueOnce(first)
      .mockImplementationOnce(() => new Promise((resolve) => { confirmUndo = resolve }))

    await chooseRowAction("First chat", "Restore")
    fireEvent.click(within(banner).getByRole("button", { name: "Undo" }))
    await waitFor(() => expect(mocks.restoreChat).toHaveBeenCalledTimes(3))
    await act(async () => confirmDirect(first))
    expect(banner).toHaveTextContent("Restored 1 of 2 chats.")

    await act(async () => confirmUndo(second))

    expect(within(banner).queryByRole("button", { name: "Undo" })).not.toBeInTheDocument()
    expect(mocks.selectServerChat).not.toHaveBeenCalled()
  })
})

describe("ServerChatList reliability states", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.selectServerChat.mockReset()
    mocks.chatTypeFilter = "all"
    storeState.value.serverChatId = null
    historyState.value = {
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
    mocks.deleteChat.mockResolvedValue(undefined)
    mocks.restoreChat.mockResolvedValue(undefined)
    mocks.confirmDanger.mockResolvedValue(true)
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

  it.each([false, true])(
    "reports an accepted row selection, including the current conversation: %s",
    (alreadySelected) => {
      const chat = createChat()
      historyState.value.data = [chat]
      historyState.value.total = 1
      historyState.value.hasUsableData = true
      if (alreadySelected) storeState.value.serverChatId = chat.id
      const onConversationSelected = vi.fn()
      render(
        <ServerChatList
          searchQuery=""
          onConversationSelected={onConversationSelected}
        />
      )
      fireEvent.click(
        screen.getByRole("button", { name: "Select Recovered chat" })
      )
      expect(onConversationSelected).toHaveBeenCalledTimes(1)
      expect(mocks.selectServerChat).toHaveBeenCalledTimes(1)
      expect(mocks.selectServerChat.mock.invocationCallOrder[0]).toBeLessThan(
        onConversationSelected.mock.invocationCallOrder[0]
      )
    }
  )

  it("does not close the history list or report selection when the transition is declined", () => {
    historyState.value.data = [createChat()]
    historyState.value.total = 1
    historyState.value.hasUsableData = true
    mocks.selectServerChat.mockReturnValueOnce(false)
    const onConversationSelected = vi.fn()
    render(<ServerChatList searchQuery="" onConversationSelected={onConversationSelected} />)
    fireEvent.click(screen.getByRole("button", { name: "Select Recovered chat" }))
    expect(mocks.selectServerChat).toHaveBeenCalledOnce()
    expect(onConversationSelected).not.toHaveBeenCalled()
  })

  it("opens a saved chat read-only in temporary mode without management actions (TASK-13389)", () => {
    historyState.value.data = [createChat()]
    historyState.value.total = 1
    historyState.value.hasUsableData = true
    const onConversationSelected = vi.fn()
    render(
      <ServerChatList
        searchQuery=""
        readOnly
        onConversationSelected={onConversationSelected}
      />
    )

    expect(screen.queryByRole("button", { name: "common:pin" })).toBeNull()
    expect(
      screen.queryByRole("button", { name: "More actions: Recovered chat" })
    ).toBeNull()

    fireEvent.click(
      screen.getByRole("button", { name: "Select Recovered chat" })
    )
    expect(mocks.selectServerChat).toHaveBeenCalledTimes(1)
    expect(onConversationSelected).toHaveBeenCalledTimes(1)
  })

  it.each(["bulk", "trash"])(
    "does not report conversation selection for %s actions",
    (mode) => {
      historyState.value.data = [createChat()]
      historyState.value.total = 1
      historyState.value.hasUsableData = true
      if (mode === "trash") mocks.chatTypeFilter = "trash"
      const onConversationSelected = vi.fn()
      render(
        <ServerChatList
          searchQuery=""
          selectionMode={mode === "bulk"}
          onConversationSelected={onConversationSelected}
        />
      )
      fireEvent.click(
        screen.getByRole("button", { name: "Select Recovered chat" })
      )
      expect(onConversationSelected).not.toHaveBeenCalled()
      expect(mocks.selectServerChat).not.toHaveBeenCalled()
    }
  )

  it("shows a recoverable refresh warning when old chat data is still usable", () => {
    historyState.value = {
      data: [createChat()],
      total: 1,
      status: "error",
      isLoading: false,
      sidebarRefreshState: "recoverable-error",
      hasUsableData: true,
      isShowingStaleData: true,
      isServerPagedResult: false,
      isFetching: false,
      refetch: vi.fn()
    }

    render(<ServerChatList searchQuery="" />)

    expect(
      screen.getByText(/Showing saved chats from the last successful refresh\./)
    ).toBeInTheDocument()
    expect(screen.getByText("Recovered chat")).toBeInTheDocument()
  })

  it("shows an unavailable message instead of an empty state when refresh failed without usable data", () => {
    historyState.value = {
      data: [],
      total: 0,
      status: "error",
      isLoading: false,
      sidebarRefreshState: "recoverable-error",
      hasUsableData: false,
      isShowingStaleData: false,
      isServerPagedResult: false,
      isFetching: false,
      refetch: vi.fn()
    }

    render(<ServerChatList searchQuery="" />)

    expect(
      screen.getByText(
        "Could not refresh Server history. Try again; cached copies remain in On this device."
      )
    ).toBeInTheDocument()
    expect(screen.queryByText("No server chats yet")).not.toBeInTheDocument()
  })

  it("shows conflict-specific delete feedback when delete still fails after retry", async () => {
    historyState.value = {
      data: [createChat()],
      total: 1,
      status: "success",
      isLoading: false,
      sidebarRefreshState: "ready",
      hasUsableData: true,
      isShowingStaleData: false,
      isServerPagedResult: false,
      isFetching: false,
      refetch: vi.fn()
    }
    mocks.deleteChat.mockRejectedValueOnce(
      Object.assign(new Error("409 conflict: expected version mismatch"), {
        status: 409
      })
    )

    render(<ServerChatList searchQuery="" />)

    fireEvent.click(screen.getByRole("button", { name: "delete" }))

    await waitFor(() => {
      expect(antdMessage.error).toHaveBeenCalledWith(
        "This chat changed on the server. Refresh and try again."
      )
    })
  })

  it("keeps server-paged search rows visible when navigating beyond page 1", async () => {
    historyState.value = {
      data: [createChat({ id: "chat-26", title: "Search page 2 row" })],
      total: 50,
      status: "success",
      isLoading: false,
      sidebarRefreshState: "ready",
      hasUsableData: true,
      isShowingStaleData: false,
      isServerPagedResult: true,
      isFetching: false,
      refetch: vi.fn()
    }

    render(<ServerChatList searchQuery="quota" />)

    expect(screen.getByText("Search page 2 row")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Next" }))

    await waitFor(() => {
      expect(screen.getByText("Search page 2 row")).toBeInTheDocument()
      expect(screen.getByDisplayValue("2")).toBeInTheDocument()
    })
  })
})

describe("owned visible Server results for combined discovery", () => {
  beforeEach(() => {
    historyState.value = {
      data: [createChat()],
      total: 1,
      status: "success",
      isLoading: false,
      sidebarRefreshState: "ready",
      hasUsableData: true,
      isShowingStaleData: false,
      isServerPagedResult: true,
      isFetching: false,
      refetch: vi.fn()
    }
    mocks.selectServerChat.mockClear()
    mocks.chatTypeFilter = "all"
    useChatSurfaceCoordinatorStore.getState().markPanelEngaged("server-history")
  })
  it("reports only exact currently successful visible scoped identities", async () => {
    const visible = vi.fn()
    render(
      <ServerChatList searchQuery="needle" onVisibleChatsChange={visible} />
    )
    await waitFor(() =>
      expect(visible).toHaveBeenCalledWith(
        expect.objectContaining({ serverScopeKey: "A", query: "needle" })
      )
    )
    const receipt = visible.mock.calls.at(-1)![0]
    expect([...receipt.ids]).toEqual(["chat-1"])
    expect(receipt.isCurrent()).toBe(true)
    mocks.connected = false
    expect(receipt.isCurrent()).toBe(false)
  })
  it.each(["pending", "error"] as const)(
    "does not expose server rows before owner verification (%s)",
    (state) => {
      mocks.verificationState = state
      render(<ServerChatList searchQuery="needle" />)
      expect(
        screen.queryByRole("button", { name: "Select Recovered chat" })
      ).toBeNull()
      if (state === "error") {
        fireEvent.click(screen.getByRole("button", { name: "Retry" }))
        expect(mocks.retryVerification).toHaveBeenCalledOnce()
      }
    }
  )
  it("rejects selection after imperative owner loss without waiting for rerender", () => {
    render(<ServerChatList searchQuery="needle" />)
    mocks.ownerCurrent = false
    fireEvent.click(
      screen.getByRole("button", { name: "Select Recovered chat" })
    )
    expect(mocks.selectServerChat).not.toHaveBeenCalled()
  })
  it("keeps a failed refresh distinct, retryable and unable to hide a cached copy", async () => {
    historyState.value.status = "error"
    historyState.value.sidebarRefreshState = "hard-error"
    const visible = vi.fn()
    render(
      <ServerChatList searchQuery="needle" onVisibleChatsChange={visible} />
    )
    expect(screen.getByText("Recovered chat")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    expect(historyState.value.refetch).toHaveBeenCalledOnce()
    await waitFor(() => expect(visible).toHaveBeenLastCalledWith(null))
    fireEvent.click(
      screen.getByRole("button", { name: "Select Recovered chat" })
    )
    expect(mocks.selectServerChat).not.toHaveBeenCalled()
  })
  it("does not cut off a full page when counts fall back and can return from a later empty page", async () => {
    historyState.value.data = Array.from({ length: 25 }, (_, i) =>
      createChat({ id: `chat-${i}`, title: `Page row ${i}` })
    )
    historyState.value.total = 25
    const view = render(<ServerChatList searchQuery="needle" />)
    fireEvent.click(screen.getByRole("button", { name: "Next" }))
    historyState.value.data = []
    historyState.value.total = 0
    historyState.value.hasUsableData = false
    view.rerender(<ServerChatList searchQuery="needle" />)
    expect(screen.getByRole("button", { name: "Previous" })).toBeEnabled()
    fireEvent.click(screen.getByRole("button", { name: "Previous" }))
  })
  it("rejects foreign workspace responses rather than exposing or deduplicating them", async () => {
    historyState.value.data = [
      { ...createChat(), scope_type: "workspace", workspace_id: "W" }
    ]
    const visible = vi.fn()
    render(
      <ServerChatList searchQuery="needle" onVisibleChatsChange={visible} />
    )
    expect(screen.getByText("This list only shows chats outside workspaces. Some results are hidden.")).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Select Recovered chat" })
    ).toBeNull()
    await waitFor(() =>
      expect(visible).toHaveBeenLastCalledWith(
        expect.objectContaining({ ids: new Set() })
      )
    )
  })
})

it("keeps the filter and bounded Next reachable when the current page has no visible scoped rows", () => {
  mocks.connected = true
  mocks.ownerCurrent = true
  mocks.verificationState = "ready"
  mocks.chatTypeFilter = "character"
  historyState.value = {
    data: [{ ...createChat(), scope_type: "workspace", workspace_id: "W" }],
    total: 50,
    status: "success",
    isLoading: false,
    sidebarRefreshState: "ready",
    hasUsableData: true,
    isShowingStaleData: false,
    isServerPagedResult: true,
    isFetching: false,
    refetch: vi.fn()
  }
  useChatSurfaceCoordinatorStore.getState().markPanelEngaged("server-history")
  render(<ServerChatList searchQuery="needle" />)
  expect(screen.getByTestId("chat-filter-select")).toBeInTheDocument()
  expect(screen.getByRole("button", { name: "Next" })).toBeEnabled()
})

describe("retired Server history management", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.chatTypeFilter = "all"
    historyState.value = {
      data: [createChat()],
      total: 1,
      status: "success",
      isLoading: false,
      sidebarRefreshState: "ready",
      hasUsableData: true,
      isShowingStaleData: false,
      isServerPagedResult: true,
      isFetching: false,
      refetch: vi.fn()
    }
    mocks.deleteChat.mockResolvedValue(undefined)
    mocks.confirmDanger.mockResolvedValue(true)
    useChatSurfaceCoordinatorStore.getState().markPanelEngaged("server-history")
  })
  it("disables the real row checkbox and bulk actions after a selected page becomes stale", () => {
    mocks.realRow = true
    const view = render(<ServerChatList searchQuery="needle" selectionMode />)
    fireEvent.click(screen.getByRole("checkbox"))
    expect(screen.getByRole("button", { name: "Move to trash" })).toBeEnabled()
    historyState.value.status = "error"
    historyState.value.sidebarRefreshState = "hard-error"
    view.rerender(<ServerChatList searchQuery="needle" selectionMode />)
    expect(screen.getByRole("checkbox")).toBeDisabled()
    expect(screen.getByRole("button", { name: "Move to trash" })).toBeDisabled()
    fireEvent.click(screen.getByRole("checkbox"))
    fireEvent.click(screen.getByRole("button", { name: "Move to trash" }))
    expect(mocks.deleteChat).not.toHaveBeenCalled()
  })
  // Only the permanent delete in Trash still asks first (XP-17, decision 8).
  it("rejects a held permanent-delete confirmation after imperative account loss", async () => {
    let confirm!: (value: boolean) => void
    mocks.confirmDanger.mockImplementationOnce(
      () =>
        new Promise<boolean>((resolve) => {
          confirm = resolve
        })
    )
    mocks.chatTypeFilter = "trash"
    render(<ServerChatList searchQuery="needle" />)
    fireEvent.click(screen.getByRole("button", { name: "delete" }))
    mocks.ownerCurrent = false
    await act(async () => confirm(true))
    expect(mocks.deleteChat).not.toHaveBeenCalled()
    expect(mocks.clearChat).not.toHaveBeenCalled()
  })
  it("dispatches against the captured account and does not clear a newer view on a late acknowledgement", async () => {
    let acknowledge!: () => void
    mocks.deleteChat.mockImplementationOnce(
      () =>
        new Promise<void>((resolve) => {
          acknowledge = resolve
        })
    )
    storeState.value.serverChatId = "chat-1"
    render(<ServerChatList searchQuery="needle" />)
    fireEvent.click(screen.getByRole("button", { name: "delete" }))
    await waitFor(() =>
      expect(mocks.deleteChat).toHaveBeenCalledWith(
        "chat-1",
        expect.objectContaining({
          requestScope: expect.objectContaining({ userId: "A" }),
          scope: { type: "global" }
        })
      )
    )
    act(() => usePlaygroundSessionStore.getState().markSourceSelectionIntent())
    await act(async () => acknowledge())
    expect(mocks.clearChat).not.toHaveBeenCalled()
  })
})

it("distinguishes real Server rows and checkboxes when their titles and timestamps match", () => {
  mocks.realRow = true
  mocks.chatTypeFilter = "all"
  historyState.value = {
    data: [
      createChat({ id: "A", title: "Same title" }),
      createChat({ id: "B", title: "Same title" })
    ],
    total: 2,
    status: "success",
    isLoading: false,
    sidebarRefreshState: "ready",
    hasUsableData: true,
    isShowingStaleData: false,
    isServerPagedResult: true,
    isFetching: false,
    refetch: vi.fn()
  }
  useChatSurfaceCoordinatorStore.getState().markPanelEngaged("server-history")
  render(<ServerChatList searchQuery="needle" selectionMode />)
  expect(
    screen.getByRole("button", { name: "Same title · Chat A" })
  ).toBeInTheDocument()
  expect(
    screen.getByRole("button", { name: "Same title · Chat B" })
  ).toBeInTheDocument()
  expect(
    screen.getByRole("checkbox", {
      name: "Toggle selection: Same title · Chat A"
    })
  ).toBeInTheDocument()
  expect(screen.getByText("Chat B")).toBeVisible()
})
it("retires a held bulk restore after New and makes a fresh operation usable", async () => {
  mocks.realRow = true
  mocks.chatTypeFilter = "trash"
  historyState.value = {
    data: [createChat()],
    total: 1,
    status: "success",
    isLoading: false,
    sidebarRefreshState: "ready",
    hasUsableData: true,
    isShowingStaleData: false,
    isServerPagedResult: true,
    isFetching: false,
    refetch: vi.fn()
  }
  useChatSurfaceCoordinatorStore.getState().markPanelEngaged("server-history")
  mocks.restoreChat.mockClear()
  mocks.clearChat.mockClear()
  let acknowledge!: (value: unknown) => void
  mocks.restoreChat.mockImplementationOnce(
    () =>
      new Promise((resolve) => {
        acknowledge = resolve
      })
  )
  render(<ServerChatList searchQuery="needle" selectionMode />)
  fireEvent.click(screen.getByRole("checkbox"))
  fireEvent.click(screen.getByRole("button", { name: "Restore" }))
  await waitFor(() => expect(mocks.restoreChat).toHaveBeenCalledTimes(1))
  act(() => usePlaygroundSessionStore.getState().markSourceSelectionIntent())
  await act(async () => acknowledge(createChat()))
  fireEvent.click(screen.getByRole("button", { name: "Select all" }))
  expect(screen.getByRole("button", { name: "Restore" })).toBeEnabled()
  expect(mocks.clearChat).not.toHaveBeenCalled()
})


describe("acknowledged Server history device cache cleanup", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.deleteChat.mockReset().mockResolvedValue(undefined)
    mocks.removeMirror.mockReset().mockResolvedValue(["mirror"])
    mocks.confirmDanger.mockResolvedValue(true)
    storeState.value.serverChatId = null
    historyState.value = {
      data: [createChat()],
      total: 1,
      status: "success",
      isLoading: false,
      sidebarRefreshState: "ready",
      hasUsableData: true,
      isShowingStaleData: false,
      isServerPagedResult: true,
      isFetching: false,
      refetch: vi.fn()
    }
    useChatSurfaceCoordinatorStore.getState().markPanelEngaged("server-history")
  })
  const deleteFromList = async (bulk: boolean, permanent: boolean) => {
    mocks.chatTypeFilter = permanent ? "trash" : "all"
    const view = render(<ServerChatList searchQuery="needle" selectionMode={bulk} />)
    if (bulk) {
      fireEvent.click(screen.getByRole("button", { name: "Select all" }))
      fireEvent.click(
        screen.getByRole("button", {
          name: permanent ? "Delete permanently" : "Move to trash"
        })
      )
      // Move to trash happens at once; only a permanent delete asks first.
      if (permanent)
        fireEvent.click(screen.getByRole("button", { name: "Confirm deletion" }))
    } else if (mocks.realRow) {
      fireEvent.click(screen.getByRole("button", { name: "More actions: Recovered chat" }))
      fireEvent.click(await screen.findByRole("menuitem", { name: permanent ? "Delete permanently" : "Delete" }))
    } else fireEvent.click(screen.getByRole("button", { name: "delete" }))
    await waitFor(() => expect(mocks.deleteChat).toHaveBeenCalled())
    return view
  }
  it.each([
    [false, false],
    [false, true],
    [true, false],
    [true, true]
  ])(
    "cleans current acknowledged cache for bulk=%s permanent=%s",
    async (bulk, permanent) => {
      await deleteFromList(bulk, permanent)
      await waitFor(() =>
        expect(mocks.removeMirror).toHaveBeenCalledWith(
          expect.objectContaining({
            chatId: "chat-1",
            ownerKey: "A",
            scope: { type: "global" },
            validate_lease: expect.any(Function)
          })
        )
      )
      expect(mocks.deleteChat).toHaveBeenCalledWith(
        "chat-1",
        expect.objectContaining({
          requestScope: expect.objectContaining({ userId: "A" }),
          expectedVersion: 4,
          ...(permanent ? { hardDelete: true } : {})
        })
      )
    }
  )
  it.each(["owner", "view", "unmount"])(
    "retires a held device cleanup before feedback or clearing a newer source: %s",
    async (ending) => {
      let finish!: () => void
      mocks.removeMirror.mockReturnValue(
        new Promise<void>((resolve) => {
          finish = resolve
        })
      )
      storeState.value.serverChatId = "chat-1"
      mocks.chatTypeFilter = "all"
      const view = render(<ServerChatList searchQuery="needle" />)
      fireEvent.click(screen.getByRole("button", { name: "delete" }))
      await waitFor(() => expect(mocks.removeMirror).toHaveBeenCalled())
      const lease = mocks.removeMirror.mock.calls[0][0]
        .validate_lease as () => boolean
      if (ending === "owner") mocks.ownerCurrent = false
      else if (ending === "view")
        act(() =>
          usePlaygroundSessionStore.getState().markSourceSelectionIntent()
        )
      else view.unmount()
      expect(lease()).toBe(false)
      await act(async () => {
        finish()
      })
      expect(mocks.clearChat).not.toHaveBeenCalled()
      expect(antdMessage.warning).not.toHaveBeenCalled()
      expect(antdMessage.error).not.toHaveBeenCalled()
    }
  )
  it("does not clean a rejected server operation", async () => {
    mocks.deleteChat.mockRejectedValue(new Error("HTTP 500"))
    await deleteFromList(false, false)
    await waitFor(() => expect(antdMessage.error).toHaveBeenCalled())
    expect(mocks.removeMirror).not.toHaveBeenCalled()
  })

  it.each([
    {
      kind: "a changed account during Move to Trash",
      permanent: false,
      error: createServicePromptScopeChangedError("private scope detail"),
      feedback: 'Could not confirm whether "Recovered chat" moved to Trash. The active server or account changed. Reopen the page and try again.'
    },
    {
      kind: "an acknowledged Sync write with a failed history update",
      permanent: false,
      error: Object.assign(new Error("private projection detail"), {
        status: 503,
        details: { detail: { error_code: "sync_server_origin_materialization_failed" } }
      }),
      feedback: "The server accepted the move to Trash. Chat history could not be updated. Refresh Chat history and Trash before trying again."
    },
    {
      kind: "permanent deletion refused during synchronization",
      permanent: true,
      error: Object.assign(new Error("private sync detail"), {
        status: 400,
        details: { detail: { error_code: "sync_v2_chat_hard_delete_not_supported" } }
      }),
      feedback: "Permanent deletion is unavailable while chat synchronization is active on this server."
    }
  ])("explains $kind without a device write or Undo", async ({ permanent, error, feedback }) => {
    mocks.realRow = true
    mocks.deleteChat.mockRejectedValueOnce(error)
    await deleteFromList(false, permanent)

    await waitFor(() => expect(antdMessage.error).toHaveBeenCalledWith(feedback))
    expect(mocks.removeMirror).not.toHaveBeenCalled()
    expect(screen.queryByRole("button", { name: "Undo" })).not.toBeInTheDocument()
  })

  it("keeps acknowledged Trash distinct from a device cleanup failure", async () => {
    mocks.removeMirror.mockRejectedValue(new Error("IndexedDB unavailable"))
    await deleteFromList(true, false)
    await waitFor(() => expect(antdMessage.warning).toHaveBeenCalled())
    // The inline Undo offer reports the move, in place of a success toast.
    expect(await screen.findByTestId("server-chat-undo")).toHaveTextContent(/to Trash\./)
    expect(antdMessage.success).not.toHaveBeenCalled()
    expect(antdMessage.error).not.toHaveBeenCalled()
    expect(mocks.deleteChat).toHaveBeenCalledTimes(1)
  })
  it("cleans only the acknowledged subset after partial bulk Trash", async () => {
    historyState.value.data = [
      createChat(),
      createChat({ id: "failed", title: "Keep failed" })
    ]
    historyState.value.total = 2
    mocks.deleteChat.mockImplementation(async (id: string) => {
      if (id === "failed") throw new Error("HTTP 500")
    })
    await deleteFromList(true, false)
    await waitFor(() => expect(mocks.removeMirror).toHaveBeenCalledTimes(1))
    expect(mocks.removeMirror.mock.calls[0][0].chatId).toBe("chat-1")
    expect(antdMessage.warning).toHaveBeenCalledWith(
      "Moved 1 of 2 chats to Trash. Could not confirm the move to Trash. Refresh Chat history and check Trash before trying again."
    )
  })

  it.each([false, true])("keeps unconfirmed bulk rows selected through refresh, permanent=%s", async (permanent) => {
    mocks.realRow = true
    const remaining = createChat({ id: "remaining", title: "Remaining chat" })
    historyState.value.data = [createChat(), remaining]
    historyState.value.total = 2
    mocks.deleteChat.mockResolvedValueOnce(undefined).mockRejectedValueOnce(
      Object.assign(new Error("private permission detail"), { status: 403 })
    )
    const view = await deleteFromList(true, permanent)
    await waitFor(() => expect(mocks.invalidateQueries).toHaveBeenCalledWith({ queryKey: ["serverChatHistory"] }))

    historyState.value.isFetching = true
    view.rerender(<ServerChatList searchQuery="needle" selectionMode />)
    historyState.value = { ...historyState.value, isFetching: false, data: [remaining], total: 1 }
    view.rerender(<ServerChatList searchQuery="needle" selectionMode />)

    expect(screen.getByRole("checkbox", { name: /Remaining chat/ })).toBeChecked()
    const prefix = permanent
      ? "Permanently deleted 1 of 2 chats. Could not confirm permanent deletion."
      : "Moved 1 of 2 chats to Trash. Could not confirm the move to Trash."
    expect(antdMessage.warning).toHaveBeenCalledWith(
      `${prefix} Your account does not have permission for this action.`
    )
  })

  it("retires a bulk permanent-delete confirmation when the selection changes", () => {
    mocks.realRow = true
    mocks.chatTypeFilter = "trash"
    historyState.value.data = [createChat(), createChat({ id: "other", title: "Other chat" })]
    historyState.value.total = 2
    render(<ServerChatList searchQuery="needle" selectionMode />)
    fireEvent.click(screen.getByRole("checkbox", { name: /Recovered chat/ }))
    fireEvent.click(screen.getByRole("button", { name: "Delete permanently" }))
    expect(screen.getByRole("dialog", { name: "Delete selected chats permanently?" })).toBeInTheDocument()

    fireEvent.click(screen.getByRole("checkbox", { name: /Other chat/ }))

    expect(screen.queryByRole("dialog", { name: "Delete selected chats permanently?" })).not.toBeInTheDocument()
    expect(mocks.deleteChat).not.toHaveBeenCalled()
  })

  it("removes a permanently deleted chat from the matching Undo without claiming a restore", async () => {
    mocks.realRow = true
    const remaining = createChat({ id: "remaining", title: "Remaining chat" })
    historyState.value.data = [createChat(), remaining]
    historyState.value.total = 2
    const view = await deleteFromList(true, false)
    const undo = await screen.findByTestId("server-chat-undo")
    await waitFor(() => expect(undo).toHaveTextContent("Moved 2 chats to Trash."))

    mocks.chatTypeFilter = "trash"
    view.rerender(<ServerChatList searchQuery="needle" selectionMode />)
    fireEvent.click(screen.getByRole("checkbox", { name: /Recovered chat/ }))
    fireEvent.click(screen.getByRole("button", { name: "Delete permanently" }))
    fireEvent.click(screen.getByRole("button", { name: "Confirm deletion" }))

    await waitFor(() => expect(undo).toHaveTextContent('Moved "Remaining chat" to Trash.'))
    expect(undo).not.toHaveTextContent("Restored")
    expect(mocks.deleteChat).toHaveBeenLastCalledWith("chat-1", expect.objectContaining({ hardDelete: true }))
  })
})
