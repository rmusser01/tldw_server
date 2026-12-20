// @vitest-environment jsdom
/**
 * XS-07 (#3105): the side-panel tab menu's Delete and Rename act on the real
 * conversation, and say what they do. Renders the real context menu (antd
 * Dropdown and Modal) and checks the chat services it calls.
 */
import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import React from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import type { SidepanelChatTab } from "@/store/sidepanel-chat-tabs"
import { SidepanelChatSidebar } from "../Sidebar"

const io = vi.hoisted(() => ({
  deleteChat: vi.fn(),
  updateChat: vi.fn(),
  restoreChat: vi.fn(),
  getChat: vi.fn(),
  getTitleById: vi.fn(),
  removeServerChatMirror: vi.fn(),
  updateHistory: vi.fn(),
  renameTab: vi.fn(),
  showUndoNotification: vi.fn(),
  messageError: vi.fn(),
  messageInfo: vi.fn(),
  messageSuccess: vi.fn(),
  messageWarning: vi.fn(),
  folderApiAvailable: false,
  exportServerChat: vi.fn()
}))
vi.mock("@/services/chat-transcript-export", () => ({
  exportServerChat: (...args: unknown[]) => io.exportServerChat(...args),
  ChatExportTooLargeError: class ChatExportTooLargeError extends Error {}
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?: string | ({ defaultValue?: string } & Record<string, unknown>),
      maybeOptions?: Record<string, unknown>
    ) => {
      const options =
        typeof defaultValueOrOptions === "object" ? defaultValueOrOptions : maybeOptions || {}
      const template =
        typeof defaultValueOrOptions === "string"
          ? defaultValueOrOptions
          : defaultValueOrOptions?.defaultValue || key
      return template.replace(/\{\{(\w+)\}\}/g, (_match, name: string) => String(options[name] ?? ""))
    }
  })
}))
vi.mock("antd", async (importOriginal) => {
  const actual = await importOriginal<typeof import("antd")>()
  return { ...actual, message: { ...actual.message, error: io.messageError, success: io.messageSuccess, info: io.messageInfo, warning: io.messageWarning,
    loading: vi.fn(), destroy: vi.fn() } }
})
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: async () => {},
    searchConversationsWithMeta: async () => ({ chats: [], total: 0 }),
    listChatsWithMeta: async () => ({ chats: [], total: 0 }),
    deleteChat: (...args: unknown[]) => io.deleteChat(...args),
    updateChat: (...args: unknown[]) => io.updateChat(...args),
    restoreChat: (...args: unknown[]) => io.restoreChat(...args),
    getChat: (...args: unknown[]) => io.getChat(...args)
  }
}))
vi.mock("@/db/dexie/server-chat-mirror", () => ({
  removeServerChatMirror: (...args: unknown[]) => io.removeServerChatMirror(...args)
}))
vi.mock("@/db/dexie/helpers", () => ({
  updateHistory: (...args: unknown[]) => io.updateHistory(...args),
  getTitleById: (...args: unknown[]) => io.getTitleById(...args)
}))
vi.mock("@/db/dexie/chat-persistence-transaction", () => ({
  runChatPersistenceTransaction: (_signal: unknown, operation: () => Promise<unknown>) => operation()
}))
vi.mock("@/db/dexie/chat", () => ({
  watchOnDeviceHistoryChanges: () => () => {},
  PageAssistDatabase: vi.fn(function MockPageAssistDatabase(this: Record<string, unknown>) {
    this.fullTextSearchChatHistories = async () => []
    this.getRecentChatHistories = async () => []
  })
}))
vi.mock("@/hooks/useUndoNotification", () => ({
  useUndoNotification: () => ({ showUndoNotification: io.showUndoNotification })
}))
vi.mock("@/store/sidepanel-chat-tabs", () => ({
  useSidepanelChatTabsStore: (select?: (state: unknown) => unknown) =>
    typeof select === "function"
      ? select({ togglePinned: vi.fn(), renameTab: io.renameTab, setStatus: vi.fn() })
      : {}
}))
vi.mock("@/store/ui-mode", () => ({
  useUiModeStore: (select?: (state: { mode: string }) => unknown) =>
    typeof select === "function" ? select({ mode: "pro" }) : { mode: "pro" }
}))
vi.mock("@/store/folder", () => {
  return {
    useFolderStore: (select?: (value: { getFoldersForConversation: () => []; uiPrefs: object; folderApiAvailable: boolean }) => unknown) => {
      const state = { getFoldersForConversation: (): [] => [], uiPrefs: {}, folderApiAvailable: io.folderApiAvailable }
      return typeof select === "function" ? select(state) : state
    }
  }
})
vi.mock("@plasmohq/storage/hook", () => ({ useStorage: () => [288, vi.fn()] }))
vi.mock("../ModeToggle", () => ({ ModeToggle: () => null }))
vi.mock("../FolderPickerModal", () => ({
  FolderPickerModal: ({ open, conversationId, operation }: { open: boolean; conversationId: string; operation?: { requestScope: { userId: number }; isCurrent: () => boolean } }) =>
    open ? <div data-testid="folder-picker-target" data-account={operation?.requestScope.userId} data-current={operation?.isCurrent()}>{conversationId}</div> : null
}))
vi.mock("../BulkFolderPickerModal", () => ({
  default: ({ open, conversationIds, operation }: { open: boolean; conversationIds: string[]; operation?: { requestScope: { userId: number }; isCurrent: () => boolean } }) =>
    open ? <div data-testid="bulk-folder-picker-target" data-account={operation?.requestScope.userId} data-current={operation?.isCurrent()}>{conversationIds.join(",")}</div> : null
}))
vi.mock("../BulkTagPickerModal", () => ({
  default: ({ open, conversationIds, operation }: { open: boolean; conversationIds: string[]; operation?: { requestScope: { userId: number }; isCurrent: () => boolean } }) =>
    open ? <div data-testid="bulk-tag-picker-target" data-account={operation?.requestScope.userId} data-current={operation?.isCurrent()}>{conversationIds.join(",")}</div> : null
}))
vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionState: () => ({ isConnected: true })
}))

const owner = {
  ownerKey: "alice-owner",
  isCurrent: () => true,
  snapshot: {
    requestScope: {
      config: { serverUrl: "http://chat.test", authMode: "multi-user" as const },
      userId: 1
    }
  }
}
const serverTab: SidepanelChatTab = {
  id: "tab-server",
  label: "Quarterly plan",
  labelSource: "auto",
  historyId: "mirror-1",
  serverChatId: "chat-1",
  serverChatTopic: null,
  updatedAt: Date.now()
}
/** A chat whose title is longer than the 40 characters a tab label keeps. */
const fullTitle = "Quarterly planning review for the northern region sales team"
const longTab: SidepanelChatTab = {
  id: "tab-long",
  label: `${fullTitle.slice(0, 40)}...`,
  labelSource: "auto",
  historyId: "mirror-long",
  serverChatId: "chat-long",
  serverChatTopic: null,
  updatedAt: Date.now()
}
const serverTitles: Record<string, string> = { "chat-1": "Quarterly plan", "chat-long": fullTitle }
const localTitles: Record<string, string> = { "mirror-1": "Quarterly plan", "mirror-long": fullTitle, "local-1": "Scratch notes" }
const localTab: SidepanelChatTab = {
  id: "tab-local",
  label: "Scratch notes",
  labelSource: "auto",
  historyId: "local-1",
  serverChatId: null,
  serverChatTopic: null,
  updatedAt: Date.now()
}

const renderSidebar = (overrides: Partial<React.ComponentProps<typeof SidepanelChatSidebar>> = {}) => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const props = {
    owner,
    open: true,
    variant: "docked" as const,
    tabs: [serverTab, localTab],
    activeTabId: serverTab.id,
    onSelectTab: vi.fn(),
    onCloseTab: vi.fn(),
    onNewTab: vi.fn(),
    onOpenServerChat: vi.fn(),
    searchQuery: "",
    onSearchQueryChange: vi.fn(),
    ...overrides
  }
  const view = render(
    <QueryClientProvider client={client}>
      <SidepanelChatSidebar {...props} />
    </QueryClientProvider>,
    { wrapper: LiveAnnouncer }
  )
  return { ...props, client, view }
}

/** Right-click a tab row and pick an item from its menu, as a user does. */
const chooseTabMenuItem = async (label: string, item: string) => {
  fireEvent.contextMenu(screen.getByRole("button", { name: label }))
  fireEvent.click(await screen.findByRole("menuitem", { name: item }))
}

/**
 * Whether antd has started closing a dialog. jsdom never finishes the close
 * animation, so a closed dialog stays in the document in its leave state.
 */
const isClosing = (dialog: HTMLElement) => /-leave\b/.test(dialog.className)

/** Open a tab's Rename dialog and wait until its title field is ready to edit. */
const openRenameDialog = async (label: string) => {
  await chooseTabMenuItem(label, "Rename")
  const dialog = await screen.findByRole("dialog", { name: "Rename chat" })
  const textbox = within(dialog).getByRole("textbox", { name: "Chat title" })
  await waitFor(() => expect(textbox).toBeEnabled())
  return { dialog, textbox }
}

describe("side-panel tab menu acts on the real conversation (XS-07)", () => {
  it("filters tabs only after a search composition is committed", () => {
    const { onSearchQueryChange } = renderSidebar()
    const input = screen.getByTestId("sidepanel-sidebar-search")
    fireEvent.compositionStart(input)
    fireEvent.change(input, { target: { value: "とう" } })
    expect(input).toHaveValue("とう")
    expect(onSearchQueryChange).not.toHaveBeenCalled()
    fireEvent.change(input, { target: { value: "東京" } })
    fireEvent.compositionEnd(input)
    expect(onSearchQueryChange).toHaveBeenCalledExactlyOnceWith("東京")
  })

  beforeEach(() => {
    io.folderApiAvailable = false
    io.deleteChat.mockReset().mockResolvedValue(undefined)
    io.updateChat.mockReset().mockImplementation(async (_id: string, data: { title: string }) => ({ id: "chat-1", title: data.title, version: 3 }))
    io.restoreChat.mockReset().mockResolvedValue({ id: "chat-1", title: "Quarterly plan", created_at: "2026-10-01T00:00:00Z" })
    io.getChat.mockReset().mockImplementation(async (id: string) => ({ id, title: serverTitles[id] }))
    io.getTitleById.mockReset().mockImplementation(async (id: string) => localTitles[id] ?? "")
    io.removeServerChatMirror.mockReset().mockResolvedValue(["mirror-1"])
    io.updateHistory.mockReset().mockResolvedValue(undefined)
    io.renameTab.mockReset()
    io.showUndoNotification.mockReset()
    io.messageError.mockReset()
    io.messageInfo.mockReset()
    io.messageSuccess.mockReset()
    io.messageWarning.mockReset()
  })

  const openBulkDialog = async () => {
    fireEvent.click(screen.getByRole("button", { name: "Select chats" }))
    fireEvent.click(screen.getByRole("button", { name: "Select all" }))
    fireEvent.click(screen.getByRole("button", { name: "Delete" }))
    return screen.findByRole("dialog", { name: "Delete selected chats?" })
  }

  /** Bulk Delete of saved chats only: no dialog, they go to Trash at once (XP-17). */
  const deleteAllSelected = () => {
    fireEvent.click(screen.getByRole("button", { name: "Select chats" }))
    fireEvent.click(screen.getByRole("button", { name: "Select all" }))
    fireEvent.click(screen.getByRole("button", { name: "Delete" }))
  }

  // XP-17 review: only a selection that would discard a local or Temporary
  // tab asks first; saved chats go to Trash at once with one inline Undo.
  it("moves selected saved chats to Trash without asking and offers one Undo for them", async () => {
    const props = renderSidebar({ tabs: [serverTab] })
    deleteAllSelected()

    await waitFor(() => expect(io.deleteChat).toHaveBeenCalledWith("chat-1", { requestScope: owner.snapshot.requestScope }))
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    const offer = await screen.findByTestId("sidepanel-chat-undo")
    await waitFor(() => expect(offer).toHaveTextContent('Moved "Quarterly plan" to Trash.'))
    expect(io.messageSuccess).not.toHaveBeenCalled()

    fireEvent.click(within(offer).getByRole("button", { name: "Undo" }))
    await waitFor(() => expect(io.restoreChat).toHaveBeenCalledWith("chat-1", { requestScope: owner.snapshot.requestScope }))
    await waitFor(() =>
      expect(props.onOpenServerChat).toHaveBeenCalledWith(expect.objectContaining({ id: "chat-1" }))
    )
  })

  it("asks first when the selection would close a local tab, then offers Undo for the trashed chats", async () => {
    renderSidebar()
    const dialog = await openBulkDialog()
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete" }))

    const offer = await screen.findByTestId("sidepanel-chat-undo")
    await waitFor(() => expect(offer).toHaveTextContent('Moved "Quarterly plan" to Trash.'))
  })

  it("names local Temporary discard before accepting one bulk choice, and Cancel closes nothing", async () => {
    const props = renderSidebar({ tabs: [localTab] })
    const dialog = await openBulkDialog()
    expect(dialog).toHaveTextContent(
      "Closing a Temporary tab discards its messages."
    )
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }))
    expect(props.onCloseTab).not.toHaveBeenCalled()
    expect(io.deleteChat).not.toHaveBeenCalled()
  })

  it("awaits each local closure and counts only accepted tabs", async () => {
    let finish!: (accepted: boolean) => void
    const second = { ...localTab, id: "tab-second", label: "Second local" }
    const close = vi
      .fn()
      .mockImplementationOnce(
        () =>
          new Promise<boolean>((resolve) => {
            finish = resolve
          })
      )
      .mockResolvedValueOnce(false)
    renderSidebar({ tabs: [localTab, second], onCloseTab: close })
    const dialog = await openBulkDialog()
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete" }))
    await waitFor(() => expect(close).toHaveBeenCalledTimes(1))
    expect(close).toHaveBeenCalledWith(
      "tab-local",
      expect.objectContaining({
        discardTemporaryConfirmed: true,
        isCurrent: expect.any(Function)
      })
    )
    expect(io.messageInfo).not.toHaveBeenCalled()
    await act(async () => {
      finish(true)
    })
    await waitFor(() => expect(close).toHaveBeenCalledTimes(2))
    expect(io.messageInfo).toHaveBeenCalledWith("1 local chat(s) were closed.")
    expect(screen.getByText("1 selected")).toBeInTheDocument()
  })

  it("keeps declined local tabs selected without reporting closure", async () => {
    renderSidebar({ tabs: [localTab], onCloseTab: vi.fn(async () => false) })
    const dialog = await openBulkDialog()
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete" }))
    await waitFor(() => expect(isClosing(dialog)).toBe(true))
    expect(io.messageInfo).not.toHaveBeenCalled()
    expect(screen.getByText("1 selected")).toBeInTheDocument()
  })

  it("uses the verified request scope for bulk Trash and retains failed server tabs", async () => {
    io.deleteChat.mockRejectedValue(Object.assign(new Error("private refusal detail"), { status: 403 }))
    const props = renderSidebar()
    const dialog = await openBulkDialog()
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete" }))
    await waitFor(() => expect(isClosing(dialog)).toBe(true))
    expect(io.deleteChat).toHaveBeenCalledWith("chat-1", {
      requestScope: owner.snapshot.requestScope
    })
    expect(props.onCloseTab).toHaveBeenCalledExactlyOnceWith(
      "tab-local",
      expect.objectContaining({
        discardTemporaryConfirmed: true,
        isCurrent: expect.any(Function)
      })
    )
    expect(screen.getByText("1 selected")).toBeInTheDocument()
    expect(screen.getByTestId("live-announcer-assertive")).toHaveTextContent("Your account does not have permission")
    expect(screen.getByTestId("live-announcer-polite")).toHaveTextContent("1 local chat(s) were closed.")
    expect(io.messageError).toHaveBeenCalledWith(
      "Could not confirm the move to Trash. Your account does not have permission for this action."
    )
  })

  it.each(["server", "local"])(
    "retires aggregate closure and feedback after held %s work loses its owner",
    async (boundary) => {
      let current = true
      let finish!: () => void
      const held = new Promise<void>((resolve) => {
        finish = resolve
      })
      const owned = { ...owner, isCurrent: () => current }
      const close = boundary === "local" ? vi.fn(() => held) : vi.fn()
      if (boundary === "server") io.deleteChat.mockReturnValue(held)
      renderSidebar({
        owner: owned,
        tabs:
          boundary === "local"
            ? [localTab, { ...localTab, id: "second", label: "Second local" }]
            : [serverTab, localTab],
        onCloseTab: close
      })
      const dialog = await openBulkDialog()
      fireEvent.click(within(dialog).getByRole("button", { name: "Delete" }))
      await waitFor(() =>
        expect(
          boundary === "local" ? close : io.deleteChat
        ).toHaveBeenCalledTimes(1)
      )
      current = false
      await act(async () => {
        finish()
      })
      expect(close).toHaveBeenCalledTimes(boundary === "local" ? 1 : 0)
      expect(io.messageSuccess).not.toHaveBeenCalled()
      expect(io.messageInfo).not.toHaveBeenCalled()
      expect(screen.getByText("2 selected")).toBeInTheDocument()
    }
  )

  it("retires held bulk Trash when a selected tab binds a different conversation under the same ID", async () => {
    let finish!: () => void
    io.deleteChat.mockReturnValue(
      new Promise<void>((resolve) => {
        finish = resolve
      })
    )
    const props = renderSidebar()
    const dialog = await openBulkDialog()
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete" }))
    await waitFor(() => expect(io.deleteChat).toHaveBeenCalledTimes(1))
    props.view.rerender(
      <QueryClientProvider client={props.client}>
        <SidepanelChatSidebar
          {...props}
          tabs={[{ ...serverTab, serverChatId: "replacement-chat" }, localTab]}
        />
      </QueryClientProvider>
    )
    await act(async () => {
      finish()
    })
    expect(props.onCloseTab).not.toHaveBeenCalled()
    expect(io.messageInfo).not.toHaveBeenCalled()
    expect(io.messageSuccess).not.toHaveBeenCalled()
    expect(screen.getByText("2 selected")).toBeInTheDocument()
  })

  it.each(["cancel", "selection", "unmount"])(
    "retires held local closure after %s without later closes or aggregate feedback",
    async (ending) => {
      let finish!: () => void
      const close = vi.fn(
        () =>
          new Promise<void>((resolve) => {
            finish = resolve
          })
      )
      const props = renderSidebar({
        tabs: [localTab, { ...localTab, id: "second", label: "Second local" }],
        onCloseTab: close
      })
      const dialog = await openBulkDialog()
      fireEvent.click(within(dialog).getByRole("button", { name: "Delete" }))
      await waitFor(() => expect(close).toHaveBeenCalledTimes(1))
      if (ending === "cancel")
        fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }))
      else if (ending === "selection")
        fireEvent.click(screen.getByRole("button", { name: "Clear" }))
      else props.view.unmount()
      await act(async () => {
        finish()
      })
      expect(close).toHaveBeenCalledTimes(1)
      expect(io.messageInfo).not.toHaveBeenCalled()
      if (ending === "cancel")
        expect(screen.getByText("2 selected")).toBeInTheDocument()
      if (ending === "selection")
        expect(screen.getByText("0 selected")).toBeInTheDocument()
    }
  )

  it("allows a new bulk attempt after Cancel and prevents old completion from clearing its loading state", async () => {
    let finishOld!: () => void
    let finishNew!: () => void
    const close = vi
      .fn()
      .mockImplementationOnce(
        () =>
          new Promise<void>((resolve) => {
            finishOld = resolve
          })
      )
      .mockImplementationOnce(
        () =>
          new Promise<void>((resolve) => {
            finishNew = resolve
          })
      )
    renderSidebar({ tabs: [localTab], onCloseTab: close })
    const dialog = await openBulkDialog()
    fireEvent.click(within(dialog).getByRole("button", { name: /Delete$/ }))
    await waitFor(() => expect(close).toHaveBeenCalledTimes(1))
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }))
    fireEvent.click(
      within(screen.getByTestId("sidepanel-chat-sidebar")).getByRole("button", {
        name: "Delete"
      })
    )
    const currentDialog = await screen.findByRole("dialog", {
      name: "Delete selected chats?"
    })
    fireEvent.click(
      within(currentDialog).getByRole("button", { name: /Delete$/ })
    )
    await waitFor(() => expect(close).toHaveBeenCalledTimes(2))
    await act(async () => {
      finishOld()
    })
    expect(
      within(currentDialog).getByRole("button", { name: /Delete$/ }).className
    ).toContain("ant-btn-loading")
    expect(io.messageInfo).not.toHaveBeenCalled()
    await act(async () => {
      finishNew()
    })
    expect(io.messageInfo).toHaveBeenCalledExactlyOnceWith(
      "1 local chat(s) were closed."
    )
  })

  it.each(["owner", "unmount"])(
    "silences an old single Trash failure after %s retirement",
    async (ending) => {
      let current = true
      let fail!: (error: Error) => void
      io.deleteChat.mockReturnValue(
        new Promise<void>((_resolve, reject) => {
          fail = reject
        })
      )
      const props = renderSidebar({
        owner: { ...owner, isCurrent: () => current }
      })
      await chooseTabMenuItem("Quarterly plan", "Move to Trash")
      await waitFor(() => expect(io.deleteChat).toHaveBeenCalledTimes(1))
      if (ending === "owner") current = false
      else props.view.unmount()
      await act(async () => {
        fail(new Error("Old Trash failure"))
      })
      expect(io.messageError).not.toHaveBeenCalled()
      expect(props.onCloseTab).not.toHaveBeenCalled()
      expect(io.removeServerChatMirror).not.toHaveBeenCalled()
    }
  )

  it("removes acknowledged Trash from device discovery even when tab closure declines", async () => {
    let finish!: (accepted: boolean) => void
    const props = renderSidebar({
      onCloseTab: vi.fn(
        () =>
          new Promise<boolean>((resolve) => {
            finish = resolve
          })
      )
    })
    await chooseTabMenuItem("Quarterly plan", "Move to Trash")
    await waitFor(() => expect(props.onCloseTab).toHaveBeenCalled())
    expect(io.removeServerChatMirror).toHaveBeenCalledWith(
      expect.objectContaining({ chatId: "chat-1", ownerKey: "alice-owner" })
    )
    await act(async () => {
      finish(false)
    })
    expect(io.removeServerChatMirror).toHaveBeenCalledTimes(1)
    expect(io.deleteChat).toHaveBeenCalledExactlyOnceWith("chat-1", {
      requestScope: owner.snapshot.requestScope
    })
    // Trash already succeeded; keep its Undo available even when the tab stays open.
    expect(await screen.findByTestId("sidepanel-chat-undo-undo")).toBeInTheDocument()
  })
  it.each(["clear", "binding", "owner"])(
    "retires held compact cleanup at %s before any close or aggregate feedback",
    async (ending) => {
      let current = true
      let finish!: () => void
      io.removeServerChatMirror.mockReturnValue(
        new Promise<void>((resolve) => {
          finish = resolve
        })
      )
      const props = renderSidebar({
        owner: { ...owner, isCurrent: () => current },
        tabs: [serverTab]
      })
      deleteAllSelected()
      await waitFor(() => expect(io.removeServerChatMirror).toHaveBeenCalled())
      const lease = io.removeServerChatMirror.mock.calls[0][0]
        .validate_lease as () => boolean
      if (ending === "clear")
        fireEvent.click(screen.getByRole("button", { name: "Clear" }))
      else if (ending === "owner") current = false
      else
        props.view.rerender(
          <QueryClientProvider client={props.client}>
            <SidepanelChatSidebar
              {...props}
              tabs={[{ ...serverTab, serverChatId: "new-chat" }]}
            />
          </QueryClientProvider>
        )
      expect(lease()).toBe(false)
      await act(async () => {
        finish()
      })
      expect(props.onCloseTab).not.toHaveBeenCalled()
      expect(io.messageWarning).not.toHaveBeenCalled()
      expect(io.messageInfo).not.toHaveBeenCalled()
    }
  )

  it("cleans acknowledged bulk Trash even if the saved tab close is refused", async () => {
    const props = renderSidebar({
      tabs: [serverTab],
      onCloseTab: vi.fn().mockResolvedValue(false)
    })
    deleteAllSelected()
    await waitFor(() => expect(props.onCloseTab).toHaveBeenCalled())
    expect(io.removeServerChatMirror).toHaveBeenCalledWith(
      expect.objectContaining({
        chatId: "chat-1",
        ownerKey: "alice-owner",
        scope: { type: "global" },
        validate_lease: expect.any(Function)
      })
    )
    expect(io.deleteChat).toHaveBeenCalledTimes(1)
    expect(io.messageInfo).not.toHaveBeenCalled()
  })
  it("warns about the retained device cache without retrying acknowledged bulk Trash", async () => {
    io.removeServerChatMirror.mockRejectedValue(
      new Error("Pending local settings")
    )
    const props = renderSidebar({
      tabs: [serverTab],
      onCloseTab: vi.fn().mockResolvedValue(true)
    })
    deleteAllSelected()
    await waitFor(() => expect(io.messageWarning).toHaveBeenCalled())
    expect(props.onCloseTab).toHaveBeenCalledTimes(1)
    expect(io.deleteChat).toHaveBeenCalledTimes(1)
    expect(io.messageError).not.toHaveBeenCalled()
    // The inline Undo offer reports the move, in place of a success toast.
    expect(await screen.findByTestId("sidepanel-chat-undo")).toHaveTextContent("to Trash.")
  })

  // XP-17 (#3101, decision 8): Move to Trash happens at once, with no
  // dialog, and Undo stays inline in the panel until it is dismissed.
  it("moves a server chat to Trash without asking, drops its local copy and closes its tab, with inline Undo", async () => {
    const props = renderSidebar()
    await chooseTabMenuItem("Quarterly plan", "Move to Trash")

    await waitFor(() => expect(props.onCloseTab).toHaveBeenCalledWith("tab-server"))
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    expect(io.deleteChat).toHaveBeenCalledWith("chat-1", { requestScope: owner.snapshot.requestScope })
    expect(io.deleteChat.mock.calls[0][1]).not.toHaveProperty("hardDelete")
    expect(io.removeServerChatMirror).toHaveBeenCalledWith(expect.objectContaining({ chatId: "chat-1", ownerKey: "alice-owner" }))
    expect(io.showUndoNotification).not.toHaveBeenCalled()

    const offer = await screen.findByTestId("sidepanel-chat-undo")
    expect(offer).toHaveTextContent('Moved "Quarterly plan" to Trash.')
    fireEvent.click(within(offer).getByRole("button", { name: "Undo" }))

    await waitFor(() =>
      expect(io.restoreChat).toHaveBeenCalledWith("chat-1", { requestScope: owner.snapshot.requestScope })
    )
    await waitFor(() =>
      expect(props.onOpenServerChat).toHaveBeenCalledWith(expect.objectContaining({ id: "chat-1", title: "Quarterly plan" }))
    )
    await waitFor(() => expect(within(offer).queryByRole("button", { name: "Undo" })).not.toBeInTheDocument())
  })

  it("explains a failed restore inline and lets the user retry the same saved chat", async () => {
    io.restoreChat.mockRejectedValueOnce(Object.assign(new Error("private server detail"), { status: 401 }))
    const props = renderSidebar()
    await chooseTabMenuItem("Quarterly plan", "Move to Trash")

    const offer = await screen.findByTestId("sidepanel-chat-undo")
    const undo = await within(offer).findByRole("button", { name: "Undo" })
    fireEvent.click(undo)

    const status = within(offer).getByRole("status")
    await waitFor(() => expect(status).toHaveTextContent("Sign in again or check your API key in Settings."))
    expect(status).not.toHaveTextContent("private server detail")
    expect(io.messageError).not.toHaveBeenCalled()
    expect(props.onOpenServerChat).not.toHaveBeenCalled()

    fireEvent.click(undo)
    await waitFor(() => expect(status).toHaveTextContent("Chat restored."))
    expect(props.onOpenServerChat).toHaveBeenCalledTimes(1)
  })

  it("reports confirmed bulk restores and retries only the other side-panel chat", async () => {
    io.restoreChat.mockImplementation(async (id: string) => {
      if (id === "chat-long") throw new Error("Failed to fetch")
      return { id }
    })
    const props = renderSidebar({ tabs: [serverTab, longTab] })
    deleteAllSelected()

    const offer = await screen.findByTestId("sidepanel-chat-undo")
    fireEvent.click(await within(offer).findByRole("button", { name: "Undo" }))

    const status = within(offer).getByRole("status")
    await waitFor(() =>
      expect(status).toHaveTextContent(`Restored 1 of 2 chats. Could not confirm the restore of "${longTab.label}". Check what was restored before trying again.`)
    )
    expect(props.onOpenServerChat).toHaveBeenCalledTimes(1)
    expect(props.onOpenServerChat).toHaveBeenCalledWith(expect.objectContaining({ id: "chat-1" }))

    io.restoreChat.mockReset().mockResolvedValue({ id: "chat-long" })
    fireEvent.click(within(offer).getByRole("button", { name: "Undo" }))
    await waitFor(() => expect(status).toHaveTextContent("Chats restored."))
    expect(io.restoreChat.mock.calls.map(([id]) => id)).toEqual(["chat-long"])
  })

  it("does not reopen a side-panel chat after its pending Undo was dismissed", async () => {
    let finishRestore!: (chat: { id: string }) => void
    io.restoreChat.mockImplementationOnce(
      () => new Promise<{ id: string }>((resolve) => { finishRestore = resolve })
    )
    const props = renderSidebar()
    await chooseTabMenuItem("Quarterly plan", "Move to Trash")

    const offer = await screen.findByTestId("sidepanel-chat-undo")
    fireEvent.click(await within(offer).findByRole("button", { name: "Undo" }))
    await waitFor(() => expect(io.restoreChat).toHaveBeenCalledTimes(1))
    fireEvent.click(within(offer).getByRole("button", { name: "Dismiss" }))

    await act(async () => finishRestore({ id: "chat-1" }))

    expect(props.onOpenServerChat).not.toHaveBeenCalled()
    expect(within(offer).getByRole("status")).toBeEmptyDOMElement()
  })

  it("keeps the tab and offers no Undo when the server cannot move the chat to Trash", async () => {
    io.deleteChat.mockRejectedValue(new Error("HTTP 500"))
    const props = renderSidebar()
    await chooseTabMenuItem("Quarterly plan", "Move to Trash")

    await waitFor(() => expect(io.messageError).toHaveBeenCalledWith(
      'Could not confirm whether "Quarterly plan" moved to Trash. Refresh Chat history and check Trash before trying again.'
    ))
    expect(props.onCloseTab).not.toHaveBeenCalled()
    expect(io.removeServerChatMirror).not.toHaveBeenCalled()
    expect(screen.queryByTestId("sidepanel-chat-undo-undo")).not.toBeInTheDocument()
  })

  it("offers 'Close tab' rather than 'Delete' for a tab with no server chat", async () => {
    const props = renderSidebar()
    fireEvent.contextMenu(screen.getByRole("button", { name: "Scratch notes" }))
    await screen.findByRole("menuitem", { name: "Close tab" })
    expect(screen.queryByRole("menuitem", { name: /Delete/ })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole("menuitem", { name: "Close tab" }))

    expect(props.onCloseTab).toHaveBeenCalledWith("tab-local")
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    expect(io.deleteChat).not.toHaveBeenCalled()
  })

  it("renames the server chat, its local copy and the tab", async () => {
    renderSidebar()
    const { dialog, textbox } = await openRenameDialog("Quarterly plan")
    fireEvent.change(textbox, { target: { value: "Q4 plan" } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Save" }))

    await waitFor(() => expect(io.renameTab).toHaveBeenCalledWith("tab-server", "Q4 plan"))
    expect(io.updateChat).toHaveBeenCalledWith("chat-1", { title: "Q4 plan" }, { requestScope: owner.snapshot.requestScope })
    expect(io.updateHistory).toHaveBeenCalledWith("mirror-1", "Q4 plan")
    expect(screen.getByTestId("live-announcer-polite").textContent).toBe("Chat title updated.")
  })

  it("keeps the draft editable when the server rename is unconfirmed", async () => {
    io.updateChat.mockRejectedValue(Object.assign(new Error("private transport detail"), { status: 504 }))
    renderSidebar()
    const { dialog, textbox } = await openRenameDialog("Quarterly plan")
    fireEvent.change(textbox, { target: { value: "Q4 plan" } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Save" }))

    await waitFor(() => expect(io.messageError).toHaveBeenCalledWith(
      "Could not confirm the chat title change. Refresh Chat history and check the saved chat before trying again."
    ))
    expect(io.renameTab).not.toHaveBeenCalled()
    expect(io.updateHistory).not.toHaveBeenCalled()
    expect(isClosing(screen.getByRole("dialog", { name: "Rename chat" }))).toBe(false)
    expect(textbox).toHaveValue("Q4 plan")
    expect(textbox).toBeEnabled()
  })

  it("keeps a local-only draft available when its saved title cannot be updated", async () => {
    io.updateHistory.mockRejectedValue(new Error("private device failure"))
    renderSidebar()
    const { dialog, textbox } = await openRenameDialog("Scratch notes")
    fireEvent.change(textbox, { target: { value: "Ideas" } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Save" }))

    await waitFor(() => expect(io.messageError).toHaveBeenCalledWith(
      "Could not confirm the title on this device. Reopen the chat and try again."
    ))
    expect(io.renameTab).not.toHaveBeenCalled()
    expect(textbox).toHaveValue("Ideas")
    expect(textbox).toBeEnabled()
  })

  it("reflects the acknowledged server title when its device copy fails", async () => {
    io.updateHistory.mockResolvedValueOnce(0)
    renderSidebar()
    const { dialog, textbox } = await openRenameDialog("Quarterly plan")
    fireEvent.change(textbox, { target: { value: "Q4 plan" } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Save" }))

    await waitFor(() => expect(io.messageWarning).toHaveBeenCalledWith(
      "Chat title saved. The copy on this device could not be updated."
    ))
    expect(io.renameTab).toHaveBeenCalledWith(serverTab.id, "Q4 plan")
    expect(screen.getByTestId("live-announcer-polite").children).toHaveLength(1)
    expect(io.messageError).not.toHaveBeenCalled()
  })

  it("ignores a rename acknowledgement after the same tab is rebound and returned", async () => {
    let acknowledge!: (updated: { title: string }) => void
    io.updateChat.mockImplementationOnce(() => new Promise((resolve) => { acknowledge = resolve }))
    const { client, view, ...props } = renderSidebar()
    const { dialog, textbox } = await openRenameDialog("Quarterly plan")
    fireEvent.change(textbox, { target: { value: "Retired draft" } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Save" }))
    await waitFor(() => expect(io.updateChat).toHaveBeenCalled())
    view.rerender(
      <QueryClientProvider client={client}>
        <SidepanelChatSidebar {...props} tabs={[{ ...serverTab, serverChatId: "chat-2", historyId: "mirror-2" }, localTab]} />
      </QueryClientProvider>
    )
    view.rerender(
      <QueryClientProvider client={client}>
        <SidepanelChatSidebar {...props} />
      </QueryClientProvider>
    )

    await act(async () => acknowledge({ title: "Retired draft" }))
    expect(screen.getByTestId("live-announcer-polite")).toBeEmptyDOMElement()
    expect(io.updateHistory).not.toHaveBeenCalled()
    expect(io.renameTab).not.toHaveBeenCalled()
    expect(io.messageWarning).not.toHaveBeenCalled()
  })

  it("opens the single folder picker for the verified tab and retires it on rebind", async () => {
    const { client, view, ...props } = renderSidebar()
    await chooseTabMenuItem("Quarterly plan", "Add to folder...")
    const picker = await screen.findByTestId("folder-picker-target")
    expect(picker).toHaveTextContent("chat-1")
    expect(picker).toHaveAttribute("data-account", "1")
    expect(picker).toHaveAttribute("data-current", "true")

    view.rerender(
      <QueryClientProvider client={client}>
        <SidepanelChatSidebar {...props} tabs={[{ ...serverTab, serverChatId: "chat-2", historyId: "mirror-2" }, localTab]} />
      </QueryClientProvider>
    )
    expect(screen.queryByTestId("folder-picker-target")).not.toBeInTheDocument()
    view.rerender(
      <QueryClientProvider client={client}>
        <SidepanelChatSidebar {...props} />
      </QueryClientProvider>
    )
    expect(screen.queryByTestId("folder-picker-target")).not.toBeInTheDocument()
  })

  it.each([
    ["Add to folders", "bulk-folder-picker-target"],
    ["Add tags", "bulk-tag-picker-target"]
  ])("opens %s for just the verified saved chats in the selection", async (action, pickerId) => {
    io.folderApiAvailable = true
    renderSidebar()
    fireEvent.click(screen.getByRole("button", { name: "Select chats" }))
    fireEvent.click(screen.getByRole("button", { name: "Select all" }))
    fireEvent.click(screen.getByRole("button", { name: action }))

    const picker = await screen.findByTestId(pickerId)
    expect(picker).toHaveTextContent("chat-1")
    expect(picker).toHaveAttribute("data-account", "1")
    expect(picker).toHaveAttribute("data-current", "true")
    fireEvent.click(screen.getByRole("button", { name: "Exit selection" }))
    expect(screen.queryByTestId(pickerId)).not.toBeInTheDocument()
  })

  it("renames a local-only conversation's saved history and its tab", async () => {
    renderSidebar()
    const { dialog, textbox } = await openRenameDialog("Scratch notes")
    fireEvent.change(textbox, { target: { value: "Ideas" } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Save" }))

    await waitFor(() => expect(io.renameTab).toHaveBeenCalledWith("tab-local", "Ideas"))
    expect(io.updateHistory).toHaveBeenCalledWith("local-1", "Ideas")
    expect(screen.getByTestId("live-announcer-polite").textContent).toBe("Chat title updated.")
    expect(io.updateChat).not.toHaveBeenCalled()
  })

  it("prefills Rename with the chat's full title, not its truncated tab label", async () => {
    renderSidebar({ tabs: [longTab, localTab], activeTabId: longTab.id })
    const { dialog, textbox } = await openRenameDialog(longTab.label)
    expect(textbox).toHaveValue(fullTitle)
    fireEvent.change(textbox, { target: { value: `${(textbox as HTMLInputElement).value} v2` } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Save" }))

    await waitFor(() => expect(io.updateChat).toHaveBeenCalled())
    expect(io.updateChat).toHaveBeenCalledWith(
      "chat-long",
      { title: `${fullTitle} v2` },
      { requestScope: owner.snapshot.requestScope }
    )
    expect(io.getChat).toHaveBeenCalledWith("chat-long", { requestScope: owner.snapshot.requestScope })
  })

  it("does nothing when the full title is saved unchanged", async () => {
    renderSidebar({ tabs: [longTab, localTab], activeTabId: longTab.id })
    const { dialog, textbox } = await openRenameDialog(longTab.label)
    expect(textbox).toHaveValue(fullTitle)
    fireEvent.click(within(dialog).getByRole("button", { name: "Save" }))

    await waitFor(() => expect(isClosing(dialog)).toBe(true))
    expect(io.updateChat).not.toHaveBeenCalled()
    expect(io.renameTab).not.toHaveBeenCalled()
    expect(io.updateHistory).not.toHaveBeenCalled()
  })

  it("falls back to the local copy's full title when the server can't be read", async () => {
    io.getChat.mockRejectedValue(new Error("offline"))
    renderSidebar({ tabs: [longTab, localTab], activeTabId: longTab.id })
    const { textbox } = await openRenameDialog(longTab.label)
    expect(textbox).toHaveValue(fullTitle)
    expect(io.getTitleById).toHaveBeenCalledWith("mirror-long")
  })
})

describe("side-panel tab menu: visible button and server export (CS-09)", () => {
  beforeEach(() => {
    io.getChat.mockReset().mockImplementation(async (id: string) => ({ id, title: serverTitles[id] }))
    io.getTitleById.mockReset().mockImplementation(async (id: string) => localTitles[id] ?? "")
    io.exportServerChat.mockReset().mockResolvedValue(undefined)
    io.messageError.mockReset()
    io.messageSuccess.mockReset()
  })

  it.each(["right-click", "Shift+F10", "ContextMenu"])(
    "opens the linked actions menu from the inactive row with %s",
    async gesture => {
      const { onSelectTab } = renderSidebar()
      const row = screen.getByRole("button", { name: "Scratch notes" })
      const trigger = screen.getByRole("button", { name: "Chat actions: Scratch notes" })
      row.focus()
      const handled = gesture === "right-click"
        ? fireEvent.contextMenu(row)
        : fireEvent.keyDown(row, gesture === "Shift+F10"
            ? { key: "F10", shiftKey: true }
            : { key: "ContextMenu" })
      expect(handled).toBe(false)
      expect(trigger).toHaveAttribute("aria-expanded", "true")
      const rename = await screen.findByRole("menuitem", { name: "Rename" })
      await waitFor(() => expect(rename).toHaveFocus())
      expect(trigger).toHaveAttribute("aria-controls", screen.getByRole("menu").id)
      // jsdom does not finish Ant's dropdown entrance animation.
      const popup = rename.closest(".ant-dropdown")!
      await waitFor(() => expect(popup.className).toMatch(/(?:appear|enter)-active/))
      fireEvent(popup, new Event("webkitAnimationEnd", { bubbles: true }))
      fireEvent.animationEnd(popup)
      await waitFor(() => expect(screen.getByRole("menuitem", { name: "Close tab" })).toBeVisible())
      fireEvent.keyDown(rename, { key: "Escape", keyCode: 27 })
      expect(trigger).toHaveFocus()
      expect(trigger).toHaveAttribute("aria-expanded", "false")
      expect(onSelectTab).not.toHaveBeenCalled()
    }
  )

  it("leaves ordinary F10 and bulk-selection rows alone", () => {
    renderSidebar()
    const tab = () => screen.getByRole("button", { name: "Scratch notes" })
    expect(fireEvent.keyDown(tab(), { key: "ContextMenu", keyCode: 229 })).toBe(true)
    expect(fireEvent.keyDown(tab(), { key: "F10" })).toBe(true)
    fireEvent.click(screen.getByRole("button", { name: "Select chats" }))
    expect(fireEvent.keyDown(tab(), { key: "ContextMenu" })).toBe(true)
    expect(fireEvent.contextMenu(tab())).toBe(true)
    expect(screen.queryByRole("menu")).toBeNull()
  })

  it("opens the same menu from a visible button on the tab", async () => {
    renderSidebar()
    const button = screen.getByRole("button", { name: "Chat actions: Quarterly plan" })
    expect(button).toHaveAttribute("aria-expanded", "false")
    fireEvent.click(button)
    await waitFor(() => expect(button).toHaveAttribute("aria-expanded", "true"))
    fireEvent.click(await screen.findByRole("menuitem", { name: "Rename" }))
    expect(await screen.findByRole("dialog", { name: "Rename chat" })).toBeInTheDocument()
  })

  it("exports a chat saved only on the server, reading it from the server", async () => {
    const serverOnly: SidepanelChatTab = { ...serverTab, historyId: null }
    renderSidebar({ tabs: [serverOnly, localTab] })
    fireEvent.contextMenu(screen.getByRole("button", { name: "Quarterly plan" }))
    fireEvent.mouseEnter(await screen.findByRole("menuitem", { name: /^Export/ }))
    fireEvent.click(await screen.findByRole("menuitem", { name: "Export as Markdown" }))
    await waitFor(() =>
      expect(io.exportServerChat).toHaveBeenCalledWith("chat-1", "markdown", {
        title: "Quarterly plan",
        requestScope: owner.snapshot.requestScope,
        isCurrent: expect.any(Function)
      })
    )
    await waitFor(() => expect(io.messageSuccess).toHaveBeenCalledWith(expect.objectContaining({ content: "Chat exported." })))
    expect(io.messageError).not.toHaveBeenCalled()
  })

  it("says when the server export fails", async () => {
    io.exportServerChat.mockRejectedValue(new Error("HTTP 503"))
    renderSidebar()
    fireEvent.contextMenu(screen.getByRole("button", { name: "Quarterly plan" }))
    fireEvent.mouseEnter(await screen.findByRole("menuitem", { name: /^Export/ }))
    fireEvent.click(await screen.findByRole("menuitem", { name: "Export as JSON" }))
    await waitFor(() => expect(io.messageError).toHaveBeenCalledWith(expect.objectContaining({ content: "Could not export this chat. Try again." })))
    expect(io.exportServerChat).toHaveBeenCalledWith("chat-1", "json", expect.any(Object))
  })

  it("does not export a server tab without a verified account", async () => {
    renderSidebar({ owner: undefined })
    fireEvent.contextMenu(screen.getByRole("button", { name: "Quarterly plan" }))
    fireEvent.mouseEnter(await screen.findByRole("menuitem", { name: /^Export/ }))
    fireEvent.click(await screen.findByRole("menuitem", { name: "Export as JSON" }))
    expect(io.exportServerChat).not.toHaveBeenCalled()
    expect(io.messageError).toHaveBeenCalledWith("Could not verify the active account. Try exporting again.")
    expect(screen.getByTestId("live-announcer-assertive").children).toHaveLength(1)
  })

  it("retires an export when the same tab is rebound and returned", async () => {
    let finish!: () => void
    io.exportServerChat.mockImplementationOnce(() => new Promise<void>((resolve) => { finish = resolve }))
    const { client, view, ...props } = renderSidebar()
    fireEvent.contextMenu(screen.getByRole("button", { name: "Quarterly plan" }))
    fireEvent.mouseEnter(await screen.findByRole("menuitem", { name: /^Export/ }))
    fireEvent.click(await screen.findByRole("menuitem", { name: "Export as JSON" }))
    const { isCurrent } = io.exportServerChat.mock.calls[0][2]
    try {
      expect(isCurrent()).toBe(true)
      view.rerender(
        <QueryClientProvider client={client}>
          <SidepanelChatSidebar {...props} tabs={[{ ...serverTab, serverChatId: "chat-2", historyId: "mirror-2" }, localTab]} />
        </QueryClientProvider>
      )
      view.rerender(
        <QueryClientProvider client={client}>
          <SidepanelChatSidebar {...props} />
        </QueryClientProvider>
      )
      expect(isCurrent()).toBe(false)
    } finally {
      await act(async () => finish())
    }
    expect(io.messageSuccess).not.toHaveBeenCalled()
  })
})
