import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer"
import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { Header } from "../Header"
import { resetServerChatSaveStatus } from "@/store/server-chat-save-status"

const clearChatMock = vi.fn()
const setTemporaryChatMock = vi.fn()
const setHeaderShortcutsExpandedMock = vi.fn().mockResolvedValue(undefined)
const setSelectedCharacterMock = vi.fn()
const navigateMock = vi.fn()
let locationPathname = "/chat"

const messageOptionState = {
  clearChat: clearChatMock,
  historyId: "history-1",
  temporaryChat: false,
  setTemporaryChat: setTemporaryChatMock,
  serverChatId: null as string | null
}

let selectedCharacter: { id: string; name: string } | null = null
const forkParent = vi.hoisted(() => ({ value: null as { id: string; title: string } | null, requested: [] as unknown[] }))
const chatFiles = vi.hoisted(() => ({ exportServerChat: vi.fn(), success: vi.fn(), error: vi.fn(), loading: vi.fn(), destroy: vi.fn() }))
const exportOwner = vi.hoisted(() => ({
  requestScope: { config: { serverUrl: "https://chat.test", authMode: "multi-user" }, userId: "U1" },
  isCurrent: vi.fn(() => true),
  retryVerification: vi.fn()
}))
vi.mock("@/hooks/useChatDraftOwner", () => ({ useVerifiedChatOwner: () => exportOwner }))
const chatTitle = vi.hoisted(() => ({
  owner: { saving: false, serverChatId: "chat-1" },
  isCurrent: vi.fn(() => true),
  rename: vi.fn(),
  warning: vi.fn()
}))
vi.mock("@/hooks/useActiveChatTitle", () => ({
  useActiveChatTitle: () => ({
    title: "Saved title", owner: chatTitle.owner, isCurrent: chatTitle.isCurrent, renameTitle: chatTitle.rename, ready: true
  })
}))
vi.mock("@/services/chat-transcript-export", () => ({
  exportServerChat: (...args: unknown[]) => chatFiles.exportServerChat(...args),
  ChatExportTooLargeError: class ChatExportTooLargeError extends Error {}
}))
vi.mock("@/components/Sidepanel/Chat/FolderPickerModal", () => ({
  default: ({ open, conversationId, operation }: { open: boolean; conversationId: string; operation?: { requestScope: { userId: string }; isCurrent: () => boolean } }) =>
    open ? <div data-testid="folder-picker" data-chat={conversationId} data-user={operation?.requestScope.userId}
      data-current={String(operation?.isCurrent())} /> : null
}))
vi.mock("@/services/service-prompts", () => ({
  resolveServicePromptScope: async () => ({ config: { serverUrl: "https://chat.test", authMode: "multi-user" }, userId: "U1" })
}))

const mockT = (
  key: string,
  fallback?: string | { defaultValue?: string },
  values?: Record<string, unknown>
) => {
  const template = typeof fallback === "string" ? fallback : fallback?.defaultValue
  if (!template) return key
  if (!values) return template
  return Object.entries(values).reduce((acc, [name, value]) => {
    return acc.replaceAll(`{{${name}}}`, String(value))
  }, template)
}

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: mockT
  })
}))

vi.mock("react-router-dom", () => ({
  useLocation: () => ({ pathname: locationPathname }),
  useNavigate: () => navigateMock
}))

vi.mock("antd", () => ({
  Tooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  Modal: ({ open, children }: { open: boolean; children: React.ReactNode }) =>
    open ? <div data-testid="share-modal">{children}</div> : null,
  Button: ({ children, onClick, disabled, ...rest }: any) => (
    <button type="button" onClick={onClick} disabled={disabled} {...rest}>
      {children}
    </button>
  ),
  Input: ({ value, onChange, placeholder }: any) => (
    <input value={value} onChange={onChange} placeholder={placeholder} />
  ),
  message: { success: chatFiles.success, error: chatFiles.error, loading: chatFiles.loading, destroy: chatFiles.destroy, warning: chatTitle.warning },
  InputNumber: ({ value, onChange }: any) => (
    <input
      type="number"
      value={value}
      onChange={(event) => onChange?.(Number(event.target.value))}
    />
  )
}))

vi.mock("@/hooks/useSetting", () => ({
  useSetting: () => [false, setHeaderShortcutsExpandedMock]
}))

vi.mock("@/hooks/useDarkmode", () => ({
  useDarkMode: () => ({ mode: "dark", toggleDarkMode: vi.fn() })
}))

vi.mock("@/hooks/useSelectedCharacter", () => ({
  useSelectedCharacter: () => [selectedCharacter, setSelectedCharacterMock]
}))

vi.mock("~/hooks/useMessageOption", () => ({
  useMessageOption: () => ({
    ...messageOptionState,
    effectiveAssistantState: selectedCharacter
      ? { mode: "tracked_character", kind: "character", displayName: selectedCharacter.name }
      : { mode: "plain", kind: null, displayName: null }
  })
}))

vi.mock("@/db", () => ({
  getTitleById: vi.fn().mockResolvedValue("Saved title"),
  updateHistory: vi.fn().mockResolvedValue(undefined)
}))

vi.mock("@/hooks/chat/useForkParentChat", () => ({
  useForkParentChat: (chatId: unknown) => {
    forkParent.requested.push(chatId)
    return forkParent.value
  }
}))

vi.mock("../ChatHeader", () => ({
  ChatHeader: ({
    parentChatTitle,
    onOpenParentChat,
    onExportChat,
    onEditFolders,
    onOpenCommandPalette,
    onStartSavedChat,
    onStartTemporaryChat,
    onStartCharacterChat,
    activeCharacterName, persistenceKind, showChatTitle, chatTitle, isEditingTitle, onTitleChange, onTitleEditStart, onTitleCancel, onTitleCommit
  }: {
    onOpenCommandPalette?: () => void
    onStartSavedChat?: () => void
    onStartTemporaryChat?: () => void
    onStartCharacterChat?: () => void
    persistenceKind?: string
    activeCharacterName?: string | null
    parentChatTitle?: string | null
    onOpenParentChat?: () => void
    onExportChat?: (format: "markdown" | "json") => void
    onEditFolders?: () => void
    showChatTitle?: boolean
    chatTitle: string
    isEditingTitle: boolean
    onTitleChange: (value: string) => void
    onTitleEditStart: () => void
    onTitleCancel: () => void
    onTitleCommit: (value: string) => void
  }) => (
    <div>
      {showChatTitle && (isEditingTitle ? (
        <input onKeyDown={event => { if (event.key === "Escape") onTitleCancel() }} aria-label="Conversation title" value={chatTitle} onChange={(event) => onTitleChange(event.target.value)} onBlur={() => onTitleCommit(chatTitle)} />
      ) : (
        <button type="button" onClick={onTitleEditStart}>Rename conversation</button>
      ))}
      {onExportChat ? (
        <button type="button" onClick={() => onExportChat("json")}>Export JSON</button>
      ) : null}
      {onEditFolders ? (
        <button type="button" onClick={() => onEditFolders()}>Add to folder</button>
      ) : null}
      {onOpenParentChat ? (
        <button type="button" onClick={() => onOpenParentChat()}>
          Back to {parentChatTitle}
        </button>
      ) : null}
      <output data-testid="header-persistence">{persistenceKind}</output>
      <button type="button" onClick={() => onOpenCommandPalette?.()}>
        Open command palette
      </button>
      {onStartSavedChat ? (
        <button type="button" onClick={() => onStartSavedChat()}>
          New saved chat
        </button>
      ) : null}
      {onStartTemporaryChat ? (
        <button type="button" onClick={() => onStartTemporaryChat()}>
          Temporary chat
        </button>
      ) : null}
      {onStartCharacterChat ? (
        <button type="button" onClick={() => onStartCharacterChat()}>
          Character chat
        </button>
      ) : null}
      <div data-testid="active-character">
        {activeCharacterName || "none"}
      </div>
    </div>
  )
}))

vi.mock("@/components/Sidepanel/Chat/TtsClipsDrawer", () => ({
  TtsClipsDrawer: () => null
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    listConversationShareLinks: vi.fn(async () => ({ links: [] })),
    createConversationShareLink: vi.fn(),
    revokeConversationShareLink: vi.fn()
  }
}))

describe("Header branch lineage (CM-12)", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    messageOptionState.serverChatId = "branch-chat"
    messageOptionState.temporaryChat = false
    forkParent.value = null
    forkParent.requested = []
    locationPathname = "/chat"
  })

  it("leads from a branch back to the chat it came from through the chat's address", () => {
    forkParent.value = { id: "trip", title: "Trip plan" }
    render(<Header />)
    expect(forkParent.requested.at(-1)).toBe("branch-chat")
    fireEvent.click(screen.getByRole("button", { name: "Back to Trip plan" }))
    expect(navigateMock).toHaveBeenCalledWith("/chat?chat=trip")
  })

  it("looks up no lineage off the chat page or in a temporary chat", () => {
    locationPathname = "/notes"
    render(<Header />)
    expect(forkParent.requested.at(-1)).toBeNull()
  })

  it("offers no way back for a chat that isn't a branch", () => {
    render(<Header />)
    expect(screen.queryByRole("button", { name: /^Back to/ })).not.toBeInTheDocument()
  })
})

describe("Header per-chat Export and Move to folder (CS-09)", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    exportOwner.isCurrent.mockReturnValue(true)
    messageOptionState.serverChatId = "saved-chat"
    messageOptionState.temporaryChat = false
    forkParent.value = null
    locationPathname = "/chat"
  })

  it("exports the open saved chat from the server", async () => {
    chatFiles.exportServerChat.mockResolvedValue(undefined)
    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Export JSON" }))
    await vi.waitFor(() =>
      expect(chatFiles.exportServerChat).toHaveBeenCalledWith("saved-chat", "json", expect.objectContaining({
        title: "Saved title", requestScope: exportOwner.requestScope, isCurrent: expect.any(Function)
      }))
    )
    await vi.waitFor(() => expect(chatFiles.success).toHaveBeenCalledWith(expect.objectContaining({ content: "Chat exported." })))
  })

  it("says when the export fails", async () => {
    chatFiles.exportServerChat.mockRejectedValue(new Error("HTTP 503"))
    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Export JSON" }))
    await vi.waitFor(() => expect(chatFiles.error).toHaveBeenCalledWith(expect.objectContaining({ content: "Could not export this chat. Try again." })))
  })

  it("asks to verify the active account before exporting a saved chat", () => {
    exportOwner.isCurrent.mockReturnValue(false)
    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Export JSON" }))
    expect(chatFiles.exportServerChat).not.toHaveBeenCalled()
    expect(chatFiles.error).toHaveBeenCalledWith("Could not verify the active account. Try exporting again.")
    expect(exportOwner.retryVerification).toHaveBeenCalledOnce()
  })

  it("edits the open saved chat's folders for the current account", async () => {
    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Add to folder" }))
    const picker = await screen.findByTestId("folder-picker")
    expect(picker).toHaveAttribute("data-chat", "saved-chat")
    expect(picker).toHaveAttribute("data-user", "U1")
    expect(picker).toHaveAttribute("data-current", "true")
  })

  it("offers neither for a chat that isn't saved on the server", () => {
    messageOptionState.serverChatId = null
    render(<Header />)
    expect(screen.queryByRole("button", { name: "Export JSON" })).toBeNull()
    expect(screen.queryByRole("button", { name: "Add to folder" })).toBeNull()
  })
})

describe("Header title recovery", () => {
  beforeEach(() => {
    locationPathname = "/chat"
    messageOptionState.temporaryChat = false
    chatTitle.isCurrent.mockReset().mockReturnValue(true)
    chatTitle.rename.mockReset()
    chatTitle.warning.mockClear()
  })

  const submitDraft = () => {
    fireEvent.click(screen.getByRole("button", { name: "Rename conversation" }))
    const field = screen.getByRole("textbox", { name: "Conversation title" })
    fireEvent.change(field, { target: { value: "Title draft" } })
    fireEvent.blur(field)
  }

  it.each([
    ["confirmed", { title: "Title draft", deviceCopyFailed: false }, true],
    ["unchanged", { title: "Saved title", deviceCopyFailed: false }, false],
    ["skipped", undefined, false],
    ["left Chat", { title: "Title draft", deviceCopyFailed: false }, false],
    ["superseded", { title: "Title draft", deviceCopyFailed: false }, false]
  ] as const)("only announces a current title change after acknowledgement (%s)", async (kind, result, expected) => {
    let finish!: () => void
    chatTitle.rename.mockImplementationOnce(() => new Promise(resolve => { finish = () => resolve(result) }))
    const view = render(<Header />, { wrapper: LiveAnnouncer })
    submitDraft()
    const live = screen.getByTestId("live-announcer-polite")
    expect(live).toBeEmptyDOMElement()
    if (kind === "left Chat") {
      locationPathname = "/notes"
      view.rerender(<Header />)
    }
    if (kind === "superseded") chatTitle.isCurrent.mockReturnValueOnce(false)
    await act(async () => finish())
    expect(live.textContent).toBe(expected ? "Chat title updated." : "")
  })

  it("discards a cancelled title draft without requesting a rename", () => {
    render(<Header />)
    const edit = () => fireEvent.click(screen.getByRole("button", { name: "Rename conversation" }))
    edit()
    const field = screen.getByRole("textbox", { name: "Conversation title" })
    fireEvent.change(field, { target: { value: "Discard me" } })
    fireEvent.keyDown(field, { key: "Escape" })
    edit()
    expect(screen.getByRole("textbox", { name: "Conversation title" })).toHaveValue("Saved title")
    expect(chatTitle.rename).not.toHaveBeenCalled()
  })

  it("shows shared recovery and reopens the submitted title for editing", async () => {
    chatTitle.rename.mockRejectedValueOnce(Object.assign(new Error("private timeout detail"), { status: 504 }))
    render(<Header />)
    submitDraft()

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not confirm the chat title change. Refresh Chat history and check the saved chat before trying again."
    )
    fireEvent.click(screen.getByRole("button", { name: "Retry rename" }))
    expect(screen.getByRole("textbox", { name: "Conversation title" })).toHaveValue("Title draft")
  })

  it("shows a separate warning for an acknowledged server rename", async () => {
    chatTitle.rename.mockResolvedValueOnce({ deviceCopyFailed: true })
    render(<Header />, { wrapper: LiveAnnouncer })
    submitDraft()

    await waitFor(() => expect(chatTitle.warning).toHaveBeenCalledWith("Chat title saved. The copy on this device could not be updated."))
    expect(screen.getByTestId("live-announcer-polite").children).toHaveLength(1)
    expect(screen.getByTestId("live-announcer-polite")).toHaveTextContent("Chat title saved. The copy on this device could not be updated.")
    expect(screen.queryByRole("button", { name: "Retry rename" })).not.toBeInTheDocument()
  })
})

describe("Header character mode sequencing", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    resetServerChatSaveStatus()
    messageOptionState.serverChatId = null
    selectedCharacter = null
    locationPathname = "/chat"
  })

  it("does not call cold server-linked history saved without current acknowledgement", () => {
    messageOptionState.serverChatId = "cold-unconfirmed-chat"
    render(<Header />)
    expect(screen.getByTestId("header-persistence")).toHaveTextContent("serverUnconfirmed")
  })

  it("enters character mode and opens selection before scene controls when no character is active", () => {
    const actorListener = vi.fn()
    const assistantListener = vi.fn()
    const characterModeListener = vi.fn()
    window.addEventListener("tldw:open-actor-settings", actorListener)
    window.addEventListener("tldw:open-assistant-select", assistantListener)
    window.addEventListener("tldw:character-chat-mode-intent", characterModeListener)

    try {
      render(<Header />)

      fireEvent.click(screen.getByRole("button", { name: "Character chat" }))

      expect(setTemporaryChatMock).not.toHaveBeenCalled()
      expect(clearChatMock).not.toHaveBeenCalled()
      expect(actorListener).not.toHaveBeenCalled()
      expect(characterModeListener).toHaveBeenCalledWith(
        expect.objectContaining({
          detail: { source: "chat-header", characterId: null }
        })
      )
      expect(assistantListener).toHaveBeenCalledWith(
        expect.objectContaining({
          detail: { tab: "character", applyAs: "tracked", source: "chat-header" }
        })
      )
    } finally {
      window.removeEventListener("tldw:open-actor-settings", actorListener)
      window.removeEventListener("tldw:open-assistant-select", assistantListener)
      window.removeEventListener("tldw:character-chat-mode-intent", characterModeListener)
    }
  })

  it("keeps an active character selected and preserves the current chat", () => {
    selectedCharacter = { id: "char-1", name: "Rin" }
    const actorListener = vi.fn()
    const assistantListener = vi.fn()
    const focusListener = vi.fn()
    window.addEventListener("tldw:open-actor-settings", actorListener)
    window.addEventListener("tldw:open-assistant-select", assistantListener)
    window.addEventListener("tldw:focus-composer", focusListener)

    try {
      render(<Header />)

      expect(screen.getByTestId("active-character")).toHaveTextContent("Rin")
      fireEvent.click(screen.getByRole("button", { name: "Character chat" }))

      expect(setTemporaryChatMock).not.toHaveBeenCalled()
      expect(clearChatMock).not.toHaveBeenCalled()
      expect(actorListener).not.toHaveBeenCalled()
      expect(assistantListener).not.toHaveBeenCalled()
      expect(focusListener).toHaveBeenCalledTimes(1)
    } finally {
      window.removeEventListener("tldw:open-actor-settings", actorListener)
      window.removeEventListener("tldw:open-assistant-select", assistantListener)
      window.removeEventListener("tldw:focus-composer", focusListener)
    }
  })

  it("omits chat session actions on non-chat surfaces", () => {
    locationPathname = "/settings/characters"
    selectedCharacter = { id: "char-1", name: "Rin" }
    render(<Header />)

    expect(
      screen.queryByRole("button", { name: "New saved chat" })
    ).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Temporary chat" })
    ).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Character chat" })
    ).not.toBeInTheDocument()
    expect(setTemporaryChatMock).not.toHaveBeenCalled()
    expect(clearChatMock).not.toHaveBeenCalled()
    expect(navigateMock).not.toHaveBeenCalled()
  })

  it("preserves identity and temporary mode when the clear action is declined", () => {
    selectedCharacter = { id: "char-1", name: "Rin" }
    clearChatMock.mockReturnValueOnce(false).mockReturnValueOnce(false)
    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "New saved chat" }))
    fireEvent.click(screen.getByRole("button", { name: "Temporary chat" }))
    expect(setSelectedCharacterMock).not.toHaveBeenCalled()
    expect(setTemporaryChatMock).not.toHaveBeenCalled()
  })

  it("clears character state when switching back to saved or temporary chat", () => {
    selectedCharacter = { id: "char-1", name: "Rin" }
    render(<Header />)

    fireEvent.click(screen.getByRole("button", { name: "New saved chat" }))
    fireEvent.click(screen.getByRole("button", { name: "Temporary chat" }))

    expect(setSelectedCharacterMock).toHaveBeenCalledTimes(2)
    expect(setSelectedCharacterMock).toHaveBeenCalledWith(null)
    expect(setTemporaryChatMock).toHaveBeenCalledWith(false)
    expect(setTemporaryChatMock).toHaveBeenCalledWith(true)
    expect(clearChatMock).toHaveBeenCalledTimes(2)
  })

  it("dispatches the global command palette event from the header search trigger", () => {
    const openListener = vi.fn()
    window.addEventListener("tldw:open-command-palette", openListener)

    try {
      render(<Header />)

      fireEvent.click(screen.getByRole("button", { name: "Open command palette" }))

      expect(openListener).toHaveBeenCalledWith(expect.any(CustomEvent))
    } finally {
      window.removeEventListener("tldw:open-command-palette", openListener)
    }
  })
})
