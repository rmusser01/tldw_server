import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import commonEn from "@/assets/locale/en/common.json"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import { Header } from "../Header"

const listConversationShareLinksMock = vi.fn()
const createConversationShareLinkMock = vi.fn()
const revokeConversationShareLinkMock = vi.fn()
const setHeaderShortcutsExpandedMock = vi.fn().mockResolvedValue(undefined)
const toggleDarkModeMock = vi.fn()
const setSelectedCharacterMock = vi.fn()
const navigateMock = vi.fn()
const shareScope = vi.hoisted(() => ({
  owner: { saving: false, controller: new AbortController() },
  requestScope: { config: { serverUrl: "http://chat.test", authMode: "multi-user" }, userId: "owner" },
  isCurrent: vi.fn(() => true)
}))
const mockT = vi.fn(
  (
    key: string,
    fallback?: string | { defaultValue?: string },
    values?: Record<string, unknown>
  ) => {
    if (key === "common:loading.title") return commonEn.loading.title
    const template = typeof fallback === "string" ? fallback : fallback?.defaultValue
    if (!template) return key
    if (!values) return template
    return Object.entries(values).reduce((acc, [name, value]) => {
      return acc.replaceAll(`{{${name}}}`, String(value))
    }, template)
  }
)

const messageOptionState = {
  clearChat: vi.fn(),
  historyId: "history-1",
  temporaryChat: false,
  setTemporaryChat: vi.fn(),
  serverChatId: "server-chat-1"
}

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: mockT
  })
}))

vi.mock("react-router-dom", () => ({
  useLocation: () => ({ pathname: "/chat" }),
  useNavigate: () => navigateMock
}))

vi.mock("antd", () => ({
  message: { error: vi.fn(), warning: vi.fn() },
  Tooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  Modal: ({ open, children }: { open: boolean; children: React.ReactNode }) =>
    open ? <div data-testid="share-modal">{children}</div> : null,
  Button: ({
    children,
    onClick,
    disabled,
    loading: _loading,
    danger: _danger,
    ...rest
  }: any) => (
    <button type="button" onClick={onClick} disabled={disabled} {...rest}>
      {children}
    </button>
  ),
  Input: ({ value, onChange, placeholder, readOnly, onFocus }: any) => (
    <input value={value} onChange={onChange} placeholder={placeholder} readOnly={readOnly} onFocus={onFocus} />
  ),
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
  useDarkMode: () => ({ mode: "dark", toggleDarkMode: toggleDarkModeMock })
}))

vi.mock("@/hooks/useSelectedCharacter", () => ({
  useSelectedCharacter: () => [null, setSelectedCharacterMock]
}))

vi.mock("~/hooks/useMessageOption", () => ({
  useMessageOption: () => messageOptionState
}))

vi.mock("@/hooks/useActiveChatTitle", () => ({
  useActiveChatTitle: () => ({ title: "Saved chat", owner: shareScope.owner, isCurrent: shareScope.isCurrent, ready: true, renameTitle: vi.fn() })
}))

vi.mock("@/hooks/useChatDraftOwner", () => ({
  useVerifiedChatOwner: () => ({ requestScope: shareScope.requestScope, isCurrent: shareScope.isCurrent })
}))

vi.mock("@/services/service-prompts", () => ({
  loadServicePromptSnapshot: async (_ids: string[], { signal }: { signal: AbortSignal }) => ({
    requestScope: shareScope.requestScope,
    scopeSignal: signal,
    release: vi.fn()
  })
}))

vi.mock("@/db", () => ({
  getTitleById: vi.fn().mockResolvedValue("Saved title"),
  updateHistory: vi.fn().mockResolvedValue(undefined)
}))

vi.mock("../ChatHeader", () => ({
  ChatHeader: ({
    onOpenShareModal,
    shareStatusLabel,
    shareButtonDisabled
  }: {
    onOpenShareModal?: () => void
    shareStatusLabel?: string | null
    shareButtonDisabled?: boolean
  }) => (
    <div>
      <button
        type="button"
        onClick={() => onOpenShareModal?.()}
        disabled={shareButtonDisabled}
      >
        Open share modal
      </button>
      <div data-testid="header-share-status">{shareStatusLabel || "none"}</div>
    </div>
  )
}))

vi.mock("@/components/Sidepanel/Chat/TtsClipsDrawer", () => ({
  TtsClipsDrawer: () => null
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    listConversationShareLinks: (...args: unknown[]) =>
      listConversationShareLinksMock(...args),
    createConversationShareLink: (...args: unknown[]) =>
      createConversationShareLinkMock(...args),
    revokeConversationShareLink: (...args: unknown[]) =>
      revokeConversationShareLinkMock(...args)
  }
}))

describe("Header share links integration", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    listConversationShareLinksMock.mockReset()
    createConversationShareLinkMock.mockReset()
    revokeConversationShareLinkMock.mockReset()
    shareScope.isCurrent.mockReset().mockReturnValue(true)
    messageOptionState.serverChatId = "server-chat-1"
    Object.defineProperty(navigator, "clipboard", {
      value: {
        writeText: vi.fn().mockResolvedValue(undefined)
      },
      configurable: true
    })
  })

  it("loads share links on modal open and publishes active share status to the header", async () => {
    listConversationShareLinksMock.mockResolvedValue({
      conversation_id: "server-chat-1",
      links: [
        {
          id: "active",
          permission: "view",
          created_at: "2026-02-20T10:00:00.000Z",
          expires_at: "2126-02-20T10:00:00.000Z",
          revoked_at: null,
          share_path: "/knowledge/shared/active"
        },
        {
          id: "expired",
          permission: "view",
          created_at: "2026-02-19T10:00:00.000Z",
          expires_at: "2000-02-20T10:00:00.000Z",
          revoked_at: null,
          share_path: "/knowledge/shared/expired"
        }
      ]
    })

    render(<Header />)

    fireEvent.click(screen.getByRole("button", { name: "Open share modal" }))

    await waitFor(() => {
      expect(listConversationShareLinksMock).toHaveBeenCalledWith("server-chat-1", expect.objectContaining({ requestScope: shareScope.requestScope }))
    })
    await waitFor(() => {
      expect(screen.getByTestId("header-share-status")).toHaveTextContent(
        "1 active link(s)"
      )
    })
  })

  it("keeps translated share actions, link statuses and recovery copy on the shared scale", async () => {
    listConversationShareLinksMock.mockResolvedValue({ conversation_id: "server-chat-1", links: [link] })
    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Open share modal" }))
    const modal = screen.getByTestId("chat-share-modal")
    const copy = await screen.findByTestId("chat-share-copy-confirmed-link")
    expect(modal).toHaveClass("[overflow-wrap:anywhere]")
    for (const button of modal.querySelectorAll("button")) {
      expect(button).toHaveClass("max-w-full", "!h-auto", "!whitespace-normal", "!rounded-lg", "!text-control", "[@media(pointer:coarse)]:min-h-11")
    }
    expect(copy).toHaveClass("min-h-7")
    expect(screen.getByTestId("chat-share-create-button")).toHaveClass("min-h-8")
    expect(screen.getByText("Share links").parentElement).toHaveClass("flex-wrap")
    expect(screen.getByText("Label").parentElement).toHaveClass("text-control")
    expect(screen.getByText("Active")).toHaveClass("text-caption")
    vi.mocked(navigator.clipboard.writeText).mockRejectedValueOnce(new Error("Denied"))
    fireEvent.click(copy)
    expect(await screen.findByRole("alert")).toHaveClass("text-control")
    expect(modal.querySelector(".text-xs")).toBeNull()
  })

  it("uses a scalar translation key while share links are loading", async () => {
    listConversationShareLinksMock.mockImplementation(
      () => new Promise(() => undefined)
    )

    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Open share modal" }))

    await waitFor(() => {
      expect(listConversationShareLinksMock).toHaveBeenCalledWith("server-chat-1", expect.objectContaining({ requestScope: shareScope.requestScope }))
    })
    await waitFor(() => {
      expect(screen.getByText(commonEn.loading.title)).toBeInTheDocument()
    })
    expect(mockT).toHaveBeenCalledWith("common:loading.title", "Loading...")
  })

  it("creates and revokes share links with ttl controls", async () => {
    let links: Array<Record<string, unknown>> = []
    listConversationShareLinksMock.mockImplementation(async () => ({
      conversation_id: "server-chat-1",
      links
    }))

    createConversationShareLinkMock.mockImplementation(async () => {
      links = [
        {
          id: "new-link",
          permission: "view",
          created_at: "2026-02-20T11:00:00.000Z",
          expires_at: "2126-02-20T11:00:00.000Z",
          revoked_at: null,
          share_path: "/knowledge/shared/new-link"
        }
      ]
      return {
        share_id: "new-link",
        permission: "view",
        created_at: "2026-02-20T11:00:00.000Z",
        expires_at: "2126-02-20T11:00:00.000Z",
        token: "token-new-link",
        share_path: "/knowledge/shared/new-link"
      }
    })
    revokeConversationShareLinkMock.mockImplementation(async () => {
      links = [
        {
          id: "new-link",
          permission: "view",
          created_at: "2026-02-20T11:00:00.000Z",
          expires_at: "2126-02-20T11:00:00.000Z",
          revoked_at: "2026-02-20T12:00:00.000Z",
          share_path: null
        }
      ]
      return {
        success: true,
        share_id: "new-link"
      }
    })

    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Open share modal" }))

    const ttlInput = screen.getByDisplayValue("24")
    fireEvent.change(ttlInput, { target: { value: "2" } })
    fireEvent.click(screen.getByTestId("chat-share-create-button"))

    await waitFor(() => {
      expect(createConversationShareLinkMock).toHaveBeenCalledWith(
        "server-chat-1",
        expect.objectContaining({
          permission: "view",
          ttl_seconds: 7200
        }),
        expect.objectContaining({ requestScope: shareScope.requestScope })
      )
    })

    await waitFor(() => {
      expect(screen.getByTestId("chat-share-revoke-new-link")).toBeInTheDocument()
    })

    const region = screen.getByTestId("live-announcer-polite")
    expect(screen.getByTestId("chat-share-modal")).toContainElement(region)
    await waitFor(() => expect(region.textContent).toBe("Share link created and copied to clipboard."))
    fireEvent.click(screen.getByTestId("chat-share-revoke-new-link"))

    await waitFor(() => {
      expect(revokeConversationShareLinkMock).toHaveBeenCalledWith(
        "server-chat-1",
        "new-link",
        expect.objectContaining({ requestScope: shareScope.requestScope })
      )
    })
    await waitFor(() => expect(Array.from(region.children, item => item.textContent)).toEqual([
      "Share link created and copied to clipboard.",
      "Share link revoked."
    ]))
  })

  const created = {
    share_id: "confirmed-link",
    permission: "view",
    created_at: "2026-02-20T11:00:00.000Z",
    expires_at: "2126-02-20T11:00:00.000Z",
    token: "test-link-token",
    share_path: "/knowledge/shared/confirmed-link"
  }
  const link = { ...created, id: created.share_id, revoked_at: null }

  it("identifies each action by label and distinguishes matching IDs without exposing link contents", async () => {
    listConversationShareLinksMock.mockResolvedValue({
      conversation_id: "server-chat-1",
      links: [
        { ...link, id: "aaaaaaaa-1", label: " Review " },
        { ...link, id: "aaaaaaaa-2", label: "Review", share_path: "/knowledge/shared/second" },
        { ...link, id: "bbbbbbbb-3", label: "   " },
        { ...link, id: "cccccccc-4", label: "Team", revoked_at: "2000-01-01T00:00:00Z" }
      ]
    })
    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Open share modal" }))
    await screen.findByTestId("chat-share-copy-aaaaaaaa-2")
    for (const name of ["Review · aaaaaaaa-1", "Review · aaaaaaaa-2", "bbbbbbbb", "Team · cccccccc"]) {
      expect(screen.getByText(name)).toBeVisible()
      expect(screen.getByRole("button", { name: "Copy " + name })).toBeInTheDocument()
      expect(screen.getByRole("button", { name: "Revoke " + name })).toBeInTheDocument()
    }
    expect(screen.getByRole("button", { name: "Revoke Team · cccccccc" })).toBeDisabled()
    fireEvent.click(screen.getByRole("button", { name: "Copy Review · aaaaaaaa-2" }))
    expect(await screen.findByRole("button", { name: "Copied Review · aaaaaaaa-2" })).toBeEnabled()
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith(window.location.origin + "/knowledge/shared/second")
    expect(screen.getByTestId("live-announcer-polite").textContent).toBe("Share link copied to clipboard.")
  })

  it("announces each completed copy only in the dialog that requested it", async () => {
    listConversationShareLinksMock.mockResolvedValue({ conversation_id: "server-chat-1", links: [link] })
    render(<Header />)
    const open = screen.getByRole("button", { name: "Open share modal" })
    fireEvent.click(open)
    const copy = await screen.findByTestId("chat-share-copy-confirmed-link")
    const region = screen.getByTestId("live-announcer-polite")
    for (const count of [1, 2]) {
      fireEvent.click(copy)
      await waitFor(() => expect(region.children).toHaveLength(count))
      expect(region.lastChild?.textContent).toBe("Share link copied to clipboard.")
    }
    let finish!: () => void
    vi.mocked(navigator.clipboard.writeText).mockReturnValueOnce(new Promise<void>(resolve => { finish = resolve }))
    fireEvent.click(copy)
    expect(region.children).toHaveLength(2)
    fireEvent.click(screen.getByRole("button", { name: "Close" }))
    fireEvent.click(open)
    await act(async () => finish())
    expect(screen.getByTestId("live-announcer-polite")).toBeEmptyDOMElement()
  })

  it("keeps the confirmed link available when clipboard access and refresh fail", async () => {
    let saved = false
    listConversationShareLinksMock.mockImplementation(async () => {
      if (saved) throw Object.assign(new Error("private refresh detail"), { status: 503 })
      return { conversation_id: "server-chat-1", links: [] }
    })
    createConversationShareLinkMock.mockImplementation(async () => {
      saved = true
      return created
    })
    vi.mocked(navigator.clipboard.writeText).mockRejectedValueOnce(new DOMException("Permission denied", "NotAllowedError"))

    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Open share modal" }))
    fireEvent.change(screen.getByRole("textbox", { name: "Label" }), { target: { value: " Planning " } })
    fireEvent.click(screen.getByTestId("chat-share-create-button"))

    expect(await screen.findByText("Share link created. Select the link below to copy it manually.")).toBeInTheDocument()
    expect(screen.getByRole("textbox", { name: "Share link to copy" })).toHaveValue(`${window.location.origin}${created.share_path}`)
    expect(screen.getByRole("button", { name: "Copy Planning · confirme" })).toBeEnabled()
    expect(screen.getByTestId("live-announcer-polite")).toBeEmptyDOMElement()
    expect(screen.queryByText("Unable to create a share link.")).not.toBeInTheDocument()
  })

  it("keeps a confirmed revoke visible when a refresh fails", async () => {
    let revoked = false
    listConversationShareLinksMock.mockImplementation(async () => {
      if (revoked) throw Object.assign(new Error("private refresh detail"), { status: 503 })
      return { conversation_id: "server-chat-1", links: [link] }
    })
    revokeConversationShareLinkMock.mockImplementation(async () => {
      revoked = true
      return { success: true, share_id: link.id }
    })

    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Open share modal" }))
    fireEvent.click(await screen.findByTestId("chat-share-revoke-confirmed-link"))

    expect(await screen.findByText("Revoked")).toBeInTheDocument()
    expect(screen.getByTestId("chat-share-copy-confirmed-link")).toBeDisabled()
    expect(await screen.findByText("Could not load share links. Try again.")).toBeInTheDocument()
  })

  it("offers shared recovery and an explicit retry for a refused list request", async () => {
    listConversationShareLinksMock.mockRejectedValue(Object.assign(new Error("private session detail"), { status: 401 }))
    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Open share modal" }))

    expect(await screen.findByText("Could not load share links. Sign in again or check your API key in Settings.")).toBeInTheDocument()
    expect(screen.queryByText("No share links yet for this conversation.")).not.toBeInTheDocument()
    listConversationShareLinksMock.mockResolvedValue({ conversation_id: "server-chat-1", links: [link] })
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    expect(await screen.findByTestId("chat-share-copy-confirmed-link")).toBeEnabled()
  })

  it("asks the user to check the list after an unconfirmed create", async () => {
    listConversationShareLinksMock.mockResolvedValue({ conversation_id: "server-chat-1", links: [] })
    createConversationShareLinkMock.mockRejectedValue(Object.assign(new Error("private timeout detail"), { status: 504 }))
    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Open share modal" }))
    fireEvent.click(screen.getByTestId("chat-share-create-button"))

    expect(await screen.findByText("Could not confirm that a share link was created. Refresh the share links and check what changed before trying again.")).toBeInTheDocument()
    expect(createConversationShareLinkMock).toHaveBeenCalledOnce()
  })

  it("retains the active link and explains the scope refusal on revoke", async () => {
    listConversationShareLinksMock.mockResolvedValue({ conversation_id: "server-chat-1", links: [link] })
    revokeConversationShareLinkMock.mockRejectedValue(createServicePromptScopeChangedError())
    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Open share modal" }))
    fireEvent.click(await screen.findByTestId("chat-share-revoke-confirmed-link"))

    expect(await screen.findByText("Could not confirm that the share link was revoked. The active server or account changed. Reopen the page and try again.")).toBeInTheDocument()
    expect(screen.getByTestId("chat-share-copy-confirmed-link")).toBeEnabled()
    expect(screen.getByTestId("live-announcer-polite")).toBeEmptyDOMElement()
    expect(revokeConversationShareLinkMock).toHaveBeenCalledOnce()
  })

  it("keeps the latest list when the first request finishes after opening the modal", async () => {
    let finish!: (value: { conversation_id: string; links: [] }) => void
    listConversationShareLinksMock
      .mockImplementationOnce(() => new Promise((resolve) => { finish = resolve }))
      .mockResolvedValue({ conversation_id: "server-chat-1", links: [link] })
    render(<Header />)
    await waitFor(() => expect(listConversationShareLinksMock).toHaveBeenCalledOnce())
    fireEvent.click(screen.getByRole("button", { name: "Open share modal" }))
    expect(await screen.findByTestId("chat-share-copy-confirmed-link")).toBeEnabled()

    await act(async () => finish({ conversation_id: "server-chat-1", links: [] }))
    expect(screen.getByTestId("chat-share-copy-confirmed-link")).toBeEnabled()
  })

  it("keeps a late created link out of the next chat and clipboard", async () => {
    let finish!: (value: typeof created) => void
    listConversationShareLinksMock.mockImplementation(async (id) => ({ conversation_id: id, links: [] }))
    createConversationShareLinkMock.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve }))
    const view = render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Open share modal" }))
    fireEvent.click(screen.getByTestId("chat-share-create-button"))
    await waitFor(() => expect(createConversationShareLinkMock).toHaveBeenCalled())
    messageOptionState.serverChatId = "server-chat-2"
    view.rerender(<Header />)
    await act(async () => finish(created))

    expect(screen.queryByTestId("chat-share-modal")).not.toBeInTheDocument()
    expect(navigator.clipboard.writeText).not.toHaveBeenCalled()
    expect(screen.queryByTestId("chat-share-copy-confirmed-link")).not.toBeInTheDocument()
  })

  it("does not copy a created link when the verified owner has retired", async () => {
    let finish!: (value: typeof created) => void
    listConversationShareLinksMock.mockResolvedValue({ conversation_id: "server-chat-1", links: [] })
    createConversationShareLinkMock.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve }))
    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Open share modal" }))
    fireEvent.click(screen.getByTestId("chat-share-create-button"))
    await waitFor(() => expect(createConversationShareLinkMock).toHaveBeenCalled())

    shareScope.isCurrent.mockReturnValue(false)
    await act(async () => finish(created))
    expect(navigator.clipboard.writeText).not.toHaveBeenCalled()
    expect(screen.queryByTestId("chat-share-copy-confirmed-link")).not.toBeInTheDocument()
  })

  it("shows read-only role scope and opens workflow automation shortcut", async () => {
    listConversationShareLinksMock.mockResolvedValue({
      conversation_id: "server-chat-1",
      links: []
    })

    render(<Header />)
    fireEvent.click(screen.getByRole("button", { name: "Open share modal" }))

    expect(screen.getByTestId("chat-share-role-scope")).toHaveTextContent(
      "Read-only viewer"
    )
    expect(screen.getByText("Read-only viewer")).toHaveClass("text-caption")
    expect(screen.getByTestId("chat-share-role-scope")).toHaveTextContent(
      "cannot send, edit, or delete"
    )

    fireEvent.click(screen.getByTestId("chat-share-open-workflows"))

    expect(navigateMock).toHaveBeenCalledWith(
      "/workflow-editor?source=chat-share&conversationId=server-chat-1"
    )
  })
})
