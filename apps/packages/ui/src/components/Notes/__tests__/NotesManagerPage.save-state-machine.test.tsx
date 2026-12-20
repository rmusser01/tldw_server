import React from "react"
import { Modal } from "antd"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import NotesManagerPage from "../NotesManagerPage"
import type { NotesLeaveGuardState } from "../hooks/useNotesEditorState"
import * as notesEditorState from "../hooks/useNotesEditorState"

// The Notes page on the save state machine (#3102: NS-01, NS-03, NS-N2,
// NS-05, NS-02, NS-06).

// Pin the notes authority scope like the other Notes stage suites, so the
// list and saves never depend on ambient connection state.
const titleTrial = vi.hoisted(() => ({ enabled: false }))
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, fallback: unknown) => [
    key === "ff_workspaceTitle" ? titleTrial.enabled : fallback, vi.fn()
  ]
}))

const notesConnectionConfig = {
  serverUrl: "https://notes.example.test",
  authMode: "multi-user" as const,
  accessToken: "test-access-token"
}

vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: () => ({
    config: notesConnectionConfig,
    loading: false,
    authorityLoading: false
  })
}))

vi.mock("@/services/tldw/TldwAuth", () => ({
  tldwAuth: {
    getCurrentUser: vi.fn(async () => ({ id: 1, is_active: true }))
  }
}))

vi.mock("@/components/Notes/hooks/useNotesGraphAuthorityScope", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/components/Notes/hooks/useNotesGraphAuthorityScope")>()
  return {
    ...actual,
    useNotesGraphAuthorityScope: () =>
      notesAuthority.principalId == null ? null :
        actual.createNotesGraphAuthorityScope(notesConnectionConfig.serverUrl, notesAuthority.principalId)
  }
})

const {
  mockBgRequest,
  mockMessageSuccess,
  mockMessageError,
  mockMessageWarning,
  mockMessageInfo,
  mockNavigate,
  mockConfirmDanger,
  mockGetSetting,
  mockClearSetting,
  notesAuthority,
  server
} = vi.hoisted(() => ({
  mockBgRequest: vi.fn(),
  mockMessageSuccess: vi.fn(),
  mockMessageError: vi.fn(),
  mockMessageWarning: vi.fn(),
  mockMessageInfo: vi.fn(),
  mockNavigate: vi.fn(),
  mockConfirmDanger: vi.fn(),
  mockGetSetting: vi.fn(),
  mockClearSetting: vi.fn(),
  notesAuthority: { principalId: 1 as number | null },
  server: {
    note: { id: 11, title: "Saved note", content: "Saved body", version: 1 },
    created: 0
  }
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValueOrOptions?: string | { defaultValue?: string }) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
      return key
    }
  })
}))

vi.mock("react-router-dom", () => ({
  useNavigate: () => mockNavigate
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: mockBgRequest
}))

vi.mock("@/hooks/useServerOnline", () => ({
  useServerOnline: () => true
}))

vi.mock("@/context/demo-mode", () => ({
  useDemoMode: () => ({ demoEnabled: false })
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: { hasNotes: true },
    loading: false
  })
}))

vi.mock("@/components/Common/confirm-danger", () => ({
  useConfirmDanger: () => mockConfirmDanger
}))

vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => ({
    success: mockMessageSuccess,
    error: mockMessageError,
    warning: mockMessageWarning,
    info: mockMessageInfo
  })
}))

vi.mock("@/services/note-keywords", () => ({
  getAllNoteKeywordStats: vi.fn(async () => []),
  searchNoteKeywords: vi.fn(async () => [])
}))

vi.mock("@/store/option", () => ({
  useStoreMessageOption: (selector: (state: Record<string, unknown>) => unknown) =>
    selector({
      setHistory: vi.fn(),
      setMessages: vi.fn(),
      setHistoryId: vi.fn(),
      setServerChatId: vi.fn(),
      setServerChatState: vi.fn(),
      setServerChatTopic: vi.fn(),
      setServerChatClusterId: vi.fn(),
      setServerChatSource: vi.fn(),
      setServerChatExternalRef: vi.fn()
    })
}))

vi.mock("@/services/settings/registry", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/services/settings/registry")>()
  return {
    ...actual,
    getSetting: mockGetSetting,
    clearSetting: mockClearSetting
  }
})

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: vi.fn(async () => undefined),
    getChat: vi.fn(async () => null),
    listChatMessages: vi.fn(async () => []),
    getCharacter: vi.fn(async () => null)
  }
}))

vi.mock("@/hooks/useCallerCapabilities", () => {
  const capabilities = { monitoringAlerts: "denied", userId: 1, refreshAfterForbidden: vi.fn(async () => undefined) }
  return { useCallerCapabilities: () => capabilities }
})

vi.mock("@/components/Notes/NotesListPanel", () => ({
  default: ({ onSelectNote }: { onSelectNote: (id: string) => void }) => (
    <button data-testid="notes-list-panel" onClick={() => onSelectNote("11")}>
      Open saved note
    </button>
  )
}))

type NoteBody = { title?: string; content?: string; auto_title?: boolean; [key: string]: unknown }
type RequestInit = { path?: string; method?: string; headers?: Record<string, string>; body?: NoteBody }

const EDITOR_PLACEHOLDER = "Write your note here... (Markdown supported)"

const requestsTo = (method: string, path: string) =>
  mockBgRequest.mock.calls
    .map(([request]) => request as RequestInit)
    .filter((request) => String(request.method || "GET").toUpperCase() === method && request.path === path)

const serverResponds = async (request: RequestInit) => {
  const path = String(request.path || "")
  const method = String(request.method || "GET").toUpperCase()
  if (path.startsWith("/api/v1/notes/?")) {
    return { items: [], pagination: { total_items: 0, total_pages: 1 } }
  }
  if (path === "/api/v1/notes/" && method === "POST") {
    server.created += 1
    const body = request.body || {}
    return {
      id: 50 + server.created,
      title: body.title || "Named by the server",
      content: body.content,
      version: 1,
      last_modified: "2026-10-03T12:00:00.000Z"
    }
  }
  if (/^\/api\/v1\/notes\/5\d$/.test(path) && method === "GET") {
    const created = requestsTo("POST", "/api/v1/notes/").at(-1)?.body || {}
    return {
      id: Number(path.split("/").at(-1)),
      title: created.title || "Named by the server",
      content: created.content,
      metadata: { keywords: [] },
      version: 1,
      last_modified: "2026-10-03T12:00:00.000Z"
    }
  }
  if (path === "/api/v1/notes/11" && method === "GET") {
    return { ...server.note, metadata: { keywords: [] }, last_modified: "2026-10-03T11:00:00.000Z" }
  }
  if (path === "/api/v1/notes/11" && method === "PUT") {
    if (Number(request.headers?.["expected-version"]) !== server.note.version) {
      throw { status: 409, message: "Version conflict (PUT /api/v1/notes/11)" }
    }
    server.note = {
      ...server.note,
      content: String(request.body?.content),
      version: server.note.version + 1
    }
    return { ...server.note, last_modified: "2026-10-03T12:30:00.000Z" }
  }
  return {}
}

const leaveGuard: { current: NotesLeaveGuardState | null } = { current: null }
const CaptureLeaveGuard: React.FC<NotesLeaveGuardState> = (props) => {
  leaveGuard.current = props
  return null
}

const renderPage = () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } }
  })
  return render(
    <QueryClientProvider client={queryClient}>
      <NotesManagerPage LeaveGuard={CaptureLeaveGuard} />
    </QueryClientProvider>
  )
}

const openSavedNote = async () => {
  fireEvent.click(screen.getByText("Open saved note"))
  await waitFor(() => expect(screen.getByPlaceholderText(EDITOR_PLACEHOLDER)).toHaveValue(server.note.content))
  await waitFor(() => expect(screen.getByTestId("notes-save-status")).toHaveAttribute("data-state", "saved"))
}

const type = (value: string) => {
  fireEvent.change(screen.getByPlaceholderText(EDITOR_PLACEHOLDER), { target: { value } })
}

// antd-heavy page: each interaction can take seconds on a loaded runner.
describe("NotesManagerPage save state machine", { timeout: 60_000 }, () => {
  beforeEach(() => {
    vi.clearAllMocks()
    titleTrial.enabled = false
    localStorage.clear()
    leaveGuard.current = null
    notesAuthority.principalId = 1
    server.note = { id: 11, title: "Saved note", content: "Saved body", version: 1 }
    server.created = 0
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockClearSetting.mockResolvedValue(undefined)
    mockBgRequest.mockImplementation(serverResponds)
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText: vi.fn(async () => undefined) }
    })
  })

  afterEach(() => {
    Reflect.deleteProperty(navigator, "clipboard")
  })

  it.each([
    { name: "initial authority arrives", previousPrincipal: null, nextPrincipal: 1 },
    { name: "verified account changes", previousPrincipal: 1, nextPrincipal: 2 },
  ])("retires the draft lock when $name without clearing a newer draft", async ({ previousPrincipal, nextPrincipal }) => {
    let release!: () => void
    const pendingDecision = new Promise<void>((resolve) => { release = resolve })
    const actualUseNotesEditorState = notesEditorState.useNotesEditorState
    vi.spyOn(notesEditorState, "useNotesEditorState").mockImplementation((deps) => {
      const editor = actualUseNotesEditorState(deps)
      return {
        ...editor,
        confirmDiscardIfDirty: async (...args) => {
          const decision = await editor.confirmDiscardIfDirty(...args)
          await pendingDecision
          return decision
        },
      }
    })
    notesAuthority.principalId = previousPrincipal
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const tree = () => <QueryClientProvider client={client}><NotesManagerPage LeaveGuard={CaptureLeaveGuard} /></QueryClientProvider>
    const view = render(tree())
    fireEvent.click(screen.getAllByRole("button", { name: "New note", exact: true })[0])
    view.rerender(tree())
    expect(screen.getByPlaceholderText("Title")).toBeDisabled()
    try {
      notesAuthority.principalId = nextPrincipal
      view.rerender(tree())
      expect(screen.getByPlaceholderText("Title")).toBeEnabled()
      fireEvent.change(screen.getByPlaceholderText("Title"), { target: { value: "New owner draft" } })
      type("Keep the new owner body")
      await act(async () => { release() })
      expect(screen.getByPlaceholderText("Title")).toHaveValue("New owner draft")
      expect(screen.getByPlaceholderText(EDITOR_PLACEHOLDER)).toHaveValue("Keep the new owner body")
      expect(requestsTo("POST", "/api/v1/notes/")).toHaveLength(0)
      expect(requestsTo("PUT", "/api/v1/notes/11")).toHaveLength(0)
    } finally {
      await act(async () => { release() })
      view.unmount()
      client.clear()
    }
  })

  it("focuses the existing note title from the workspace heading without a save", async () => {
    titleTrial.enabled = true
    renderPage()
    await openSavedNote()
    const heading = screen.getByRole("heading", { level: 2, name: "Saved note" })
    const edit = within(heading).getByRole("button", { name: "Saved note" })
    expect(edit).toHaveAccessibleDescription("Edit note title")
    fireEvent.click(edit)
    const field = screen.getByPlaceholderText("Title")
    expect(field).toHaveFocus()
    expect(screen.getByTestId("notes-save-status")).toHaveAttribute("data-state", "saved")
    fireEvent.change(field, { target: { value: "Updated heading" } })
    expect(edit).toHaveAccessibleName("Updated heading")
    expect(screen.getByTestId("notes-save-status")).toHaveAttribute("data-state", "dirty")
  })

  it.each(["new", "save-and-new"])("protects the prior note while %s waits for its save refresh", async (action) => {
    let release!: () => void
    const refresh = new Promise<void>((resolve) => { release = resolve })
    const createdNotes = new Map<number, Record<string, unknown>>()
    mockBgRequest.mockImplementation(async (request: RequestInit) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()
      if (method === "GET" && /^\/api\/v1\/notes\/5\d$/.test(path)) {
        const id = Number(path.split("/").at(-1))
        if (id === 51) await refresh
        return { ...createdNotes.get(id), metadata: { keywords: [] } }
      }
      const response = await serverResponds(request)
      if (method === "POST" && path === "/api/v1/notes/" && "id" in response) createdNotes.set(Number(response.id), response)
      return response
    })
    renderPage()
    fireEvent.change(screen.getByPlaceholderText("Title"), { target: { value: "Orchid note" } })
    type("Orchid body")
    fireEvent.click(screen.getByTestId(action === "new" ? "notes-save-button" : "notes-save-and-new-button"))
    await waitFor(() => expect(requestsTo("GET", "/api/v1/notes/51")).toHaveLength(1))
    if (action === "new") fireEvent.click(screen.getAllByRole("button", { name: "New note" })[0])
    try {
      expect(screen.getByPlaceholderText("Title")).toBeDisabled()
      expect(screen.getByPlaceholderText(EDITOR_PLACEHOLDER)).toHaveAttribute("readonly")
    } finally {
      await act(async () => { release() })
    }
    await waitFor(() => expect(screen.getByPlaceholderText("Title")).toHaveValue(""))
    expect(screen.getByPlaceholderText(EDITOR_PLACEHOLDER)).toHaveValue("")
    expect(screen.getByPlaceholderText("Title")).not.toBeDisabled()
    fireEvent.change(screen.getByPlaceholderText("Title"), { target: { value: "Harbor note" } })
    type("Harbor body")
    fireEvent.click(screen.getByTestId("notes-save-button"))
    await waitFor(() => expect(createdNotes.size).toBe(2))
    await waitFor(() => expect(screen.getByTestId("notes-save-status")).toHaveAttribute("data-state", "saved"))
    expect(createdNotes.get(51)).toMatchObject({ id: 51, title: "Orchid note", content: "Orchid body", version: 1 })
    expect(createdNotes.get(52)).toMatchObject({ id: 52, title: "Harbor note", content: "Harbor body", version: 1 })
    expect(requestsTo("PUT", "/api/v1/notes/51")).toHaveLength(0)
  })

  it("does not drain the next session draft when an old save refresh settles after logout", async () => {
    let release!: () => void
    const refresh = new Promise<void>((resolve) => { release = resolve })
    mockBgRequest.mockImplementation(async (request: RequestInit) => {
      if (request.method === "GET" && request.path === "/api/v1/notes/51") await refresh
      return serverResponds(request)
    })
    renderPage()
    fireEvent.change(screen.getByPlaceholderText("Title"), { target: { value: "Old session note" } })
    type("Old session body")
    fireEvent.click(screen.getByTestId("notes-save-button"))
    await waitFor(() => expect(requestsTo("GET", "/api/v1/notes/51")).toHaveLength(1))
    fireEvent.click(screen.getAllByRole("button", { name: "New note" })[0])
    try {
      expect(screen.getByPlaceholderText("Title")).toBeDisabled()
      act(() => window.dispatchEvent(new CustomEvent("tldw:auth-principal-changed", { detail: { kind: "logout" } })))
      expect(screen.getByPlaceholderText("Title")).not.toBeDisabled()
      fireEvent.change(screen.getByPlaceholderText("Title"), { target: { value: "Next session draft" } })
      type("Keep this next session body")
    } finally {
      await act(async () => { release() })
    }
    expect(requestsTo("POST", "/api/v1/notes/")).toHaveLength(1)
    expect(screen.getByPlaceholderText("Title")).toHaveValue("Next session draft")
    expect(screen.getByPlaceholderText(EDITOR_PLACEHOLDER)).toHaveValue("Keep this next session body")
    expect(leaveGuard.current?.when).toBe(true)
  })

  it.each([{ status: 409, choice: "Discard my changes" }, { status: 422, choice: "Try saving again" }])("retires a pending new-draft confirmation on logout without clearing or saving the next session draft ($choice)", async ({ status, choice }) => {
    let decision: Parameters<typeof Modal.confirm>[0] | undefined
    const confirm = vi.spyOn(Modal, "confirm").mockImplementation(options => {
      decision = options
      return { destroy: vi.fn(), update: vi.fn() }
    })
    mockBgRequest.mockImplementation(async (request: RequestInit) => {
      if (request.method === "PUT") throw { status, message: status === 409 ? "Version conflict" : "Invalid note" }
      return serverResponds(request)
    })
    try {
      renderPage()
      await openSavedNote()
      type("Old session edit")
      fireEvent.click(screen.getAllByRole("button", { name: "New note" })[0])
      await waitFor(() => expect(confirm).toHaveBeenCalledTimes(1))
      expect(decision?.okText).toBe(choice)
      act(() => window.dispatchEvent(new CustomEvent("tldw:auth-principal-changed", { detail: { kind: "logout" } })))
      expect(screen.getByPlaceholderText("Title")).not.toBeDisabled()
      fireEvent.change(screen.getByPlaceholderText("Title"), { target: { value: "Next session draft" } })
      type("Keep this next session body")
      await act(async () => { await decision?.onOk?.() })
      expect(screen.getByPlaceholderText("Title")).toHaveValue("Next session draft")
      expect(screen.getByPlaceholderText(EDITOR_PLACEHOLDER)).toHaveValue("Keep this next session body")
      expect(leaveGuard.current?.when).toBe(true)
      expect(requestsTo("POST", "/api/v1/notes/")).toHaveLength(0)
    } finally {
      await act(async () => { decision?.onCancel?.() })
      confirm.mockRestore()
    }
  })

  it("flushes an edit typed just before navigating away, then lets the navigation go (NS-01)", async () => {
    renderPage()
    await openSavedNote()
    expect(leaveGuard.current?.when).toBe(false)

    type("Typed one second before clicking Chat")
    expect(leaveGuard.current?.when).toBe(true)

    let leave = false
    await act(async () => {
      leave = (await leaveGuard.current?.onLeave()) ?? false
    })

    expect(leave).toBe(true)
    const [put] = requestsTo("PUT", "/api/v1/notes/11")
    expect(put.body?.content).toBe("Typed one second before clicking Chat")
    expect(put.headers?.["expected-version"]).toBe("1")
    expect(leaveGuard.current?.when).toBe(false)
  })

  it("guards a full page unload while edits are unsaved", async () => {
    renderPage()
    await openSavedNote()
    type("Not saved yet")

    const unload = new Event("beforeunload", { cancelable: true })
    window.dispatchEvent(unload)

    expect(unload.defaultPrevented).toBe(true)
  })

  it("says Saved only after the server acknowledges, and announces outcomes only (NS-06)", async () => {
    let acknowledge!: () => void
    mockBgRequest.mockImplementation(async (request: RequestInit) => {
      if (String(request.method).toUpperCase() === "PUT") {
        await new Promise<void>((resolve) => {
          acknowledge = resolve
        })
      }
      return serverResponds(request)
    })
    renderPage()
    await openSavedNote()

    type("An edit to save")
    const status = screen.getByTestId("notes-save-status")
    const announcement = screen.getByTestId("notes-save-status-announcement")
    expect(status).toHaveAttribute("data-state", "dirty")
    expect(screen.getByTestId("notes-editor-revision-meta")).not.toHaveTextContent("Stored on")
    expect(announcement).toBeEmptyDOMElement()
    expect(screen.queryByTestId("notes-save-feedback")).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("notes-save-button"))
    await waitFor(() => expect(status).toHaveAttribute("data-state", "saving"))
    expect(status).not.toHaveTextContent(/^Saved/)
    expect(screen.getByTestId("notes-editor-revision-meta")).not.toHaveTextContent("Stored on")
    expect(announcement).toBeEmptyDOMElement()
    expect(mockMessageSuccess).not.toHaveBeenCalled()

    await act(async () => {
      acknowledge()
    })
    await waitFor(() => expect(status).toHaveAttribute("data-state", "saved"))
    expect(status).toHaveTextContent(/^Saved/)
    expect(announcement).toBeEmptyDOMElement()
    expect(mockMessageSuccess).toHaveBeenCalledExactlyOnceWith("Note updated")
    expect(screen.getByTestId("notes-editor-revision-meta")).toHaveTextContent("Version 2")
    expect(screen.getByTestId("notes-editor-revision-meta")).toHaveTextContent("Stored on notes.example.test")
  })

  it("makes Save the primary action only while there are unsaved edits (NS-06)", async () => {
    renderPage()
    await openSavedNote()
    expect(screen.getByTestId("notes-save-button")).not.toHaveClass("ant-btn-primary")

    type("Now there is something to save")

    expect(screen.getByTestId("notes-save-button")).toHaveClass("ant-btn-primary")
  })

  it("turns a 409 into one conflict panel and resolves it with the server's latest version (NS-03)", async () => {
    renderPage()
    await openSavedNote()
    server.note = { ...server.note, content: "Their body", version: 2 }

    type("My body")
    fireEvent.click(screen.getByTestId("notes-save-button"))

    const panel = await screen.findByTestId("notes-save-issue")
    expect(panel).toHaveAttribute("data-kind", "conflict")
    expect(panel).toHaveTextContent(/changed in another tab or device/i)
    expect(panel).not.toHaveTextContent(/connection/i)
    expect(screen.getByTestId("notes-save-status")).toHaveAttribute("data-state", "conflict")
    expect(screen.getByTestId("notes-editor-revision-meta")).not.toHaveTextContent("Stored on")
    expect(screen.queryByTestId("notes-save-feedback")).not.toBeInTheDocument()
    expect(mockMessageError).not.toHaveBeenCalled()
    expect(screen.getAllByTestId("notes-save-issue")).toHaveLength(1)

    // Save again never resends the stale version.
    fireEvent.click(screen.getByTestId("notes-save-button"))
    await act(async () => {})
    expect(requestsTo("PUT", "/api/v1/notes/11")).toHaveLength(1)

    fireEvent.click(within(panel).getByTestId("notes-conflict-keep-mine"))

    await waitFor(() => expect(screen.getByTestId("notes-save-status")).toHaveAttribute("data-state", "saved"))
    const puts = requestsTo("PUT", "/api/v1/notes/11")
    expect(puts).toHaveLength(2)
    expect(puts[1].headers?.["expected-version"]).toBe("2")
    expect(server.note).toMatchObject({ content: "My body", version: 3 })
    expect(screen.queryByTestId("notes-save-issue")).not.toBeInTheDocument()
  })

  it("does not overwrite a server edit newer than the compared version", async () => {
    renderPage()
    await openSavedNote()
    server.note = { ...server.note, content: "Compared draft", version: 2 }
    type("Local draft")
    fireEvent.click(screen.getByTestId("notes-save-button"))
    fireEvent.click(await screen.findByTestId("notes-conflict-compare"))
    const dialog = await screen.findByTestId("notes-conflict-diff-modal")
    expect(await within(dialog).findByText("Compared draft")).toBeInTheDocument()
    server.note = { ...server.note, content: "Unseen edit", version: 3 }

    fireEvent.click(screen.getByTestId("notes-conflict-diff-keep-mine"))
    await waitFor(() => expect(requestsTo("PUT", "/api/v1/notes/11")).toHaveLength(2))
    expect(server.note.content).toBe("Unseen edit")
    expect(requestsTo("PUT", "/api/v1/notes/11")[1].headers?.["expected-version"]).toBe("2")
    await waitFor(() => expect(screen.getByTestId("notes-save-status")).toHaveAttribute("data-state", "conflict"))
    expect(screen.getByPlaceholderText(EDITOR_PLACEHOLDER)).toHaveValue("Local draft")
  })

  it("lets the user take their version after a conflict, copying the local text first", async () => {
    renderPage()
    await openSavedNote()
    server.note = { ...server.note, content: "Their body", version: 2 }
    type("My body")
    fireEvent.click(screen.getByTestId("notes-save-button"))
    const panel = await screen.findByTestId("notes-save-issue")

    fireEvent.click(within(panel).getByTestId("notes-conflict-take-theirs"))

    await waitFor(() => expect(screen.getByPlaceholderText(EDITOR_PLACEHOLDER)).toHaveValue("Their body"))
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith(expect.stringContaining("My body"))
    await waitFor(() => expect(screen.getByTestId("notes-save-status")).toHaveAttribute("data-state", "saved"))
    expect(screen.queryByTestId("notes-save-issue")).not.toBeInTheDocument()
  })

  it("copies my text from the conflict panel without leaving the conflict", async () => {
    renderPage()
    await openSavedNote()
    server.note = { ...server.note, content: "Their body", version: 2 }
    type("My body")
    fireEvent.click(screen.getByTestId("notes-save-button"))
    const panel = await screen.findByTestId("notes-save-issue")

    fireEvent.click(within(panel).getByTestId("notes-conflict-copy-mine"))

    await waitFor(() =>
      expect(navigator.clipboard.writeText).toHaveBeenCalledWith(expect.stringContaining("My body"))
    )
    expect(screen.getByTestId("notes-save-issue")).toHaveAttribute("data-kind", "conflict")
    expect(screen.getByPlaceholderText(EDITOR_PLACEHOLDER)).toHaveValue("My body")
  })

  it("lets the server name a note typed without a title (NS-02)", async () => {
    renderPage()
    type("First line names the note")

    fireEvent.click(screen.getByTestId("notes-save-button"))

    await waitFor(() => expect(requestsTo("POST", "/api/v1/notes/")).toHaveLength(1))
    const [post] = requestsTo("POST", "/api/v1/notes/")
    expect(post.body).toMatchObject({ auto_title: true })
    expect(post.body).not.toHaveProperty("title")
    await waitFor(() => expect(screen.getByPlaceholderText("Title")).toHaveValue("Named by the server"))
    expect(screen.queryByTestId("notes-save-issue")).not.toBeInTheDocument()
  })
})
