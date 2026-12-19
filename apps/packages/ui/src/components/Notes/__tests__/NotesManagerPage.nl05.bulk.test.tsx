import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer"
import NotesManagerPage from "../NotesManagerPage"

// NL-05 (#3101): bulk actions and Trash at scale.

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
      actual.createNotesGraphAuthorityScope(notesConnectionConfig.serverUrl, 1)
  }
})

const {
  mockBgRequest,
  mockMessageSuccess,
  mockMessageError,
  mockMessageWarning,
  mockMessageInfo,
  mockMessageOpen,
  mockNavigate,
  mockConfirmDanger,
  mockGetSetting,
  mockSetSetting,
  mockClearSetting,
  mockPromptBulkAddTags,
  mockShowUndoNotification
} = vi.hoisted(() => ({
  mockBgRequest: vi.fn(),
  mockMessageSuccess: vi.fn(),
  mockMessageError: vi.fn(),
  mockMessageWarning: vi.fn(),
  mockMessageInfo: vi.fn(),
  mockMessageOpen: vi.fn(),
  mockNavigate: vi.fn(),
  mockConfirmDanger: vi.fn(),
  mockGetSetting: vi.fn(),
  mockSetSetting: vi.fn(),
  mockClearSetting: vi.fn(),
  mockPromptBulkAddTags: vi.fn(),
  mockShowUndoNotification: vi.fn()
}))

vi.mock("@/components/Notes/NotesBulkAddTagsPrompt", () => ({
  promptBulkAddTags: mockPromptBulkAddTags
}))

vi.mock("@/hooks/useUndoNotification", () => ({
  useUndoNotification: () => ({ showUndoNotification: mockShowUndoNotification })
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValueOrOptions?: string | { defaultValue?: string; [key: string]: unknown }) => {
      const template =
        typeof defaultValueOrOptions === "string" ? defaultValueOrOptions : defaultValueOrOptions?.defaultValue
      if (!template) return key
      if (typeof defaultValueOrOptions !== "object") return template
      // Like i18next, a placeholder without a value stays as written.
      return template.replace(/\{\{(\w+)\}\}/g, (match, name: string) => String(defaultValueOrOptions[name] ?? match))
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
    info: mockMessageInfo,
    open: mockMessageOpen,
    destroy: vi.fn()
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
    setSetting: mockSetSetting,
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

vi.mock("@/components/Common/MarkdownPreview", () => ({
  MarkdownPreview: ({ content }: { content: string }) => (
    <div data-testid="markdown-preview-content">{content}</div>
  )
}))

type Request = { path?: string; method?: string; body?: Record<string, unknown> }
type Route = (request: Request, path: string, method: string) => unknown

const ACTIVE_NOTES = [
  { id: "n1", title: "Alpha", content: "a", version: 1 },
  { id: "n2", title: "Beta", content: "b", version: 1 },
  { id: "n3", title: "Gamma", content: "c", version: 1 }
]

/** Routes requests through `route` first; anything it leaves undefined gets a default. */
const serve = (route: Route = () => undefined) => {
  mockBgRequest.mockImplementation(async (request: Request) => {
    const path = String(request.path || "")
    const method = String(request.method || "GET").toUpperCase()
    const routed = await route(request, path, method)
    if (routed !== undefined) return routed
    if (path.startsWith("/api/v1/notes/?")) {
      return { items: ACTIVE_NOTES, pagination: { total: ACTIVE_NOTES.length } }
    }
    if (path === "/api/v1/admin/notes/title-settings") {
      return { llm_enabled: false, default_strategy: "heuristic", effective_strategy: "heuristic", strategies: ["heuristic"] }
    }
    const detail = path.match(/^\/api\/v1\/notes\/(n\d)$/)
    if (detail && method === "GET") {
      const note = ACTIVE_NOTES.find((row) => row.id === detail[1])
      return { ...note, keywords: [] }
    }
    return {}
  })
}

const deferred = <T = unknown,>() => {
  let resolve!: (value: T) => void
  let reject!: (error: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

const noteIdOf = (path: string) => path.match(/^\/api\/v1\/notes\/([^/?]+)/)?.[1] ?? ""

const callsTo = (method: string, id?: string) =>
  mockBgRequest.mock.calls.filter(([request]: [Request]) => {
    const path = String(request?.path || "")
    return String(request?.method || "GET").toUpperCase() === method && (id == null || noteIdOf(path) === id)
  })

const renderPage = () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } }
  })
  return render(
    <QueryClientProvider client={queryClient}>
      <LiveAnnouncer>
        <NotesManagerPage />
      </LiveAnnouncer>
    </QueryClientProvider>
  )
}

const selectRows = async (...ids: string[]) => {
  for (const id of ids) fireEvent.click(await screen.findByTestId(`notes-select-checkbox-${id}`))
  await waitFor(() => {
    expect(screen.getByTestId("notes-bulk-selected-count")).toHaveTextContent(`${ids.length} selected`)
  })
}

describe("NotesManagerPage NL-05 bulk runs", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockSetSetting.mockResolvedValue(undefined)
    mockClearSetting.mockResolvedValue(undefined)
  })

  it("shows n/N progress and disables the bar while a bulk delete runs", async () => {
    const pending: Record<string, ReturnType<typeof deferred>> = { n1: deferred(), n2: deferred() }
    serve((_request, path, method) => (method === "DELETE" ? pending[noteIdOf(path)].promise : undefined))
    renderPage()
    await selectRows("n1", "n2")

    fireEvent.click(screen.getByTestId("notes-bulk-delete"))

    const progress = await screen.findByTestId("notes-bulk-progress")
    expect(progress).toHaveTextContent("Moving to Trash 0/2")
    for (const testId of ["notes-bulk-export", "notes-bulk-assign-keywords", "notes-bulk-delete", "notes-bulk-clear-selection"]) {
      expect(screen.getByTestId(testId)).toBeDisabled()
    }
    // A second bulk action cannot start while this one runs.
    fireEvent.click(screen.getByTestId("notes-bulk-assign-keywords"))
    expect(mockPromptBulkAddTags).not.toHaveBeenCalled()

    pending.n1.resolve({})
    await waitFor(() => expect(screen.getByTestId("notes-bulk-progress")).toHaveTextContent("Moving to Trash 1/2"))
    pending.n2.resolve({})

    await waitFor(() => expect(screen.queryByTestId("notes-bulk-progress")).not.toBeInTheDocument())
    expect(await screen.findByTestId("notes-undo")).toHaveTextContent("Moved 2 notes to Trash.")
    expect(callsTo("DELETE")).toHaveLength(2)
  })

  it("announces the first selection and clearing it through the persistent polite region", async () => {
    serve()
    renderPage()
    const region = screen.getByTestId("live-announcer-polite")
    expect(region).toBeEmptyDOMElement()
    expect(screen.queryByTestId("notes-bulk-actions-bar")).not.toBeInTheDocument()

    await selectRows("n1")
    expect(within(region).getAllByText("1 selected")).toHaveLength(1)

    const clear = screen.getByTestId("notes-bulk-clear-selection")
    clear.focus()
    fireEvent.click(clear)
    expect(screen.getByTestId("notes-open-button-n1")).toHaveFocus()
    expect(screen.queryByTestId("notes-bulk-actions-bar")).not.toBeInTheDocument()
    expect(within(region).getByText("0 selected")).toBeInTheDocument()
    expect(screen.getByTestId("live-announcer-polite")).toBe(region)
  })

  it("does not repeat the selection announcement when a bulk run starts", async () => {
    const pending: Record<string, ReturnType<typeof deferred>> = { n1: deferred() }
    serve((_request, path, method) => (method === "DELETE" ? pending[noteIdOf(path)].promise : undefined))
    renderPage()
    await selectRows("n1")
    const bar = screen.getByTestId("notes-bulk-actions-bar")
    expect(bar).not.toHaveAttribute("aria-live")
    expect(screen.getByTestId("notes-bulk-selected-count").closest("[aria-live]")).toBeNull()

    fireEvent.click(screen.getByTestId("notes-bulk-delete"))
    const progress = await screen.findByTestId("notes-bulk-progress")
    expect(progress).toHaveAttribute("role", "status")
    expect(screen.getByTestId("notes-bulk-delete").closest("[aria-live]")).toBeNull()
    const region = screen.getByTestId("live-announcer-polite")
    expect(within(region).getAllByText("1 selected")).toHaveLength(1)
    pending.n1.resolve({})
    await waitFor(() => expect(screen.queryByTestId("notes-bulk-progress")).not.toBeInTheDocument())
  })

  it("lists the notes a bulk delete could not delete, and Retry deletes only those", async () => {
    let failBeta = true
    serve((_request, path, method) => {
      if (method !== "DELETE") return undefined
      if (noteIdOf(path) === "n2" && failBeta) {
        failBeta = false
        throw new Error("server unavailable")
      }
      return {}
    })
    renderPage()
    await selectRows("n1", "n2")
    fireEvent.click(screen.getByTestId("notes-bulk-delete"))

    const failures = await screen.findByTestId("notes-bulk-failures")
    expect(failures).toHaveTextContent("Moves to check (1)")
    expect(within(failures).queryByRole("status")).toBeNull()
    expect(mockMessageWarning).toHaveBeenCalledTimes(1)
    expect(mockMessageWarning).toHaveBeenCalledWith(
      "Could not confirm the move to Trash for 1 note. Check Notes and Trash before trying again."
    )
    expect(within(failures).getByText("Beta")).toBeInTheDocument()
    expect(failures).not.toHaveTextContent("Alpha")

    const retry = within(failures).getByTestId("notes-bulk-retry")
    retry.focus()
    fireEvent.click(retry)
    await waitFor(() => expect(screen.getByTestId("notes-undo-undo")).toHaveFocus())

    await waitFor(() => expect(callsTo("DELETE", "n2")).toHaveLength(2))
    await waitFor(() => expect(screen.queryByTestId("notes-bulk-failures")).not.toBeInTheDocument())
    expect(callsTo("DELETE", "n1")).toHaveLength(1)
    expect(mockConfirmDanger).not.toHaveBeenCalled()
  })

  it.each([
    ["Beta", "Untitled note"],
    ["  ", "Untitled note (1)"]
  ])("keeps internal IDs out of the warning and retry list alongside %j", async (otherTitle, label) => {
    mockPromptBulkAddTags.mockResolvedValue(["research"])
    serve((_request, path, method) => {
      if (path.startsWith("/api/v1/notes/?")) {
        return { items: [{ ...ACTIVE_NOTES[0], title: "" }, { ...ACTIVE_NOTES[1], title: otherTitle }], pagination: { total: 2 } }
      }
      if (method !== "PUT") return undefined
      if (noteIdOf(path) === "n1" && callsTo("PUT", "n1").length === 1) throw new Error("server unavailable")
      return { id: noteIdOf(path), version: 2, keywords: ["research"] }
    })
    renderPage()
    await selectRows("n1", "n2")
    fireEvent.click(screen.getByTestId("notes-bulk-assign-keywords"))
    const failures = await screen.findByTestId("notes-bulk-failures")
    expect(within(failures).getByText(label)).toBeInTheDocument()
    expect(mockMessageWarning).toHaveBeenCalledWith(expect.stringContaining('for "' + label + '"'))
    fireEvent.click(within(failures).getByTestId("notes-bulk-retry"))
    await waitFor(() => expect(screen.queryByTestId("notes-bulk-failures")).toBeNull())
    expect(callsTo("PUT", "n1")).toHaveLength(2)
    expect(callsTo("PUT", "n2")).toHaveLength(1)
  })

  it("retries failed tag additions with the same tags, without asking again", async () => {
    mockPromptBulkAddTags.mockResolvedValue(["research"])
    let failAlpha = true
    serve((_request, path, method) => {
      if (method !== "PUT") return undefined
      if (noteIdOf(path) === "n1" && failAlpha) {
        failAlpha = false
        throw new Error("server unavailable")
      }
      return { id: noteIdOf(path), version: 2, keywords: ["research"] }
    })
    renderPage()
    await selectRows("n1", "n2")
    fireEvent.click(screen.getByTestId("notes-bulk-assign-keywords"))

    const failures = await screen.findByTestId("notes-bulk-failures")
    expect(failures).toHaveTextContent("Tag changes to check (1)")
    expect(within(failures).queryByRole("status")).toBeNull()
    expect(mockMessageWarning).toHaveBeenCalledTimes(1)
    expect(mockMessageWarning).toHaveBeenCalledWith(
      'Could not confirm the tag changes for "Alpha". Refresh Notes and check the tags before trying again.'
    )
    expect(within(failures).getByText("Alpha")).toBeInTheDocument()

    fireEvent.click(within(failures).getByTestId("notes-bulk-retry"))

    await waitFor(() => expect(callsTo("PUT", "n1")).toHaveLength(2))
    await waitFor(() => expect(screen.queryByTestId("notes-bulk-failures")).not.toBeInTheDocument())
    expect(mockPromptBulkAddTags).toHaveBeenCalledTimes(1)
    const retried = callsTo("PUT", "n1")[1][0] as Request
    expect(retried.body?.keywords).toEqual(["research"])
  })

  it.each([
    ["DELETE", "notes-bulk-delete", "Could not confirm the move to Trash for 1 note."],
    ["PUT", "notes-bulk-assign-keywords", 'Could not confirm the tag changes for "Alpha".']
  ])("reports rate limits for %s without leaking the request", async (method, button, summary) => {
    mockPromptBulkAddTags.mockResolvedValue(["research"])
    serve((_request, _path, verb) => {
      if (verb === method) throw Object.assign(new Error("internal request"), { status: 429 })
    })
    renderPage()
    await selectRows("n1")
    fireEvent.click(screen.getByTestId(button))
    await screen.findByTestId("notes-bulk-retry")
    expect(mockMessageWarning).toHaveBeenCalledWith(summary + " Wait a moment and try again.")
  })

  it.each([
    ["DELETE", "notes-bulk-delete"],
    ["PUT", "notes-bulk-assign-keywords"]
  ])("prioritizes a server or account change over earlier %s failures", async (method, button) => {
    mockPromptBulkAddTags.mockResolvedValue(["research"])
    serve((_request, path, verb) => {
      if (verb !== method) return
      if (noteIdOf(path) === "n1") throw Object.assign(new Error("internal rate limit"), { status: 429 })
      throw { status: 412, details: { detail: { code: "request_config_scope_changed" } } }
    })
    renderPage()
    await selectRows("n1", "n2")
    fireEvent.click(screen.getByTestId(button))
    await screen.findByTestId("notes-bulk-retry")
    expect(mockMessageWarning).toHaveBeenCalledTimes(1)
    expect(mockMessageWarning).toHaveBeenCalledWith(expect.stringMatching(
      /The active server or account changed. Reopen the page and try again.$/
    ))
  })

  it.each([false, true])("returns focus to Retry unless the user moved away (%s)", async (moveAway) => {
    const pending = deferred()
    let attempts = 0
    serve((_request, _path, method) => {
      if (method !== "DELETE") return
      if (++attempts === 1) throw new Error("unavailable")
      return pending.promise
    })
    renderPage()
    await selectRows("n1")
    fireEvent.click(screen.getByTestId("notes-bulk-delete"))
    const retry = await screen.findByTestId("notes-bulk-retry")
    retry.focus()
    fireEvent.click(retry)
    await screen.findByTestId("notes-bulk-progress")
    const elsewhere = screen.getByTestId("notes-open-button-n2")
    if (moveAway) elsewhere.focus()
    pending.reject(new Error("unavailable"))
    const nextRetry = await screen.findByTestId("notes-bulk-retry")
    expect(moveAway ? elsewhere : nextRetry).toHaveFocus()
  })

  it("dismisses the failure list", async () => {
    serve((_request, path, method) => {
      if (method === "DELETE" && noteIdOf(path) === "n1") throw new Error("server unavailable")
      return undefined
    })
    renderPage()
    await selectRows("n1")
    fireEvent.click(screen.getByTestId("notes-bulk-delete"))
    const failures = await screen.findByTestId("notes-bulk-failures")
    const dismiss = within(failures).getByTestId("notes-bulk-dismiss-failures")
    dismiss.focus()
    fireEvent.click(dismiss)
    expect(screen.getByTestId("notes-open-button-n1")).toHaveFocus()
    await waitFor(() => expect(screen.queryByTestId("notes-bulk-failures")).not.toBeInTheDocument())
  })
})

/** Active notes that DELETE moves to a Trash the restore and lookup routes read. */
const serveDeletableLibrary = (options: { failRestoreOnce?: string; failDeleteOnce?: string } = {}) => {
  let active = ACTIVE_NOTES.slice()
  const trash: Array<(typeof ACTIVE_NOTES)[number] & { deleted: true }> = []
  let failRestore = options.failRestoreOnce
  let failDelete = options.failDeleteOnce
  serve((_request, path, method) => {
    if (path.startsWith("/api/v1/notes/?")) return { items: active, pagination: { total: active.length } }
    if (path.startsWith("/api/v1/notes/trash?")) return { items: trash, total: trash.length }
    const restore = path.match(/^\/api\/v1\/notes\/(n\d)\/restore\?expected_version=(\d+)$/)
    if (restore && method === "POST") {
      const [, id, version] = restore
      if (failRestore === id) {
        failRestore = undefined
        throw new Error("server unavailable")
      }
      const note = trash.find((row) => row.id === id)
      if (!note || String(note.version) !== version) throw Object.assign(new Error("Version conflict"), { status: 409 })
      trash.splice(trash.indexOf(note), 1)
      active = [...active, { ...note, version: note.version + 1 }]
      return { id, version: note.version + 1, deleted: false }
    }
    if (method === "DELETE") {
      const id = noteIdOf(path)
      if (failDelete === id) {
        failDelete = undefined
        throw new Error("server unavailable")
      }
      const note = active.find((row) => row.id === id)
      if (note) {
        active = active.filter((row) => row.id !== id)
        trash.push({ ...note, version: note.version + 1, deleted: true })
      }
      return {}
    }
    const detail = path.match(/^\/api\/v1\/notes\/(n\d)$/)
    if (detail && method === "GET") {
      const note = active.find((row) => row.id === detail[1])
      if (!note) throw Object.assign(new Error("Note not found"), { status: 404 })
      return { ...note, keywords: [] }
    }
    return undefined
  })
}

// NL-05 with XP-17 (#3101, decision 8): bulk Move to Trash happens at once and
// offers one inline Undo that puts every deleted note back.
describe("NotesManagerPage NL-05 bulk delete Undo", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockSetSetting.mockResolvedValue(undefined)
    mockClearSetting.mockResolvedValue(undefined)
  })

  it("moves the selected notes to Trash without asking, and Undo restores each one", async () => {
    serveDeletableLibrary()
    renderPage()
    await selectRows("n1", "n2")
    // The button says what it does now that it doesn't ask first.
    expect(screen.getByTestId("notes-bulk-delete")).toHaveTextContent("Move selected to Trash")

    fireEvent.click(screen.getByTestId("notes-bulk-delete"))

    const offer = await screen.findByTestId("notes-undo")
    await waitFor(() => expect(offer).toHaveTextContent("Moved 2 notes to Trash."))
    expect(mockConfirmDanger).not.toHaveBeenCalled()
    await waitFor(() => expect(screen.queryByTestId("notes-open-button-n1")).not.toBeInTheDocument())

    fireEvent.click(within(offer).getByRole("button", { name: "Undo" }))

    await waitFor(() =>
      expect(restoreCalls().sort()).toEqual([
        "/api/v1/notes/n1/restore?expected_version=2",
        "/api/v1/notes/n2/restore?expected_version=2"
      ])
    )
    await waitFor(() => expect(within(offer).queryByRole("button", { name: "Undo" })).not.toBeInTheDocument())
    expect(mockMessageSuccess).toHaveBeenCalledWith("Restored 2 notes")
    expect(await screen.findByTestId("notes-open-button-n1")).toBeInTheDocument()
    // The Trash list was read once for both versions, not once per note.
    expect(callsTo("GET").filter(([request]: [Request]) => String(request.path).startsWith("/api/v1/notes/trash?"))).toHaveLength(1)
  })

  it("adds the notes a Retry moves to Trash to the Undo offer already shown", async () => {
    serveDeletableLibrary({ failDeleteOnce: "n2" })
    renderPage()
    await selectRows("n1", "n2")
    fireEvent.click(screen.getByTestId("notes-bulk-delete"))
    const offer = await screen.findByTestId("notes-undo")
    await waitFor(() => expect(offer).toHaveTextContent("Moved 1 note to Trash."))

    fireEvent.click(within(await screen.findByTestId("notes-bulk-failures")).getByTestId("notes-bulk-retry"))

    await waitFor(() => expect(screen.getByTestId("notes-undo")).toHaveTextContent("Moved 2 notes to Trash."))
    fireEvent.click(within(screen.getByTestId("notes-undo")).getByRole("button", { name: "Undo" }))
    await waitFor(() =>
      expect(restoreCalls().map((path) => noteIdOf(path)).sort()).toEqual(["n1", "n2"])
    )
  })

  it("keeps recovery on Undo when no restore can be confirmed", async () => {
    serveDeletableLibrary({ failRestoreOnce: "n1" })
    renderPage()
    await selectRows("n1")
    fireEvent.click(screen.getByTestId("notes-bulk-delete"))
    const offer = await screen.findByTestId("notes-undo")
    fireEvent.click(within(offer).getByRole("button", { name: "Undo" }))
    await waitFor(() => expect(within(offer).getByRole("status")).toHaveTextContent(
      "Could not confirm whether the note was restored. Refresh Trash and check which notes remain before trying again."
    ))
    expect(mockMessageWarning).not.toHaveBeenCalled()
    expect(mockMessageSuccess).not.toHaveBeenCalled()
    fireEvent.click(screen.getByTestId("notes-bulk-retry"))
    await waitFor(() => expect(mockMessageSuccess).toHaveBeenCalledWith("Restored 1 note"))
    expect(screen.queryByTestId("notes-undo-undo")).not.toBeInTheDocument()
    await waitFor(() => expect(screen.queryByTestId("notes-bulk-failures")).not.toBeInTheDocument())
  })

  it("lists the notes Undo could not restore, and Retry restores only those", async () => {
    serveDeletableLibrary({ failRestoreOnce: "n2" })
    renderPage()
    await selectRows("n1", "n2")
    fireEvent.click(screen.getByTestId("notes-bulk-delete"))
    const offer = await screen.findByTestId("notes-undo")
    await waitFor(() => expect(offer).toHaveTextContent("Moved 2 notes to Trash."))

    fireEvent.click(within(offer).getByRole("button", { name: "Undo" }))

    const failures = await screen.findByTestId("notes-bulk-failures")
    expect(failures).toHaveTextContent("Restores to check (1)")
    expect(within(failures).queryByRole("status")).toBeNull()
    expect(mockMessageWarning).toHaveBeenCalledTimes(1)
    expect(mockMessageWarning).toHaveBeenCalledWith("Confirmed 1 of 2 restores. Refresh Trash and check which notes remain before trying again.")
    expect(mockMessageSuccess).not.toHaveBeenCalled()
    await waitFor(() => expect(within(offer).getByRole("status")).toBeEmptyDOMElement())
    expect(within(failures).getByText("Beta")).toBeInTheDocument()

    fireEvent.click(within(failures).getByTestId("notes-bulk-retry"))

    await waitFor(() => expect(restoreCalls().filter((path) => path.includes("/n2/"))).toHaveLength(2))
    await waitFor(() => expect(screen.queryByTestId("notes-bulk-failures")).not.toBeInTheDocument())
    expect(restoreCalls().filter((path) => path.includes("/n1/"))).toHaveLength(1)
  })
})

const listParams = (path: string) => new URLSearchParams(path.split("?")[1] ?? "")

/** A library bigger than the visible page: the list shows 3 rows, gathers read pages of 100. */
const serveLibrary = (library: Array<{ id: string; title: string; content: string; version: number }>) =>
  serve((_request, path, method) => {
    if (method === "GET" && path.startsWith("/api/v1/notes/?")) {
      const params = listParams(path)
      const limit = Number(params.get("limit"))
      const offset = Number(params.get("offset"))
      const rows = limit >= 100 ? library.slice(offset, offset + limit) : library.slice(0, 3)
      return { items: rows, pagination: { total: library.length } }
    }
    if (method === "DELETE") return {}
    return undefined
  })

const gatherRequests = () =>
  mockBgRequest.mock.calls.filter(([request]: [Request]) => {
    const path = String(request?.path || "")
    return path.startsWith("/api/v1/notes/?") && listParams(path).get("limit") === "100"
  })

const makeLibrary = (size: number) =>
  Array.from({ length: size }, (_, index) => ({ id: `m${index + 1}`, title: `Match ${index + 1}`, content: "x", version: 1 }))

describe("NotesManagerPage NL-05 select all", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockSetSetting.mockResolvedValue(undefined)
    mockClearSetting.mockResolvedValue(undefined)
  })

  it("selects every row on the page from the header checkbox, and clears them again", async () => {
    serve()
    renderPage()
    const selectAll = await screen.findByTestId("notes-select-all-page")
    await screen.findByTestId("notes-select-checkbox-n3")

    fireEvent.click(selectAll)
    await waitFor(() => expect(screen.getByTestId("notes-bulk-selected-count")).toHaveTextContent("3 selected"))
    for (const id of ["n1", "n2", "n3"]) expect(screen.getByTestId(`notes-select-checkbox-${id}`)).toBeChecked()
    expect(selectAll).toBeChecked()

    fireEvent.click(selectAll)
    await waitFor(() => expect(screen.queryByTestId("notes-bulk-actions-bar")).not.toBeInTheDocument())
  })

  it("selects all matching notes beyond the page and runs the bulk action on every one", async () => {
    serveLibrary(makeLibrary(5))
    renderPage()
    await screen.findByTestId("notes-select-checkbox-m3")
    fireEvent.click(screen.getByTestId("notes-select-all-page"))

    const selectMatching = await screen.findByTestId("notes-bulk-select-all-matching")
    expect(selectMatching).toHaveTextContent("Select all 5 matching")
    fireEvent.click(selectMatching)

    await waitFor(() => expect(screen.getByTestId("notes-bulk-selected-count")).toHaveTextContent("5 selected"))
    const matchingSummary = "All 5 matching notes are selected."
    expect(screen.getByTestId("notes-bulk-matching-status")).toHaveTextContent(matchingSummary)
    const region = within(screen.getByTestId("live-announcer-polite"))
    expect(region.getAllByText(matchingSummary)).toHaveLength(1)
    expect(region.queryByText("5 selected")).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("notes-bulk-delete"))
    await waitFor(() => expect(callsTo("DELETE")).toHaveLength(5))
    expect(await screen.findByTestId("notes-undo")).toHaveTextContent("Moved 5 notes to Trash.")
    expect(mockConfirmDanger).not.toHaveBeenCalled()
  })

  it.each([
    [Object.assign(new Error("private selection error"), { status: 429 }), "Wait a moment and try again."],
    [{ status: 412, details: { detail: { code: "request_config_scope_changed" } } }, "The active server or account changed. Reopen the page and try again."],
    [new Error("private selection error"), "Try again."]
  ] as const)("keeps page selection and explains a failed gather (%s)", async (error, recovery) => {
    const library = makeLibrary(5)
    serve((_request, path, method) => {
      if (method !== "GET" || !path.startsWith("/api/v1/notes/?")) return undefined
      if (listParams(path).get("limit") === "100") throw error
      return { items: library.slice(0, 3), pagination: { total: library.length } }
    })
    renderPage()
    await screen.findByTestId("notes-select-checkbox-m3")
    fireEvent.click(screen.getByTestId("notes-select-all-page"))
    fireEvent.click(await screen.findByTestId("notes-bulk-select-all-matching"))
    await waitFor(() => expect(mockMessageError).toHaveBeenCalledExactlyOnceWith(
      "Could not select all matching notes. " + recovery
    ))
    expect(screen.getByTestId("notes-bulk-selected-count")).toHaveTextContent("3 selected")
    expect(screen.getByTestId("notes-bulk-select-all-matching")).toBeEnabled()
  })

  it("goes back to the page selection when a row is unchecked after Select all matching", async () => {
    serveLibrary(makeLibrary(5))
    renderPage()
    await screen.findByTestId("notes-select-checkbox-m3")
    fireEvent.click(screen.getByTestId("notes-select-all-page"))
    fireEvent.click(await screen.findByTestId("notes-bulk-select-all-matching"))
    await waitFor(() => expect(screen.getByTestId("notes-bulk-selected-count")).toHaveTextContent("5 selected"))

    fireEvent.click(screen.getByTestId("notes-select-checkbox-m1"))

    await waitFor(() => expect(screen.getByTestId("notes-bulk-selected-count")).toHaveTextContent("2 selected"))
    expect(screen.queryByTestId("notes-bulk-matching-status")).not.toBeInTheDocument()
  })

  it("does not bring an all-matching selection back after Notes -> Trash -> Notes", async () => {
    serveLibrary(makeLibrary(5))
    renderPage()
    await screen.findByTestId("notes-select-checkbox-m3")
    fireEvent.click(screen.getByTestId("notes-select-all-page"))
    fireEvent.click(await screen.findByTestId("notes-bulk-select-all-matching"))
    await waitFor(() => expect(screen.getByTestId("notes-bulk-selected-count")).toHaveTextContent("5 selected"))

    fireEvent.click(screen.getByTestId("notes-mode-trash"))
    await waitFor(() => expect(screen.getByTestId("notes-mode-trash")).toBeChecked())
    fireEvent.click(screen.getByTestId("notes-mode-active"))
    await screen.findByTestId("notes-select-checkbox-m3")

    expect(screen.queryByTestId("notes-bulk-actions-bar")).not.toBeInTheDocument()
    expect(screen.getByTestId("notes-select-checkbox-m1")).not.toBeChecked()
  })

  it("abandons a running Select all matching when a row is toggled, and locks the actions meanwhile", async () => {
    const gather = deferred()
    const library = makeLibrary(5)
    serve((_request, path, method) => {
      if (method === "GET" && path.startsWith("/api/v1/notes/?")) {
        if (listParams(path).get("limit") === "100") return gather.promise
        return { items: library.slice(0, 3), pagination: { total: library.length } }
      }
      return undefined
    })
    renderPage()
    await screen.findByTestId("notes-select-checkbox-m3")
    fireEvent.click(screen.getByTestId("notes-select-all-page"))
    fireEvent.click(await screen.findByTestId("notes-bulk-select-all-matching"))
    await waitFor(() => expect(gatherRequests()).toHaveLength(1))
    for (const testId of ["notes-bulk-export", "notes-bulk-assign-keywords", "notes-bulk-delete"]) {
      expect(screen.getByTestId(testId)).toBeDisabled()
    }

    fireEvent.click(screen.getByTestId("notes-select-checkbox-m1"))
    gather.resolve({ items: library, pagination: { total: library.length } })

    await waitFor(() => expect(screen.getByTestId("notes-bulk-selected-count")).toHaveTextContent("2 selected"))
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(screen.getByTestId("notes-bulk-selected-count")).toHaveTextContent("2 selected")
    expect(screen.queryByTestId("notes-bulk-matching-status")).not.toBeInTheDocument()
    expect(screen.getByTestId("notes-bulk-delete")).not.toBeDisabled()
  })

  it("gathers the library oldest first, so notes edited meanwhile are not skipped", async () => {
    serveLibrary(makeLibrary(5))
    renderPage()
    await screen.findByTestId("notes-select-checkbox-m3")
    fireEvent.click(screen.getByTestId("notes-select-all-page"))
    fireEvent.click(await screen.findByTestId("notes-bulk-select-all-matching"))
    await waitFor(() => expect(screen.getByTestId("notes-bulk-selected-count")).toHaveTextContent("5 selected"))

    const params = listParams(String((gatherRequests()[0][0] as Request).path))
    expect(params.get("sort_by")).toBe("created_at")
    expect(params.get("sort_order")).toBe("asc")
  })

  it("caps Select all matching at the first 1000 notes", async () => {
    serveLibrary(makeLibrary(1500))
    renderPage()
    await screen.findByTestId("notes-select-checkbox-m3")
    fireEvent.click(screen.getByTestId("notes-select-all-page"))

    const selectMatching = await screen.findByTestId("notes-bulk-select-all-matching")
    expect(selectMatching).toHaveTextContent("Select the first 1000 matching")
    fireEvent.click(selectMatching)

    await waitFor(() => expect(screen.getByTestId("notes-bulk-selected-count")).toHaveTextContent("1000 selected"))
    const matchingSummary = "The first 1000 of 1500 matching notes are selected."
    expect(screen.getByTestId("notes-bulk-matching-status")).toHaveTextContent(matchingSummary)
    expect(within(screen.getByTestId("live-announcer-polite")).getAllByText(matchingSummary)).toHaveLength(1)
    expect(gatherRequests()).toHaveLength(10)
  })
})

const TRASH_NOTES = [
  { id: "t1", title: "Old idea", content: "o", version: 3, deleted: true },
  { id: "t2", title: "Draft plan", content: "d", version: 5, deleted: true },
  { id: "t3", title: "Scratch", content: "s", version: 2, deleted: true }
]

const restoreCalls = () =>
  mockBgRequest.mock.calls
    .map(([request]: [Request]) => request)
    .filter((request) => String(request?.method || "").toUpperCase() === "POST" && String(request?.path || "").includes("/restore"))
    .map((request) => String(request.path))

const serveTrash = (
  onRestore: (id: string) => unknown = (id) => ({ id, version: 9, deleted: false }),
  options: { trash?: typeof TRASH_NOTES; activeDetail?: (id: string) => unknown } = {}
) => {
  let trash = options.trash ?? TRASH_NOTES.slice()
  serve((_request, path, method) => {
    if (path.startsWith("/api/v1/notes/trash?")) {
      const text = (listParams(path).get("query") || "").toLowerCase()
      const rows = text ? trash.filter((note) => `${note.title} ${note.content}`.toLowerCase().includes(text)) : trash
      return { items: rows, total: rows.length }
    }
    const restore = path.match(/^\/api\/v1\/notes\/(t\d)\/restore\?expected_version=(\d+)$/)
    if (restore && method === "POST") {
      const result = onRestore(restore[1])
      trash = trash.filter((note) => note.id !== restore[1])
      return result
    }
    const detail = path.match(/^\/api\/v1\/notes\/(t\d)$/)
    if (detail && method === "GET" && options.activeDetail) return options.activeDetail(detail[1])
    if (detail && method === "GET") {
      // GET reads active notes only: a note still in Trash is not found.
      if (trash.some((row) => row.id === detail[1])) {
        throw Object.assign(new Error("Note not found"), { status: 404 })
      }
      const note = TRASH_NOTES.find((row) => row.id === detail[1])
      return { ...note, version: 9, deleted: false, keywords: [] }
    }
    return undefined
  })
}

const openTrash = async () => {
  fireEvent.click(await screen.findByTestId("notes-mode-trash"))
  await screen.findByTestId("notes-trash-row-t1")
}

describe("NotesManagerPage NL-05 Trash", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockSetSetting.mockResolvedValue(undefined)
    mockClearSetting.mockResolvedValue(undefined)
  })

  it("identifies both actions by the full title even when the row is shortened", async () => {
    const title = "Long note ".repeat(10) + "final"
    serveTrash(undefined, { trash: TRASH_NOTES.map(note => note.id === "t2" ? { ...note, title } : note) })
    renderPage()
    await openTrash()
    for (const [id, action] of [["restore", "Restore"], ["trash-purge", "Delete permanently"]]) {
      const button = screen.getByTestId("notes-" + id + "-t2")
      expect(button).toHaveAccessibleName(action + " " + title)
      expect(button).toHaveClass("!text-control", "min-h-7", "[@media(pointer:coarse)]:min-h-11", "!whitespace-normal")
    }
  })

  it.each([
    ["t1", "t2"], ["t2", "t3"], ["t3", "t2"]
  ])("moves keyboard focus from restored %s to the selection checkbox for %s", async (id, neighbor) => {
    serveTrash()
    renderPage()
    await openTrash()
    const restore = screen.getByTestId("notes-restore-" + id)
    restore.focus()
    fireEvent.click(restore)
    await waitFor(() => expect(restore).not.toBeInTheDocument())
    expect(screen.getByTestId("notes-select-checkbox-" + neighbor)).toHaveFocus()
  })

  it("leaves focus at the user's new position when a delayed restore completes", async () => {
    const pending = deferred()
    serveTrash(() => pending.promise)
    renderPage()
    await openTrash()
    const restore = screen.getByTestId("notes-restore-t1")
    restore.focus()
    fireEvent.click(restore)
    const elsewhere = screen.getByTestId("notes-select-checkbox-t3")
    elsewhere.focus()
    pending.resolve({ id: "t1", version: 9, deleted: false })
    await waitFor(() => expect(restore).not.toBeInTheDocument())
    expect(elsewhere).toHaveFocus()
  })

  it("returns focus to the list region after the last Trash row leaves", async () => {
    serveTrash(undefined, { trash: TRASH_NOTES.slice(0, 1) })
    renderPage()
    await openTrash()
    const restore = screen.getByTestId("notes-restore-t1")
    restore.focus()
    fireEvent.click(restore)
    await waitFor(() => expect(restore).not.toBeInTheDocument())
    expect(screen.getByTestId("notes-list-region")).toHaveFocus()
  })

  it("stays in Trash after a restore and offers Open note in the toast", async () => {
    serveTrash()
    renderPage()
    await openTrash()

    fireEvent.click(screen.getByTestId("notes-restore-t1"))

    await waitFor(() => expect(mockMessageOpen).toHaveBeenCalled())
    expect(restoreCalls()).toEqual(["/api/v1/notes/t1/restore?expected_version=3"])
    await waitFor(() => expect(screen.queryByTestId("notes-trash-row-t1")).not.toBeInTheDocument())
    expect(screen.getByTestId("notes-mode-trash")).toBeChecked()
    expect(screen.getByTestId("notes-trash-row-t2")).toBeInTheDocument()
    expect(callsTo("GET", "t1")).toHaveLength(0)

    const toast = render(<>{mockMessageOpen.mock.calls[0][0].content}</>)
    expect(toast.container).toHaveTextContent("Note restored")
    fireEvent.click(within(toast.container).getByTestId("notes-restored-open-note"))

    await waitFor(() => expect(screen.getByTestId("notes-mode-trash")).not.toBeChecked())
    await waitFor(() => expect(callsTo("GET", "t1").length).toBeGreaterThan(0))
  })

  it("shows one restore toast at a time when notes are restored one by one", async () => {
    serveTrash()
    renderPage()
    await openTrash()
    fireEvent.click(screen.getByTestId("notes-restore-t1"))
    await waitFor(() => expect(mockMessageOpen).toHaveBeenCalledTimes(1))
    fireEvent.click(await screen.findByTestId("notes-restore-t2"))
    await waitFor(() => expect(mockMessageOpen).toHaveBeenCalledTimes(2))
    const keys = mockMessageOpen.mock.calls.map(([config]) => config.key)
    expect(keys[0]).toBe(keys[1])
  })

  it("selects Trash notes with checkboxes and restores them together", async () => {
    serveTrash()
    renderPage()
    await openTrash()

    fireEvent.click(screen.getByTestId("notes-select-checkbox-t1"))
    fireEvent.click(screen.getByTestId("notes-select-checkbox-t2"))
    await waitFor(() => expect(screen.getByTestId("notes-bulk-selected-count")).toHaveTextContent("2 selected"))
    expect(screen.queryByTestId("notes-bulk-delete")).not.toBeInTheDocument()
    expect(screen.queryByTestId("notes-bulk-export")).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("notes-bulk-restore"))

    await waitFor(() => expect(mockMessageSuccess).toHaveBeenCalledWith("Restored 2 notes"))
    expect(restoreCalls()).toEqual([
      "/api/v1/notes/t1/restore?expected_version=3",
      "/api/v1/notes/t2/restore?expected_version=5"
    ])
    expect(screen.getByTestId("notes-mode-trash")).toBeChecked()
    await waitFor(() => expect(screen.queryByTestId("notes-trash-row-t1")).not.toBeInTheDocument())
    expect(screen.getByTestId("notes-trash-row-t3")).toBeInTheDocument()
  })

  it("selects every Trash note on the page from the header checkbox", async () => {
    serveTrash()
    renderPage()
    await openTrash()
    fireEvent.click(screen.getByTestId("notes-select-all-page"))
    await waitFor(() => expect(screen.getByTestId("notes-bulk-selected-count")).toHaveTextContent("3 selected"))
    expect(screen.getByTestId("notes-bulk-restore")).toBeInTheDocument()
  })

  it("lists notes that could not be restored and retries only those", async () => {
    let failDraft = true
    serveTrash((id) => {
      if (id === "t2" && failDraft) {
        failDraft = false
        throw new Error("server unavailable")
      }
      return { id, version: 9, deleted: false }
    })
    renderPage()
    await openTrash()
    fireEvent.click(screen.getByTestId("notes-select-checkbox-t1"))
    fireEvent.click(screen.getByTestId("notes-select-checkbox-t2"))
    fireEvent.click(await screen.findByTestId("notes-bulk-restore"))

    const failures = await screen.findByTestId("notes-bulk-failures")
    expect(failures).toHaveTextContent("Restores to check (1)")
    expect(within(failures).queryByRole("status")).toBeNull()
    expect(mockMessageWarning).toHaveBeenCalledTimes(1)
    expect(mockMessageWarning).toHaveBeenCalledWith("Confirmed 1 of 2 restores. Refresh Trash and check which notes remain before trying again.")
    expect(mockMessageSuccess).not.toHaveBeenCalled()
    expect(within(failures).getByText("Draft plan")).toBeInTheDocument()

    const retry = within(failures).getByTestId("notes-bulk-retry")
    retry.focus()
    fireEvent.click(retry)
    await waitFor(() =>
      expect(restoreCalls().filter((path) => path.includes("/t2/"))).toEqual([
        "/api/v1/notes/t2/restore?expected_version=5",
        "/api/v1/notes/t2/restore?expected_version=5"
      ])
    )
    await waitFor(() => expect(screen.queryByTestId("notes-bulk-failures")).not.toBeInTheDocument())
    await waitFor(() => expect(document.getElementById("notes-list-region")).toHaveFocus())
  })

  it("searches Trash on the server, and shows a no-results state with Clear", async () => {
    serveTrash()
    renderPage()
    await openTrash()

    const search = screen.getByTestId("notes-trash-search")
    fireEvent.change(search, { target: { value: "draft" } })
    fireEvent.keyDown(search, { key: "Enter", code: "Enter", keyCode: 13 })

    await waitFor(() => {
      expect(screen.queryByTestId("notes-trash-row-t1")).not.toBeInTheDocument()
      expect(screen.getByTestId("notes-trash-row-t2")).toBeInTheDocument()
    })
    const searched = mockBgRequest.mock.calls
      .map(([request]: [Request]) => String(request?.path || ""))
      .filter((path) => path.startsWith("/api/v1/notes/trash?") && listParams(path).get("query") === "draft")
    expect(searched.length).toBeGreaterThan(0)

    fireEvent.change(search, { target: { value: "zzz" } })
    fireEvent.keyDown(search, { key: "Enter", code: "Enter", keyCode: 13 })
    const empty = await screen.findByTestId("notes-list-no-results-state")
    expect(empty).toHaveTextContent('No notes match "zzz".')

    fireEvent.click(within(empty).getByRole("button", { name: /Clear search/ }))
    expect(await screen.findByTestId("notes-trash-row-t1")).toBeInTheDocument()
    expect(screen.getByTestId("notes-trash-search")).toHaveValue("")
  })

  it("reports the restored fraction after cancellation and leaves unattempted notes selected", async () => {
    const pending = deferred()
    serveTrash(() => pending.promise)
    renderPage()
    await openTrash()
    await selectRows("t1", "t2")
    fireEvent.click(screen.getByTestId("notes-bulk-restore"))
    await waitFor(() => expect(restoreCalls()).toHaveLength(1))
    fireEvent.click(screen.getByTestId("notes-bulk-cancel"))
    pending.resolve({ id: "t1", version: 9, deleted: false })
    await waitFor(() => expect(screen.queryByTestId("notes-bulk-progress")).not.toBeInTheDocument())
    expect(mockMessageSuccess).toHaveBeenCalledWith("Restored 1 of 2 notes.")
    expect(restoreCalls()).toHaveLength(1)
    expect(screen.getByTestId("notes-select-checkbox-t2")).toBeChecked()
    expect(screen.queryByTestId("notes-bulk-failures")).not.toBeInTheDocument()
  })

  it("disables each row's Restore while a bulk restore runs", async () => {
    const pending = deferred()
    serveTrash((id) => (id === "t1" ? pending.promise : { id, version: 9, deleted: false }))
    renderPage()
    await openTrash()
    fireEvent.click(screen.getByTestId("notes-select-checkbox-t1"))
    fireEvent.click(screen.getByTestId("notes-select-checkbox-t2"))
    fireEvent.click(await screen.findByTestId("notes-bulk-restore"))

    await waitFor(() => expect(screen.getByTestId("notes-restore-t3")).toBeDisabled())
    pending.resolve({ id: "t1", version: 9, deleted: false })
    await waitFor(() => expect(screen.queryByTestId("notes-bulk-progress")).not.toBeInTheDocument())
    expect(screen.getByTestId("notes-restore-t3")).not.toBeDisabled()
  })

  it.each([{}, { id: "t1" }, { id: "other", deleted: false }, { id: "t1", deleted: true }])(
    "keeps an unconfirmed restore available for Retry after detail %j",
    async (detail) => {
      serveTrash(() => { throw Object.assign(new Error("internal limit"), { status: 429 }) }, {
        activeDetail: () => detail
      })
      renderPage()
      await openTrash()
      fireEvent.click(screen.getByTestId("notes-select-checkbox-t1"))
      fireEvent.click(await screen.findByTestId("notes-bulk-restore"))
      await waitFor(() => expect(mockMessageWarning).toHaveBeenCalledWith(
        "Could not confirm whether the note was restored. Wait a moment and try again."
      ))
      expect(mockMessageSuccess).not.toHaveBeenCalled()
      expect(screen.getByTestId("notes-bulk-retry")).toBeEnabled()
      expect(screen.getByTestId("notes-select-checkbox-t1")).toBeChecked()
    }
  )

  it("counts a note that already left Trash as restored, not failed", async () => {
    serveTrash(
      (id) => {
        if (id === "t2") throw Object.assign(new Error("version mismatch"), { status: 409 })
        return { id, version: 9, deleted: false }
      },
      { activeDetail: (id) => ({ id, title: "Draft plan", version: 6, deleted: false, keywords: [] }) }
    )
    renderPage()
    await openTrash()
    fireEvent.click(screen.getByTestId("notes-select-checkbox-t1"))
    fireEvent.click(screen.getByTestId("notes-select-checkbox-t2"))
    fireEvent.click(await screen.findByTestId("notes-bulk-restore"))

    await waitFor(() => expect(mockMessageSuccess).toHaveBeenCalledWith("Restored 2 notes"))
    expect(screen.queryByTestId("notes-bulk-failures")).not.toBeInTheDocument()
    expect(mockMessageWarning).not.toHaveBeenCalled()
  })

  it("retries a failed restore with the version it already knew unless the failure was a conflict", async () => {
    const trash = TRASH_NOTES.map((note) => ({ ...note }))
    let failDraft = true
    serveTrash(
      (id) => {
        if (id === "t2" && failDraft) {
          failDraft = false
          // The list now reports a newer version, but the failure was not a conflict.
          trash[1].version = 6
          throw new Error("server unavailable")
        }
        return { id, version: 9, deleted: false }
      },
      { trash, activeDetail: () => { throw Object.assign(new Error("Note not found"), { status: 404 }) } }
    )
    renderPage()
    await openTrash()
    // t1 succeeds, so Trash is read again and now lists t2 at version 6.
    fireEvent.click(screen.getByTestId("notes-select-checkbox-t1"))
    fireEvent.click(screen.getByTestId("notes-select-checkbox-t2"))
    fireEvent.click(await screen.findByTestId("notes-bulk-restore"))
    const failures = await screen.findByTestId("notes-bulk-failures")
    await waitFor(() => expect(screen.queryByTestId("notes-trash-row-t1")).not.toBeInTheDocument())
    fireEvent.click(within(failures).getByTestId("notes-bulk-retry"))

    await waitFor(() =>
      expect(restoreCalls().filter((path) => path.includes("/t2/"))).toEqual([
        "/api/v1/notes/t2/restore?expected_version=5",
        "/api/v1/notes/t2/restore?expected_version=5"
      ])
    )
  })
})

describe("NotesManagerPage NL-05 single actions during a bulk run", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockSetSetting.mockResolvedValue(undefined)
    mockClearSetting.mockResolvedValue(undefined)
  })

  it("refuses the editor's Delete while a bulk delete runs", async () => {
    const pending = deferred()
    serve((_request, path, method) => {
      if (method === "DELETE") return pending.promise
      if (path.startsWith("/api/v1/notes/n3/neighbors")) return { nodes: [], edges: [] }
      return undefined
    })
    renderPage()
    await selectRows("n1", "n2")
    fireEvent.click(screen.getByTestId("notes-bulk-delete"))
    await screen.findByTestId("notes-bulk-progress")

    fireEvent.click(screen.getByTestId("notes-open-button-n3"))
    await screen.findByDisplayValue("Gamma")
    fireEvent.click(await screen.findByTestId("notes-overflow-menu-button"))
    fireEvent.click(await screen.findByText("Delete"))

    await waitFor(() => expect(mockMessageInfo).toHaveBeenCalledWith("Wait for the bulk action to finish."))
    expect(callsTo("DELETE", "n3")).toHaveLength(0)
    expect(mockConfirmDanger).not.toHaveBeenCalled()
    pending.resolve({})
  })

  it("gathers Trash oldest first too", async () => {
    serve((_request, path) => {
      if (path.startsWith("/api/v1/notes/trash?")) {
        const limit = Number(listParams(path).get("limit"))
        const rows = limit >= 100 ? TRASH_NOTES : TRASH_NOTES.slice(0, 2)
        return { items: rows, total: TRASH_NOTES.length }
      }
      return undefined
    })
    renderPage()
    fireEvent.click(await screen.findByTestId("notes-mode-trash"))
    await screen.findByTestId("notes-trash-row-t2")
    fireEvent.click(screen.getByTestId("notes-select-all-page"))
    fireEvent.click(await screen.findByTestId("notes-bulk-select-all-matching"))
    await waitFor(() => expect(screen.getByTestId("notes-bulk-selected-count")).toHaveTextContent("3 selected"))

    const gathered = mockBgRequest.mock.calls
      .map(([request]: [Request]) => String(request?.path || ""))
      .find((path) => path.startsWith("/api/v1/notes/trash?") && listParams(path).get("limit") === "100")
    expect(listParams(String(gathered)).get("sort_by")).toBe("created_at")
    expect(listParams(String(gathered)).get("sort_order")).toBe("asc")
  })
})
