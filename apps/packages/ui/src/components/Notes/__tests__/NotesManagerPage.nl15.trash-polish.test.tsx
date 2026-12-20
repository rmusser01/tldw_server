import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import NotesManagerPage from "../NotesManagerPage"

// NL-15: Trash is labelled as Trash, shows Trash guidance instead of a blank
// editor, and restoring a note retires its stale inline Undo offer (XP-17).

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
  mockNavigate,
  mockConfirmDanger,
  mockGetSetting,
  mockClearSetting,
  mockMessageError,
  mockSuccess,
  mockWarning,
  mockMessageDestroy,
  responsiveState
} = vi.hoisted(() => ({
  mockBgRequest: vi.fn(),
  mockNavigate: vi.fn(),
  mockConfirmDanger: vi.fn(),
  mockGetSetting: vi.fn(),
  mockClearSetting: vi.fn(),
  mockMessageError: vi.fn(),
  mockSuccess: vi.fn(),
  mockWarning: vi.fn(),
  mockMessageDestroy: vi.fn(),
  responsiveState: { isMobile: false }
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?: string | { defaultValue?: string; [key: string]: unknown }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) {
        return defaultValueOrOptions.defaultValue.replace(/\{\{(\w+)\}\}/g, (_, name: string) =>
          String(defaultValueOrOptions[name] ?? `{{${name}}}`)
        )
      }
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

vi.mock("@/hooks/useMediaQuery", () => ({
  useMobile: () => responsiveState.isMobile
}))

vi.mock("@/components/Common/confirm-danger", () => ({
  useConfirmDanger: () => mockConfirmDanger
}))

vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => ({
    success: mockSuccess,
    error: mockMessageError,
    warning: mockWarning,
    info: vi.fn(),
    open: vi.fn(),
    destroy: mockMessageDestroy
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

const queryClients: QueryClient[] = []

const renderPage = () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false }
    }
  })
  queryClients.push(queryClient)
  return render(
    <QueryClientProvider client={queryClient}>
      <NotesManagerPage />
    </QueryClientProvider>
  )
}

const trashedNote = {
  id: "n-trash",
  title: "Old draft",
  content: "Gone for now",
  version: 3,
  deleted: true,
  last_modified: "2026-10-02T17:00:00.000Z",
  metadata: { keywords: [] }
}

describe("NotesManagerPage NL-15 Trash polish", { timeout: 60_000 }, () => {
  beforeEach(() => {
    vi.clearAllMocks()
    responsiveState.isMobile = false
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockClearSetting.mockResolvedValue(undefined)
    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()
      if (path.startsWith("/api/v1/notes/trash?")) {
        return { items: [trashedNote], total: 1 }
      }
      if (path.startsWith("/api/v1/notes/?")) {
        return { items: [], pagination: { total_items: 0, total_pages: 1 } }
      }
      if (path.startsWith("/api/v1/notes/n-trash/restore") && method === "POST") {
        return { ...trashedNote, deleted: false, version: 4 }
      }
      if (path === "/api/v1/notes/n-trash" && method === "GET") {
        return { ...trashedNote, deleted: false, version: 4 }
      }
      return {}
    })
  })

  afterEach(async () => {
    cleanup()
    while (queryClients.length > 0) {
      const queryClient = queryClients.pop()
      if (!queryClient) continue
      await queryClient.cancelQueries()
      queryClient.clear()
    }
  })

  it("labels the panel Trash and replaces the blank editor with Trash guidance", async () => {
    renderPage()

    fireEvent.click(await screen.findByTestId("notes-mode-trash"))

    expect(await screen.findByTestId("notes-restore-n-trash", undefined, { timeout: 10_000 })).toBeInTheDocument()
    expect(screen.getByTestId("notes-sidebar-header-label")).toHaveTextContent("Trash")
    expect(screen.getByTestId("notes-trash-guidance")).toHaveAttribute("id", "notes-editor-region")
    expect(screen.queryByTestId("notes-editor-empty-create")).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Import" })).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Export" })).not.toBeInTheDocument()
  })

  it("says how long Trash keeps notes when the server reports it (R2-SAF-02)", async () => {
    const defaultImplementation = mockBgRequest.getMockImplementation()!
    mockBgRequest.mockImplementation(async (request: { path?: string }) =>
      String(request.path || "").startsWith("/api/v1/notes/trash?")
        ? { items: [trashedNote], total: 1, trash_retention_days: 30 }
        : defaultImplementation(request)
    )
    renderPage()

    fireEvent.click(await screen.findByTestId("notes-mode-trash"))

    expect(await screen.findByText("Notes in Trash are deleted permanently after 30 days.")).toBeInTheDocument()
  })

  it("promises no retention period when the server reports none (R2-SAF-02)", async () => {
    renderPage()

    fireEvent.click(await screen.findByTestId("notes-mode-trash"))
    await screen.findByTestId("notes-restore-n-trash", undefined, { timeout: 10_000 })

    expect(screen.queryByText(/deleted permanently after/)).not.toBeInTheDocument()
  })

  const scopeChanged = { status: 412, details: { detail: { code: "request_config_scope_changed" } } }
  const scopeHint = "The active server or account changed. Reopen the page and try again."
  const emptySummary = "Could not confirm whether Trash was emptied."
  it.each([
    ["notes-trash-purge-n-trash", scopeChanged, "Could not confirm permanent deletion of the note. " + scopeHint],
    ["notes-trash-empty-button", scopeChanged, emptySummary + " " + scopeHint],
    ["notes-trash-empty-button", { status: 500 }, emptySummary + " Refresh Trash and check which notes remain before trying again."],
    ["notes-trash-purge-n-trash", { status: 409 }, "The note changed. Refresh Trash before deleting it permanently."]
  ] as const)("gives recovery guidance for %s (%j)", async (button, failure, expected) => {
    const fallback = mockBgRequest.getMockImplementation()!
    mockBgRequest.mockImplementation(async (request: { path?: string }) => {
      if (request.path === "/api/v1/notes/n-trash/purge" || request.path === "/api/v1/notes/trash/empty") {
        throw Object.assign(new Error("internal request detail"), failure)
      }
      return fallback(request)
    })
    renderPage()
    fireEvent.click(await screen.findByTestId("notes-mode-trash"))
    await screen.findByTestId("notes-trash-purge-n-trash", undefined, { timeout: 10_000 })
    fireEvent.click(screen.getByTestId(button))
    await waitFor(() => expect(mockMessageError).toHaveBeenCalled())
    expect(mockMessageError).toHaveBeenCalledWith(expected)
  })

  const reviewTrash = "Refresh Trash and check which notes remain before trying again."
  it.each([
    ["empty", { purged_count: 2, skipped_count: 1, failed_count: 3, sync_queued_count: 1 }, "warning",
      "Permanently deleted 2 notes. 1 deletion is waiting to sync. Skipped 1 changed note. Could not delete 3 notes. " + reviewTrash],
    ["empty", { purged_count: 0, skipped_count: 2 }, "warning",
      "No notes were deleted. Skipped 2 changed notes. " + reviewTrash],
    ["empty", { purged_count: 0 }, "success", "Trash is already empty."],
    ["empty", { purged_count: 1, sync_tombstone_published: true }, "success",
      "Permanently deleted 1 note. Synced devices will delete their copies."],
    ["empty", { purged_count: 2, sync_queued_count: 2 }, "success",
      "Permanently deleted 2 notes. 2 deletions are waiting to sync."],
    ["empty", { purged_count: -1 }, "warning", emptySummary + " " + reviewTrash],
    ["empty", { purged_count: 1, failed_count: "unknown" }, "warning", emptySummary + " " + reviewTrash],
    ["purge", { purged: true, note_id: "n-trash", sync_tombstone_queued: true }, "success",
      "Note permanently deleted. 1 deletion is waiting to sync."],
    ["purge", { purged: true, note_id: "n-trash", sync_tombstone_queued: "false" }, "success",
      "Note permanently deleted. Synced devices may take time to remove their copies."],
    ["empty", { purged_count: 1, sync_queued_count: 2 }, "warning", emptySummary + " " + reviewTrash],
    ["purge", { purged: false }, "warning", "Could not confirm permanent deletion of the note. " + reviewTrash],
    ["purge", { purged: true, note_id: "other" }, "warning", "Could not confirm permanent deletion of the note. " + reviewTrash]
  ] as const)("announces one %s result for %j", async (action, result, kind, expected) => {
    const fallback = mockBgRequest.getMockImplementation()!
    mockBgRequest.mockImplementation(async request => request.path.endsWith("/" + action)
      ? { ...result, message: "internal request detail" } : fallback(request))
    renderPage()
    fireEvent.click(await screen.findByTestId("notes-mode-trash"))
    fireEvent.click(await screen.findByTestId(action === "empty" ? "notes-trash-empty-button" : "notes-trash-purge-n-trash"))
    await waitFor(() => expect(mockSuccess.mock.calls.length + mockWarning.mock.calls.length).toBe(1))
    expect(kind === "success" ? mockSuccess : mockWarning).toHaveBeenCalledWith(expected)
    expect(mockMessageError).not.toHaveBeenCalled()
  })

  it("says permanent delete also removes synced copies (R2-SAF-01)", async () => {
    mockConfirmDanger.mockResolvedValue(false)
    renderPage()

    fireEvent.click(await screen.findByTestId("notes-mode-trash"))
    fireEvent.click(await screen.findByTestId("notes-trash-purge-n-trash", undefined, { timeout: 10_000 }))

    await waitFor(() => expect(mockConfirmDanger).toHaveBeenCalled())
    const { content } = mockConfirmDanger.mock.calls[0][0] as { content: string }
    expect(mockConfirmDanger.mock.calls[0][0].title).toBe('Delete “Old draft” permanently?')
    expect(content).toContain("Synced devices remove their copies too.")
    expect(content).toContain("This can't be undone.")
    expect(mockBgRequest.mock.calls.some(([request]) => request.path?.endsWith("/purge"))).toBe(false)
    expect(content).not.toMatch(/cloud backup|retention policy/)
  })

  it("keeps Restore primary and says how many notes Empty Trash deletes (R2-SAF-04)", async () => {
    mockConfirmDanger.mockResolvedValue(false)
    renderPage()

    fireEvent.click(await screen.findByTestId("notes-mode-trash"))
    const purge = await screen.findByTestId("notes-trash-purge-n-trash", undefined, { timeout: 10_000 })
    expect(purge.className).toMatch(/ant-btn-variant-text/)
    expect(screen.getByTestId("notes-restore-n-trash").className).toMatch(/ant-btn-variant-solid/)

    const emptyTrash = screen.getByTestId("notes-trash-empty-button")
    expect(emptyTrash).toHaveTextContent("Empty Trash (1)")
    fireEvent.click(emptyTrash)
    await waitFor(() => expect(mockConfirmDanger).toHaveBeenCalled())
    const { content } = mockConfirmDanger.mock.calls[0][0] as { content: string }
    expect(content).toContain("The note in Trash is permanently deleted.")
    expect(content).toContain("This can't be undone.")
    expect(mockBgRequest.mock.calls.some(([request]) => request.path?.endsWith("/trash/empty"))).toBe(false)
  })

  it("uses a generic question for an untitled note", async () => {
    mockConfirmDanger.mockResolvedValue(false)
    const fallback = mockBgRequest.getMockImplementation()!
    mockBgRequest.mockImplementation(async request => request.path.startsWith("/api/v1/notes/trash?")
      ? { items: [{ ...trashedNote, title: "  " }], total: 1 } : fallback(request))
    renderPage()
    fireEvent.click(await screen.findByTestId("notes-mode-trash"))
    fireEvent.click(await screen.findByTestId("notes-trash-purge-n-trash"))
    expect(mockConfirmDanger.mock.calls[0][0].title).toBe("Delete note permanently?")
  })

  it("counts all pages and warns that Empty Trash also deletes notes hidden by search", async () => {
    mockConfirmDanger.mockResolvedValue(false)
    const fallback = mockBgRequest.getMockImplementation()!
    mockBgRequest.mockImplementation(async request => request.path.startsWith("/api/v1/notes/trash?")
      ? { items: [trashedNote], total: request.path.includes("query=draft") ? 1 : 54 } : fallback(request))
    renderPage()
    fireEvent.click(await screen.findByTestId("notes-mode-trash"))
    fireEvent.click(await screen.findByTestId("notes-trash-empty-button"))
    expect(mockConfirmDanger.mock.calls[0][0].content).toContain("All 54 notes in Trash are permanently deleted.")
    const search = screen.getByTestId("notes-trash-search")
    fireEvent.change(search, { target: { value: "draft" } })
    fireEvent.keyDown(search, { key: "Enter", code: "Enter", keyCode: 13 })
    await waitFor(() => expect(screen.getByTestId("notes-trash-empty-button")).toHaveTextContent(/^Empty Trash$/))
    fireEvent.click(screen.getByTestId("notes-trash-empty-button"))
    const { content } = mockConfirmDanger.mock.calls[1][0]
    expect(content).toContain("including notes hidden by this search")
    expect(content).toContain("Synced devices remove their copies too.")
    expect(content).toContain("This can't be undone.")
    expect(mockBgRequest.mock.calls.some(([request]) => request.path?.endsWith("/trash/empty"))).toBe(false)
  })

  it("goes back to the notes from the Trash guidance", async () => {
    renderPage()

    fireEvent.click(await screen.findByTestId("notes-mode-trash"))
    fireEvent.click(await screen.findByRole("button", { name: "Back to notes" }))

    await waitFor(() => {
      expect(screen.getByTestId("notes-sidebar-header-label")).toHaveTextContent("Notes")
    })
    expect(screen.queryByTestId("notes-trash-guidance")).not.toBeInTheDocument()
  })

  it("retires the note's inline Undo offer when it is restored from Trash", async () => {
    let inTrash = false
    const activeNote = { ...trashedNote, deleted: false, version: 2 }
    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()
      if (path.startsWith("/api/v1/notes/trash?")) {
        return inTrash ? { items: [trashedNote], total: 1 } : { items: [], total: 0 }
      }
      if (path.startsWith("/api/v1/notes/?")) {
        return inTrash
          ? { items: [], pagination: { total_items: 0, total_pages: 1 } }
          : { items: [activeNote], pagination: { total_items: 1, total_pages: 1 } }
      }
      if (path.startsWith("/api/v1/notes/n-trash?expected_version=2") && method === "DELETE") {
        inTrash = true
        return {}
      }
      if (path.startsWith("/api/v1/notes/n-trash/restore") && method === "POST") {
        inTrash = false
        return { ...trashedNote, deleted: false, version: 4 }
      }
      if (path === "/api/v1/notes/n-trash" && method === "GET") return activeNote
      return {}
    })
    renderPage()

    fireEvent.click(await screen.findByTestId("notes-open-button-n-trash", undefined, { timeout: 10_000 }))
    await screen.findByDisplayValue("Old draft")
    fireEvent.click(await screen.findByTestId("notes-overflow-menu-button"))
    fireEvent.click(await screen.findByText("Delete"))
    expect(await screen.findByTestId("notes-undo-undo")).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("notes-mode-trash"))
    fireEvent.click(await screen.findByTestId("notes-restore-n-trash", undefined, { timeout: 10_000 }))

    await waitFor(() => {
      expect(screen.queryByTestId("notes-undo-undo")).not.toBeInTheDocument()
    })
  })
})
