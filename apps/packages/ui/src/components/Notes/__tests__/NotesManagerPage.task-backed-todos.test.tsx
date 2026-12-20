import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import NotesManagerPage from "../NotesManagerPage"
import type { MarkdownPreviewProps } from "@/components/Common/MarkdownPreview"
import type { NoteTaskStatusUpdate } from "@/services/notes-tasks"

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
  mockNavigate,
  mockConfirmDanger,
  mockGetSetting,
  mockClearSetting
} = vi.hoisted(() => {
  return {
    mockBgRequest: vi.fn(),
    mockMessageSuccess: vi.fn(),
    mockMessageError: vi.fn(),
    mockMessageWarning: vi.fn(),
    mockMessageInfo: vi.fn(),
    mockNavigate: vi.fn(),
    mockConfirmDanger: vi.fn(),
    mockGetSetting: vi.fn(),
    mockClearSetting: vi.fn()
  }
})

// Set per test: Preview task box tests render the real MarkdownPreview, and
// one renders the editor disabled by turning off the notes capability.
const { realPreview, notesCapabilities } = vi.hoisted(() => ({
  realPreview: { Component: null as React.ComponentType<MarkdownPreviewProps> | null },
  notesCapabilities: { hasNotes: true }
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string
            [key: string]: unknown
          }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      const options = defaultValueOrOptions
      if (options?.defaultValue) {
        // Interpolate like i18next, so labels such as "Tasks {{done}}/{{total}}" render.
        return options.defaultValue.replace(/\{\{(\w+)\}\}/g, (match, name: string) =>
          name in options ? String(options[name]) : match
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
  bgRequest: (...args: unknown[]) => mockBgRequest(...args)
}))

vi.mock("@/hooks/useServerOnline", () => ({
  useServerOnline: () => true
}))

vi.mock("@/context/demo-mode", () => ({
  useDemoMode: () => ({ demoEnabled: false })
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: { hasNotes: notesCapabilities.hasNotes },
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

vi.mock("@/components/Common/MarkdownPreview", () => ({
  MarkdownPreview: (props: MarkdownPreviewProps) =>
    realPreview.Component ? (
      <realPreview.Component {...props} />
    ) : (
      <div data-testid="markdown-preview-content">{props.content}</div>
    )
}))

vi.mock("@/components/Notes/NotesListPanel", () => ({
  default: ({ onSelectNote }: { onSelectNote: (id: string) => void }) => (
    <button data-testid="notes-list-panel" onClick={() => onSelectNote("note-1")}>
      Open task note
    </button>
  )
}))

const renderPage = async () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false }
    }
  })
  const view = render(
    <QueryClientProvider client={queryClient}>
      <NotesManagerPage />
    </QueryClientProvider>
  )
  fireEvent.click(screen.getByText("Open task note"))
  await screen.findByTestId("notes-task-activity-notice")
  return view
}

const setupTaskBackedNoteMock = (
  options: { conflictOnSave?: boolean; taskStatus?: "open" | "done"; projected?: boolean } = {}
) => {
  let noteContent = "- [ ] Draft PRD"
  let noteVersion = 2
  let taskStatus: "open" | "done" = options.taskStatus ?? "open"
  const projected = options.projected ?? true
  let taskVersion = 5
  let activityDismissed = false

  mockGetSetting.mockResolvedValue(null)

  mockBgRequest.mockImplementation(async (request: {
    path?: string
    method?: string
    body?: { updates?: NoteTaskStatusUpdate[]; content?: string }
  }) => {
    const path = String(request.path || "")
    const method = String(request.method || "GET").toUpperCase()

    if (path.startsWith("/api/v1/notes/?")) {
      return {
        items: [
          {
            id: "note-1",
            title: "Task note",
            content_preview: noteContent,
            version: noteVersion,
            updated_at: "2026-06-05T07:00:00Z"
          }
        ],
        pagination: { total_items: 1, total_pages: 1 }
      }
    }

    if (path.startsWith("/api/v1/notes/note-1/neighbors")) {
      return { nodes: [], edges: [] }
    }

    if (path === "/api/v1/notes/note-1" && method === "GET") {
      return {
        id: "note-1",
        title: "Task note",
        content: noteContent,
        metadata: { keywords: [] },
        version: noteVersion,
        last_modified: "2026-06-05T07:00:00Z"
      }
    }

    if (path.startsWith("/api/v1/notes/note-1/tasks") && method === "GET") {
      return {
        tasks: [
          {
            id: "task-1",
            note_id: "note-1",
            text: "Draft PRD",
            status: taskStatus,
            metadata: {},
            projection_status: projected ? "live" : "unlinked",
            version: taskVersion,
            projection: projected
              ? {
                  note_id: "note-1",
                  note_version: noteVersion,
                  line_number: 1,
                  start_offset: 0,
                  end_offset: noteContent.length,
                  raw_line: noteContent,
                  has_child_content: false,
                  projection_status: "live"
                }
              : null
          }
        ],
        reconciliation: { status: "clean", note_id: "note-1", note_version: noteVersion }
      }
    }

    if (path.startsWith("/api/v1/notes/tasks/activity") && method === "GET") {
      return {
        events: activityDismissed
          ? []
          : [
              {
                id: "event-1",
                task_id: "task-1",
                note_id: "note-1",
                event_type: "status_changed",
                actor_type: "agent",
                actor_id: "agent-1",
                tool_name: "notes.tasks.set_status",
                created_at: "2026-06-05T07:05:00Z"
              }
            ]
      }
    }

    if (path === "/api/v1/notes/tasks/activity/event-1" && method === "PATCH") {
      activityDismissed = true
      return {
        event_id: "event-1",
        user_id: "1",
        dismissed_at: "2026-06-05T07:06:00Z"
      }
    }

    if (path === "/api/v1/notes/tasks/status" && method === "POST") {
      taskStatus = request.body?.updates?.[0]?.status || "done"
      taskVersion += 1
      noteVersion += 1
      noteContent = taskStatus === "done" ? "- [x] Draft PRD" : "- [ ] Draft PRD"
      return { tasks: [] }
    }

    if (path === "/api/v1/notes/note-1" && method === "PUT") {
      if (options.conflictOnSave) {
        const error = new Error("version mismatch") as Error & { status?: number }
        error.status = 409
        throw error
      }
      noteContent = String(request.body?.content || noteContent)
      noteVersion += 1
      return {
        id: "note-1",
        title: "Task note",
        content: noteContent,
        metadata: { keywords: [] },
        version: noteVersion,
        last_modified: "2026-06-05T07:10:00Z"
      }
    }

    return {}
  })
}

// The checkable task list sits behind a compact chip so it does not
// duplicate the rendered preview (NE-09).
const openTaskList = async () => {
  const chip = await screen.findByRole("button", { name: /^Tasks \d+\/\d+$/ })
  if (chip.getAttribute("aria-expanded") !== "true") fireEvent.click(chip)
}

const enableRealPreview = async () => {
  realPreview.Component = (
    await vi.importActual<typeof import("@/components/Common/MarkdownPreview")>(
      "@/components/Common/MarkdownPreview"
    )
  ).MarkdownPreview
  await import("@/components/Common/Markdown")
}

// Without onTaskToggle (editor disabled) the box keeps remark-gfm's unnamed form.
const findPreviewTaskBox = async (name?: string) => {
  fireEvent.click(screen.getByRole("button", { name: "Preview" }))
  const surface = await screen.findByTestId("notes-preview-surface")
  return within(surface).findByRole("checkbox", name ? { name } : {}, { timeout: 15_000 })
}

describe("NotesManagerPage task-backed todos", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    realPreview.Component = null
    notesCapabilities.hasNotes = true
    mockConfirmDanger.mockResolvedValue(true)
    mockClearSetting.mockResolvedValue(undefined)
  })

  it("renders task-backed checkboxes in preview while edit mode keeps raw markdown", async () => {
    setupTaskBackedNoteMock()
    await renderPage()

    expect(await screen.findByDisplayValue("- [ ] Draft PRD")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Preview" }))
    await openTaskList()

    expect(await screen.findByRole("checkbox", { name: /Draft PRD/ })).not.toBeChecked()

    fireEvent.click(screen.getByRole("button", { name: "Edit" }))

    expect(screen.getByDisplayValue("- [ ] Draft PRD")).toBeInTheDocument()
  }, 30_000)

  it("shows tasks as one chip in Preview, without a duplicate list or a jargon notice (NE-09)", async () => {
    setupTaskBackedNoteMock()
    await renderPage()

    await screen.findByDisplayValue("- [ ] Draft PRD")
    expect(
      screen.queryByText("Portable markdown with best-effort task continuity")
    ).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Preview" }))
    const chip = await screen.findByRole("button", { name: "Tasks 0/1" })
    expect(chip).toHaveAttribute("aria-expanded", "false")
    expect(screen.queryAllByRole("checkbox")).toHaveLength(0)
    expect(screen.getByTestId("markdown-preview-content")).toHaveTextContent("Draft PRD")
  }, 30_000)

  it("uses the backend status endpoint for clean checkbox toggles and refreshes the note", async () => {
    setupTaskBackedNoteMock()
    await renderPage()

    await screen.findByDisplayValue("- [ ] Draft PRD")
    fireEvent.click(screen.getByRole("button", { name: "Preview" }))
    await openTaskList()
    fireEvent.click(await screen.findByRole("checkbox", { name: /Draft PRD/ }))

    await waitFor(() => {
      expect(mockBgRequest).toHaveBeenCalledWith(
        expect.objectContaining({
          path: "/api/v1/notes/tasks/status",
          method: "POST",
          body: {
            updates: [
              {
                task_id: "task-1",
                status: "done",
                expected_task_version: 5,
                expected_note_version: 2
              }
            ]
          }
        })
      )
    })

    fireEvent.click(screen.getByRole("button", { name: "Edit" }))
    expect(await screen.findByDisplayValue("- [x] Draft PRD")).toBeInTheDocument()
  }, 30_000)

  it("keeps dirty checkbox toggles local and preserves the draft on save conflict", async () => {
    setupTaskBackedNoteMock({ conflictOnSave: true })
    await renderPage()

    const textarea = await screen.findByDisplayValue("- [ ] Draft PRD")
    fireEvent.change(textarea, { target: { value: "- [ ] Draft PRD\nlocal note" } })
    fireEvent.click(screen.getByRole("button", { name: "Preview" }))
    await openTaskList()
    fireEvent.click(await screen.findByRole("checkbox", { name: /Draft PRD/ }))

    expect(mockBgRequest).not.toHaveBeenCalledWith(
      expect.objectContaining({ path: "/api/v1/notes/tasks/status" })
    )

    fireEvent.click(screen.getByRole("button", { name: "Edit" }))
    expect(await screen.findByLabelText("Note content")).toHaveValue("- [x] Draft PRD\nlocal note")

    fireEvent.click(screen.getByTestId("notes-save-button"))

    expect(await screen.findByTestId("notes-save-issue")).toHaveAttribute("data-kind", "conflict")
    expect(mockMessageError).not.toHaveBeenCalled()
    expect(screen.getByLabelText("Note content")).toHaveValue("- [x] Draft PRD\nlocal note")
  }, 30_000)

  it("shows unread agent task activity and can dismiss it", async () => {
    setupTaskBackedNoteMock()
    await renderPage()

    expect(
      await screen.findByText("agent-1 via notes.tasks.set_status changed 1 task in Task note.")
    ).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Dismiss task activity" }))

    await waitFor(() => {
      expect(mockBgRequest).toHaveBeenCalledWith(
        expect.objectContaining({
          path: "/api/v1/notes/tasks/activity/event-1",
          method: "PATCH",
          body: { dismissed: true }
        })
      )
    })
    await waitFor(() => {
      expect(
        screen.queryByText("agent-1 via notes.tasks.set_status changed 1 task in Task note.")
      ).not.toBeInTheDocument()
    })
  }, 30_000)

  // RN-TSK-01: a Preview task box follows the checklist list's rule.
  it("disables the Preview box of a clean note whose task has no projection", async () => {
    await enableRealPreview()
    setupTaskBackedNoteMock({ projected: false })
    await renderPage()
    await screen.findByDisplayValue("- [ ] Draft PRD")

    expect(await findPreviewTaskBox("Task: Draft PRD")).toBeDisabled()
  }, 60_000)

  it("sends no status when a Preview tick asks for the state the task already has", async () => {
    await enableRealPreview()
    // Done on the server while the Markdown still says "[ ]" until reconcile.
    setupTaskBackedNoteMock({ taskStatus: "done" })
    await renderPage()
    await screen.findByDisplayValue("- [ ] Draft PRD")

    const box = await findPreviewTaskBox("Task: Draft PRD")
    expect(box).toBeEnabled()
    fireEvent.click(box)
    // The status toggle only awaits mocks, so one timer turn lets it finish.
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50))
    })

    expect(mockBgRequest).not.toHaveBeenCalledWith(
      expect.objectContaining({ path: "/api/v1/notes/tasks/status" })
    )
  }, 60_000)

  it("keeps Preview task boxes disabled while the editor is disabled", async () => {
    await enableRealPreview()
    notesCapabilities.hasNotes = false
    setupTaskBackedNoteMock()
    await renderPage()
    await screen.findByDisplayValue("- [ ] Draft PRD")

    expect(await findPreviewTaskBox()).toBeDisabled()
  }, 60_000)

  // A dirty note's box follows its unsaved Markdown, not the saved task status.
  // A failed autosave (409) keeps the draft dirty, whatever the test's timing.
  it.each([
    ["open", "- [ ]", "- [x]"],
    ["done", "- [x]", "- [ ]"]
  ] as const)(
    "ticks and unticks a %s task in Preview on a dirty note, line by line",
    async (taskStatus, start, flipped) => {
      await enableRealPreview()
      setupTaskBackedNoteMock({ conflictOnSave: true, taskStatus })
      await renderPage()
      const rest = "\n- [x] Ship it\n\nlocal note"
      fireEvent.change(await screen.findByDisplayValue("- [ ] Draft PRD"), {
        target: { value: `${start} Draft PRD${rest}` }
      })
      fireEvent.click(screen.getByRole("button", { name: "Split" }))
      const surface = await screen.findByTestId("notes-split-preview-surface")
      const box = () =>
        within(surface).findByRole("checkbox", { name: "Task: Draft PRD" }, { timeout: 15_000 })

      fireEvent.click(await box())
      expect(screen.getByLabelText("Note content")).toHaveValue(`${flipped} Draft PRD${rest}`)
      fireEvent.click(await box())
      expect(screen.getByLabelText("Note content")).toHaveValue(`${start} Draft PRD${rest}`)
      expect(mockBgRequest).not.toHaveBeenCalledWith(
        expect.objectContaining({ path: "/api/v1/notes/tasks/status" })
      )
    },
    60_000
  )
})
