import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import NotesStudioView from "../NotesStudioView"
import NotesConflictDiffModal from "../NotesConflictDiffModal"
import NotesInspectorRail, { type NotesInspectorTab } from "../NotesInspectorRail"
import NotesAttachmentsPanel from "../NotesAttachmentsPanel"
import NotesTasksWorkspace from "../NotesTasksWorkspace"
import {
  readNoteRouteViewMode,
  withNoteRouteViewMode,
} from "@/routes/hooks/useNotesRouteAddress"
import { getFlashcardSourceMeta } from "@/components/Flashcards/utils/source-reference"
import { useNotesDockStore } from "@/store/notes-dock"

const { mockBgRequest } = vi.hoisted(() => ({
  mockBgRequest: vi.fn(),
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: mockBgRequest,
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?: string | { defaultValue?: string; [k: string]: unknown }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) {
        let out = defaultValueOrOptions.defaultValue
        for (const [k, v] of Object.entries(defaultValueOrOptions)) {
          if (k !== "defaultValue") out = out.replace(`{{${k}}}`, String(v))
        }
        return out
      }
      return key
    },
  }),
}))

const renderWithQuery = (ui: React.ReactElement) => {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  })
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>)
}

describe("ADR-142 Notes UX Remediation", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("defaults NotesStudioView to theme-adaptive paper and toggles Print preview (Light paper)", () => {
    const onPrint = vi.fn()
    render(
      <NotesStudioView
        note={{ id: "s1", title: "Biology Notes", content: "Cell division" }}
        studioDocument={{
          note_id: "s1",
          template_type: "lined",
          handwriting_mode: "off",
          source_note_id: "src-1",
          excerpt_snapshot: "Cell division",
          excerpt_hash: "h1",
          companion_content_hash: "h2",
          render_version: 1,
          payload_json: {
            sections: [
              { id: "sec-1", kind: "body", title: "Mitosis", body: "Phases", items: ["Prophase", "Metaphase"] },
            ],
          },
          created_at: "2026-12-05T00:00:00Z",
          last_modified: "2026-12-05T00:00:00Z",
        }}
        isStale
        staleReason="companion_content_hash_mismatch"
        paperSize="A4"
        onPaperSizeChange={vi.fn()}
        onRegenerate={vi.fn()}
        onPrint={onPrint}
        onContinueEditingPlainNote={vi.fn()}
      />
    )

    const shell = screen.getByTestId("notes-studio-view")
    expect(shell).toHaveAttribute("data-paper-theme", "theme-adaptive")
    expect(screen.getByTestId("notes-studio-stale-banner")).toHaveTextContent(
      /note's Markdown changed after this Studio sheet was generated/i
    )

    fireEvent.click(screen.getByTestId("notes-studio-print-preview-toggle"))
    expect(shell).toHaveAttribute("data-paper-theme", "light-print-preview")

    fireEvent.click(screen.getByTestId("notes-studio-print-button"))
    expect(onPrint).toHaveBeenCalledTimes(1)
  })

  it("loads server version in NotesConflictDiffModal and invokes keep/take actions", async () => {
    mockBgRequest.mockResolvedValue({
      id: "n-409",
      title: "Server Title",
      content: "Line 1\nServer Line 2",
      version: 5,
    })
    const onKeepMine = vi.fn()
    const onTakeTheirs = vi.fn()
    const onClose = vi.fn()

    render(
      <NotesConflictDiffModal
        open
        noteId="n-409"
        localTitle="Local Title"
        localContent={"Line 1\nLocal Line 2"}
        onClose={onClose}
        onKeepMine={onKeepMine}
        onTakeTheirs={onTakeTheirs}
      />
    )

    expect(await screen.findByText("Server Title")).toBeInTheDocument()
    expect(screen.getByText("Your title")).toHaveClass("text-label", "uppercase")
    expect(screen.getByText("Server title")).not.toHaveClass("ant-typography")
    expect(within(screen.getByText("Server Line 2")).getByText("2")).toHaveClass("text-caption")
    expect(screen.getByText("Local Line 2")).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("notes-conflict-diff-keep-mine"))
    expect(onKeepMine).toHaveBeenCalledTimes(1)
    expect(onClose).toHaveBeenCalled()
  })

  it("cannot overwrite without a compared version number", async () => {
    mockBgRequest.mockResolvedValue({ id: "n-409", title: "Remote", content: "Unversioned" })
    render(
      <NotesConflictDiffModal
        open
        noteId="n-409"
        localTitle="Local"
        localContent="Unsaved"
        onClose={vi.fn()}
        onKeepMine={vi.fn()}
        onTakeTheirs={vi.fn()}
      />
    )
    expect(await screen.findByText("Unversioned")).toBeInTheDocument()
    expect(screen.getByTestId("notes-conflict-diff-keep-mine")).toBeDisabled()
  })

  it("lines up the versions after an inserted line instead of flagging every later line (R2-SAF-03)", async () => {
    mockBgRequest.mockResolvedValue({ id: "n-409", title: "Same", content: "New first line\nA\nB\nC", version: 5 })
    render(
      <NotesConflictDiffModal
        open
        noteId="n-409"
        localTitle="Same"
        localContent={"A\nB\nC"}
        onClose={vi.fn()}
        onKeepMine={vi.fn()}
        onTakeTheirs={vi.fn()}
      />
    )

    expect(await screen.findByText("1 differing line(s) between your draft and the server copy.")).toBeInTheDocument()
  })

  it.each([
    ["while the server copy loads", () => new Promise(() => {})],
    ["when the server copy fails to load", () => Promise.reject(new Error("offline"))],
  ])("keeps both choices disabled %s (R2-SAF-03)", async (_label, response) => {
    mockBgRequest.mockImplementation(response)
    render(
      <NotesConflictDiffModal
        open
        noteId="n-409"
        localTitle="Local"
        localContent="Local body"
        onClose={vi.fn()}
        onKeepMine={vi.fn()}
        onTakeTheirs={vi.fn()}
      />
    )

    await waitFor(() => expect(mockBgRequest).toHaveBeenCalled())
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(screen.getByTestId("notes-conflict-diff-keep-mine")).toBeDisabled()
    expect(screen.getByTestId("notes-conflict-diff-take-theirs")).toBeDisabled()
  })

  function Inspector({ outline = true, tasks = true }: { outline?: boolean; tasks?: boolean }) {
    const [selected, setSelected] = React.useState<NotesInspectorTab>("all")
    return (
      <NotesInspectorRail open activeTab={selected} onTabChange={setSelected} onClose={vi.fn()}
        hasOutline={outline} hasLinks hasTasks={tasks} hasFiles={false} hasSources={false}
        outlineContent={<span>Outline body</span>} linksContent={<span>Links body</span>}
        tasksContent={<span>Tasks body</span>} />
    )
  }

  it("links inspector sections locally and moves through visible tabs without intercepting shortcuts", () => {
    render(<><Inspector /><Inspector outline={false} /></>)
    const [first, second] = screen.getAllByRole("complementary")
    const scope = within(first)
    const [all, outline, links, tasks] = scope.getAllByRole("tab")
    for (const tab of screen.getAllByRole("tab")) {
      expect(document.getElementById(tab.id)).toBe(tab)
      const panel = document.getElementById(tab.getAttribute("aria-controls")!)
      expect(panel).toHaveAttribute("role", "tabpanel")
      expect(panel?.closest("aside")).toBe(tab.closest("aside"))
      expect(tab.tabIndex).toBe(tab.getAttribute("aria-selected") === "true" ? 0 : -1)
    }
    expect(scope.getAllByText("Outline body")).toHaveLength(1)
    all.focus()
    expect(fireEvent.keyDown(all, { key: "ArrowRight", altKey: true })).toBe(true)
    expect(all).toHaveFocus()
    fireEvent.keyDown(all, { key: "ArrowRight" })
    expect(outline).toHaveFocus()
    expect(outline.tabIndex).toBe(0)
    expect(all.tabIndex).toBe(-1)
    expect(scope.getByRole("tabpanel", { name: "Outline" })).toHaveTextContent("Outline body")
    expect(scope.queryByText("Links body")).toBeNull()
    fireEvent.keyDown(outline, { key: "End" })
    expect(tasks).toHaveFocus()
    fireEvent.keyDown(tasks, { key: "ArrowRight" })
    expect(all).toHaveFocus()
    fireEvent.keyDown(all, { key: "ArrowLeft" })
    expect(tasks).toHaveFocus()
    fireEvent.keyDown(tasks, { key: "ArrowLeft" })
    expect(links).toHaveFocus()
    fireEvent.keyDown(links, { key: "Home" })
    expect(all).toHaveFocus()
    expect(within(second).getByRole("tabpanel", { name: "All" })).toBeVisible()
  })

  it("retains inspector focus when a selected section disappears or the tab list collapses", () => {
    const view = render(<Inspector />)
    const outline = screen.getByRole("tab", { name: "Outline" })
    outline.focus()
    fireEvent.click(outline)
    view.rerender(<Inspector outline={false} />)
    expect(screen.getByRole("tab", { name: "All", selected: true })).toHaveFocus()
    view.rerender(<Inspector outline={false} tasks={false} />)
    expect(screen.queryByRole("tablist")).toBeNull()
    expect(screen.queryByRole("tabpanel")).toBeNull()
    expect(screen.getByText("Links body")).toBeVisible()
    expect(screen.getByRole("button", { name: "Hide inspector" })).toHaveFocus()
  })

  it("switches sections and collapses in NotesInspectorRail", () => {
    const onTabChange = vi.fn()
    const onClose = vi.fn()
    render(
      <NotesInspectorRail
        open
        activeTab="outline"
        onTabChange={onTabChange}
        onClose={onClose}
        hasOutline
        hasLinks
        hasTasks
        hasSources
        hasFiles
        outlineContent={<div data-testid="outline-slot">Outline body</div>}
        linksContent={<div data-testid="links-slot">Links body</div>}
      />
    )

    expect(screen.getByTestId("outline-slot")).toBeInTheDocument()
    expect(screen.queryByTestId("links-slot")).not.toBeInTheDocument()
    expect(screen.getByText("Inspector")).toHaveClass("text-label", "uppercase")
    expect(screen.getByText("Inspector")).not.toHaveClass("ant-typography")
    const outlineTab = screen.getByTestId("notes-inspector-tab-outline")
    expect(outlineTab).toHaveAttribute("aria-selected", "true")
    expect(outlineTab).toHaveClass("bg-primary", "text-primary-foreground")

    fireEvent.click(screen.getByTestId("notes-inspector-tab-links"))
    expect(onTabChange).toHaveBeenCalledWith("links")

    fireEvent.click(screen.getByTestId("notes-inspector-close"))
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it("renders NotesAttachmentsPanel metadata-only blob badge and handles Sync-unavailable state", async () => {
    mockBgRequest.mockResolvedValueOnce({
      items: [
        {
          attachment_id: "att-1",
          file_name: "diagram.png",
          content_type: "image/png",
          size_bytes: 2048,
          blob_available: false,
          etag: '"etag-1"',
        },
      ],
    })

    renderWithQuery(<NotesAttachmentsPanel noteId="n-1" isOnline />)
    const activeFilter = screen.getByTestId("notes-attachments-filter-live")
    expect(activeFilter).toHaveAttribute("aria-pressed", "true")
    expect(activeFilter).toHaveClass("bg-primary", "text-primary-foreground", "text-control")
    expect(screen.getByText("Attachments")).toHaveClass("text-label", "uppercase")

    expect(await screen.findByText("diagram.png")).toBeInTheDocument()
    expect(screen.getByTestId("notes-attachment-blob-pending")).toHaveClass("text-caption")
  })

  it("announces a failed comparison and keeps both version choices disabled", async () => {
    mockBgRequest.mockRejectedValue({ status: 412, code: "request_config_scope_changed", message: "private detail" })
    render(
      <NotesConflictDiffModal
        open noteId="n-1" localTitle="Local" localContent="Unsaved"
        onClose={vi.fn()} onKeepMine={vi.fn()} onTakeTheirs={vi.fn()}
      />
    )
    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent("Could not load the server version for comparison. The active server or account changed.")
    expect(alert).not.toHaveTextContent("private detail")
    expect(screen.getByTestId("notes-conflict-diff-keep-mine")).toBeDisabled()
    expect(screen.getByTestId("notes-conflict-diff-take-theirs")).toBeDisabled()
  })

  it.each([
    ["Delete attachment", "Could not confirm the attachment was deleted."],
    ["Restore", "Could not confirm the attachment was restored."],
    ["Rename attachment", "Could not confirm the attachment was renamed."],
    ["Load more attachments", "Could not load more attachments."]
  ])("explains %s failures without exposing the response", async (action, summary) => {
    mockBgRequest.mockResolvedValueOnce({
      items: [{ attachment_id: "file-1", file_name: "diagram.png", deleted: action === "Restore", etag: "v1" }],
      next_cursor: "next", has_more: true
    }).mockRejectedValue({ status: 500, message: "private detail" })
    renderWithQuery(<NotesAttachmentsPanel noteId="n-1" isOnline />)
    fireEvent.click(await screen.findByRole("button", { name: action }))
    if (action === "Rename attachment") {
      fireEvent.change(screen.getByRole("textbox", { name: "Rename attachment" }), { target: { value: "figure.png" } })
      fireEvent.click(screen.getByRole("button", { name: "Save" }))
    }
    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent(summary)
    expect(alert).toHaveTextContent(action === "Load more attachments" ? "Try again." : "Check Active and Deleted before trying again.")
    expect(alert).not.toHaveTextContent("private detail")
    if (action === "Rename attachment") expect(screen.getByRole("textbox", { name: "Rename attachment" })).toHaveValue("figure.png")
  })

  it("offers Undo after an attachment is deleted (R2-SAF-05)", async () => {
    const attachment = {
      attachment_id: "att-1",
      file_name: "diagram.png",
      content_type: "image/png",
      size_bytes: 2048,
      blob_available: true,
      etag: '"etag-1"',
    }
    mockBgRequest.mockImplementation(async (req: { path?: string; method?: string }) => {
      const method = String(req.method || "GET").toUpperCase()
      if (method === "DELETE") return { ...attachment, state: "tombstoned", deleted: true, etag: '"etag-2"' }
      if (String(req.path || "").endsWith("/restore")) return { ...attachment, etag: '"etag-3"' }
      return { items: [attachment] }
    })
    renderWithQuery(<NotesAttachmentsPanel noteId="n-1" isOnline />)

    fireEvent.click(await screen.findByRole("button", { name: /Delete attachment/ }))
    fireEvent.click(await screen.findByRole("button", { name: /Undo/ }))

    await waitFor(() => expect(mockBgRequest).toHaveBeenCalledWith(expect.objectContaining({
      path: "/api/v1/notes/n-1/attachments/by-id/att-1/restore",
      method: "POST",
      headers: expect.objectContaining({ "If-Match": '"etag-2"' }),
    })))
  })

  it("speaks plainly about tasks that no longer match their note (R2-TSK-03)", async () => {
    mockBgRequest.mockImplementation(async (req: { path?: string; method?: string }) => {
      const path = String(req.path || "")
      if (path.startsWith("/api/v1/notes/tasks/drifts")) {
        return {
          drifts: [{
            id: "drift-1", note_id: "note-1", task_id: "task-1", marker_base_revision: 1, marker_base_hash: "abc",
            reason_code: "both_changed", status: "open", lifecycle_revision: 1,
            created_at: "2026-12-05T00:00:00Z", updated_at: "2026-12-05T00:00:00Z",
          }],
        }
      }
      if (path.startsWith("/api/v1/notes/tasks")) {
        return {
          tasks: [
            { id: "task-1", note_id: "note-1", text: "Review the roadmap", status: "open", metadata: {}, projection_status: "ambiguous", version: 2, note: { id: "note-1", title: "Roadmap", version: 3 } },
            { id: "task-2", note_id: "note-1", text: "Ship docs", status: "open", metadata: {}, projection_status: "live", version: 1, note: { id: "note-1", title: "Roadmap", version: 3 } },
          ],
          reconciliation: { status: "clean" },
        }
      }
      return {}
    })
    renderWithQuery(
      <NotesTasksWorkspace isOnline notes={[{ id: "note-1", title: "Roadmap", version: 3 }]} selectedNoteId="note-1" onSelectNote={vi.fn()} onBackToNotes={vi.fn()} />
    )

    const reviewRow = (await screen.findByText("Review the roadmap")).closest("li") as HTMLElement
    const syncedRow = screen.getByText("Ship docs").closest("li") as HTMLElement
    expect(within(reviewRow).getByText("Needs review")).toBeInTheDocument()
    expect(within(reviewRow).queryByText("ambiguous")).not.toBeInTheDocument()
    expect(within(syncedRow).queryByRole("button", { name: /reconcile|re-check/i })).not.toBeInTheDocument()
    expect(screen.queryByText(/reconcile/i)).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("notes-task-review-drifts-task-1"))
    const drift = await screen.findByTestId("notes-task-drift-drift-1")
    expect(within(drift).getByText("The task and its line in the note were both edited.")).toBeInTheDocument()
    expect(within(drift).getByText("Review the roadmap")).toBeInTheDocument()
    expect(screen.getByTestId("notes-task-drifts-panel")).not.toHaveTextContent(/drift|projection|both changed|task-1/i)
  })

  it("lists tasks, creates a structured task, and resolves projection drift in NotesTasksWorkspace", async () => {
    mockBgRequest.mockImplementation(async (req: { path?: string; method?: string }) => {
      const path = String(req.path || "")
      const method = String(req.method || "GET").toUpperCase()
      if (path.startsWith("/api/v1/notes/tasks/drifts")) {
        return {
          drifts: [
            {
              id: "drift-1",
              note_id: "note-1",
              task_id: "task-1",
              marker_base_revision: 1,
              marker_base_hash: "abc",
              reason_code: "text_mismatch",
              status: "open",
              lifecycle_revision: 1,
              created_at: "2026-12-05T00:00:00Z",
              updated_at: "2026-12-05T00:00:00Z",
            },
          ],
        }
      }
      if (path.includes("/drifts/drift-1/resolve") && method === "POST") {
        return { id: "drift-1", status: "resolved" }
      }
      if (path.startsWith("/api/v1/notes/tasks") && method === "GET") {
        return {
          tasks: [
            {
              id: "task-1",
              note_id: "note-1",
              text: "Verify ADR-142 acceptance criteria",
              status: "open",
              metadata: { due_date: "2026-12-10", priority: "high", estimate: "30m" },
              projection_status: "ambiguous",
              version: 2,
              note: { id: "note-1", title: "Roadmap", version: 3 },
            },
          ],
          reconciliation: { status: "clean" },
        }
      }
      if (path === "/api/v1/notes/note-1/tasks" && method === "POST") {
        return {
          id: "task-2",
          note_id: "note-1",
          text: "Ship docs",
          status: "open",
          metadata: {},
          projection_status: "live",
          version: 1,
        }
      }
      return {}
    })

    renderWithQuery(
      <NotesTasksWorkspace
        isOnline
        notes={[{ id: "note-1", title: "Roadmap", version: 3 }]}
        selectedNoteId="note-1"
        onSelectNote={vi.fn()}
        onBackToNotes={vi.fn()}
      />
    )

    expect(await screen.findByText("Verify ADR-142 acceptance criteria")).toBeInTheDocument()
    expect(screen.getByText("Due 2026-12-10")).toBeInTheDocument()

    // Open drift review panel and resolve
    fireEvent.click(screen.getByTestId("notes-task-review-drifts-task-1"))
    expect(await screen.findByTestId("notes-task-drift-drift-1")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Keep task" }))

    await waitFor(() => {
      expect(
        mockBgRequest.mock.calls.some(([req]) =>
          String((req as { path?: string }).path).includes("/drifts/drift-1/resolve")
        )
      ).toBe(true)
    })

    // Create a new task
    fireEvent.click(await screen.findByTestId("notes-tasks-create-open"))
    fireEvent.change(screen.getByTestId("notes-tasks-create-input"), {
      target: { value: "Ship docs" },
    })
    fireEvent.click(screen.getByTestId("notes-tasks-create-submit"))

    await waitFor(() => {
      expect(
        mockBgRequest.mock.calls.some(
          ([req]) =>
            (req as { path?: string; method?: string }).path === "/api/v1/notes/note-1/tasks" &&
            (req as { method?: string }).method === "POST"
        )
      ).toBe(true)
    })
  })

  it("reads and writes /notes?view=tasks route query parameters and canonical Flashcard note links", () => {
    expect(readNoteRouteViewMode("?view=tasks")).toBe("tasks")
    expect(readNoteRouteViewMode("?note=42")).toBeNull()
    expect(withNoteRouteViewMode("?note=42", "tasks")).toBe("?note=42&view=tasks")
    expect(withNoteRouteViewMode("?note=42&view=tasks", "list")).toBe("?note=42")

    expect(
      getFlashcardSourceMeta({
        source_ref_type: "note",
        source_ref_id: "note-99",
        conversation_id: null,
        message_id: null,
      })
    ).toMatchObject({
      type: "note",
      href: "/notes?note=note-99",
      unavailable: false,
    })
  })

  it("treats HTTP 403 in NotesAttachmentsPanel as permission denied rather than Sync unavailable", async () => {
    mockBgRequest.mockRejectedValueOnce({ status: 403, message: "Forbidden" })

    renderWithQuery(<NotesAttachmentsPanel noteId="n-403" isOnline />)

    expect(await screen.findByTestId("notes-attachments-permission-denied")).toBeInTheDocument()
    expect(screen.queryByTestId("notes-attachments-sync-readonly")).not.toBeInTheDocument()
  })

  it("names the new-task note and priority pickers for assistive tech (R2-VIS-01)", async () => {
    mockBgRequest.mockResolvedValue({ tasks: [], reconciliation: { status: "clean" } })

    renderWithQuery(
      <NotesTasksWorkspace
        isOnline
        notes={[{ id: "note-1", title: "Roadmap", version: 1 }]}
        selectedNoteId="note-1"
        onSelectNote={vi.fn()}
        onBackToNotes={vi.fn()}
      />
    )

    fireEvent.click(await screen.findByTestId("notes-tasks-create-open"))
    expect(await screen.findByRole("combobox", { name: "Target note" })).toBeInTheDocument()
    expect(screen.getByRole("combobox", { name: "Priority" })).toBeInTheDocument()
  })

  it("keeps Add task collapsed, takes a real date, and finds target notes on the server (R2-TSK-04)", async () => {
    mockBgRequest.mockImplementation(async (request: { path?: string }) => {
      const path = String(request.path || "")
      if (path.startsWith("/api/v1/notes/search/")) return [{ id: "note-far", title: "Far away note" }]
      return { tasks: [], reconciliation: { status: "clean" } }
    })
    renderWithQuery(
      <NotesTasksWorkspace
        isOnline
        notes={[{ id: "note-1", title: "Roadmap", version: 1 }]}
        selectedNoteId="note-1"
        onSelectNote={vi.fn()}
        onBackToNotes={vi.fn()}
      />
    )

    const open = await screen.findByRole("button", { name: "Add task" })
    expect(screen.queryByTestId("notes-tasks-create-form")).not.toBeInTheDocument()
    fireEvent.click(open)
    expect(screen.getByLabelText("Due date")).toHaveAttribute("type", "date")

    fireEvent.change(screen.getByRole("combobox", { name: "Target note" }), { target: { value: "Far" } })
    await waitFor(() => {
      expect(
        mockBgRequest.mock.calls.some(([req]) =>
          String((req as { path?: string }).path).startsWith("/api/v1/notes/search/?query=Far")
        )
      ).toBe(true)
    })
    expect(await screen.findByText("Far away note")).toBeInTheDocument()
  })

  it("says tasks failed to load and offers Retry instead of an empty list (R2-TSK-02)", async () => {
    mockBgRequest.mockRejectedValue(new Error("boom"))

    renderWithQuery(
      <NotesTasksWorkspace
        isOnline
        notes={[{ id: "note-1", title: "Roadmap", version: 1 }]}
        selectedNoteId="note-1"
        onSelectNote={vi.fn()}
        onBackToNotes={vi.fn()}
      />
    )

    expect(await screen.findByRole("alert")).toHaveTextContent("Couldn't load tasks.")
    expect(screen.queryByTestId("notes-tasks-empty")).not.toBeInTheDocument()

    mockBgRequest.mockResolvedValue({ tasks: [], reconciliation: { status: "clean" } })
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    const empty = await screen.findByTestId("notes-tasks-empty")
    // Markdown shows as typed text, not raw backticks (R2-TSK-05).
    expect(empty).toHaveTextContent("Start a line with - [ ] in any note, or use Add task.")
  })

  it("exposes aria-pressed on NotesTasksWorkspace status and link filter buttons", async () => {
    mockBgRequest.mockResolvedValue({ tasks: [], reconciliation: { status: "clean" } })

    renderWithQuery(
      <NotesTasksWorkspace
        isOnline
        notes={[{ id: "note-1", title: "Roadmap", version: 1 }]}
        selectedNoteId="note-1"
        onSelectNote={vi.fn()}
        onBackToNotes={vi.fn()}
      />
    )

    const statusAll = await screen.findByTestId("notes-tasks-status-all")
    const statusOpen = screen.getByTestId("notes-tasks-status-open")
    expect(statusOpen).toHaveAttribute("aria-pressed", "true")
    expect(statusAll).toHaveAttribute("aria-pressed", "false")

    fireEvent.click(statusAll)
    expect(statusAll).toHaveAttribute("aria-pressed", "true")
    expect(statusOpen).toHaveAttribute("aria-pressed", "false")

    const linkAll = screen.getByTestId("notes-tasks-projection-all")
    const linkLive = screen.getByTestId("notes-tasks-projection-live")
    expect(linkAll).toHaveAttribute("aria-pressed", "true")
    expect(linkLive).toHaveAttribute("aria-pressed", "false")

    fireEvent.click(linkLive)
    expect(linkAll).toHaveAttribute("aria-pressed", "false")
    expect(linkLive).toHaveAttribute("aria-pressed", "true")
  })

  it("scopes NotesDock drafts to the active account, drops server notes on hydrate, and preserves originalNote", async () => {
    const makeConfig = (sub: string) =>
      JSON.stringify({
        serverUrl: "http://localhost:8000",
        authMode: "multi-user",
        authSource: "manual",
        accessToken: `hdr.${btoa(JSON.stringify({ sub }))}.sig`,
      })

    localStorage.clear()
    localStorage.setItem("tldwConfig", makeConfig("alice"))
    useNotesDockStore.setState({ notes: [], activeNoteId: null })

    // Server note opened into dock preserves originalNote across openNote and markSaved, and is never persisted
    const opened = useNotesDockStore.getState().openNote({
      id: 77,
      title: "Server Note",
      content: "Original body",
      keywords: ["k1"],
      version: 1,
      originalNote: { id: 77, provenance: "keep-me" },
    })
    expect(opened.originalNote).toEqual({ id: 77, provenance: "keep-me" })

    const saved = useNotesDockStore.getState().markSaved(opened.localId, {
      id: 77,
      title: "Server Note v2",
      content: "Updated body",
      keywords: ["k1"],
      version: 2,
      originalNote: { id: 77, provenance: "keep-me-v2" },
    })
    expect(saved?.originalNote).toEqual({ id: 77, provenance: "keep-me-v2" })

    // Local unsaved draft IS persisted with Alice's draftScope; server note is excluded
    const draft = useNotesDockStore.getState().createDraft()
    useNotesDockStore.getState().updateNote(draft.localId, { title: "Alice Draft", content: "Secret" })

    const rawPersisted = localStorage.getItem("tldw-notes-dock")
    expect(rawPersisted).toBeTruthy()
    const parsedPersisted = JSON.parse(rawPersisted as string)
    expect(parsedPersisted.state.notes).toHaveLength(1)
    expect(parsedPersisted.state.notes[0].title).toBe("Alice Draft")
    expect(parsedPersisted.state.notes[0].id).toBeUndefined()
    expect(parsedPersisted.state.draftScope).toBeTruthy()

    // Rehydrating under Bob's account drops Alice's persisted draft
    localStorage.setItem("tldwConfig", makeConfig("bob"))
    await useNotesDockStore.persist.rehydrate()
    expect(useNotesDockStore.getState().notes).toEqual([])
    expect(useNotesDockStore.getState().activeNoteId).toBeNull()

    // Account boundary events clear live notes
    const bobDraft = useNotesDockStore.getState().createDraft()
    useNotesDockStore.getState().updateNote(bobDraft.localId, { title: "Bob Draft", content: "Private" })
    expect(useNotesDockStore.getState().notes).toHaveLength(1)

    window.dispatchEvent(new Event("tldw:auth-credentials-changed"))
    expect(useNotesDockStore.getState().notes).toEqual([])
    expect(useNotesDockStore.getState().activeNoteId).toBeNull()
    localStorage.clear()
  })

  it("notifies onRefreshNotes with the mutated note id after Tasks workspace toggle and create", async () => {
    const onRefreshNotes = vi.fn()
    mockBgRequest.mockImplementation(async (req: { path: string; method?: string }) => {
      if (req.path.startsWith("/api/v1/notes/tasks/status")) {
        return { tasks: [] }
      }
      if (req.path.startsWith("/api/v1/notes/note-7/tasks") && req.method === "POST") {
        return { id: "t-2", note_id: "note-7", text: "Follow up", status: "open", version: 1 }
      }
      if (req.path === "/api/v1/notes/note-7" && req.method === "GET") {
        return { id: "note-7", title: "Alpha", version: 6 }
      }
      return {
        tasks: [
          {
            id: "t-1",
            note_id: "note-7",
            text: "Ship fix",
            status: "open",
            projection_status: "live",
            version: 1,
            note: { id: "note-7", title: "Alpha", version: 5 },
          },
        ],
        reconciliation: { status: "clean" },
      }
    })

    renderWithQuery(
      <NotesTasksWorkspace
        isOnline
        notes={[{ id: "note-7", title: "Alpha", version: 5 }]}
        selectedNoteId="note-7"
        onSelectNote={vi.fn()}
        onBackToNotes={vi.fn()}
        onRefreshNotes={onRefreshNotes}
      />
    )

    const toggleCheckbox = await screen.findByTestId("notes-task-checkbox-t-1")
    fireEvent.click(toggleCheckbox)
    await waitFor(() => {
      expect(onRefreshNotes).toHaveBeenCalledWith("note-7")
    })

    fireEvent.click(await screen.findByTestId("notes-tasks-create-open"))
    const createInput = screen.getByTestId("notes-tasks-create-input")
    fireEvent.change(createInput, { target: { value: "Follow up" } })
    fireEvent.submit(screen.getByTestId("notes-tasks-create-form"))
    await waitFor(() => {
      expect(onRefreshNotes).toHaveBeenCalledTimes(2)
      expect(onRefreshNotes).toHaveBeenLastCalledWith("note-7")
    })
  })
})
