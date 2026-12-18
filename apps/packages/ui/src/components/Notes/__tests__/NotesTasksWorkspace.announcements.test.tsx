import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, within, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"
import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer"
import type { NoteTask, NoteTaskStatus, NoteTaskStatusUpdate } from "@/services/notes-tasks"
import NotesTasksWorkspace from "../NotesTasksWorkspace"

const { request } = vi.hoisted(() => ({ request: vi.fn() }))

vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, options?: { defaultValue?: string }) => options?.defaultValue ?? key
  })
}))

function renderTasks(updateStatus: (status: NoteTaskStatus) => Promise<void>, title = "Release plan") {
  const note = { id: "note-1", title, version: 1 }
  let task: NoteTask = {
    id: "task-1",
    note_id: note.id,
    note,
    text: "Review the draft",
    status: "open",
    metadata: {},
    projection_status: "live",
    version: 1
  }
  request.mockImplementation(async ({ path, body }: {
    path: string
    body?: { updates: NoteTaskStatusUpdate[] }
  }) => {
    const url = new URL(path, "https://notes.example.test")
    if (url.pathname === "/api/v1/notes/tasks/status" && body) {
      const { status } = body.updates[0]
      await updateStatus(status)
      task = { ...task, status, version: task.version + 1 }
      return { tasks: [task] }
    }
    if (url.pathname === "/api/v1/notes/tasks") {
      const status = url.searchParams.get("status")
      return {
        tasks: status === null || status === task.status ? [task] : [],
        reconciliation: { status: "clean" }
      }
    }
    if (url.pathname === "/api/v1/notes/note-2/tasks") return task
    throw new Error(`Unexpected request to ${path}`)
  })

  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const user = userEvent.setup()
  render(
    <QueryClientProvider client={client}>
      <LiveAnnouncer>
        <NotesTasksWorkspace
          isOnline
          notes={title ? [note] : [note, { id: "note-2", title: "  ", version: 1 }]}
          selectedNoteId={note.id}
          onSelectNote={vi.fn()}
          onBackToNotes={vi.fn()}
        />
      </LiveAnnouncer>
    </QueryClientProvider>
  )
  return user
}

describe("Notes Tasks status announcements", () => {
  it("selects the second unnamed note without exposing internal IDs in the listbox", async () => {
    const user = renderTasks(vi.fn(), "")
    await screen.findByRole("button", { name: "Untitled note" })
    await user.click(screen.getByTestId("notes-tasks-create-open"))
    await user.type(screen.getByTestId("notes-tasks-create-input"), "Follow up")
    const target = screen.getByRole("combobox", { name: "Target note" })
    await user.click(target)
    const options = await screen.findByRole("listbox")
    expect(options).not.toHaveTextContent("note-")
    await user.click(within(options).getByRole("option", { name: "Untitled note (2)" }))
    await user.click(screen.getByTestId("notes-tasks-create-submit"))
    await waitFor(() => expect(request).toHaveBeenCalledWith(expect.objectContaining({
      method: "POST", path: "/api/v1/notes/note-2/tasks"
    })))
  })

  it("announces confirmed changes through the shared region when the task leaves the current filter", async () => {
    let confirmCompletion!: () => void
    const completion = new Promise<void>(resolve => { confirmCompletion = resolve })
    const updateStatus = vi.fn().mockResolvedValue(undefined).mockReturnValueOnce(completion)
    const user = renderTasks(updateStatus)
    const region = screen.getByTestId("live-announcer-polite")
    const openTask = await screen.findByRole("checkbox", { name: "Review the draft" })

    openTask.focus()
    await user.keyboard(" ")
    expect(updateStatus).toHaveBeenCalledWith("done")
    expect(region).toBeEmptyDOMElement()
    confirmCompletion()

    await screen.findByTestId("notes-tasks-empty")
    expect(within(region).getAllByText("Task marked complete.")).toHaveLength(1)

    await user.click(screen.getByRole("button", { name: "Done" }))
    const completedTask = await screen.findByRole("checkbox", { name: "Review the draft" })
    expect(completedTask).toBeChecked()
    await user.click(completedTask)

    await screen.findByTestId("notes-tasks-empty")
    expect(within(region).getAllByText("Task reopened.")).toHaveLength(1)
    expect(screen.getByTestId("live-announcer-polite")).toBe(region)
  })

  it.each([
    [{ status: 409 }, "The task changed. Refresh Tasks and check the note before trying again."],
    [{ status: 412, code: "request_config_scope_changed" }, "The active server or account changed. Reopen the page and try again."],
    [{ status: 503 }, "Check Tasks and the note before trying again."],
    [{ status: 403 }, "Your account does not have permission for this action."]
  ] as const)("explains a failed status change without announcing success for %j", async (failure, advice) => {
    const error = Object.assign(new Error("private detail"), failure)
    const user = renderTasks(vi.fn().mockRejectedValue(error))
    const task = await screen.findByRole("checkbox", { name: "Review the draft" })

    await user.click(task)

    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent("Could not confirm the task status. " + advice)
    expect(alert).not.toHaveTextContent("private detail")
    expect(task).not.toBeChecked()
    expect(screen.getByTestId("live-announcer-polite")).toBeEmptyDOMElement()
  })
})
