import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, within } from "@testing-library/react"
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

function renderTasks(updateStatus: (status: NoteTaskStatus) => Promise<void>) {
  const note = { id: "note-1", title: "Release plan", version: 1 }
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
    throw new Error(`Unexpected request to ${path}`)
  })

  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const user = userEvent.setup()
  render(
    <QueryClientProvider client={client}>
      <LiveAnnouncer>
        <NotesTasksWorkspace
          isOnline
          notes={[note]}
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

  it("shows the inline error when the server rejects a change", async () => {
    const error = "The task changed. Refresh and try again."
    const user = renderTasks(vi.fn().mockRejectedValue(new Error(error)))
    const task = await screen.findByRole("checkbox", { name: "Review the draft" })

    await user.click(task)

    expect(await screen.findByRole("alert")).toHaveTextContent(error)
    expect(task).not.toBeChecked()
    expect(screen.getByTestId("live-announcer-polite")).toBeEmptyDOMElement()
  })
})
