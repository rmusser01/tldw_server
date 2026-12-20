import React from "react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { RESUME_TOUCH_TARGET_CLASS, localDateString, NotesResumeBlock, summarizeDueTasks } from "../NotesResumeBlock"
import type { NoteTask } from "@/services/notes-tasks"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, o?: string | { defaultValue?: string; [k: string]: unknown }) => {
      const raw = typeof o === "string" ? o : o?.defaultValue ?? key
      return raw.replace(/\{\{(\w+)\}\}/g, (_m, k) => String((o as any)?.[k] ?? ""))
    }
  })
}))

const task = (status: "open" | "done", due: string | null): NoteTask =>
  ({ id: `${status}${due}`, note_id: "n", text: "t", status, metadata: { due_date: due } }) as NoteTask

describe("summarizeDueTasks", () => {
  it("counts only open tasks, by date part", () => {
    const tasks = [
      task("open", "2026-12-18"),
      task("open", "2026-12-19T09:00:00Z"),
      task("done", "2026-12-19"),
      task("open", "2026-12-20"),
      task("open", null),
      task("open", "12/18/2026")
    ]
    expect(summarizeDueTasks(tasks, "2026-12-19")).toEqual({ overdue: 1, dueToday: 1 })
  })
})

describe("localDateString", () => {
  it("uses local date parts, not UTC", () => {
    // Local 23:30 on Dec 19 is already Dec 20 in UTC for any zone west of UTC.
    expect(localDateString(new Date(2026, 11, 19, 23, 30))).toBe("2026-12-19")
    expect(localDateString(new Date(2026, 0, 5, 0, 10))).toBe("2026-01-05")
  })
})

describe("NotesResumeBlock", () => {
  afterEach(cleanup)
  const none = { overdue: 0, dueToday: 0 }

  it("offers to continue the last note", () => {
    const onOpenNote = vi.fn()
    render(
      <NotesResumeBlock
        lastNote={{ id: "a1", title: "Alpha" }}
        dueCounts={none}
        onOpenNote={onOpenNote}
        onOpenTasks={vi.fn()}
      />
    )
    fireEvent.click(screen.getByRole("button", { name: "Continue “Alpha”" }))
    expect(onOpenNote).toHaveBeenCalledWith("a1")
  })

  it("gives both buttons a 44 px touch target", () => {
    render(
      <NotesResumeBlock
        lastNote={{ id: "a1", title: "Alpha" }}
        dueCounts={{ overdue: 1, dueToday: 0 }}
        onOpenNote={vi.fn()}
        onOpenTasks={vi.fn()}
      />
    )
    for (const button of screen.getAllByRole("button")) {
      expect(button.className).toContain(RESUME_TOUCH_TARGET_CLASS)
      expect(button.className).toContain("min-h-[44px]")
    }
  })

  it("shows due counts beside an Open tasks button", () => {
    const onOpenTasks = vi.fn()
    render(
      <NotesResumeBlock
        lastNote={null}
        dueCounts={{ overdue: 1, dueToday: 1 }}
        onOpenNote={vi.fn()}
        onOpenTasks={onOpenTasks}
      />
    )
    expect(screen.getByText("1 overdue · 1 due today")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Open tasks" }))
    expect(onOpenTasks).toHaveBeenCalled()
  })

  it("renders nothing without a note or due tasks, and no Continue without an id", () => {
    const { container, rerender } = render(
      <NotesResumeBlock lastNote={null} dueCounts={none} onOpenNote={vi.fn()} onOpenTasks={vi.fn()} />
    )
    expect(container).toBeEmptyDOMElement()
    rerender(
      <NotesResumeBlock lastNote={{ id: "", title: "X" }} dueCounts={none} onOpenNote={vi.fn()} onOpenTasks={vi.fn()} />
    )
    expect(container).toBeEmptyDOMElement()
  })
})
