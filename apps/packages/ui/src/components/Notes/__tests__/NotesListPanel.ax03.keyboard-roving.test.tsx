import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import NotesListPanel from "../NotesListPanel"
import type { NoteListItem } from "../types"

// AX-03: the notes list is a single Tab stop with keyboard row actions.

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?: string | { defaultValue?: string; [key: string]: unknown }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) {
        return defaultValueOrOptions.defaultValue.replace(/{{(\w+)}}/g,
          (_, name) => String(defaultValueOrOptions[name]))
      }
      return key
    }
  })
}))

const makeNotes = (count: number): NoteListItem[] =>
  Array.from({ length: count }, (_, index) => ({
    id: `n${index + 1}`,
    title: `Note ${index + 1} title`,
    content: `Body of note ${index + 1}`,
    updated_at: "2026-10-02T15:00:00.000Z",
    deleted: false,
    keywords: index === 0 ? ["research"] : []
  }))

type PanelOverrides = Partial<React.ComponentProps<typeof NotesListPanel>>

const renderPanel = (overrides: PanelOverrides = {}) => {
  const props: React.ComponentProps<typeof NotesListPanel> = {
    listMode: "active",
    searchQuery: "",
    bulkSelectedIds: [],
    isOnline: true,
    isFetching: false,
    demoEnabled: false,
    capsLoading: false,
    capabilities: { hasNotes: true } as PanelOverrides["capabilities"],
    notes: makeNotes(3),
    total: 3,
    page: 1,
    pageSize: 20,
    selectedId: null,
    onSelectNote: vi.fn(),
    onToggleBulkSelection: vi.fn(),
    onTogglePinned: vi.fn(),
    onChangePage: vi.fn(),
    onCreateNote: vi.fn(),
    onResetEditor: vi.fn(),
    onOpenSettings: vi.fn(),
    onOpenHealth: vi.fn(),
    onRestoreNote: vi.fn(),
    onExportAllMd: vi.fn(),
    onExportAllCsv: vi.fn(),
    onExportAllJson: vi.fn(),
    ...overrides
  }
  const utils = render(<NotesListPanel {...props} />)
  return { ...utils, props }
}

const rowButton = (index: number) =>
  screen.getByRole("button", { name: `Open note Note ${index} title` })

describe("NotesListPanel AX-03 keyboard access", () => {
  it("keeps the default 20-row page fully rendered", () => {
    renderPanel({ notes: makeNotes(20), pageSize: 20, total: 1053 })
    const last = screen.getByTestId("notes-open-button-n20")
    expect(last.closest('[role="listitem"]')).not.toHaveClass("[content-visibility:auto]")
  })

  it("reports absolute positions and the actual range on a short page", () => {
    renderPanel({ page: 6, pageSize: 20, total: 1053 })
    const rows = screen.getByTestId("notes-results-scroll").querySelectorAll('[role="listitem"]')
    expect(rows[0]).toHaveAttribute("aria-posinset", "101")
    expect(rows[2]).toHaveAttribute("aria-posinset", "103")
    expect(rows[2]).toHaveAttribute("aria-setsize", "1053")
    expect(screen.getByText("Showing 101-103 of 1053")).toBeInTheDocument()
  })

  it("keeps deferred rows reachable by End and bulk selection", () => {
    const { props } = renderPanel({ notes: makeNotes(100), pageSize: 100, total: 1053 })
    const first = screen.getByTestId("notes-open-button-n1")
    const last = screen.getByTestId("notes-open-button-n100")
    expect(last.closest('[role="listitem"]')).toHaveClass("[content-visibility:auto]")
    fireEvent.keyDown(first, { key: "End" })
    expect(last).toHaveFocus()
    fireEvent.keyDown(last, { key: "x" })
    expect(props.onToggleBulkSelection).toHaveBeenCalledWith("n100", true, false)
  })

  it("exposes the results as one Tab stop with row controls out of the Tab order", () => {
    renderPanel({ selectedId: "n2" })

    expect(rowButton(1)).toHaveAttribute("tabindex", "-1")
    expect(rowButton(2)).toHaveAttribute("tabindex", "0")
    expect(rowButton(3)).toHaveAttribute("tabindex", "-1")
    for (const checkbox of screen.getAllByRole("checkbox")) {
      expect(checkbox).toHaveAttribute("tabindex", "-1")
    }
    expect(screen.getByTestId("notes-pin-toggle-n1")).toHaveAttribute("tabindex", "-1")
  })

  it("makes the first row the Tab stop when no note is open and follows focus", () => {
    renderPanel()

    expect(rowButton(1)).toHaveAttribute("tabindex", "0")
    rowButton(1).focus()
    fireEvent.keyDown(rowButton(1), { key: "ArrowDown" })
    expect(rowButton(2)).toHaveFocus()
    expect(rowButton(2)).toHaveAttribute("tabindex", "0")
    expect(rowButton(1)).toHaveAttribute("tabindex", "-1")
  })

  it("supports Home, End, PageUp and PageDown", () => {
    renderPanel({ notes: makeNotes(25), total: 25 })

    rowButton(1).focus()
    fireEvent.keyDown(rowButton(1), { key: "End" })
    expect(rowButton(25)).toHaveFocus()

    fireEvent.keyDown(rowButton(25), { key: "Home" })
    expect(rowButton(1)).toHaveFocus()

    fireEvent.keyDown(rowButton(1), { key: "PageDown" })
    expect(rowButton(11)).toHaveFocus()

    fireEvent.keyDown(rowButton(11), { key: "PageUp" })
    expect(rowButton(1)).toHaveFocus()
  })

  it("selects with X or Space and pins with P on the focused row", () => {
    const onToggleBulkSelection = vi.fn()
    const onTogglePinned = vi.fn()
    renderPanel({ onToggleBulkSelection, onTogglePinned, bulkSelectedIds: ["n2"] })

    fireEvent.keyDown(rowButton(1), { key: "x" })
    expect(onToggleBulkSelection).toHaveBeenLastCalledWith("n1", true, false)

    fireEvent.keyDown(rowButton(2), { key: " " })
    expect(onToggleBulkSelection).toHaveBeenLastCalledWith("n2", false, false)

    fireEvent.keyDown(rowButton(3), { key: "p" })
    expect(onTogglePinned).toHaveBeenCalledWith("n3")
  })

  it("keeps Space on a row from also opening the note when the key comes up", () => {
    const onSelectNote = vi.fn()
    const onToggleBulkSelection = vi.fn()
    renderPanel({ onSelectNote, onToggleBulkSelection })

    fireEvent.keyDown(rowButton(1), { key: " " })
    // Buttons activate on keyup (Firefox clicks even when keydown was cancelled).
    const notCancelled = fireEvent.keyUp(rowButton(1), { key: " " })
    expect(notCancelled).toBe(false)
    expect(onToggleBulkSelection).toHaveBeenCalledTimes(1)
  })

  it("copies the target row by click or L and reports refused writes without opening it", async () => {
    const writeText = vi.fn().mockResolvedValueOnce(undefined).mockRejectedValueOnce(new Error("denied"))
    const previous = Object.getOwnPropertyDescriptor(navigator, "clipboard")
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } })
    try {
      const { props } = renderPanel()
      const copy = screen.getByRole("button", { name: "Copy note link for Note 2 title" })
      expect(copy).toHaveAttribute("tabindex", "-1")
      fireEvent.click(copy)
      expect(await screen.findByText("Note link copied")).toBeInTheDocument()
      expect(writeText).toHaveBeenCalledWith("[[Note 2 title]]")
      const row = rowButton(1)
      row.focus()
      fireEvent.keyDown(row, { key: "l", ctrlKey: true })
      fireEvent.keyDown(row, { key: "l" })
      expect(await screen.findByText("Could not copy the note link.")).toBeInTheDocument()
      expect(writeText).toHaveBeenCalledTimes(2)
      expect(writeText).toHaveBeenLastCalledWith("[[Note 1 title]]")
      expect(row).toHaveFocus()
      expect(props.onSelectNote).not.toHaveBeenCalled()
      expect(props.onToggleBulkSelection).not.toHaveBeenCalled()
    } finally {
      if (previous) Object.defineProperty(navigator, "clipboard", previous)
      else Reflect.deleteProperty(navigator, "clipboard")
    }
  })

  it("offers neither a button nor a shortcut for an unsafe legacy title", () => {
    const notes = [{ ...makeNotes(1)[0], title: "one]] and [[two" }]
    renderPanel({ notes, total: 1 })
    expect(screen.queryByRole("button", { name: /Copy note link/ })).toBeNull()
    expect(screen.getByTestId("notes-open-button-n1")).not.toHaveAttribute("aria-keyshortcuts")
  })

  it("omits copy actions in Trash", () => {
    renderPanel({ listMode: "trash" })
    expect(screen.queryByRole("button", { name: /Copy note link/ })).toBeNull()
  })

  it("opens through the keyboard handler on Enter so the editor can take focus", () => {
    const onSelectNote = vi.fn()
    const onOpenNoteFromKeyboard = vi.fn()
    renderPanel({ onSelectNote, onOpenNoteFromKeyboard })

    fireEvent.keyDown(rowButton(2), { key: "Enter" })
    expect(onOpenNoteFromKeyboard).toHaveBeenCalledWith("n2")
    expect(onSelectNote).not.toHaveBeenCalled()

    fireEvent.click(rowButton(3))
    expect(onSelectNote).toHaveBeenCalledWith("n3")
  })

  it("keeps the accessible name to the title and describes the row details", () => {
    renderPanel()

    const button = rowButton(1)
    const describedBy = String(button.getAttribute("aria-describedby") || "")
    const description = describedBy
      .split(/\s+/)
      .filter(Boolean)
      .map((id) => document.getElementById(id)?.textContent || "")
      .join(" ")
    expect(description).toContain("Body of note 1")
    expect(description).toContain("research")
    expect(description).toMatch(/Enter/)
  })
})

// axe scrollable-region-focusable: an empty library has no rows to focus, so
// the scrolling results area itself must be reachable and named. With rows,
// the rows stay the single Tab stop.
describe("NotesListPanel results scroller", () => {
  it("is a named Tab stop when there are no notes to focus", () => {
    renderPanel({ notes: [], total: 0 })

    const scroller = screen.getByTestId("notes-results-scroll")
    expect(scroller).toHaveAttribute("tabindex", "0")
    // Distinct from the sidebar's "Notes list" region (axe landmark-unique).
    expect(scroller).toHaveAccessibleName("Notes results")
  })

  it("adds no Tab stop when the rows are focusable", () => {
    renderPanel()

    expect(screen.getByTestId("notes-results-scroll")).not.toHaveAttribute("tabindex")
  })
})
