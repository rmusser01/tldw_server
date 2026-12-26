import React from "react"
import { render, screen, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import NotesSidebar from "../NotesSidebar"
import { buildNotesSidebarProps } from "./notes-sidebar-test-props"
import { openFilterSortPanel } from "./notes-filter-sort-helpers"
import { openNotesViewSelect } from "./notes-view-select-test-utils"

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
      if (defaultValueOrOptions?.defaultValue) {
        return String(defaultValueOrOptions.defaultValue).replace(
          /\{\{(\w+)\}\}/g,
          (_match, token) => String(defaultValueOrOptions[token] ?? "")
        )
      }
      return key
    }
  })
}))

vi.mock("@/components/Notes/NotesListPanel", () => ({
  default: () => <div data-testid="notes-list-panel" />
}))

const baseProps = buildNotesSidebarProps({
  total: 1,
  queryInput: "server failure",
  hasActiveFilters: true,
  activeFilterSummary: {
    countText: "Showing 0 of 1 notes",
    detailsText: 'Query: "server failure"'
  },
  query: "server failure",
  hasListError: true,
  listErrorMessage: "Backend unavailable"
})

// AX-15 (#3124): the selected list mode and view must be exposed to assistive
// technology, not only shown by button fill colour.
// AX-16 (#3124): the section help icons need at least a 24x24 px target.
// AX-08 (#3124): and a focus ring in the focus colour.

describe("NotesSidebar toggle and help-button accessibility", () => {
  // NL-12: Notes and Trash are a radio group, so the choice is aria-checked.
  it("exposes the selected list mode as the checked radio", () => {
    const { rerender } = render(<NotesSidebar {...baseProps} />)

    expect(screen.getByTestId("notes-mode-active")).toBeChecked()
    expect(screen.getByTestId("notes-mode-trash")).not.toBeChecked()

    rerender(<NotesSidebar {...baseProps} listMode="trash" />)

    expect(screen.getByTestId("notes-mode-active")).not.toBeChecked()
    expect(screen.getByTestId("notes-mode-trash")).toBeChecked()
  })

  // NL-12: the view is a select, so the choice is the selected option.
  it("exposes the selected view as the selected option", async () => {
    render(<NotesSidebar {...baseProps} listViewMode="timeline" />)
    await openNotesViewSelect()

    const selected = ["list", "timeline", "moodboard", "graph"].map((mode) => [
      mode,
      screen.getByTestId(`notes-view-mode-${mode}`).getAttribute("aria-selected")
    ])
    expect(selected).toEqual([
      ["list", "false"],
      ["timeline", "true"],
      ["moodboard", "false"],
      ["graph", "false"]
    ])
  })

  it("gives section help icons a 24px target and a focus ring", async () => {
    render(<NotesSidebar {...baseProps} />)
    await openFilterSortPanel()

    const help = screen.getByRole("button", { name: "Saved filters help" })
    expect(help).toHaveClass("min-h-6", "min-w-6")
    expect(help).toHaveClass("focus-visible:ring-focus")
  })

  // AX-14 (#3123): screen-reader users move through the sidebar by heading.
  it("names its collapsible sections with headings that hold their toggles", async () => {
    render(
      <NotesSidebar
        {...baseProps}
        recentNotes={[{ id: "n1", title: "Alpha note" }]}
      />
    )
    await openFilterSortPanel()

    // The Views and Filters headings are gone: views sit on one row and the filters live in the panel (RN-NAV-01).
    const saved = screen.getByRole("heading", { level: 2, name: "Saved filters" })
    expect(within(saved).getByRole("button", { name: "Saved filters" })).toHaveAttribute(
      "aria-expanded",
      "false"
    )
    const recent = screen.getByRole("heading", { level: 2, name: "Recent notes" })
    expect(within(recent).getByRole("button", { name: "Recent notes" })).toHaveAttribute(
      "aria-expanded",
      "false"
    )
  })

  it("puts the timeline's date groups under a Results heading", () => {
    render(
      <NotesSidebar
        {...baseProps}
        hasListError={false}
        listViewMode="timeline"
        timelineSections={[{ key: "today", label: "Today", notes: [] }]}
      />
    )

    const timeline = screen.getByTestId("notes-timeline-view")
    expect(within(timeline).getByRole("heading", { level: 2, name: "Results" })).toBeInTheDocument()
    expect(within(timeline).getByRole("heading", { level: 3, name: "Today" })).toBeInTheDocument()
  })
})
