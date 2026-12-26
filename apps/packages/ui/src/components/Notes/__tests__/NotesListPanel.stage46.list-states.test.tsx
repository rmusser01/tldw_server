import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"
import NotesActionsMenu from "../NotesActionsMenu"
import NotesListPanel from "../NotesListPanel"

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
      if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
      return key
    }
  })
}))

vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionActions: () => ({
    checkOnce: vi.fn()
  })
}))

const renderPanel = (
  overrides: Partial<React.ComponentProps<typeof NotesListPanel>> = {}
) => {
  const props: React.ComponentProps<typeof NotesListPanel> = {
    listMode: "active",
    searchQuery: "",
    isOnline: true,
    isFetching: false,
    demoEnabled: false,
    capsLoading: false,
    capabilities: { hasNotes: true } as any,
    notes: [],
    total: 0,
    page: 1,
    pageSize: 20,
    selectedId: null,
    onCreateNote: vi.fn(),
    onSelectNote: vi.fn(),
    onChangePage: vi.fn(),
    onResetEditor: vi.fn(),
    onOpenSettings: vi.fn(),
    onOpenHealth: vi.fn(),
    onRestoreNote: vi.fn(),
    ...overrides
  }

  const view = render(<NotesListPanel {...props} />)
  return (next: Partial<React.ComponentProps<typeof NotesListPanel>>) =>
    view.rerender(<NotesListPanel {...props} {...next} />)
}

const renderMenu = (overrides: Partial<React.ComponentProps<typeof NotesActionsMenu>> = {}) => {
  const props: React.ComponentProps<typeof NotesActionsMenu> = {
    isOnline: true,
    isTrashView: false,
    hasNotes: true,
    capsLoading: false,
    capabilities: { hasNotes: true } as any,
    onExportAllMd: vi.fn(),
    onExportAllCsv: vi.fn(),
    onExportAllJson: vi.fn(),
    ...overrides
  }
  const view = render(<NotesActionsMenu {...props} />)
  return {
    update: (next: Partial<typeof props>) =>
      view.rerender(<NotesActionsMenu {...props} {...next} />)
  }
}

describe("NotesListPanel stage 46 list states", () => {
  it("renders loading state with an accessible status label", () => {
    renderPanel({ isFetching: true })

    expect(screen.getByTestId("notes-list-loading")).toHaveAttribute("role", "status")
    expect(screen.getByText("Loading notes...")).toBeInTheDocument()
  })

  it("renders first-time empty state separately from filtered no-results state", async () => {
    renderPanel({ hasActiveFilters: false })

    expect(await screen.findByText("No notes yet")).toBeInTheDocument()
    expect(screen.queryByText("No notes match your filters")).not.toBeInTheDocument()
  })

  it("renders no-results state for active search and exposes clear filters", async () => {
    const onClearFilters = vi.fn()
    renderPanel({
      searchQuery: "alpha",
      hasActiveFilters: true,
      onClearFilters
    })

    expect(await screen.findByText("No notes match your filters")).toBeInTheDocument()
    expect(screen.getByText('No notes match "alpha".')).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Clear search & filters" }))
    expect(onClearFilters).toHaveBeenCalledTimes(1)
  })

  it("renders list load errors with retry action instead of an empty state", async () => {
    const onRetry = vi.fn()
    renderPanel({
      hasError: true,
      errorMessage: "Server unavailable",
      onRetry
    })

    expect(await screen.findByTestId("notes-list-error-state")).toHaveTextContent(
      "Could not load notes"
    )
    expect(screen.getByText("Server unavailable")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    expect(onRetry).toHaveBeenCalledTimes(1)
  })

  it("opens Notes actions from the keyboard and returns focus on Escape", async () => {
    const user = userEvent.setup()
    renderMenu()
    const trigger = screen.getByRole("button", { name: "Notes actions" })

    expect(trigger).toHaveAttribute("aria-haspopup", "menu")
    expect(trigger).toHaveAttribute("aria-expanded", "false")
    trigger.focus()
    await user.keyboard("{Enter}")
    const menu = await screen.findByRole("menu")
    expect(trigger).toHaveAttribute("aria-controls", menu.id)
    expect(trigger).toHaveAttribute("aria-expanded", "true")
    const first = screen.getByRole("menuitem", { name: "Import notes…" })
    await waitFor(() => expect(first).toHaveFocus())

    await user.keyboard("{Escape}")
    expect(trigger).toHaveFocus()
    expect(trigger).toHaveAttribute("aria-expanded", "false")
  })

  it("returns focus to the trigger and disables export while the selected format runs", async () => {
    const user = userEvent.setup()
    const onExportAllCsv = vi.fn()
    const view = renderMenu({ onExportAllCsv })
    const trigger = screen.getByRole("button", { name: "Notes actions" })
    trigger.focus()
    await user.keyboard(" ")
    const csv = await screen.findByRole("menuitem", { name: "Export matching notes as CSV" })
    csv.focus()
    fireEvent.click(csv)

    expect(onExportAllCsv).toHaveBeenCalledOnce()
    expect(trigger).toHaveFocus()
    view.update({ exportInProgress: true })
    await user.keyboard("{Enter}")
    const again = await screen.findByRole("menuitem", { name: "Export matching notes as CSV" })
    expect(again).toHaveAttribute("aria-disabled", "true")
    fireEvent.click(again)
    expect(onExportAllCsv).toHaveBeenCalledOnce()
  })
})
