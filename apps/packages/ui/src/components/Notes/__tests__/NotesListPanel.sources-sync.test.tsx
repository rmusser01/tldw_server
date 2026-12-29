import React from "react"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import NotesActionsMenu from "../NotesActionsMenu"
import NotesListPanel from "../NotesListPanel"
import type { ServerCapabilities } from "@/services/tldw/server-capabilities"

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

const baseCapabilities = {
  hasNotes: true,
  hasIngestionSources: true,
  canCreateLocalDirectoryIngestionSource: true
} as ServerCapabilities

type MenuProps = React.ComponentProps<typeof NotesActionsMenu>

const renderMenu = (overrides: Partial<MenuProps> = {}) => {
  const props: MenuProps = {
    isOnline: true,
    isTrashView: false,
    hasNotes: true,
    capsLoading: false,
    capabilities: baseCapabilities,
    onExportAllMd: vi.fn(),
    onExportAllCsv: vi.fn(),
    onExportAllJson: vi.fn(),
    onImportNotes: vi.fn(),
    onSyncFolder: vi.fn(),
    ...overrides
  }
  return { ...render(<NotesActionsMenu {...props} />), props }
}

// Opens the menu unless it is already open, so several lookups keep it open.
const openMenu = async () => {
  const trigger = screen.getByRole("button", { name: "Notes actions" })
  if (trigger.getAttribute("aria-expanded") !== "true") fireEvent.click(trigger)
  return screen.findByRole("menu")
}

const item = async (name: string) =>
  within(await openMenu()).findByRole("menuitem", { name })

describe("NotesActionsMenu", () => {
  it("lists import, sync and the three exports", async () => {
    renderMenu()
    const menu = await openMenu()
    for (const name of [
      "Import notes…",
      "Sync folder…",
      "Export matching notes as Markdown (.md)",
      "Export matching notes as CSV",
      "Export matching notes as JSON"
    ]) {
      expect(await within(menu).findByRole("menuitem", { name })).toBeInTheDocument()
    }
  })

  it("runs the handlers", async () => {
    const { props } = renderMenu()
    fireEvent.click(await item("Sync folder…"))
    expect(props.onSyncFolder).toHaveBeenCalledTimes(1)
  })

  it("has no menu in trash view (NL-15)", () => {
    renderMenu({ isTrashView: true })
    expect(screen.queryByRole("button", { name: "Notes actions" })).not.toBeInTheDocument()
  })

  it("disables everything offline with the connection reasons", async () => {
    renderMenu({ isOnline: false })
    const sync = await item("Sync folder…")
    expect(sync).toHaveAttribute("aria-disabled", "true")
    expect(sync).toHaveAttribute("title", "Connect to sync folders")
    const imp = await item("Import notes…")
    expect(imp).toHaveAttribute("aria-disabled", "true")
    expect(imp).toHaveAttribute("title", "Connect to import notes")
    const exp = await item("Export matching notes as CSV")
    expect(exp).toHaveAttribute("aria-disabled", "true")
    expect(exp).toHaveAttribute("title", "Connect to export notes")
  })

  it("disables import while one is running and export while one is running", async () => {
    renderMenu({ importInProgress: true, exportInProgress: true })
    expect(await item("Import notes…")).toHaveAttribute("aria-disabled", "true")
    const exp = await item("Export matching notes as JSON")
    expect(exp).toHaveAttribute("aria-disabled", "true")
    expect(exp).toHaveAttribute("title", "Export in progress")
  })

  it("disables export when there is nothing to export", async () => {
    renderMenu({ hasNotes: false })
    const exp = await item("Export matching notes as Markdown (.md)")
    expect(exp).toHaveAttribute("aria-disabled", "true")
    expect(exp).toHaveAttribute("title", "No results to export")
  })

  it("disables Sync folder when Sources are unsupported", async () => {
    renderMenu({ capabilities: { ...baseCapabilities, hasIngestionSources: false } })
    const sync = await item("Sync folder…")
    expect(sync).toHaveAttribute("aria-disabled", "true")
    expect(sync).toHaveAttribute("title", "Sources are not available on this server")
  })

  it("disables Sync folder when the entitlement is false", async () => {
    renderMenu({
      capabilities: { ...baseCapabilities, canCreateLocalDirectoryIngestionSource: false }
    })
    const sync = await item("Sync folder…")
    expect(sync).toHaveAttribute("aria-disabled", "true")
    expect(sync).toHaveAttribute(
      "title",
      "Ask an administrator to enable server folder sync for this account"
    )
  })

  it("keeps Sync folder enabled while the entitlement is unknown", async () => {
    const { props } = renderMenu({
      capabilities: { ...baseCapabilities, canCreateLocalDirectoryIngestionSource: null }
    })
    const sync = await item("Sync folder…")
    expect(sync).not.toHaveAttribute("aria-disabled", "true")
    fireEvent.click(sync)
    expect(props.onSyncFolder).toHaveBeenCalledTimes(1)
  })
})

describe("NotesListPanel results bar and footer", () => {
  const panelProps = {
    listMode: "active",
    isOnline: true,
    isFetching: false,
    demoEnabled: false,
    capsLoading: false,
    capabilities: baseCapabilities,
    notes: [{ id: "n1", title: "One", content: "x", version: 1 }],
    total: 120,
    page: 1,
    pageSize: 20,
    selectedId: null,
    onCreateNote: vi.fn(),
    onSelectNote: vi.fn(),
    onResetEditor: vi.fn(),
    onOpenSettings: vi.fn(),
    onOpenHealth: vi.fn(),
    onRestoreNote: vi.fn()
  } as unknown as React.ComponentProps<typeof NotesListPanel>

  it("has no Import button and no antd size changer", () => {
    const { container } = render(<NotesListPanel {...panelProps} onChangePage={vi.fn()} />)
    expect(screen.queryByRole("button", { name: "Import" })).not.toBeInTheDocument()
    expect(container.querySelector(".ant-pagination-options-size-changer")).toBeNull()
  })

  // Trash has no Filter & sort panel, so its footer keeps the page size changer.
  it("keeps a page size changer in Trash", async () => {
    const onChangePage = vi.fn()
    const { container } = render(<NotesListPanel {...panelProps} listMode="trash" onChangePage={onChangePage} />)
    const changer = container.querySelector(".ant-pagination-options-size-changer")
    expect(changer).not.toBeNull()
    fireEvent.mouseDown(within(changer as HTMLElement).getByRole("combobox"))
    fireEvent.click(await screen.findByTitle("50 / page"))
    expect(onChangePage).toHaveBeenCalledWith(1, 50)
  })

  // The page size select moved into the sidebar's Filter & sort panel (RN-NAV-01); its change is tested in NotesSidebar.filter-sort-panel.
  it("keeps the page size select out of the footer", () => {
    render(<NotesListPanel {...panelProps} onChangePage={vi.fn()} />)
    expect(screen.queryByTestId("notes-page-size-select")).not.toBeInTheDocument()
  })

  it("keeps row checkboxes in the a11y tree but visually quiet until hover, focus or selection", () => {
    render(<NotesListPanel {...panelProps} onChangePage={vi.fn()} />)
    const box = screen.getByTestId("notes-select-checkbox-n1")
    expect(box.closest("label")?.className).toContain("opacity-0")
    expect(box.closest("label")?.className).toContain("group-hover:opacity-100")
    expect(box).toHaveAttribute("tabindex", "-1")
  })

  it("shows every row checkbox while any note is selected", () => {
    render(<NotesListPanel {...panelProps} bulkSelectedIds={["n1"]} onChangePage={vi.fn()} />)
    expect(screen.getByTestId("notes-select-checkbox-n1").closest("label")?.className).not.toContain("opacity-0")
  })
})
