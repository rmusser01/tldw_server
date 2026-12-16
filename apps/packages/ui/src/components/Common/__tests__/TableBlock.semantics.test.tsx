import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import Markdown from "../Markdown"
import { TableBlock } from "../TableBlock"

// AX-10 (#3123): Markdown tables in chat answers and the notes preview must
// keep real table semantics, so screen readers can announce rows, columns and
// headers instead of orphan cells.

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      fallback?: string | { defaultValue?: string; [name: string]: unknown }
    ) => {
      if (typeof fallback === "string") return fallback
      const template = fallback?.defaultValue ?? key
      return template.replace(/\{\{(\w+)\}\}/g, (_, name) => String(fallback?.[name] ?? ""))
    }
  })
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) =>
    React.useState(defaultValue)
}))

const GFM_TABLE = [
  "| Name | Score |",
  "| --- | --- |",
  "| Ada | 3 |",
  "| Linus | 5 |"
].join("\n")

const originalClipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard")
const setClipboard = (writeText?: (text: string) => Promise<void>) =>
  Object.defineProperty(navigator, "clipboard", {
    configurable: true,
    value: writeText ? { writeText } : undefined
  })

afterEach(() => {
  if (originalClipboard) Object.defineProperty(navigator, "clipboard", originalClipboard)
  else Reflect.deleteProperty(navigator, "clipboard")
  vi.restoreAllMocks()
})

describe("TableBlock table semantics", () => {
  it("renders a Markdown table as a real table with column headers", () => {
    render(<Markdown message={GFM_TABLE} />)

    const table = screen.getByRole("table")
    const headers = within(table).getAllByRole("columnheader")
    expect(headers.map((header) => header.textContent)).toEqual([
      "Name",
      "Score"
    ])
    expect(within(table).getAllByRole("row")).toHaveLength(3)
    expect(within(table).getByRole("cell", { name: "Linus" })).toBeInTheDocument()
  })

  it("puts the table in a labelled scroll region keyboard users can reach", () => {
    render(<Markdown message={GFM_TABLE} />)

    const region = screen.getByRole("region", { name: "Table: Name, Score" })
    expect(region).toHaveAttribute("tabindex", "0")
    expect(within(region).getByRole("table")).toBeInTheDocument()
  })

  it("pairs each stacked value with the rendered text of its column header", () => {
    render(<Markdown message={GFM_TABLE.replace("Name", "`Name`")} />)

    const table = screen.getByRole("table")
    expect(table).toHaveAttribute("data-stackable")
    expect(within(table).getByRole("columnheader", { name: "Name" })).toHaveAttribute("scope", "col")
    expect(within(table).getByRole("cell", { name: "Linus" })).toHaveAttribute("data-column-label", "Name")
    expect(within(table).getByRole("cell", { name: "5" })).toHaveAttribute("data-column-label", "Score")
  })

  it("labels blank Markdown columns by position without changing the CSV", async () => {
    const writeText = vi.fn(async () => undefined)
    setClipboard(writeText)
    render(<Markdown message={GFM_TABLE.replace("Score", "")} />)
    const table = screen.getByRole("table")
    expect(table).toHaveAttribute("data-stackable")
    expect(within(table).getByRole("columnheader", { name: "Column 2" })).toBeEmptyDOMElement()
    expect(within(table).getByRole("cell", { name: "3" })).toHaveAttribute("data-column-label", "Column 2")
    expect(screen.getByRole("region", { name: "Table: Name, Column 2" })).toContainElement(table)
    fireEvent.click(screen.getByRole("button", { name: "Copy as CSV" }))
    await waitFor(() => expect(writeText).toHaveBeenCalledWith("Name,\nAda,3\nLinus,5"))
  })

  it("replaces a generated label when the same header gains text or a link", () => {
    const renderTable = (title: React.ReactNode) => (
      <TableBlock>
        <thead><tr><th>{title}</th></tr></thead>
        <tbody><tr><td>Ada</td></tr></tbody>
      </TableBlock>
    )
    const { rerender } = render(renderTable(null))
    const header = screen.getByRole("columnheader", { name: "Column 1" })
    rerender(renderTable("Name"))
    expect(header).toHaveAccessibleName("Name")
    expect(screen.getByRole("cell")).toHaveAttribute("data-column-label", "Name")
    rerender(renderTable(<a href="#name">Details</a>))
    expect(header).toHaveAccessibleName("Details")
    expect(screen.getByRole("table")).not.toHaveAttribute("data-stackable")
    expect(screen.getByRole("cell")).not.toHaveAttribute("data-column-label")
  })

  it("keeps an authored name for a visually empty column", () => {
    render(
      <TableBlock>
        <thead><tr><th aria-label="Team" /></tr></thead>
        <tbody><tr><td>Red</td></tr></tbody>
      </TableBlock>
    )
    expect(screen.getByRole("columnheader", { name: "Team" })).toBeEmptyDOMElement()
    expect(screen.getByRole("cell")).toHaveAttribute("data-column-label", "Team")
  })

  it("allows scrolling columns to grow with long unbroken values", () => {
    render(<Markdown message={GFM_TABLE.replace("Ada", "Long".repeat(100))} />)
    expect(screen.getByRole("table")).toHaveClass("table-auto")
    expect(screen.getByRole("table")).not.toHaveClass("table-fixed")
  })

  it("refreshes the stacked labels when the Markdown is updated", () => {
    const { rerender } = render(<Markdown message={GFM_TABLE} />)
    rerender(<Markdown message={GFM_TABLE.replace("Score", "Points")} />)

    expect(screen.getByRole("cell", { name: "3" })).toHaveAttribute("data-column-label", "Points")
  })

  it("keeps a search-highlighted column heading eligible for reflow", () => {
    const { rerender } = render(<Markdown message={GFM_TABLE} />)
    rerender(<Markdown message={GFM_TABLE} searchQuery="Score" />)

    const table = screen.getByRole("table")
    expect(table.querySelector("th mark")).toHaveTextContent("Score")
    expect(table).toHaveAttribute("data-stackable")
    expect(within(table).getByRole("cell", { name: "5" })).toHaveAttribute("data-column-label", "Score")
  })

  it("keeps linked column headers visible in the scroll layout", () => {
    render(<Markdown message={GFM_TABLE.replace("Name", "[Name](https://example.test/name)")} />)

    expect(screen.getByRole("table")).not.toHaveAttribute("data-stackable")
    expect(screen.getByRole("link", { name: "Name" })).toHaveAttribute("href", "https://example.test/name")
  })

  it("keeps a Markdown formula in its real column header", () => {
    render(<Markdown message={GFM_TABLE.replace("Name", "$\\beta$")} />)

    const table = screen.getByRole("table")
    expect(table.querySelector("th math")).not.toBeNull()
    expect(table).not.toHaveAttribute("data-stackable")
  })

  it("does not use an image's loading text as a column label", () => {
    render(
      <TableBlock>
        <thead><tr><th><span>Loading image...</span></th></tr></thead>
        <tbody><tr><td>Read the map</td></tr></tbody>
      </TableBlock>
    )

    expect(screen.getByRole("table")).not.toHaveAttribute("data-stackable")
  })

  it("keeps spanning cells in the scroll layout", () => {
    render(
      <TableBlock>
        <thead><tr><th>Name</th><th>Score</th></tr></thead>
        <tbody><tr><td colSpan={2}>No scores yet</td></tr></tbody>
      </TableBlock>
    )

    expect(screen.getByRole("table")).not.toHaveAttribute("data-stackable")
    expect(screen.getByRole("cell", { name: "No scores yet" })).toHaveAttribute("colspan", "2")
  })

  it("preserves an authored row header's scope", () => {
    render(
      <TableBlock>
        <thead><tr><th scope="row">Name</th></tr></thead>
        <tbody><tr><td>Ada</td></tr></tbody>
      </TableBlock>
    )

    const table = screen.getByRole("table")
    expect(table).not.toHaveAttribute("data-stackable")
    expect(table.querySelector("th")).toHaveAttribute("scope", "row")
  })

  // Several tables in one answer were all landmarks named "Table", which
  // screen-reader landmark lists cannot tell apart (axe landmark-unique).
  it("names each table region after its columns so several tables stay distinct", () => {
    const second = ["| City | Population |", "| --- | --- |", "| Oslo | 700k |"].join("\n")
    render(<Markdown message={`${GFM_TABLE}\n\nAnd another:\n\n${second}`} />)

    const names = screen.getAllByRole("region").map((region) => region.getAttribute("aria-label"))
    expect(names).toEqual(["Table: Name, Score", "Table: City, Population"])
  })

  it("still copies the table rows as CSV", async () => {
    const writeText = vi.fn(async () => undefined)
    setClipboard(writeText)
    render(<Markdown message={GFM_TABLE} />)

    fireEvent.click(screen.getByRole("button", { name: "Copy as CSV" }))

    await waitFor(() => {
      expect(writeText).toHaveBeenCalledWith("Name,Score\nAda,3\nLinus,5")
    })
  })

  it("announces only confirmed writes and keeps escaped CSV intact", async () => {
    let finish!: () => void
    const held = new Promise<void>((resolve) => { finish = resolve })
    const writeText = vi.fn(() => held)
    setClipboard(writeText)
    render(<Markdown message={GFM_TABLE.replace("Ada", 'Ada, "A"')} />)
    const copy = screen.getByRole("button", { name: "Copy as CSV" })
    const status = screen.getByRole("status")
    copy.focus()
    fireEvent.click(copy)
    expect(status).toBeEmptyDOMElement()
    expect(copy.querySelector(".text-success")).toBeNull()
    expect(writeText).toHaveBeenCalledWith('Name,Score\n"Ada, ""A""",3\nLinus,5')
    await act(async () => { finish(); await held })
    expect(status).toHaveTextContent("Copied")
    expect(copy).toHaveFocus()
  })

  it.each(["denied", "unsupported"])("offers CSV download when clipboard access is %s", async (reason) => {
    setClipboard(reason === "denied" ? async () => { throw new Error("private detail") } : undefined)
    render(<Markdown message={GFM_TABLE} />)
    const status = screen.getByRole("status")
    fireEvent.click(screen.getByRole("button", { name: "Copy as CSV" }))
    await waitFor(() => expect(status).toHaveTextContent("Couldn't copy"))
    expect(status).toHaveTextContent("Download CSV")
    expect(status).not.toHaveTextContent("private detail")
    expect(screen.getByRole("button", { name: "Download CSV" })).toBeEnabled()
  })

  it("ignores a late clipboard confirmation after the table changes", async () => {
    let finish!: () => void
    const held = new Promise<void>((resolve) => { finish = resolve })
    setClipboard(() => held)
    const { rerender } = render(<Markdown message={GFM_TABLE} />)
    fireEvent.click(screen.getByRole("button", { name: "Copy as CSV" }))
    rerender(<Markdown message={GFM_TABLE.replace("Linus", "Dora")} />)
    await act(async () => { finish(); await held })
    expect(screen.getByRole("status")).toBeEmptyDOMElement()
  })

  it("shows a visible focus ring on the copy and download buttons", () => {
    render(<Markdown message={GFM_TABLE} />)

    for (const name of ["Copy as CSV", "Download CSV"]) {
      const button = screen.getByRole("button", { name })
      expect(button.className).not.toMatch(/(^|\s)focus:outline-none(\s|$)/)
      expect(button).toHaveClass("focus-visible:ring-2", "focus-visible:ring-focus")
    }
  })
})
