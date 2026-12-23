import React from "react"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { RunSourceResults } from "../RunSourceResults"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback: string, options?: Record<string, unknown>) =>
      fallback.replace(/\{\{(\w+)\}\}/g, (_match, token) => String(options?.[token] ?? ""))
  })
}))

const statuses = [
  { source_id: 1, name: "The Verge", status: "ok", error: null, items_found: 10, items_ingested: 10 },
  { source_id: 2, name: "Dead blog", status: "error:404", error: "HTTP 404", items_found: 0, items_ingested: 0 },
  {
    source_id: 3,
    name: "Hacker News",
    status: "partial:extraction",
    error: "1 of 20 articles could not be read",
    items_found: 20,
    items_ingested: 19
  }
]

const renderResults = (value: unknown) => {
  const onEditSource = vi.fn()
  render(<RunSourceResults statuses={value} onEditSource={onEditSource} />)
  return { onEditSource }
}

describe("RunSourceResults", () => {
  it("names every source, what happened and why", () => {
    renderResults(statuses)

    const rows = screen.getAllByRole("row").slice(1)
    expect(rows).toHaveLength(3)
    expect(rows[0]).toHaveTextContent("Dead blog")
    expect(rows[0]).toHaveTextContent("Not found (404)")
    expect(rows[0]).toHaveTextContent("HTTP 404")
    expect(rows[1]).toHaveTextContent("Hacker News")
    expect(rows[1]).toHaveTextContent("19 of 20")
    expect(rows[2]).toHaveTextContent("The Verge")
    expect(rows[2]).toHaveTextContent("Healthy")
  })

  it("summarizes how many sources worked without counting partial extraction as healthy", () => {
    renderResults(statuses)
    expect(screen.getByText("29 updates from 1 of 3 sources.")).toBeInTheDocument()
  })

  it("does not count a paused feed as working and offers Resume feed", () => {
    const onEditSource = vi.fn()
    const onResumeSource = vi.fn()
    render(
      <RunSourceResults
        statuses={[
          statuses[0],
          { source_id: 4, name: "Paused blog", status: "paused:404", error: "Paused after repeated failed checks" }
        ]}
        onEditSource={onEditSource}
        onResumeSource={onResumeSource}
      />
    )
    expect(screen.getByText("10 updates from 1 of 2 sources.")).toBeInTheDocument()
    expect(screen.getByText("Paused: Not found (404)")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Edit feed: Paused blog" })).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Resume feed: Paused blog" }))
    expect(onResumeSource).toHaveBeenCalledWith(4)
  })

  it("offers to fix only the sources with problems", () => {
    const { onEditSource } = renderResults(statuses)

    expect(screen.queryByRole("button", { name: "Edit feed: The Verge" })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Edit feed: Dead blog" }))
    expect(onEditSource).toHaveBeenCalledWith(2)
  })

  it.each([undefined, null, "nope", []])("renders nothing for %s", (value) => {
    renderResults(value)
    expect(screen.queryByRole("table")).not.toBeInTheDocument()
  })

  it("tolerates malformed entries", () => {
    renderResults([null, { status: "error" }])
    const [row] = screen.getAllByRole("row").slice(1)
    expect(within(row).getByText("Unknown feed")).toBeInTheDocument()
    expect(within(row).queryByRole("button")).not.toBeInTheDocument()
  })

  it("falls back to sourceNamesById and shows Resumed badge for optimistically resumed feeds", () => {
    render(
      <RunSourceResults
        statuses={[{ source_id: 42, status: "paused:429", error: "Paused", items_found: 0, items_ingested: 0 }]}
        sourceNamesById={{ 42: "ArXiv Security Feed" }}
        resumedSourceIds={[42]}
        onEditSource={vi.fn()}
        onResumeSource={vi.fn()}
      />
    )
    const [row] = screen.getAllByRole("row").slice(1)
    expect(within(row).getByText("ArXiv Security Feed")).toBeInTheDocument()
    expect(within(row).getByText("Resumed")).toBeInTheDocument()
    expect(within(row).queryByRole("button", { name: /Resume feed/i })).not.toBeInTheDocument()
  })
})
