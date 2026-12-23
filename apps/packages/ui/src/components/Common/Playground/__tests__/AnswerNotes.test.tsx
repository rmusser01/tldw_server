import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { AnswerNotes } from "../AnswerNotes"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string, options?: Record<string, unknown>) =>
      (fallback || key).replace(/\{\{(\w+)\}\}/g, (_match, token) => String(options?.[token] ?? ""))
  })
}))

const web = (n: number) => Array.from({ length: n }, () => ({ mode: "web_search" }))
const rag = (n: number) => Array.from({ length: n }, () => ({ mode: "rag" }))

// Each answer says what happened to its web search and interactive request (Stage 4, Task 21).
describe("AnswerNotes", () => {
  it("says how many web results the answer used", () => {
    const onShowSources = vi.fn()
    render(<AnswerNotes sources={[...web(5), ...rag(2)]} metadataExtra={{ webSearchRan: true }} onShowSources={onShowSources} />)
    expect(screen.getByText("Searched the web · 5 results")).toBeVisible()
    fireEvent.click(screen.getByRole("button", { name: "Show sources" }))
    expect(onShowSources).toHaveBeenCalledOnce()
  })

  it("says a search ran with no results", () => {
    render(<AnswerNotes sources={rag(1)} metadataExtra={{ webSearchRan: true }} onShowSources={vi.fn()} />)
    expect(screen.getByText("Searched the web · no results")).toBeVisible()
    expect(screen.queryByRole("button", { name: "Show sources" })).toBeNull()
  })

  it("says when web search failed and offers a retry", () => {
    const onRetry = vi.fn()
    render(<AnswerNotes metadataExtra={{ webSearchFailed: true }} onRetryWithWebSearch={onRetry} />)
    expect(screen.getByText("Web search failed, answered without it")).toBeVisible()
    fireEvent.click(screen.getByRole("button", { name: "Retry with search" }))
    expect(onRetry).toHaveBeenCalledOnce()
  })

  it("offers no retry without a handler", () => {
    render(<AnswerNotes metadataExtra={{ webSearchFailed: true }} />)
    expect(screen.getByText("Web search failed, answered without it")).toBeVisible()
    expect(screen.queryByRole("button", { name: "Retry with search" })).toBeNull()
  })

  it("says an interactive request came back as plain text", () => {
    const view = render(<AnswerNotes metadataExtra={{ interactiveRequested: true }} />)
    expect(screen.getByText("Asked for an interactive view; this answer is plain text.")).toBeVisible()
    view.unmount()
    render(<AnswerNotes metadataExtra={{ interactiveRequested: true, dynamic_ui: { renderer: "openui" } }} />)
    expect(screen.queryByText("Asked for an interactive view; this answer is plain text.")).toBeNull()
  })

  it("shows nothing for an ordinary answer", () => {
    const { container } = render(<AnswerNotes sources={rag(3)} metadataExtra={{}} onShowSources={vi.fn()} />)
    expect(container).toBeEmptyDOMElement()
  })
})
