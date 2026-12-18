// @vitest-environment jsdom
import React from "react"
import { AnnounceContext } from "@/hooks/useAnnounce"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { CompactionPreviewModal } from "../CompactionPreviewModal"
import { CompactionBoundaryRule } from "../CompactionBoundaryRule"

vi.mock("react-i18next", async () => {
  const { createInstance } = await import("i18next")
  const { default: playground } = await import("@/assets/locale/en/playground.json")
  const i18n = createInstance()
  await i18n.init({ lng: "en", resources: { en: { playground } } })
  return { useTranslation: () => ({ t: i18n.t.bind(i18n) }) }
})

describe("Horizon 2.2: CompactionPreviewModal & CompactionBoundaryRule (C09)", () => {
  afterEach(() => {
    cleanup()
  })

  it("keeps Tab inside the preview and skips disabled Apply", () => {
    render(<CompactionPreviewModal open messages={[{ id: "q", message: "Question" }]}
      onApply={vi.fn()} onClose={vi.fn()} />)
    const close = screen.getByRole("button", { name: "Close" })
    const apply = screen.getByTestId("compaction-apply-button")
    expect(screen.getByText("1 earlier message · ~2 tokens")).toBeInTheDocument()
    expect(screen.getByRole("spinbutton", { name: "Recent messages to leave out" })).toBeInTheDocument()
    expect(close).toHaveFocus()
    fireEvent.keyDown(close, { key: "Tab", shiftKey: true })
    expect(apply).toHaveFocus()
    fireEvent.keyDown(apply, { key: "Tab" })
    expect(close).toHaveFocus()
    fireEvent.change(screen.getByTestId("compaction-summary-input"), { target: { value: "" } })
    expect(apply).toBeDisabled()
    fireEvent.keyDown(close, { key: "Tab", shiftKey: true })
    expect(screen.getByRole("button", { name: "Cancel" })).toHaveFocus()
  })

  it("handles the dialog's own cancel without consuming Escape elsewhere", () => {
    const onClose = vi.fn()
    render(<CompactionPreviewModal open messages={[]} onApply={vi.fn()} onClose={onClose} />)
    fireEvent.keyDown(window, { key: "Escape" })
    expect(onClose).not.toHaveBeenCalled()
    const dialog = screen.getByRole("dialog")
    expect(dialog).toHaveAttribute("open")
    fireEvent(dialog, new Event("cancel", { cancelable: true }))
    expect(onClose).toHaveBeenCalledOnce()
  })

  it("restores keyboard focus after the preview is removed", () => {
    const preview = (open: boolean) => (
      <>
        <button>Compact</button>
        <CompactionPreviewModal open={open} messages={[]} onApply={vi.fn()} onClose={vi.fn()} />
      </>
    )
    const { rerender } = render(preview(false))
    const opener = screen.getByRole("button", { name: "Compact" })
    opener.focus()
    rerender(preview(true))
    expect(screen.getByRole("button", { name: "Close" })).toHaveFocus()
    rerender(preview(false))
    expect(opener).toHaveFocus()
  })

  it("drafts only visible excerpts and keeps the original message boundary", () => {
    const onApply = vi.fn()
    const messages = [
      { id: "q", role: "user", message: "# Plan\n- [x] **Read** [[Spec|the spec]]" },
      { id: "a", isBot: true, message: "<think>internal</think>Use `grep`." },
      { id: "error", role: "assistant", message: '__tldw_error__:{"summary":"Failed.","hint":"Retry.","detail":"private"}' },
      { id: "hidden", role: "bot", isBot: true, message: "<think>unfinished" },
      { id: "recent", message: "Keep as written" },
      { id: "last", message: "Last reply" }
    ]
    const announce = vi.fn()
    render(<AnnounceContext.Provider value={announce}>
      <CompactionPreviewModal open messages={messages} onApply={onApply} onClose={vi.fn()} />
    </AnnounceContext.Provider>)
    expect(announce).not.toHaveBeenCalled()
    const draft = "- user: Plan Read the spec\n- Assistant: Use grep.\n- assistant: Failed. Retry."
    expect(screen.getByTestId("compaction-summary-input")).toHaveValue(draft)
    fireEvent.click(screen.getByTestId("compaction-apply-button"))
    expect(announce).toHaveBeenCalledExactlyOnceWith("Summary applied to this chat.")
    expect(onApply).toHaveBeenCalledWith(expect.objectContaining({
      summaryText: draft, archivedCount: 4, boundaryMessageId: "hidden"
    }))
  })

  it("leaves a supplied Markdown summary intact", () => {
    const summary = "**Keep** this [link](https://example.org)\n\n`code`"
    const modal = () => (
      <CompactionPreviewModal open messages={[{ id: "a", message: "Earlier" }]}
        initialSummary={summary} onApply={vi.fn()} onClose={vi.fn()} />
    )
    const { rerender } = render(modal())
    const input = screen.getByTestId("compaction-summary-input")
    expect(input).toHaveValue(summary)
    fireEvent.change(input, { target: { value: "**Edited** by me" } })
    rerender(modal())
    expect(input).toHaveValue("**Edited** by me")
  })

  it("previews non-destructive compaction scope, allows auxiliary model selection, and applies boundary", () => {
    const onApply = vi.fn()
    const onClose = vi.fn()
    render(
      <CompactionPreviewModal
        open={true}
        messages={[
          { id: "m1", isBot: false, message: "First question about RAG" },
          { id: "m2", isBot: true, message: "First answer explaining BM25 + dense vectors" },
          { id: "m3", isBot: false, message: "Follow-up about rerankers" },
          { id: "m4", isBot: true, message: "Cross-encoder reranking details" }
        ]}
        availableModels={["gpt-4o", "gpt-4o-mini"]}
        defaultAuxiliaryModel="gpt-4o-mini"
        onApply={onApply}
        onClose={onClose}
      />
    )

    expect(
      screen.getByRole("dialog", { name: "Summarize earlier messages" })
    ).toHaveClass("text-caption")
    expect(
      screen.getByRole("heading", { name: "Summarize earlier messages" })
    ).toHaveClass("text-body")
    expect(screen.getByText(/original messages stay in this chat/i)).toBeInTheDocument()
    expect(screen.getByText(/^2 earlier messages · ~[0-9]+ tokens$/)).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Apply summary" })).toBeEnabled()
    fireEvent.change(screen.getByRole("combobox", { name: "Summary model" }), {
      target: { value: "gpt-4o" }
    })
    const summaryInput = screen.getByTestId("compaction-summary-input") as HTMLTextAreaElement
    fireEvent.change(summaryInput, {
      target: { value: "Summary of RAG hybrid retrieval discussion." }
    })
    expect(screen.getByText("Summary · ~11 tokens")).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("compaction-apply-button"))

    expect(onApply).toHaveBeenCalledWith(
      expect.objectContaining({
        boundaryMessageId: "m2",
        archivedCount: 2,
        summaryText: "Summary of RAG hybrid retrieval discussion.",
        auxiliaryModel: "gpt-4o"
      })
    )
  })

  it("renders inline CompactionBoundaryRule with expandable summary and clear action", () => {
    const onClear = vi.fn()
    render(
      <CompactionBoundaryRule
        archivedCount={4}
        summaryText="Condensed earlier context about local SQLite FTS5."
        auxiliaryModel="gpt-4o-mini"
        createdAt="2026-12-05T12:00:00.000Z"
        onClear={onClear}
      />
    )

    expect(
      screen.getByRole("region", { name: "Chat summary" })
    ).toHaveClass("text-caption")
    expect(screen.getByText(/Summary of 4 earlier messages/i)).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("compaction-boundary-toggle"))
    expect(
      screen.getByText(/Condensed earlier context about local SQLite FTS5/i)
    ).toBeInTheDocument()
    expect(screen.getByText(/Created on 2026-12-05/)).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("compaction-boundary-clear"))
    expect(onClear).toHaveBeenCalledTimes(1)
  })
})
