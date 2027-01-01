// @vitest-environment jsdom
import React from "react"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { CompactionPreviewModal } from "../CompactionPreviewModal"
import { CompactionBoundaryRule } from "../CompactionBoundaryRule"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValueOrOptions?: unknown) =>
      typeof defaultValueOrOptions === "string"
        ? defaultValueOrOptions
        : typeof defaultValueOrOptions === "object" &&
            defaultValueOrOptions !== null &&
            "defaultValue" in defaultValueOrOptions
          ? String(
              (defaultValueOrOptions as { defaultValue?: unknown })
                .defaultValue || key
            )
          : key
  })
}))

describe("Horizon 2.2: CompactionPreviewModal & CompactionBoundaryRule (C09)", () => {
  afterEach(() => {
    cleanup()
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
      screen.getByRole("dialog", { name: "Compact conversation context" })
    ).toHaveClass("text-caption")
    expect(
      screen.getByRole("heading", { name: "Compact conversation context" })
    ).toHaveClass("text-body")
    expect(screen.getByText(/Original turns remain visible/i)).toBeInTheDocument()
    fireEvent.change(screen.getByRole("combobox", { name: "Compaction model" }), {
      target: { value: "gpt-4o" }
    })
    const summaryInput = screen.getByTestId("compaction-summary-input") as HTMLTextAreaElement
    fireEvent.change(summaryInput, {
      target: { value: "Summary of RAG hybrid retrieval discussion." }
    })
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
      screen.getByRole("region", { name: "Conversation compaction boundary" })
    ).toHaveClass("text-caption")
    expect(screen.getByText(/4 earlier turns compacted/i)).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("compaction-boundary-toggle"))
    expect(
      screen.getByText(/Condensed earlier context about local SQLite FTS5/i)
    ).toBeInTheDocument()
    expect(screen.getByText(/Compacted at: 2026-12-05/)).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("compaction-boundary-clear"))
    expect(onClear).toHaveBeenCalledTimes(1)
  })
})
