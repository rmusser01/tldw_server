// @vitest-environment jsdom
import React from "react"
import { render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import type { DocumentProcessingTurnMetadata } from "@/db/dexie/types"
import { DocumentProcessingTurn } from "../DocumentProcessingTurn"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string, options?: Record<string, unknown>) =>
      fallback?.replace("{{count}}", String(options?.count ?? "")) || _key
  })
}))

const makeMetadata = (
  overrides: Partial<DocumentProcessingTurnMetadata> = {}
): DocumentProcessingTurnMetadata => ({
  status: "processing",
  files: [
    {
      id: "file-1",
      filename: "scan.pdf",
      mode: "ocr_pages",
      status: "processing",
      summary: "Rendering pages"
    }
  ],
  ...overrides
})

describe("DocumentProcessingTurn", () => {
  it("shows document processing status and file count at the shared caption size", () => {
    render(<DocumentProcessingTurn metadata={makeMetadata()} />)

    expect(screen.getByText("Processing documents")).toBeInTheDocument()
    expect(screen.getByText("1 file")).toBeInTheDocument()
    expect(screen.getByText("scan.pdf")).toBeInTheDocument()
    expect(screen.getByText("OCR pages")).toBeInTheDocument()
    const status = screen.getByRole("status")
    expect(status).toHaveClass("text-caption")
    expect(status).toHaveAttribute("aria-live", "polite")
  })

  it("uses specific labels for preflight and pending states", () => {
    const { rerender } = render(
      <DocumentProcessingTurn metadata={makeMetadata({ status: "preflighting" })} />
    )

    expect(screen.getByText("Checking documents")).toBeInTheDocument()

    rerender(<DocumentProcessingTurn metadata={makeMetadata({ status: "pending" })} />)
    expect(screen.getByText("Ready to process")).toBeInTheDocument()
  })

  it("shows each file's state and available recovery without raw processing diagnostics", () => {
    render(
      <DocumentProcessingTurn
        metadata={makeMetadata({
          status: "blocked",
          files: [
            {
              id: "blocked",
              filename: "too-large.pdf",
              mode: "add_to_chat",
              status: "blocked",
              summary: "GET /api/v1/media/blocked-document"
            },
            {
              id: "failed",
              filename: "archive.pdf",
              mode: "ingest_to_library",
              status: "failed",
              error: "POST /api/v1/media/private-document"
            }
          ],
          recoveryActions: ["switch_to_ingest", "remove", "internal_recovery_code" as never]
        })}
      />
    )

    expect(screen.getByText("Document processing blocked")).toBeInTheDocument()
    expect(screen.getByText("Review this document before sending.")).toBeInTheDocument()
    expect(screen.getByText("Could not prepare this document.")).toBeInTheDocument()
    expect(screen.queryByText(/\/api\/v1\/media/)).not.toBeInTheDocument()
    expect(screen.queryByText("internal_recovery_code")).not.toBeInTheDocument()
    expect(screen.getByText("Switch to ingest")).toBeInTheDocument()
    expect(screen.getByText("Remove file")).toBeInTheDocument()
  })
})
