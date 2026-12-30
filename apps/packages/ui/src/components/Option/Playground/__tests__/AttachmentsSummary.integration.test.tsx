// @vitest-environment jsdom
import React from "react"
import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"
import { AttachmentsSummary } from "../AttachmentsSummary"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string) => fallback || _key
  })
}))

vi.mock("antd", () => ({
  Tooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  Image: ({ alt, src }: { alt?: string; src?: string }) => (
    <img alt={alt || "image"} src={src} />
  )
}))

describe("AttachmentsSummary integration", () => {
  it("shows the actual image filename as text next to its preview", async () => {
    const user = userEvent.setup()
    const filename = '<img src=x onerror="alert(1)">.png'
    render(<AttachmentsSummary image="data:image/png;base64,fixture"
      imageFilename={filename} documents={[]} files={[]}
      onRemoveImage={vi.fn()} onRemoveDocument={vi.fn()} onClearDocuments={vi.fn()}
      onRemoveFile={vi.fn()} onClearFiles={vi.fn()} />)
    await user.click(screen.getByRole("button", { name: /Attachments/i }))
    expect(screen.getByText(filename)).toBeVisible()
    expect(screen.getAllByRole("img")).toHaveLength(1)
  })

  it("uses shared typography for attachments and keeps warning actions available", async () => {
    const user = userEvent.setup()
    const onOpenKnowledgePanel = vi.fn()
    const onClearFiles = vi.fn()

    render(
      <AttachmentsSummary
        image=""
        documents={[
          { id: 42, title: "Planning notes", url: "https://example.com/planning" }
        ]}
        files={[
          {
            id: "file-1",
            filename: "long-report.pdf",
            size: 13 * 1024 * 1024
          },
          {
            id: "file-2",
            filename: "archive.zip",
            size: 9 * 1024 * 1024
          }
        ]}
        onRemoveImage={vi.fn()}
        onRemoveDocument={vi.fn()}
        onClearDocuments={vi.fn()}
        onRemoveFile={vi.fn()}
        onClearFiles={onClearFiles}
        onOpenKnowledgePanel={onOpenKnowledgePanel}
      />
    )

    expect(screen.getByText("Attachments (3)")).toHaveClass(
      "text-label",
      "uppercase"
    )
    await user.click(screen.getByRole("button", { name: /Attachments/i }))

    expect(
      screen.getByText("Planning notes").closest(".rounded-full")
    ).toHaveClass("text-caption")
    const warning = screen.getByTestId("attachments-large-warning")
    expect(warning.closest(".text-caption")).toContainElement(warning)
    expect(
      screen.getByText(
        "Large file attachments can increase latency and context usage."
      )
    ).toBeInTheDocument()

    await user.click(
      screen.getByRole("button", { name: "Review in context panel" })
    )
    await user.click(screen.getByRole("button", { name: "Clear files" }))

    expect(onOpenKnowledgePanel).toHaveBeenCalledTimes(1)
    expect(onClearFiles).toHaveBeenCalledTimes(1)
  })

  it("does not show large attachment warning for small file batches", async () => {
    const user = userEvent.setup()

    render(
      <AttachmentsSummary
        image=""
        documents={[]}
        files={[
          {
            id: "file-1",
            filename: "note.txt",
            size: 1 * 1024 * 1024
          },
          {
            id: "file-2",
            filename: "summary.md",
            size: 500 * 1024
          }
        ]}
        onRemoveImage={vi.fn()}
        onRemoveDocument={vi.fn()}
        onClearDocuments={vi.fn()}
        onRemoveFile={vi.fn()}
        onClearFiles={vi.fn()}
        onOpenKnowledgePanel={vi.fn()}
      />
    )

    await user.click(screen.getByRole("button", { name: /Attachments/i }))
    expect(screen.queryByTestId("attachments-large-warning")).toBeNull()
  })

  it("shows document processing status without hiding remove", async () => {
    const user = userEvent.setup()
    const onRemoveFile = vi.fn()

    render(
      <AttachmentsSummary
        image=""
        documents={[]}
        files={[
          {
            id: "file-1",
            filename: "blocked.pdf",
            size: 1 * 1024 * 1024,
            processingMode: "ocr_pages",
            processingStatus: "blocked"
          }
        ]}
        onRemoveImage={vi.fn()}
        onRemoveDocument={vi.fn()}
        onClearDocuments={vi.fn()}
        onRemoveFile={onRemoveFile}
        onClearFiles={vi.fn()}
        onOpenKnowledgePanel={vi.fn()}
      />
    )

    await user.click(screen.getByRole("button", { name: /Attachments/i }))

    expect(screen.getByText("Document processing blocked")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Remove" }))
    expect(onRemoveFile).toHaveBeenCalledWith("file-1")
  })
})
