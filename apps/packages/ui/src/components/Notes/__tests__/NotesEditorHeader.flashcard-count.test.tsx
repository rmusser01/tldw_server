import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import NotesEditorHeader from "../NotesEditorHeader"

const listFlashcards = vi.hoisted(() => vi.fn())

vi.mock("@/services/flashcards", () => ({ listFlashcards }))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, opts?: string | { defaultValue?: string; count?: number }) => {
      if (typeof opts === "string") return opts
      return (opts?.defaultValue ?? key).replace("{{count}}", String(opts?.count ?? ""))
    }
  })
}))

vi.mock("@/hooks/useMediaQuery", () => ({ useMobile: () => false }))

const renderHeader = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <NotesEditorHeader
        title="Counted note"
        selectedId="n1"
        backlinkConversationId={null}
        backlinkConversationLabel={null}
        backlinkMessageId={null}
        sourceLinks={[]}
        editorDisabled={false}
        openingLinkedChat={false}
        editorMode="edit"
        hasContent
        canSave
        canGenerateFlashcards
        canExport
        isSaving={false}
        canDelete
        onOpenLinkedConversation={() => undefined}
        onOpenSourceLink={() => undefined}
        onChangeEditorMode={() => undefined}
        onCopy={() => undefined}
        onGenerateFlashcards={() => undefined}
        onExport={() => undefined}
        onSave={() => undefined}
        onDelete={() => undefined}
      />
    </QueryClientProvider>
  )

describe("NotesEditorHeader flashcard count", () => {
  beforeEach(() => {
    listFlashcards.mockReset()
  })

  it("requests nothing until Study opens, then shows the count", async () => {
    listFlashcards.mockResolvedValue({ items: [], count: 0, total: 12 })
    renderHeader()
    expect(listFlashcards).not.toHaveBeenCalled()

    fireEvent.click(screen.getByTestId("notes-study-menu-button"))
    const item = await screen.findByRole("menuitem", { name: /Generate flashcards/ })
    await waitFor(() => expect(item).toHaveTextContent("12 made from this note"))
    expect(listFlashcards).toHaveBeenCalledWith({ source_ref_type: "note", source_ref_id: "n1", limit: 1 })
  })

  it("shows no suffix at zero", async () => {
    listFlashcards.mockResolvedValue({ items: [], count: 0, total: 0 })
    renderHeader()
    fireEvent.click(screen.getByTestId("notes-study-menu-button"))
    const item = await screen.findByRole("menuitem", { name: /Generate flashcards/ })
    await waitFor(() => expect(listFlashcards).toHaveBeenCalled())
    expect(item).not.toHaveTextContent("made from this note")
  })

  it("shows no suffix when the request fails", async () => {
    listFlashcards.mockRejectedValue(new Error("boom"))
    renderHeader()
    fireEvent.click(screen.getByTestId("notes-study-menu-button"))
    const item = await screen.findByRole("menuitem", { name: /Generate flashcards/ })
    await waitFor(() => expect(listFlashcards).toHaveBeenCalled())
    expect(item).not.toHaveTextContent("made from this note")
  })
})
