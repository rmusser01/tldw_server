import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import NotesEditorHeader from "../NotesEditorHeader"

const listFlashcards = vi.hoisted(() => vi.fn())
const viewport = vi.hoisted(() => ({ mobile: false }))

vi.mock("@/services/flashcards", () => ({ listFlashcards }))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, opts?: string | { defaultValue?: string; count?: number }) => {
      if (typeof opts === "string") return opts
      return (opts?.defaultValue ?? key).replace("{{count}}", String(opts?.count ?? ""))
    }
  })
}))

vi.mock("@/hooks/useMediaQuery", () => ({ useMobile: () => viewport.mobile }))

const COUNT_KEY = ["notes-note-flashcard-count", "n1"]
let client: QueryClient

const renderHeader = () =>
  render(
    <QueryClientProvider client={client}>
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
    viewport.mobile = false
    client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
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

  // M3: the label and the count read as two phrases, not "flashcards12".
  it("separates the count from the label in the item's name", async () => {
    listFlashcards.mockResolvedValue({ items: [], count: 0, total: 12 })
    renderHeader()
    fireEvent.click(screen.getByTestId("notes-study-menu-button"))
    expect(
      await screen.findByRole("menuitem", { name: "Generate flashcards, 12 made from this note" })
    ).toBeInTheDocument()
  })

  // M2: phones have the Study items in the ⋯ menu, so opening it asks for the count.
  it("shows the count in the ⋯ menu below 768 px", async () => {
    viewport.mobile = true
    listFlashcards.mockResolvedValue({ items: [], count: 0, total: 3 })
    renderHeader()
    expect(listFlashcards).not.toHaveBeenCalled()
    fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))
    const item = await screen.findByRole("menuitem", { name: /Generate flashcards/ })
    await waitFor(() => expect(item).toHaveTextContent("3 made from this note"))
  })

  it("shows no suffix at zero", async () => {
    listFlashcards.mockResolvedValue({ items: [], count: 0, total: 0 })
    renderHeader()
    fireEvent.click(screen.getByTestId("notes-study-menu-button"))
    const item = await screen.findByRole("menuitem", { name: /Generate flashcards/ })
    // #65: assert only once the query has settled, or the check passes before data arrives.
    await waitFor(() => expect(client.getQueryState(COUNT_KEY)?.status).toBe("success"))
    expect(item).not.toHaveTextContent("made from this note")
  })

  it("shows no suffix when the request fails", async () => {
    listFlashcards.mockRejectedValue(new Error("boom"))
    renderHeader()
    fireEvent.click(screen.getByTestId("notes-study-menu-button"))
    const item = await screen.findByRole("menuitem", { name: /Generate flashcards/ })
    await waitFor(() => expect(client.getQueryState(COUNT_KEY)?.status).toBe("error"))
    expect(item).not.toHaveTextContent("made from this note")
  })
})
