import React from "react"
import { fireEvent, render as rtlRender, screen } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { describe, expect, it, vi } from "vitest"
import NotesEditorHeader from "../NotesEditorHeader"

const render = (ui: React.ReactElement) =>
  rtlRender(ui, {
    wrapper: ({ children }) => (
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        {children}
      </QueryClientProvider>
    )
  })

// AX-17 (#3123): a control's accessible name must contain its visible label
// (WCAG 2.5.3), so speech-input users can say what they see.

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?: string | { defaultValue?: string }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
      return key
    }
  })
}))

vi.mock("@/hooks/useMediaQuery", () => ({
  useMobile: () => false
}))

describe("NotesEditorHeader label in name", () => {
  it("names the Save & new menu item by its visible label", async () => {
    render(
      <NotesEditorHeader
        title="Label note"
        selectedId="note-1"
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
        isDirty
        onOpenLinkedConversation={() => undefined}
        onOpenSourceLink={() => undefined}
        onChangeEditorMode={() => undefined}
        onCopy={() => undefined}
        onGenerateFlashcards={() => undefined}
        onExport={() => undefined}
        onSave={() => undefined}
        onSaveAndNew={() => undefined}
        onDelete={() => undefined}
      />
    )

    fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))
    const item = await screen.findByRole("menuitem", { name: "Save & new" })
    expect(item).toHaveAccessibleName(expect.stringContaining("Save & new"))
  })

  it("offers Ask about this note in place of Chat about this note", async () => {
    const onAsk = vi.fn()
    render(
      <NotesEditorHeader
        title="Label note"
        selectedId="note-1"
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
        isDirty
        onOpenLinkedConversation={() => undefined}
        onOpenSourceLink={() => undefined}
        onChangeEditorMode={() => undefined}
        onCopy={() => undefined}
        onGenerateFlashcards={() => undefined}
        onExport={() => undefined}
        onSave={() => undefined}
        onSaveAndNew={() => undefined}
        onAskAboutNote={onAsk}
        onDelete={() => undefined}
      />
    )

    fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))
    fireEvent.click(await screen.findByRole("menuitem", { name: "Ask about this note" }))
    expect(onAsk).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole("menuitem", { name: "Chat about this note" })).not.toBeInTheDocument()
  })

  // #63: an unsaved draft has no Ask tab, so it keeps the Chat hand-off.
  it("offers Chat about this note when only the Chat hand-off is given", async () => {
    const onChat = vi.fn()
    render(
      <NotesEditorHeader
        title=""
        selectedId={null}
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
        isDirty
        onOpenLinkedConversation={() => undefined}
        onOpenSourceLink={() => undefined}
        onChangeEditorMode={() => undefined}
        onCopy={() => undefined}
        onGenerateFlashcards={() => undefined}
        onExport={() => undefined}
        onSave={() => undefined}
        onChatAboutNote={onChat}
        onDelete={() => undefined}
      />
    )

    fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))
    fireEvent.click(await screen.findByRole("menuitem", { name: "Chat about this note" }))
    expect(onChat).toHaveBeenCalledTimes(1)
  })

  it("calls a saved note without a title \"Untitled note\", not by its id (R2-WRI-07)", () => {
    render(
      <NotesEditorHeader
        title=""
        selectedId="302daae4-5e8b-4f18-bc6c-db6d465dd11e"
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
        isDirty={false}
        onOpenLinkedConversation={() => undefined}
        onOpenSourceLink={() => undefined}
        onChangeEditorMode={() => undefined}
        onCopy={() => undefined}
        onGenerateFlashcards={() => undefined}
        onExport={() => undefined}
        onSave={() => undefined}
        onSaveAndNew={() => undefined}
        onDelete={() => undefined}
      />
    )

    expect(screen.getByText("Untitled note")).toBeInTheDocument()
    expect(screen.queryByText(/302daae4/)).not.toBeInTheDocument()
  })

  it("keeps the header heading for screen readers only; the page title is the editor's (RN-VIS-01)", () => {
    render(
      <NotesEditorHeader
        title=""
        selectedId={null}
        backlinkConversationId={null}
        backlinkConversationLabel={null}
        backlinkMessageId={null}
        sourceLinks={[]}
        editorDisabled={false}
        openingLinkedChat={false}
        editorMode="edit"
        hasContent={false}
        canSave={false}
        canGenerateFlashcards={false}
        canExport={false}
        isSaving={false}
        canDelete={false}
        isDirty={false}
        onOpenLinkedConversation={() => undefined}
        onOpenSourceLink={() => undefined}
        onChangeEditorMode={() => undefined}
        onCopy={() => undefined}
        onGenerateFlashcards={() => undefined}
        onExport={() => undefined}
        onSave={() => undefined}
        onSaveAndNew={() => undefined}
        onDelete={() => undefined}
      />
    )

    expect(screen.getByRole("heading", { level: 2, name: "New note" })).toHaveClass("sr-only")
  })
})
