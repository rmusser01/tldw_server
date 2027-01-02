// @vitest-environment jsdom
import React from "react"
import { createPortal } from "react-dom"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import { ConversationContextPopover } from "../ConversationContextPopover"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { ConversationContextComposition } from "@/types/conversation-context"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | { defaultValue?: string }) =>
      typeof fallback === "string" ? fallback : fallback?.defaultValue ?? key
  })
}))

vi.mock("antd", () => {
  return {
    Popover: ({
      children,
      content,
      open,
      onOpenChange
    }: {
      children: React.ReactElement<{ onClick: () => void }>
      content: React.ReactNode
      open: boolean
      onOpenChange: (open: boolean) => void
    }) => (
      <div>
        {React.cloneElement(children, { onClick: () => onOpenChange(!open) })}
        <div data-testid="conversation-context-popover-content">{content}</div>
      </div>
    ),
    Tooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>
  }
})

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: vi.fn(async () => undefined),
    listWorldBooks: vi.fn(async () => ({ world_books: [] })),
    listDictionaries: vi.fn(async () => ({ dictionaries: [] }))
  }
}))

vi.mock("../CharacterSelect", () => ({
  CharacterSelect: ({
    selectedCharacterId
  }: {
    selectedCharacterId: string | null
  }) => (
    <>
      <button type="button" data-testid="mock-character-select">
        Character slot {selectedCharacterId ?? "none"}
      </button>
      {createPortal(<input aria-label="Find an assistant" />, document.body)}
    </>
  )
}))

const buildComposition = (): ConversationContextComposition => ({
  selection: {
    chatId: "chat-1",
    characterId: "42",
    worldBookIds: [3],
    dictionaryIds: [7]
  },
  inputText: "EV",
  transformedInputText: "Echo Vault",
  pieces: [
    {
      kind: "character",
      id: "42",
      name: "Archivist",
      source: "explicit_chat",
      status: "configured"
    },
    {
      kind: "worldbook",
      id: 3,
      source: "explicit_chat",
      status: "matched",
      diagnostics: [{ entry_id: 11, world_book_id: 3 }]
    },
    {
      kind: "worldbook",
      id: 4,
      source: "character_inherited",
      status: "configured"
    },
    {
      kind: "dictionary",
      id: 7,
      source: "explicit_chat",
      status: "active",
      diagnostics: {
        replacements: 1,
        entries_used: [7]
      }
    }
  ],
  previewSections: [
    {
      name: "Dictionaries",
      content: "Echo Vault",
      source: "explicit_chat"
    },
    {
      name: "Worldbooks",
      content: "Echo Vault lore.",
      source: "explicit_chat"
    }
  ],
  providerMessages: [
    {
      role: "system",
      content: "Worldbooks:\nEcho Vault lore."
    },
    {
      role: "user",
      content: "Echo Vault"
    }
  ],
  readiness: "ready",
  warnings: []
})

const buildBlankComposition = (): ConversationContextComposition => ({
  selection: {
    chatId: "chat-1",
    characterId: null,
    worldBookIds: [3],
    dictionaryIds: [7]
  },
  inputText: "EV",
  transformedInputText: "Echo Vault",
  pieces: [
    {
      kind: "worldbook",
      id: 3,
      source: "explicit_chat",
      status: "configured"
    },
    {
      kind: "dictionary",
      id: 7,
      source: "explicit_chat",
      status: "active",
      diagnostics: {
        replacements: 1,
        entries_used: [7]
      }
    }
  ],
  previewSections: [
    {
      name: "Dictionaries",
      content: "Echo Vault",
      source: "explicit_chat"
    }
  ],
  providerMessages: [
    {
      role: "user",
      content: "Echo Vault"
    }
  ],
  readiness: "ready",
  warnings: []
})

describe("ConversationContextPopover", () => {
  it("lets a portaled assistant picker handle Escape before restoring context focus", async () => {
    render(
      <ConversationContextPopover
        chatId="chat-1"
        selectedCharacterId="42"
        setSelectedCharacterId={vi.fn()}
        composition={buildComposition()}
        compositionStatus="ready"
        worldBookOptions={[]}
        dictionaryOptions={[]}
      />
    )
    const trigger = screen.getByTestId("conversation-context-trigger")
    fireEvent.click(trigger)
    const dialog = screen.getByRole("dialog", { name: "Conversation context" })
    expect(trigger).toHaveAttribute("aria-controls", dialog.id)
    await waitFor(() => expect(dialog).toHaveFocus())
    const search = screen.getByLabelText("Find an assistant")
    search.focus()
    fireEvent.keyDown(search, { key: "Escape" })
    expect(trigger).toHaveAttribute("aria-expanded", "true")
    expect(search).toHaveFocus()
    fireEvent.keyDown(screen.getByTestId("mock-character-select"), { key: "Escape" })
    expect(trigger).toHaveAttribute("aria-expanded", "false")
    expect(trigger).toHaveFocus()
  })

  it("renders character selection as one slot inside conversation context", () => {
    render(
      <ConversationContextPopover
        chatId="chat-1"
        selectedCharacterId="42"
        setSelectedCharacterId={vi.fn()}
        composition={buildComposition()}
        compositionStatus="ready"
      />
    )

    expect(
      screen.getByTestId("conversation-context-trigger")
    ).toHaveClass("text-body")
    expect(screen.getByTestId("mock-character-select")).toHaveTextContent(
      "Character slot 42"
    )
  })

  it("shows worldbook and dictionary diagnostics with shared type roles", () => {
    render(
      <ConversationContextPopover
        chatId="chat-1"
        selectedCharacterId="42"
        setSelectedCharacterId={vi.fn()}
        composition={buildComposition()}
        compositionStatus="ready"
      />
    )

    const content = within(
      screen.getByTestId("conversation-context-popover-content")
    )
    expect(content.getByText("Conversation context")).toHaveClass("text-body")
    expect(content.getByText("Character")).toHaveClass("text-body")
    expect(content.getAllByText("Worldbooks").length).toBeGreaterThan(0)
    expect(
      content.getByText("1 matched / 2 configured").closest(".text-caption")
    ).toBeInTheDocument()
    expect(content.getAllByText("Dictionaries").length).toBeGreaterThan(0)
    expect(
      content
        .getByText("1 processed in preview / 1 configured")
        .closest(".text-caption")
    ).toBeInTheDocument()
    expect(content.getByText("Preview")).toHaveClass("text-label")
    expect(
      content.getByText("Echo Vault lore.").closest(".text-caption")
    ).toBeInTheDocument()
    expect(
      content.getByText("Character inherited").closest(".text-caption")
    ).toBeInTheDocument()
  })

  it("does not infer absent inherited lore from an empty client preview", () => {
    render(
      <ConversationContextPopover
        chatId="chat-1"
        selectedCharacterId="42"
        setSelectedCharacterId={vi.fn()}
        composition={null}
        compositionStatus="idle"
      />
    )
    expect(screen.getByText("Character lore not previewed")).toBeInTheDocument()
    expect(screen.getByText("Not previewed")).toHaveClass("bg-warn/10", "text-warn")
  })

  it("does not block blank chat when no context assets are selected", () => {
    render(
      <ConversationContextPopover
        chatId={null}
        selectedCharacterId={null}
        setSelectedCharacterId={vi.fn()}
        composition={null}
        compositionStatus="idle"
      />
    )

    const trigger = screen.getByTestId("conversation-context-trigger")
    expect(trigger).toHaveAttribute("aria-disabled", "false")
    expect(
      screen.getByText("No optional context").closest(".text-caption")
    ).toBeInTheDocument()
  })

  it("keeps the trigger size stable between loading and ready states", () => {
    const { rerender } = render(
      <ConversationContextPopover
        chatId="chat-1"
        selectedCharacterId={null}
        setSelectedCharacterId={vi.fn()}
        composition={null}
        compositionStatus="loading"
      />
    )

    const loadingClassName = screen.getByTestId(
      "conversation-context-trigger"
    ).className

    rerender(
      <ConversationContextPopover
        chatId="chat-1"
        selectedCharacterId="42"
        setSelectedCharacterId={vi.fn()}
        composition={buildComposition()}
        compositionStatus="ready"
      />
    )

    const readyClassName = screen.getByTestId(
      "conversation-context-trigger"
    ).className
    expect(loadingClassName).toContain("sm:min-h-10")
    expect(readyClassName).toContain("min-h-11")
    expect(loadingClassName).toContain("min-w-11")
    expect(readyClassName).toContain("min-w-11")
    expect(loadingClassName).toContain("sm:min-w-[104px]")
    expect(readyClassName).toContain("sm:min-w-[104px]")
  })

  it("persists selected worldbooks through conversation-scoped settings", () => {
    const saveSelection = vi.fn(async () => undefined)
    render(
      <ConversationContextPopover
        chatId="chat-1"
        selectedCharacterId={null}
        setSelectedCharacterId={vi.fn()}
        composition={buildBlankComposition()}
        compositionStatus="ready"
        saveSelection={saveSelection}
        worldBookOptions={[
          { id: 3, name: "Echo Vault" },
          { id: 5, name: "Lore Atlas" }
        ]}
        dictionaryOptions={[{ id: 7, name: "Glossary" }]}
      />
    )

    fireEvent.click(screen.getByLabelText("Lore Atlas"))

    expect(saveSelection).toHaveBeenCalledWith({
      worldBookIds: [3, 5],
      dictionaryIds: [7]
    })
  })

  it("persists selected dictionaries through nested and compatibility settings", () => {
    const saveSelection = vi.fn(async () => undefined)
    render(
      <ConversationContextPopover
        chatId="chat-1"
        selectedCharacterId={null}
        setSelectedCharacterId={vi.fn()}
        composition={buildBlankComposition()}
        compositionStatus="ready"
        saveSelection={saveSelection}
        worldBookOptions={[{ id: 3, name: "Echo Vault" }]}
        dictionaryOptions={[
          { id: 7, name: "Glossary" },
          { id: 8, name: "Aliases" }
        ]}
      />
    )

    fireEvent.click(screen.getByLabelText("Aliases"))

    expect(saveSelection).toHaveBeenCalledWith({
      worldBookIds: [3],
      dictionaryIds: [7, 8]
    })
  })

  it("does not offer destructive asset edits before a chat is persisted", () => {
    const saveSelection = vi.fn(async () => undefined)
    render(
      <ConversationContextPopover
        chatId={null}
        selectedCharacterId={null}
        setSelectedCharacterId={vi.fn()}
        composition={buildComposition()}
        compositionStatus="ready"
        saveSelection={saveSelection}
        worldBookOptions={[{ id: 5, name: "Lore Atlas" }]}
        dictionaryOptions={[{ id: 8, name: "Aliases" }]}
      />
    )

    expect(screen.getByLabelText("Lore Atlas")).toBeDisabled()
    expect(screen.getByLabelText("Aliases")).toBeDisabled()
    fireEvent.click(screen.getByLabelText("Lore Atlas"))
    expect(saveSelection).not.toHaveBeenCalled()
  })

  it("explains when the account cannot load context options", async () => {
    vi.mocked(tldwClient.listWorldBooks).mockRejectedValueOnce(
      Object.assign(new Error("GET /api/v1/worldbooks"), { status: 403 })
    )
    render(
      <ConversationContextPopover
        chatId="chat-1"
        selectedCharacterId={null}
        setSelectedCharacterId={vi.fn()}
        compositionStatus="ready"
      />
    )

    fireEvent.click(screen.getByTestId("conversation-context-trigger"))

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not load context options. Your account does not have permission for this action."
    )
    expect(screen.queryByText("GET /api/v1/worldbooks")).not.toBeInTheDocument()
  })

  it("keeps the pending save and confirmed selection through a rerender of the same chat", async () => {
    let rejectSave!: (error: Error) => void
    const saveSelection = vi.fn(() => new Promise<void>((_resolve, reject) => {
      rejectSave = reject
    }))
    const retrySelection = vi.fn(async () => undefined)
    const props = {
      chatId: "chat-1",
      selectedCharacterId: null,
      setSelectedCharacterId: vi.fn(),
      composition: buildBlankComposition(),
      compositionStatus: "ready" as const,
      worldBookOptions: [{ id: 3, name: "Echo Vault" }, { id: 5, name: "Lore Atlas" }],
      dictionaryOptions: []
    }
    const { rerender } = render(
      <ConversationContextPopover {...props} saveSelection={saveSelection} />
    )

    const option = screen.getByLabelText("Lore Atlas")
    fireEvent.click(option)
    rerender(<ConversationContextPopover {...props} saveSelection={retrySelection} />)
    expect(option).toBeDisabled()
    await act(async () => { rejectSave(new Error("context_settings_write_unconfirmed")) })

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not confirm the context changes. Check the selected options before trying again."
    )
    expect(screen.getByLabelText("Echo Vault")).toBeChecked()
    expect(option).not.toBeChecked()
    expect(screen.queryByText("context_settings_write_unconfirmed")).not.toBeInTheDocument()

    fireEvent.click(option)
    await waitFor(() => expect(option).toBeEnabled())
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
    expect(retrySelection).toHaveBeenCalledOnce()
  })

  it("keeps the next chat clear of a late failure from an earlier selection", async () => {
    let rejectSave!: (error: Error) => void
    const saveSelection = vi.fn(() => new Promise<void>((_resolve, reject) => {
      rejectSave = reject
    }))
    const props = {
      selectedCharacterId: null,
      setSelectedCharacterId: vi.fn(),
      compositionStatus: "ready" as const,
      saveSelection,
      worldBookOptions: [{ id: 5, name: "Lore Atlas" }],
      dictionaryOptions: []
    }
    const { rerender } = render(<ConversationContextPopover {...props} chatId="chat-1" />)

    fireEvent.click(screen.getByLabelText("Lore Atlas"))
    expect(saveSelection).toHaveBeenCalledOnce()
    rerender(<ConversationContextPopover {...props} chatId="chat-2" />)
    await act(async () => { rejectSave(new Error("retired_context_save_failure")) })

    expect(screen.getByLabelText("Lore Atlas")).toBeEnabled()
    expect(screen.queryByText("retired_context_save_failure")).not.toBeInTheDocument()
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })
})
