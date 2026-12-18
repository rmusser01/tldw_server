// @vitest-environment jsdom
import React from "react"
import { MemoryRouter } from "react-router-dom"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ChatHeader } from "../ChatHeader"

const createProps = (
  overrides: Partial<React.ComponentProps<typeof ChatHeader>> = {}
): React.ComponentProps<typeof ChatHeader> => ({
  t: (_key: string, defaultValueOrOptions?: unknown) =>
    typeof defaultValueOrOptions === "string"
      ? defaultValueOrOptions
      : typeof defaultValueOrOptions === "object" &&
          defaultValueOrOptions !== null &&
          "defaultValue" in defaultValueOrOptions
        ? String((defaultValueOrOptions as { defaultValue?: unknown }).defaultValue || _key)
        : _key,
  temporaryChat: false,
  historyId: null,
  chatTitle: "",
  isEditingTitle: false,
  onTitleChange: vi.fn(),
  onTitleEditStart: vi.fn(),
  onTitleCommit: vi.fn(),
  onToggleSidebar: vi.fn(),
  sidebarCollapsed: false,
  onOpenCompanionHome: vi.fn(),
  onOpenCommandPalette: vi.fn(),
  onOpenShortcutsModal: vi.fn(),
  onOpenSettings: vi.fn(),
  onToggleTheme: vi.fn(),
  themeMode: "dark",
  showChatTitle: true,
  showSessionModeBadge: true,
  persistenceKind: "local",
  shortcutsExpanded: false,
  onToggleShortcuts: vi.fn(),
  commandKeyLabel: "⌘",
  ...overrides
})

describe("Horizon 1.3: ChatHeader Temporary -> Durable promotion CTA", () => {
  afterEach(() => {
    cleanup()
  })

  it("renders Save chat button beside Temporary badge when populated and invokes callback", () => {
    const onSaveTemporaryChat = vi.fn()
    render(
      <MemoryRouter>
        <ChatHeader
          {...createProps({
            temporaryChat: true,
            persistenceKind: "temporary",
            canSaveTemporaryChat: true,
            onSaveTemporaryChat
          })}
        />
      </MemoryRouter>
    )

    const saveBtn = screen.getByTestId("chat-header-save-temporary-chat")
    expect(saveBtn).toBeInTheDocument()
    fireEvent.click(saveBtn)
    expect(onSaveTemporaryChat).toHaveBeenCalledTimes(1)
  })

  it("hides Save chat button when chat is empty or already durable", () => {
    const { rerender } = render(
      <MemoryRouter>
        <ChatHeader
          {...createProps({
            temporaryChat: true,
            persistenceKind: "temporary",
            canSaveTemporaryChat: false,
            onSaveTemporaryChat: vi.fn()
          })}
        />
      </MemoryRouter>
    )
    expect(
      screen.queryByTestId("chat-header-save-temporary-chat")
    ).not.toBeInTheDocument()

    rerender(
      <MemoryRouter>
        <ChatHeader
          {...createProps({
            temporaryChat: false,
            persistenceKind: "server",
            canSaveTemporaryChat: true,
            onSaveTemporaryChat: vi.fn()
          })}
        />
      </MemoryRouter>
    )
    expect(
      screen.queryByTestId("chat-header-save-temporary-chat")
    ).not.toBeInTheDocument()
  })
})
