// @vitest-environment jsdom
import React from "react"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { NeedsAttentionSection } from "../NeedsAttentionSection"
import { ServerChatRow } from "../ServerChatRow"
import type { ChatAttentionItem } from "@/store/chat-attention"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValueOrOptions?: unknown) =>
      typeof defaultValueOrOptions === "string"
        ? defaultValueOrOptions
        : typeof defaultValueOrOptions === "object" &&
            defaultValueOrOptions !== null &&
            "defaultValue" in defaultValueOrOptions
          ? String((defaultValueOrOptions as { defaultValue?: unknown }).defaultValue || key)
          : key
  })
}))

const mockT = ((key: string, defaultValueOrOptions?: unknown) =>
  typeof defaultValueOrOptions === "string"
    ? defaultValueOrOptions
    : typeof defaultValueOrOptions === "object" &&
        defaultValueOrOptions !== null &&
        "defaultValue" in defaultValueOrOptions
      ? String((defaultValueOrOptions as { defaultValue?: unknown }).defaultValue || key)
      : key) as any

describe("Horizon 1.3: NeedsAttentionSection & ServerChatRow Unread/Archive UX", () => {
  afterEach(() => {
    cleanup()
  })

  it("hides NeedsAttentionSection completely when queue is empty", () => {
    const { container } = render(
      <NeedsAttentionSection items={[]} onSelectItem={vi.fn()} />
    )
    expect(container.firstChild).toBeNull()
  })

  it("renders pinned NeedsAttentionSection with semantic priority badges and supports select + dismiss", () => {
    const onSelectItem = vi.fn()
    const onDismissItem = vi.fn()
    const items: ChatAttentionItem[] = [
      {
        id: "acp-1",
        targetKind: "acp",
        kind: "needs_approval",
        priority: 0,
        title: "Deploy agent",
        label: "Needs approval",
        updatedAt: 200
      },
      {
        id: "chat-7",
        targetKind: "server",
        kind: "manual_unread",
        priority: 4,
        title: "Design review",
        label: "Unread",
        updatedAt: 100,
        capturedRevision: 2
      }
    ]

    render(
      <NeedsAttentionSection
        items={items}
        onSelectItem={onSelectItem}
        onDismissItem={onDismissItem}
      />
    )

    expect(screen.getByTestId("chat-sidebar-needs-attention")).toBeInTheDocument()
    expect(screen.getByTestId("chat-sidebar-needs-attention-count")).toHaveTextContent("2")

    const renderedItems = screen.getAllByTestId("chat-sidebar-attention-item")
    expect(renderedItems).toHaveLength(2)
    expect(renderedItems[0]).toHaveAttribute("data-attention-kind", "needs_approval")
    expect(renderedItems[1]).toHaveAttribute("data-attention-kind", "manual_unread")

    fireEvent.click(screen.getByRole("button", { name: /Deploy agent/i }))
    expect(onSelectItem).toHaveBeenCalledWith(items[0])

    // Manual unread supports quick Mark as read dismissal without stealing chat
    fireEvent.click(screen.getByRole("button", { name: /Mark as read/i }))
    expect(onDismissItem).toHaveBeenCalledWith(items[1])
  })

  it("renders unread indicator on ServerChatRow when isManualUnread is true", () => {
    render(
      <ServerChatRow
        chat={{
          id: "chat-1",
          title: "Research notes",
          state: "in-progress",
          created_at: "2026-12-04T10:00:00Z",
          updated_at: "2026-12-04T10:05:00Z",
          createdAtMs: Date.parse("2026-12-04T10:00:00Z"),
          updatedAtMs: Date.parse("2026-12-04T10:05:00Z"),
          version: 3
        } as any}
        isTrashView={false}
        isArchivedView={false}
        isPinned={false}
        isManualUnread={true}
        isActive={false}
        selectionMode={false}
        openMenuFor={null}
        setOpenMenuFor={vi.fn()}
        onSelectChat={vi.fn()}
        onTogglePinned={vi.fn()}
        onToggleManualUnread={vi.fn()}
        onArchiveChat={vi.fn()}
        onUnarchiveChat={vi.fn()}
        onOpenSettings={vi.fn()}
        onRenameChat={vi.fn()}
        onCreateTable={vi.fn()}
        onEditTopic={vi.fn()}
        onDeleteChat={vi.fn()}
        onRestoreChat={vi.fn()}
        t={mockT}
      />
    )

    expect(screen.getByTestId("server-chat-unread-indicator")).toBeInTheDocument()
  })
})
