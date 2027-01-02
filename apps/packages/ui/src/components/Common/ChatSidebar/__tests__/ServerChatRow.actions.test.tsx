// @vitest-environment jsdom
/**
 * CS-09: a saved chat's row menu offers Export (Markdown or JSON) and Add to
 * folder, and calls its settings item "Chat settings".
 */
import React from "react"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"
import type { TFunction } from "i18next"

import type { ServerChatHistoryItem } from "@/hooks/useServerChatHistory"
import { ServerChatRow } from "../ServerChatRow"

const t = ((_key: string, defaultValueOrOptions?: string | { defaultValue?: string }) =>
  typeof defaultValueOrOptions === "string"
    ? defaultValueOrOptions
    : defaultValueOrOptions?.defaultValue || _key) as unknown as TFunction

const chat: ServerChatHistoryItem = {
  id: "chat-1",
  title: "Trip plan",
  created_at: "2026-03-08T00:00:00.000Z",
  updated_at: "2026-03-08T00:01:00.000Z",
  createdAtMs: Date.parse("2026-03-08T00:00:00.000Z"),
  updatedAtMs: Date.parse("2026-03-08T00:01:00.000Z"),
  state: "in-progress"
}

const menuName = "More actions: Trip plan"

const renderRow = (overrides: Record<string, unknown> = {}) => {
  const handlers = {
    onExportChat: vi.fn(),
    onEditFolders: vi.fn(),
    onOpenSettings: vi.fn(),
    onSelectChat: vi.fn()
  }
  function Row() {
    const [openMenuFor, setOpenMenuFor] = React.useState<string | null>(null)
    return (
      <ServerChatRow
        chat={chat}
        selectionMode={false}
        isTrashView={false}
        isPinned={false}
        isActive={false}
        openMenuFor={openMenuFor}
        setOpenMenuFor={setOpenMenuFor}
        onTogglePinned={vi.fn()}
        onRenameChat={vi.fn()}
        onCreateTable={vi.fn()}
        onEditTopic={vi.fn()}
        onDeleteChat={vi.fn()}
        onRestoreChat={vi.fn()}
        t={t}
        {...handlers}
        {...overrides}
      />
    )
  }
  render(<Row />)
  return handlers
}

const openMenu = async () => {
  fireEvent.click(screen.getByRole("button", { name: menuName }))
  return screen.findByRole("menu", { name: menuName })
}

describe("ServerChatRow per-chat actions (CS-09)", () => {
  it("moves focus into the row menu on Enter and back to the trigger on Escape", async () => {
    const user = userEvent.setup()
    const { onSelectChat } = renderRow()
    const trigger = screen.getByRole("button", { name: menuName })
    expect(trigger).toHaveClass("size-10", "[@media(pointer:coarse)]:min-h-11")
    trigger.focus()
    await user.keyboard("{Enter}")

    const menu = await screen.findByRole("menu", { name: menuName })
    expect(trigger).toHaveAttribute("aria-controls", menu.id)
    const pin = within(menu).getByRole("menuitem", { name: "Pin" })
    await waitFor(() => expect(pin).toHaveFocus())

    await user.keyboard("{Escape}")
    expect(trigger).toHaveAttribute("aria-expanded", "false")
    expect(trigger).toHaveFocus()
    expect(onSelectChat).not.toHaveBeenCalled()
  })

  it("exports the chat as Markdown or JSON", async () => {
    const user = userEvent.setup()
    const { onExportChat } = renderRow()
    for (const format of ["Markdown", "JSON"]) {
      const menu = await openMenu()
      await user.hover(within(menu).getByRole("menuitem", { name: "Export" }))
      // The closing submenu can still expose both formats while it ignores clicks.
      const item = await waitFor(() => {
        const option = screen.getByRole("menuitem", { name: format })
        expect(getComputedStyle(option).pointerEvents).not.toBe("none")
        return option
      })
      await user.click(item)
    }
    expect(onExportChat.mock.calls).toEqual([[chat, "markdown"], [chat, "json"]])
  })

  it("edits the chat's folders", async () => {
    const { onEditFolders } = renderRow()
    const menu = within(await openMenu())
    expect(menu.queryByRole("menuitem", { name: /Move/ })).toBeNull()
    fireEvent.click(menu.getByRole("menuitem", { name: "Add to folder…" }))
    expect(onEditFolders).toHaveBeenCalledWith(chat)
  })

  it("calls its settings item Chat settings", async () => {
    const { onOpenSettings } = renderRow()
    const menu = within(await openMenu())
    expect(menu.queryByRole("menuitem", { name: "Open current chat settings" })).toBeNull()
    fireEvent.click(menu.getByRole("menuitem", { name: "Chat settings" }))
    expect(onOpenSettings).toHaveBeenCalledWith(chat)
  })

  it("offers restore and permanent deletion in Trash", async () => {
    renderRow({ isTrashView: true })
    const menu = within(await openMenu())
    expect(menu.getByRole("menuitem", { name: "Restore" })).toBeInTheDocument()
    expect(menu.getByRole("menuitem", { name: "Delete permanently" })).toBeInTheDocument()
    expect(menu.queryByRole("menuitem", { name: "Export" })).toBeNull()
    expect(menu.queryByRole("menuitem", { name: "Add to folder…" })).toBeNull()
  })
})
