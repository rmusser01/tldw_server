import React from "react"
import { createEvent, fireEvent, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"
import { ConversationMenuButton, ConversationMenuContext } from "../ConversationMenuButton"

describe("ConversationMenuButton", () => {
  it("focuses and selects the first available conversation action by keyboard", async () => {
    const user = userEvent.setup()
    const onRename = vi.fn()
    function TestMenu() {
      const [open, onOpenChange] = React.useState(false)
      return (
        <ConversationMenuContext.Provider
          value={{
            open,
            onOpenChange,
            label: "Chat actions: Field notes",
            items: [
              { key: "export", label: "Export chat", disabled: true },
              { key: "rename", label: "Rename chat", onClick: onRename }
            ]
          }}>
          <ConversationMenuButton />
        </ConversationMenuContext.Provider>
      )
    }
    render(<TestMenu />)

    const trigger = screen.getByRole("button", { name: "Chat actions: Field notes" })
    trigger.focus()
    await user.keyboard("{Enter}")

    const rename = await screen.findByRole("menuitem", { name: "Rename chat" })
    await waitFor(() => expect(rename).toHaveFocus())
    const menu = screen.getByRole("menu")
    expect(trigger).toHaveAttribute("aria-controls", menu.id)

    const enter = createEvent.keyDown(rename, { key: "Enter", keyCode: 13 })
    fireEvent(rename, enter)
    expect(onRename).toHaveBeenCalledOnce()
    expect(trigger).toHaveFocus()
    expect(trigger).toHaveAttribute("aria-expanded", "false")
  })
})
