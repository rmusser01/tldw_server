import React from "react"
import { createEvent, fireEvent, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it } from "vitest"
import { MenuButton } from "../MenuButton"

const menu = {
  items: [
    { key: "unavailable", label: "Unavailable", disabled: true },
    { key: "available", label: "Available" },
    { key: "last", label: "Last" },
    { key: "disabled", label: "Disabled", disabled: true }
  ]
}

const renderMenu = (disabled = false) => (
  <>
    <button type="button">Previous</button>
    <MenuButton menu={menu} disabled={disabled}>
      {(triggerProps) => <button {...triggerProps} type="button">Actions</button>}
    </MenuButton>
    <button type="button">Next</button>
  </>
)

describe("MenuButton", () => {
  it("opens at either end with unmodified arrows and resets on click", async () => {
    const user = userEvent.setup()
    render(renderMenu())
    const trigger = screen.getByRole("button", { name: "Actions" })
    trigger.focus()
    await user.keyboard("{Alt>}{ArrowUp}{/Alt}")
    expect(trigger).toHaveAttribute("aria-expanded", "false")
    for (const key of ["ArrowDown", "ArrowUp", "click"]) {
      if (key === "click") await user.click(trigger)
      else await user.keyboard(`{${key}}`)
      const name = key === "ArrowUp" ? "Last" : "Available"
      await waitFor(() => expect(screen.getByRole("menuitem", { name })).toHaveFocus())
      await user.keyboard("{Escape}")
      expect(trigger).toHaveFocus()
    }
  })

  it.each([false, true])("lets the browser advance from the trigger on Tab (Shift held: %s)", async (shift) => {
    const user = userEvent.setup()
    render(renderMenu())
    const trigger = screen.getByRole("button", { name: "Actions" })
    trigger.focus()
    await user.keyboard("{Enter}")
    const firstEnabled = await screen.findByRole("menuitem", { name: "Available" })
    await waitFor(() => expect(firstEnabled).toHaveFocus())

    expect(fireEvent.keyDown(firstEnabled, { key: "Tab", shiftKey: shift })).toBe(true)
    expect(trigger).toHaveFocus()
    expect(trigger).toHaveAttribute("aria-expanded", "false")
  })

  it("consumes Enter when selection returns focus to the trigger", async () => {
    const user = userEvent.setup()
    render(renderMenu())
    const trigger = screen.getByRole("button", { name: "Actions" })
    await user.click(trigger)
    const item = await screen.findByRole("menuitem", { name: "Available" })
    await waitFor(() => expect(item).toHaveFocus())

    const enter = createEvent.keyDown(item, { key: "Enter" })
    // Ant Design reads the legacy key code from the React keyboard event.
    Object.defineProperty(enter, "keyCode", { value: 13 })
    expect(fireEvent(item, enter)).toBe(false)
    expect(trigger).toHaveFocus()
    expect(trigger).toHaveAttribute("aria-expanded", "false")
  })

  it("stays closed when an open menu becomes disabled and is enabled again", async () => {
    const user = userEvent.setup()
    const { rerender } = render(renderMenu())
    const trigger = screen.getByRole("button", { name: "Actions" })
    await user.click(trigger)
    expect(trigger).toHaveAttribute("aria-expanded", "true")

    rerender(renderMenu(true))
    expect(trigger).toBeDisabled()
    expect(trigger).toHaveAttribute("aria-expanded", "false")

    rerender(renderMenu())
    expect(trigger).toBeEnabled()
    expect(trigger).toHaveAttribute("aria-expanded", "false")
  })
})
