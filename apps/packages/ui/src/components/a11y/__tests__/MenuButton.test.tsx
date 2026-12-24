import React from "react"
import { ConfigProvider, Modal } from "antd"
import { act, createEvent, fireEvent, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, onTestFinished, vi } from "vitest"
import { MenuButton } from "../MenuButton"
import { menuCheckboxItem } from "../menu-checkbox-item"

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
  it.each(["click", "hover"] as const)("enters the submenu on Space without selecting an action (%s)", async triggerSubMenuAction => {
    // Ant checks layout before moving focus. JSDOM has no layout engine.
    const layout = vi.spyOn(HTMLElement.prototype, "offsetParent", "get")
      .mockImplementation(function (this: HTMLElement) { return this.parentElement })
    onTestFinished(() => layout.mockRestore())
    const outside = vi.fn()
    const select = vi.fn()
    const items = [{ key: "export", label: "Export", children: [
      { key: "disabled", label: "Unavailable", disabled: true },
      { key: "json", label: "JSON" }
    ] }]
    render(
      <div onKeyDown={outside}>
        <MenuButton menu={{ items, triggerSubMenuAction, onClick: select }}>
          {props => <button {...props} type="button">Actions</button>}
        </MenuButton>
      </div>
    )
    const trigger = screen.getByRole("button", { name: "Actions" })
    fireEvent.click(trigger)
    const parent = await screen.findByRole("menuitem", { name: "Export" })
    await waitFor(() => expect(parent).toHaveFocus())
    expect(fireEvent.keyDown(parent, { key: " ", shiftKey: true })).toBe(true)
    expect(fireEvent.keyDown(parent, { key: " ", isComposing: true })).toBe(true)
    expect(parent).toHaveAttribute("aria-expanded", "false")
    outside.mockClear()
    expect(fireEvent.keyDown(parent, { key: " " })).toBe(false)
    expect(outside).not.toHaveBeenCalled()
    const child = await screen.findByRole("menuitem", { name: "JSON" })
    await waitFor(() => expect(child).toHaveFocus())
    fireEvent.keyDown(child, { key: " ", repeat: true })
    expect(select).not.toHaveBeenCalled()
    fireEvent.keyDown(child, { key: "Escape", keyCode: 27, which: 27 })
    await waitFor(() => expect(parent).toHaveFocus())
    expect(trigger).toHaveAttribute("aria-expanded", "true")
  })

  it.each(["click", "hover"] as const)("backs out of Export before dismissing the root menu on Escape (%s)", async triggerSubMenuAction => {
    const user = userEvent.setup()
    const items = [{ key: "export", label: "Export", children: [{ key: "json", label: "JSON" }] }]
    render(
      <MenuButton menu={{ items, triggerSubMenuAction }}>
        {props => <button {...props} type="button">Actions</button>}
      </MenuButton>
    )
    const trigger = screen.getByRole("button", { name: "Actions" })
    await user.click(trigger)
    const parent = await screen.findByRole("menuitem", { name: "Export" })
    await waitFor(() => expect(parent).toHaveFocus())
    if (triggerSubMenuAction === "click") fireEvent.click(parent)
    else fireEvent.mouseEnter(parent)
    const child = await screen.findByRole("menuitem", { name: "JSON" })
    act(() => child.focus())
    expect(child).toHaveFocus()
    fireEvent.keyDown(child, { key: "Escape", keyCode: 27, which: 27 })
    expect(trigger).toHaveAttribute("aria-expanded", "true")
    await waitFor(() => expect(parent).toHaveFocus())
    expect(parent).toHaveAttribute("aria-expanded", "false")
    await user.keyboard("{Escape}")
    expect(trigger).toHaveFocus()
    expect(trigger).toHaveAttribute("aria-expanded", "false")
  })

  it.each([false, true])("selects once on Space and respects a focus transfer (moves: %s)", async moves => {
    const user = userEvent.setup()
    const select = vi.fn(() => {
      if (moves) screen.getByRole("textbox").focus()
    })
    render(<>
      <MenuButton menu={{ ...menu, onClick: select }}>
        {props => <button {...props} type="button">Actions</button>}
      </MenuButton>
      <input aria-label="Rename" />
    </>)
    const trigger = screen.getByRole("button", { name: "Actions" })
    await user.click(trigger)
    const item = await screen.findByRole("menuitem", { name: "Available" })
    await waitFor(() => expect(item).toHaveFocus())
    await user.keyboard(" ")
    expect(select).toHaveBeenCalledOnce()
    expect(select).toHaveBeenCalledWith(expect.objectContaining({ key: "available" }))
    expect(trigger).toHaveAttribute("aria-expanded", "false")
    expect(moves ? screen.getByRole("textbox") : trigger).toHaveFocus()
  })

  it("leaves candidate keys to the IME before Ant can activate or dismiss a menu", async () => {
    const select = vi.fn()
    render(
      <MenuButton menu={{ ...menu, onClick: select }}>
        {props => <button {...props} type="button">Actions</button>}
      </MenuButton>
    )
    const trigger = screen.getByRole("button")
    trigger.focus()
    expect(fireEvent.keyDown(trigger, { key: "ArrowDown", keyCode: 229 })).toBe(true)
    expect(trigger).toHaveAttribute("aria-expanded", "false")
    fireEvent.click(trigger)
    const row = await screen.findByRole("menuitem", { name: "Available" })
    await waitFor(() => expect(row).toHaveFocus())
    for (const event of [
      { key: " ", keyCode: 229 },
      { key: "Enter", keyCode: 13, which: 13, isComposing: true },
      { key: "Escape", keyCode: 229 },
      { key: "ArrowDown", keyCode: 40, which: 40, isComposing: true }
    ]) {
      expect(fireEvent.keyDown(row, event)).toBe(true)
      expect(trigger).toHaveAttribute("aria-expanded", "true")
      expect(row).toHaveFocus()
      expect(select).not.toHaveBeenCalled()
    }
    fireEvent.keyDown(row, { key: " ", keyCode: 32 })
    expect(select).toHaveBeenCalledOnce()
  })

  it("only handles plain, uncanceled Space on focused menu rows", async () => {
    const change = vi.fn()
    const select = vi.fn()
    const items = [
      menuCheckboxItem("setting", "Setting", false, change),
      { key: "field", label: <input aria-label="Filter" /> },
      { key: "custom", label: "Custom", onKeyDown: (e: React.KeyboardEvent) => e.preventDefault() }
    ]
    render(
      <MenuButton menu={{ items, onClick: select }}>
        {props => <button {...props} type="button">Actions</button>}
      </MenuButton>
    )
    fireEvent.click(screen.getByRole("button"))
    const row = await screen.findByRole("menuitemcheckbox")
    await waitFor(() => expect(row).toHaveFocus())
    for (const modifier of ["altKey", "ctrlKey", "metaKey", "shiftKey", "isComposing"]) {
      expect(fireEvent.keyDown(row, { key: " ", [modifier]: true })).toBe(true)
    }
    expect(fireEvent.keyDown(row, { key: " ", repeat: true })).toBe(false)
    const input = screen.getByRole("textbox")
    input.focus()
    expect(fireEvent.keyDown(input, { key: " " })).toBe(true)
    const custom = screen.getByRole("menuitem", { name: "Custom" })
    custom.focus()
    fireEvent.keyDown(custom, { key: " " })
    expect(select).not.toHaveBeenCalled()
    row.focus()
    expect(fireEvent.keyDown(row, { key: " " })).toBe(false)
    expect(change).toHaveBeenCalledExactlyOnceWith(true)
    expect(select).toHaveBeenCalledOnce()
  })

  it("keeps keyboard focus in the nearest dialog even with a client portal", async () => {
    const user = userEvent.setup()
    render(
      <ConfigProvider getPopupContainer={() => document.body}>
        <div role="dialog" aria-label="Outer">
          <div role="dialog" aria-label="Inner">{renderMenu()}</div>
        </div>
      </ConfigProvider>
    )
    const trigger = screen.getByRole("button", { name: "Actions" })
    trigger.focus()
    await user.keyboard("{ArrowDown}")
    const item = await screen.findByRole("menuitem", { name: "Available" })
    expect(screen.getByRole("dialog", { name: "Inner" })).toContainElement(item)
    await waitFor(() => expect(item).toHaveFocus())
    await user.keyboard("{Escape}")
    expect(trigger).toHaveFocus()
  })

  it("keeps the menu clickable inside an Ant modal, whose dialog ignores the pointer", async () => {
    const user = userEvent.setup()
    const select = vi.fn()
    render(
      <Modal open title="Settings">
        <MenuButton menu={{ ...menu, onClick: select }}>
          {props => <button {...props} type="button">Actions</button>}
        </MenuButton>
      </Modal>
    )
    await user.click(screen.getByRole("button", { name: "Actions" }))
    const item = await screen.findByRole("menuitem", { name: "Available" })
    expect(screen.getByRole("dialog", { name: "Settings" })).toContainElement(item)
    await user.click(item)
    expect(select).toHaveBeenCalledOnce()
  })

  it.each([false, true])("preserves client portals and explicit overrides (override: %s)", async override => {
    const user = userEvent.setup()
    render(
      <ConfigProvider getPopupContainer={() => screen.getByTestId("client")}>
        <div data-testid="client" />
        <div data-testid="custom" />
        <MenuButton menu={menu} getPopupContainer={override ? () => screen.getByTestId("custom") : undefined}>
          {props => <button {...props} type="button">Actions</button>}
        </MenuButton>
      </ConfigProvider>
    )
    await user.click(screen.getByRole("button", { name: "Actions" }))
    const popup = await screen.findByRole("menu")
    expect(screen.getByTestId(override ? "custom" : "client")).toContainElement(popup)
  })

  it("does not take focus back after the user leaves before the opening frame", async () => {
    render(renderMenu())
    const trigger = screen.getByRole("button", { name: "Actions" })
    const next = screen.getByRole("button", { name: "Next" })
    trigger.focus()
    fireEvent.keyDown(trigger, { key: "ArrowUp" })
    next.focus()
    await new Promise<void>(resolve => requestAnimationFrame(() => resolve()))
    expect(next).toHaveFocus()
  })

  it("scrolls the menu to expose the last enabled item on ArrowUp", async () => {
    render(renderMenu())
    const trigger = screen.getByRole("button", { name: "Actions" })
    trigger.focus()
    fireEvent.keyDown(trigger, { key: "ArrowUp" })
    const list = screen.getByRole("menu")
    const last = screen.getByRole("menuitem", { name: "Last" })
    list.getBoundingClientRect = () => new DOMRect(0, 10, 180, 100)
    last.getBoundingClientRect = () => new DOMRect(0, 110, 180, 44)
    await waitFor(() => expect(last).toHaveFocus())
    expect(list.scrollTop).toBe(44)
  })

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
