import React from "react"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback: string, vars?: Record<string, unknown>) =>
      fallback.replace(/\{\{(\w+)\}\}/g, (_m, name: string) => String(vars?.[name]))
  })
}))

import { ToolsModelToolsRow } from "../ToolsModelToolsRow"

const props = (overrides: Partial<React.ComponentProps<typeof ToolsModelToolsRow>> = {}) => ({
  choice: "none" as const,
  onChoiceChange: vi.fn(),
  toolCount: 12,
  loading: false,
  checked: true,
  unavailableReason: null,
  characterChat: false,
  open: true,
  onOpenChange: vi.fn(),
  onConfigure: vi.fn(),
  ...overrides
})

describe("ToolsModelToolsRow", () => {
  // Final review: keyboard users keep their place, and a carried-over choice says why it can't be sent.
  const OpenableRow = (overrides: Partial<React.ComponentProps<typeof ToolsModelToolsRow>> = {}) => {
    const [open, setOpen] = React.useState(true)
    return <ToolsModelToolsRow {...props({ open, onOpenChange: setOpen, ...overrides })} />
  }

  it("returns focus to its button when Escape closes the menu", () => {
    render(<OpenableRow />)
    const option = screen.getByRole("button", { name: "Auto" })
    option.focus()
    fireEvent.keyDown(option, { key: "Escape" })
    expect(screen.queryByRole("button", { name: "Auto" })).toBeNull()
    expect(screen.getByTestId("mcp-tools-toggle")).toHaveFocus()
  })

  it("closes the menu on Escape from its button", () => {
    render(<OpenableRow />)
    const trigger = screen.getByTestId("mcp-tools-toggle")
    trigger.focus()
    fireEvent.keyDown(trigger, { key: "Escape" })
    expect(screen.queryByRole("button", { name: "Auto" })).toBeNull()
    expect(trigger).toHaveFocus()
  })

  it("says on the row why a carried-over choice can't be sent in a character chat", () => {
    render(<ToolsModelToolsRow {...props({ open: false, choice: "auto", characterChat: true })} />)
    expect(screen.getByText("Character chats can't use model tools")).toBeInTheDocument()
  })

  // The old MCP popover's "Tool run" line (pending approval, running, done) moved here with the menu (Stage 4).
  it("shows the current tool run in its menu", () => {
    const view = render(<ToolsModelToolsRow {...props({ toolRunStatus: "Pending approval" })} />)
    expect(screen.getByText("Tool run: Pending approval")).toHaveClass("text-caption")
    view.rerender(<ToolsModelToolsRow {...props({ open: false, toolRunStatus: "Pending approval" })} />)
    expect(screen.queryByText(/Tool run:/)).toBeNull()
  })

  it("names the choices Off, Auto and Always and sends none, auto and required", () => {
    const p = props()
    render(<ToolsModelToolsRow {...p} />)
    const row = screen.getByRole("group", { name: "Model tools" })
    const choices = within(row).getByRole("group", { name: "When to use tools" })
    expect(choices).toHaveAccessibleDescription("Uses MCP tools configured on your server")
    expect(within(choices).getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true")
    fireEvent.click(within(choices).getByRole("button", { name: "Always" }))
    expect(p.onChoiceChange).toHaveBeenCalledWith("required")
    fireEvent.click(within(choices).getByRole("button", { name: "Auto" }))
    expect(p.onChoiceChange).toHaveBeenCalledWith("auto")
    expect(screen.getByTestId("mcp-tools-toggle")).toHaveTextContent("Off")
  })

  it("asks to open when clicked, before any check", () => {
    const p = props({ open: false, checked: false, toolCount: 0 })
    render(<ToolsModelToolsRow {...p} />)
    const trigger = screen.getByTestId("mcp-tools-toggle")
    expect(trigger).toBeEnabled()
    fireEvent.click(trigger)
    expect(p.onOpenChange).toHaveBeenCalledWith(true)
    expect(screen.getByText("Open the menu to check for tools")).toBeInTheDocument()
  })

  it("shows how many MCP tools are available", () => {
    render(<ToolsModelToolsRow {...props({ open: false })} />)
    expect(screen.getByText("12 tools available")).toBeInTheDocument()
  })

  it("says why model tools are unavailable", () => {
    render(<ToolsModelToolsRow {...props({ open: false, unavailableReason: "MCP tools are offline" })} />)
    expect(screen.getByText("MCP tools are offline")).toBeInTheDocument()
    expect(screen.getByTestId("mcp-tools-toggle")).toBeDisabled()
  })

  it("keeps Auto and Always off while there are no tools", () => {
    render(<ToolsModelToolsRow {...props({ toolCount: 0 })} />)
    const row = screen.getByRole("group", { name: "Model tools" })
    const choices = within(row).getByRole("group", { name: "When to use tools" })
    expect(within(choices).getByRole("button", { name: "Auto" })).toBeDisabled()
    expect(within(choices).getByRole("button", { name: "Always" })).toBeDisabled()
  })

  it("offers only Off in a character chat", () => {
    const p = props({ characterChat: true, choice: "auto" })
    render(<ToolsModelToolsRow {...p} />)
    const row = screen.getByRole("group", { name: "Model tools" })
    const choices = within(row).getByRole("group", { name: "When to use tools" })
    expect(within(choices).getByRole("button", { name: "Auto" })).toBeDisabled()
    expect(within(choices).getByRole("button", { name: "Always" })).toBeDisabled()
    expect(screen.getByText("Character chats can't use model tools")).toBeInTheDocument()
    fireEvent.click(within(choices).getByRole("button", { name: "Off" }))
    expect(p.onChoiceChange).toHaveBeenCalledWith("none")
  })

  it("opens tool settings from Configure tools", () => {
    const p = props()
    render(<ToolsModelToolsRow {...p} />)
    fireEvent.click(screen.getByRole("button", { name: "Configure tools" }))
    expect(p.onConfigure).toHaveBeenCalledOnce()
  })
})
