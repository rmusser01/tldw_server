// @vitest-environment jsdom
import React from "react"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import { PlaygroundMcpControl } from "../PlaygroundMcpControl"

const t = (_key: string, fallback?: string) => fallback ?? _key

const renderControl = (
  overrides: Partial<React.ComponentProps<typeof PlaygroundMcpControl>> = {}
) => {
  const props: React.ComponentProps<typeof PlaygroundMcpControl> = {
    hasMcp: true,
    mcpHealthState: "healthy",
    mcpToolsLoading: false,
    mcpToolsCount: 2,
    toolChoice: "auto",
    onToolChoiceChange: vi.fn(),
    toolRunStatusLabel: "Idle",
    mcpAriaLabel: "Tools: Auto, 2 tools",
    mcpSummaryLabel: "2 tools",
    mcpChoiceLabel: "Auto",
    mcpDisabledReason: "",
    mcpPopoverOpen: false,
    onMcpPopoverChange: vi.fn(),
    onOpenMcpSettings: vi.fn(),
    t,
    ...overrides
  }

  render(<PlaygroundMcpControl {...props} />)

  return props
}

describe("PlaygroundMcpControl", () => {
  it("opens the MCP popover from the visible toolbar button", () => {
    const props = renderControl()

    const trigger = screen.getByRole("button", { name: "Tools: Auto, 2 tools" })
    expect(within(trigger).getByText("Tools")).toBeVisible()
    expect(trigger).toHaveAttribute(
      "title",
      "Uses MCP tools configured on your server"
    )
    fireEvent.click(trigger)

    expect(props.onMcpPopoverChange).toHaveBeenCalledWith(true)
  })

  it.each([
    ["Always", "required"],
    ["Off", "none"]
  ])("uses the %s label for the %s request choice", (label, value) => {
    const props = renderControl({ mcpPopoverOpen: true })

    fireEvent.click(screen.getByRole("radio", { name: label }))

    expect(props.onToolChoiceChange).toHaveBeenCalledWith(value)
  })
})
