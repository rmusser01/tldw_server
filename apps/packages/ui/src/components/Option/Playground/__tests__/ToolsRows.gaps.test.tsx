import React from "react"
import { act, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string, vars?: Record<string, unknown>) =>
      String(fallback ?? _key).replace(/\{\{(\w+)\}\}/g, (_m, name: string) => String(vars?.[name]))
  })
}))

import { focusToolsRow } from "../ComposerToolsPanel"
import { ToolsStyleRow } from "../ToolsStyleRow"
import { RowsPanel } from "./harness/tools-rows-panel"

const modelTools = (overrides: Record<string, unknown> = {}) => ({
  choice: "none" as const, onChoiceChange: vi.fn(), toolCount: 0, loading: false, checked: false,
  unavailableReason: null, characterChat: false, open: false, onOpenChange: vi.fn(), onConfigure: vi.fn(),
  ...overrides
})

describe("Tools rows: value lines and focus targets", () => {
  it("says Loading… on the Instructions row while a library prompt resolves", () => {
    render(<RowsPanel instructions={{ summary: null, character: null }} />)
    expect(screen.getByRole("button", { name: "Instructions" })).toHaveAccessibleDescription("Loading…")
  })

  it("says it is checking for tools while the tool list loads, not 0 tools available", () => {
    render(<RowsPanel modelTools={modelTools({ loading: true, checked: true, toolCount: 0 })} />)
    expect(screen.getByRole("button", { name: "Model tools: Off" })).toHaveAccessibleDescription("Checking for tools…")
  })

  it("keeps a Web search row, with its reason, when search is on but the server doesn't offer it", () => {
    render(<RowsPanel hasWebSearch={false} webSearch />)
    const toggle = screen.getByRole("switch", { name: "Web search" })
    expect(toggle).toBeEnabled()
    expect(toggle).toHaveAccessibleDescription(
      "Searches the web before each answer This server doesn't offer web search"
    )
  })

  it("keeps the Web search row, off and explained, when the server doesn't offer it", () => {
    render(<RowsPanel hasWebSearch={false} webSearch={false} />)
    const toggle = screen.getByRole("switch", { name: "Web search" })
    expect(toggle).toBeDisabled()
    expect(toggle).toHaveAccessibleDescription("Off This server doesn't offer web search")
  })

  it("adds no reason while it doesn't yet know whether the server offers web search", () => {
    render(<RowsPanel hasWebSearch={null} webSearch />)
    expect(screen.getByRole("switch", { name: "Web search" })).toHaveAccessibleDescription("Searches the web before each answer")
  })

  it("focuses a named row when the row has no control to focus", () => {
    render(<RowsPanel modelTools={modelTools({ unavailableReason: "Model tools need MCP" })} />)
    act(() => focusToolsRow("modelTools"))
    expect(document.activeElement).toHaveAccessibleName("Model tools")
    expect(document.activeElement).toHaveAccessibleDescription("Model tools need MCP")
  })

  it("describes each Style preset with the value line", () => {
    const style = { preset: null, isSet: false, valueLine: "Model default", ready: true, choose: vi.fn(), reset: vi.fn() }
    render(<ToolsStyleRow style={style} />)
    for (const name of ["Creative", "Balanced", "Precise"])
      expect(screen.getByRole("button", { name })).toHaveAccessibleDescription("Model default")
  })
})
