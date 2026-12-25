import React from "react"
import { render, screen } from "@testing-library/react"
import { Globe } from "lucide-react"
import { describe, expect, it } from "vitest"
import { ToolsRow } from "../ToolsRow"

describe("ToolsRow", () => {
  it("describes its control with the value line", () => {
    render(<ToolsRow id="webSearch" icon={Globe} name="Web search" value="Off" control={<button type="button">Toggle</button>} />)
    const row = document.querySelector('[data-tools-row="webSearch"]')
    expect(row).toHaveAttribute("tabindex", "-1")
    expect(screen.getByText("Web search")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Toggle" })).toHaveAccessibleDescription("Off")
  })

  it("shows the reason under the value line and adds it to the description", () => {
    render(
      <ToolsRow
        id="webSearch"
        icon={Globe}
        name="Web search"
        value="Off"
        reason="A saved role-play chat can't send this. Start a new chat to use it."
        control={<button type="button">Toggle</button>}
      />
    )
    expect(screen.getByRole("button", { name: "Toggle" })).toHaveAccessibleDescription(
      "Off A saved role-play chat can't send this. Start a new chat to use it."
    )
  })
})
