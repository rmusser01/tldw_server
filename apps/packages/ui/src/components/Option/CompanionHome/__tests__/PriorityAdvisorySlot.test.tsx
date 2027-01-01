// @vitest-environment jsdom

import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import { PriorityAdvisorySlot } from "../PriorityAdvisorySlot"

describe("PriorityAdvisorySlot", () => {
  it("renders nothing when there are no advisories", () => {
    const { container } = render(<PriorityAdvisorySlot advisories={[]} />)
    expect(container.firstChild).toBeNull()
  })

  it("shows only the highest-priority advisory inline and collapses secondary notices behind a toggle", () => {
    render(
      <PriorityAdvisorySlot
        advisories={[
          { id: "milestone", priority: 3, node: <div>Add your first source</div> },
          { id: "error", priority: 1, node: <div>Server error</div> },
          { id: "setup", priority: 2, node: <div>Model setup</div> }
        ]}
      />
    )

    expect(screen.getByText("Server error")).toBeInTheDocument()
    expect(screen.queryByText("Model setup")).not.toBeInTheDocument()
    expect(screen.queryByText("Add your first source")).not.toBeInTheDocument()

    const toggle = screen.getByTestId("home-advisory-more-toggle")
    expect(toggle).toHaveTextContent("+2 more notices")
    expect(toggle).toHaveAttribute("aria-expanded", "false")

    fireEvent.click(toggle)
    expect(toggle).toHaveAttribute("aria-expanded", "true")
    expect(screen.getByText("Model setup")).toBeInTheDocument()
    expect(screen.getByText("Add your first source")).toBeInTheDocument()
  })
})
