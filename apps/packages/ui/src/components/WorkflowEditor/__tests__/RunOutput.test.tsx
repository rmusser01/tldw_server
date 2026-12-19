import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it } from "vitest"
import { RunOutput, formatRunOutput } from "../RunOutput"

afterEach(cleanup)

describe("formatRunOutput", () => {
  it("returns a string as it is", () => {
    expect(formatRunOutput("Hello Ada")).toBe("Hello Ada")
  })
  it("pretty-prints an object", () => {
    expect(formatRunOutput({ message: "Hello Ada" })).toBe('{\n  "message": "Hello Ada"\n}')
  })
  it("returns an empty string for undefined and null", () => {
    expect(formatRunOutput(undefined)).toBe("")
    expect(formatRunOutput(null)).toBe("")
  })
})

describe("RunOutput", () => {
  it("says when no output was returned", () => {
    render(<RunOutput value={undefined} />)
    expect(screen.getByText("No output was returned for this step.")).toBeInTheDocument()
  })
  it("says when the server did not send an oversized output", () => {
    render(<RunOutput value={null} truncated />)
    expect(screen.getByText("This output is over 64 KB, so the server did not send it.")).toBeInTheDocument()
  })
  it("uses the given empty text", () => {
    render(<RunOutput value={undefined} emptyText="The run returned no result." />)
    expect(screen.getByText("The run returned no result.")).toBeInTheDocument()
  })
  it("shows the first 2,000 characters of a long output and expands on request", () => {
    const text = "a".repeat(1000) + "b".repeat(1000) + "c".repeat(500)
    const { container } = render(<RunOutput value={text} />)
    expect(container.querySelector("pre")?.textContent).toBe(text.slice(0, 2000) + "…")
    const more = screen.getByRole("button", { name: "Show all (2500 characters)" })
    expect(more).toHaveAttribute("aria-expanded", "false")
    fireEvent.click(more)
    expect(container.querySelector("pre")?.textContent).toBe(text)
    expect(screen.getByRole("button", { name: "Show less" })).toHaveAttribute("aria-expanded", "true")
  })
})
