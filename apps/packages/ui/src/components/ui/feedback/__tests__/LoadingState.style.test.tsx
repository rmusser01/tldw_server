import React from "react"
import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { LoadingState } from "../LoadingState"

describe("LoadingState style", () => {
  it("applies surface styles to the standard loading container", () => {
    const { container } = render(
      <LoadingState mode="spinner" style={{ height: 240 }} />
    )

    const loadingState = container.querySelector(
      '[data-ds-component="LoadingState"]'
    )
    expect(loadingState).toBeInTheDocument()
    expect(loadingState).toHaveStyle({ height: "240px" })
  })

  it("keeps fullscreen sizing controlled by the fixed inset layout", () => {
    const { container } = render(
      <LoadingState fullscreen mode="spinner" style={{ height: 240 }} />
    )

    const loadingState = container.querySelector(
      '[data-ds-component="LoadingState"]'
    )
    expect(loadingState).toBeInTheDocument()
    expect(loadingState).not.toHaveStyle({ height: "240px" })
  })

  it("renders inline mode without the standard padded block wrapper", () => {
    const { getByTestId } = render(
      <LoadingState mode="inline" size="lg" data-testid="inline-loader" />
    )

    const loadingState = getByTestId("inline-loader")
    expect(loadingState).toHaveAttribute("data-ds-component", "LoadingState")
    expect(loadingState).toHaveClass("inline-flex", "items-center")
    expect(loadingState).not.toHaveClass("flex-col", "px-2", "py-4")
    expect(loadingState.querySelector("svg")).toHaveClass("size-6")
  })
})

describe("LoadingState status", () => {
  it.each([
    ["standard", { mode: "spinner" }],
    ["inline", { mode: "inline" }],
    ["fullscreen", { mode: "spinner", fullscreen: true }],
    ["overlay", { mode: "spinner", overlay: true }],
  ] as const)("only announces the %s indicator when requested", (_layout, props) => {
    const label = "Preparing the preview"
    const content = "Existing content"
    const { rerender } = render(
      <LoadingState {...props} label={label}>{content}</LoadingState>
    )
    expect(screen.queryByRole("status")).not.toBeInTheDocument()

    rerender(
      <LoadingState {...props} label={label} role="status">{content}</LoadingState>
    )
    const status = screen.getByRole("status")
    expect(status).toHaveTextContent(label)
    expect(status).not.toHaveTextContent(content)
  })
})
