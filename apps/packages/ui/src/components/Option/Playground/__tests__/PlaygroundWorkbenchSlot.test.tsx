// @vitest-environment jsdom
import fs from "node:fs"
import path from "node:path"
import React from "react"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { PlaygroundWorkbenchSlot } from "../PlaygroundWorkbenchSlot"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValueOrOptions?: unknown) =>
      typeof defaultValueOrOptions === "string" ? defaultValueOrOptions : key
  })
}))

vi.mock("antd", () => ({
  Drawer: ({
    open,
    children,
    onClose,
    "aria-label": ariaLabel
  }: {
    open?: boolean
    children?: React.ReactNode
    onClose?: () => void
    "aria-label"?: string
  }) =>
    open ? (
      <div
        role="dialog"
        aria-modal="true"
        aria-label={ariaLabel}
        data-testid="workbench-mobile-drawer"
        onKeyDown={(e) => {
          if (e.key === "Escape") onClose?.()
        }}
      >
        {children}
      </div>
    ) : null,
  Tooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>
}))

describe("Horizon 1.1: PlaygroundWorkbenchSlot (Zone 4 single right dock)", () => {
  afterEach(() => {
    cleanup()
  })

  it("renders nothing when activeTab is null (closed by default)", () => {
    const { container } = render(
      <PlaygroundWorkbenchSlot
        activeTab={null}
        onTabChange={vi.fn()}
        isDesktopViewport
        hasCanvas
        hasSideChat
        inspectContent={<div>Inspect body</div>}
        canvasContent={<div>Canvas body</div>}
        sideChatContent={<div>Side-Chat body</div>}
      />
    )

    expect(container.firstChild).toBeNull()
  })

  it("renders a single desktop aside with tab switcher, width toggle, and Escape/Close focus return", () => {
    const onTabChange = vi.fn()
    const onWidthModeChange = vi.fn()
    const onReturnFocus = vi.fn()

    render(
      <PlaygroundWorkbenchSlot
        activeTab="inspect"
        onTabChange={onTabChange}
        widthMode="standard"
        onWidthModeChange={onWidthModeChange}
        isDesktopViewport
        hasCanvas
        hasSideChat
        canvasUnreadCount={2}
        inspectContent={<div data-testid="inspect-pane">Inspect body</div>}
        canvasContent={<div data-testid="canvas-pane">Canvas body</div>}
        sideChatContent={<div data-testid="sidechat-pane">Side-Chat body</div>}
        onReturnFocus={onReturnFocus}
      />
    )

    const slot = screen.getByTestId("playground-workbench-slot")
    expect(slot).toHaveAttribute("data-workbench-tab", "inspect")
    expect(slot).toHaveAttribute("data-workbench-width", "standard")
    expect(screen.getByTestId("inspect-pane")).toBeInTheDocument()
    expect(screen.queryByTestId("canvas-pane")).not.toBeInTheDocument()
    expect(screen.queryByTestId("sidechat-pane")).not.toBeInTheDocument()

    // Switch to Canvas
    const canvasButton = screen.getByRole("button", { name: /Canvas/i })
    expect(canvasButton).toHaveClass("text-caption")
    expect(screen.getByText("2")).toHaveClass("text-caption", "tabular-nums")
    fireEvent.click(canvasButton)
    expect(onTabChange).toHaveBeenCalledWith("canvas")

    // Switch to Side-Chat
    fireEvent.click(screen.getByRole("button", { name: /Side-Chat/i }))
    expect(onTabChange).toHaveBeenCalledWith("side-chat")

    // Toggle width standard -> wide
    fireEvent.click(screen.getByRole("button", { name: /Expand workbench/i }))
    expect(onWidthModeChange).toHaveBeenCalledWith("wide")

    // Close returns focus to invoking trigger
    fireEvent.click(screen.getByRole("button", { name: /Close workbench/i }))
    expect(onTabChange).toHaveBeenCalledWith(null)
    expect(onReturnFocus).toHaveBeenCalledWith("inspect")
  })

  it("omits Canvas and Side-Chat tabs when inactive and unavailable", () => {
    render(
      <PlaygroundWorkbenchSlot
        activeTab="inspect"
        onTabChange={vi.fn()}
        isDesktopViewport
        hasCanvas={false}
        hasSideChat={false}
        inspectContent={<div>Inspect body</div>}
        canvasContent={<div>Canvas body</div>}
        sideChatContent={<div>Side-Chat body</div>}
      />
    )

    expect(screen.getByRole("button", { name: /Inspect/i })).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /Canvas/i })).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /Side-Chat/i })).not.toBeInTheDocument()
  })

  it("mounts inside a focus-trapped Drawer below 1024px and preserves mobile canvas return trigger", () => {
    const onTabChange = vi.fn()
    const onReturnFocus = vi.fn()

    render(
      <PlaygroundWorkbenchSlot
        activeTab="canvas"
        onTabChange={onTabChange}
        isDesktopViewport={false}
        hasCanvas
        hasSideChat={false}
        inspectContent={<div>Inspect body</div>}
        canvasContent={<div data-testid="canvas-pane">Canvas body</div>}
        sideChatContent={<div>Side-Chat body</div>}
        onReturnFocus={onReturnFocus}
      />
    )

    const drawer = screen.getByTestId("workbench-mobile-drawer")
    expect(drawer).toBeInTheDocument()
    expect(screen.getByTestId("playground-mobile-artifacts-sheet")).toBeInTheDocument()
    expect(screen.getByTestId("canvas-pane")).toBeInTheDocument()

    const backBtn = screen.getByTestId("playground-mobile-artifacts-return")
    expect(backBtn).toHaveClass("text-caption", "min-h-11")
    fireEvent.click(backBtn)
    expect(onTabChange).toHaveBeenCalledWith(null)
    expect(onReturnFocus).toHaveBeenCalledWith("canvas")
  })

  it("wires PlaygroundWorkbenchSlot, Cmd/Ctrl+I, Cmd/Ctrl+., and dock triggers into Playground.tsx", () => {
    const playgroundSource = fs.readFileSync(
      path.resolve(__dirname, "../Playground.tsx"),
      "utf8"
    )
    expect(playgroundSource).toContain("PlaygroundWorkbenchSlot")
    expect(playgroundSource).toContain("playgroundWorkbenchTab")
    expect(playgroundSource).toContain("playground-workbench-inspect-trigger")
    expect(playgroundSource).toContain('event.key.toLowerCase() === "i"')
    expect(playgroundSource).toContain('event.key === "."')
  })
})
