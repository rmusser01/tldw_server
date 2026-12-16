// @vitest-environment jsdom
import fs from "node:fs"
import path from "node:path"
import React from "react"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import userEvent from "@testing-library/user-event"
import { PlaygroundCockpitShell } from "../PlaygroundCockpitShell"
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

    for (const flags of [{ isComposing: true }, { keyCode: 229 }]) {
      expect(fireEvent.keyDown(slot, { key: "Escape", ...flags })).toBe(true)
    }
    expect(onTabChange).not.toHaveBeenCalled()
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

    for (const flags of [{ isComposing: true }, { keyCode: 229 }]) {
      expect(fireEvent.keyDown(screen.getByTestId("canvas-pane"), { key: "Escape", ...flags })).toBe(true)
    }
    expect(onTabChange).not.toHaveBeenCalled()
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

function Workspace({ desktop = true, open = true, focus = false, close = vi.fn() }) {
  const chatRegionId = React.useId()
  return (
    <>
      <PlaygroundCockpitShell
        mode={focus ? "focus" : "cockpit"}
        activeSurface={desktop ? "desktop" : "mobile"}
        chatRegionId={chatRegionId}
        workbenchOpen={open}
        leftRailVisible={false}
        rightRailVisible={false}
        leftRail={null}
        rightRail={null}
      >
        <button>Transcript action</button>
      </PlaygroundCockpitShell>
      {!focus && (
        <PlaygroundWorkbenchSlot
          chatRegionId={chatRegionId}
          activeTab={open ? "inspect" : null}
          onTabChange={close}
          isDesktopViewport={desktop}
          hasCanvas={false}
          hasSideChat={false}
          inspectContent={<button>Check settings</button>}
          canvasContent={null}
          sideChatContent={null}
        />
      )}
    </>
  )
}

describe("Chat workspace skip navigation", () => {
  it("bypasses the transcript in either direction without changing the URL or closing the panel", async () => {
    const user = userEvent.setup()
    const close = vi.fn()
    const url = location.href
    render(<Workspace close={close} />)
    const link = screen.getByRole("link", { name: "Skip to workbench" })
    const panel = screen.getByRole("complementary", { name: "Chat workbench" })
    expect(link).toHaveAttribute("href", "#" + panel.id)
    await user.tab()
    expect(screen.getByRole("link", { name: "Skip to chat" })).toHaveFocus()
    await user.tab()
    expect(link).toHaveFocus()
    await user.keyboard("{Enter}")
    expect(panel).toHaveFocus()
    await user.tab()
    expect(screen.getByRole("link", { name: "Back to chat" })).toHaveFocus()
    await user.keyboard("{Enter}")
    expect(screen.getByRole("region", { name: "Chat" })).toHaveFocus()
    await user.tab()
    expect(screen.getByRole("button", { name: "Transcript action" })).toHaveFocus()
    expect(location.href).toBe(url)
    expect(close).not.toHaveBeenCalled()
    await user.click(link)
    await user.keyboard("{Escape}")
    expect(close).toHaveBeenCalledExactlyOnceWith(null)
  })

  it("removes the links on close, in Focus mode and when the mobile drawer takes over", () => {
    const { rerender } = render(<Workspace />)
    expect(screen.getByRole("link", { name: "Skip to workbench" })).toBeInTheDocument()
    for (const props of [{ open: false }, { focus: true }, { desktop: false }]) {
      rerender(<Workspace {...props} />)
      expect(screen.queryByRole("link", { name: /Skip to workbench|Back to chat/ })).toBeNull()
    }
    expect(screen.getByRole("dialog", { name: "Chat workbench" })).toBeInTheDocument()
  })
})
