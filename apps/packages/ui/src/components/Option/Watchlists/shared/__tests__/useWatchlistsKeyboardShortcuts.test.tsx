import { fireEvent, renderHook } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useWatchlistsKeyboardShortcuts } from "../useWatchlistsKeyboardShortcuts"

const actions = {
  onOpenCommandPalette: vi.fn(),
  onSwitchTab: vi.fn(),
  onNewEntity: vi.fn(),
  onRefresh: vi.fn(),
  onFocusSearch: vi.fn(),
  onShowHelp: vi.fn()
}

describe("useWatchlistsKeyboardShortcuts", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    renderHook(() => useWatchlistsKeyboardShortcuts(actions))
  })
  afterEach(() => {
    document.body.innerHTML = ""
  })

  it("switches to each of the five tabs", () => {
    for (const key of ["1", "2", "3", "4", "5", "6"]) fireEvent.keyDown(document, { key })
    expect(actions.onSwitchTab.mock.calls.map(([index]) => index)).toEqual([0, 1, 2, 3, 4])
  })

  it("leaves Cmd/Ctrl+K to the app-wide palette and opens its own with a period", () => {
    fireEvent.keyDown(document, { key: "k", metaKey: true })
    fireEvent.keyDown(document, { key: "k", ctrlKey: true })
    expect(actions.onOpenCommandPalette).not.toHaveBeenCalled()

    fireEvent.keyDown(document, { key: "." })
    expect(actions.onOpenCommandPalette).toHaveBeenCalledTimes(1)
  })

  it("does not repeat a key the open view already handled", () => {
    const handled = (event: KeyboardEvent) => event.preventDefault()
    document.addEventListener("keydown", handled, true)
    fireEvent.keyDown(document, { key: "?" })
    fireEvent.keyDown(document, { key: "r" })
    document.removeEventListener("keydown", handled, true)

    expect(actions.onShowHelp).not.toHaveBeenCalled()
    expect(actions.onRefresh).not.toHaveBeenCalled()
  })

  it("ignores shortcuts while a dialog is open, but not a closed one", () => {
    document.body.innerHTML = '<div style="display: none;"><div role="dialog"></div></div>'
    fireEvent.keyDown(document, { key: "r" })
    expect(actions.onRefresh).toHaveBeenCalledTimes(1)

    document.body.innerHTML = '<div role="dialog"></div>'
    fireEvent.keyDown(document, { key: "r" })
    fireEvent.keyDown(document, { key: "1" })
    expect(actions.onRefresh).toHaveBeenCalledTimes(1)
    expect(actions.onSwitchTab).not.toHaveBeenCalled()
  })
})
