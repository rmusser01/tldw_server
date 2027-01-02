import { renderHook } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { ConnectionPhase } from "@/types/connection"
import { focusComposer, useFocusComposerOnConnect } from "../useComposerFocus"

const requested = vi.fn()

beforeEach(() => {
  vi.useFakeTimers()
  window.addEventListener("tldw:focus-composer", requested)
})

afterEach(() => {
  window.removeEventListener("tldw:focus-composer", requested)
  requested.mockClear()
  vi.useRealTimers()
})

it("keeps Quick note focused if typing starts before the connection settles", () => {
  renderHook(() => useFocusComposerOnConnect(ConnectionPhase.CONNECTED))
  const editor = document.body.appendChild(document.createElement("textarea"))
  try {
    editor.focus()
    vi.runAllTimers()
    expect(requested).not.toHaveBeenCalled()
    focusComposer()
    expect(requested).toHaveBeenCalledTimes(1)
  } finally {
    editor.remove()
  }
})

it("cancels a pending request when leaving Chat", () => {
  const hook = renderHook(() => useFocusComposerOnConnect(ConnectionPhase.CONNECTED))
  hook.unmount()
  vi.runAllTimers()
  expect(requested).not.toHaveBeenCalled()
})

it("still focuses an idle page once on connection", () => {
  const hook = renderHook(() => useFocusComposerOnConnect(ConnectionPhase.CONNECTED))
  vi.runAllTimers()
  hook.rerender()
  vi.runAllTimers()
  expect(requested).toHaveBeenCalledTimes(1)
})
