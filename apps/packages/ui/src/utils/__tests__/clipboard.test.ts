// @vitest-environment jsdom
/**
 * A clipboard write that the browser refuses must reach the caller, so the
 * copy control can say it failed instead of confirming a copy that did not
 * happen.
 */
import { afterEach, describe, expect, it, vi } from "vitest"

import { copyToClipboard } from "../clipboard"
import { writeClipboardText } from "../write-clipboard-text"

vi.mock("@/services/app", () => ({
  isRemoveReasoningTagFromCopy: async () => false
}))

const setClipboard = (value: unknown) =>
  Object.defineProperty(navigator, "clipboard", { configurable: true, value })

afterEach(() => {
  setClipboard(undefined)
  vi.unstubAllGlobals()
})

describe("copyToClipboard", () => {
  it("resolves once the text is on the clipboard", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    setClipboard({ writeText })
    await expect(copyToClipboard({ text: "Saved answer" })).resolves.toBeUndefined()
    expect(writeText).toHaveBeenCalledWith("Saved answer")
  })

  it("rejects when the browser refuses the write", async () => {
    setClipboard({ writeText: vi.fn().mockRejectedValue(new DOMException("Denied", "NotAllowedError")) })
    await expect(copyToClipboard({ text: "Saved answer" })).rejects.toThrow("Denied")
  })

  it("rejects when there is no clipboard to write to", async () => {
    setClipboard(undefined)
    await expect(copyToClipboard({ text: "Saved answer" })).rejects.toThrow("Clipboard access is not supported in this browser context")
  })
})

describe("plain clipboard writes", () => {
  it("preserves literal text and waits for browser confirmation", async () => {
    let confirm!: () => void
    const writeText = vi.fn(() => new Promise<void>(resolve => { confirm = resolve }))
    setClipboard({ writeText })
    const value = "https://example.test/share/test-link?title=%3Cthink%3E"
    const settled = vi.fn()
    const pending = writeClipboardText(value).then(settled)
    expect(writeText).toHaveBeenCalledWith(value)
    await Promise.resolve()
    expect(settled).not.toHaveBeenCalled()
    confirm()
    await pending
    expect(settled).toHaveBeenCalledOnce()
  })

  it("reports a denied plain fallback after a rejected rich write", async () => {
    vi.stubGlobal("ClipboardItem", class {})
    const write = vi.fn().mockRejectedValue(new Error("Rich clipboard unavailable"))
    const writeText = vi.fn().mockRejectedValue(new Error("Plain clipboard denied"))
    setClipboard({ write, writeText })
    await expect(copyToClipboard({ text: "Reply", formatted: true })).rejects.toThrow("Plain clipboard denied")
    expect(write).toHaveBeenCalledOnce()
    expect(writeText).toHaveBeenCalledWith("Reply")
  })
})
