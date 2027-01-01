import { beforeEach, describe, expect, it, vi } from "vitest"

const antdMessage = vi.hoisted(() => ({ loading: vi.fn(), success: vi.fn(), error: vi.fn(), destroy: vi.fn() }))
vi.mock("antd", () => ({ message: antdMessage }))

import { runChatExport } from "../chat-export-action"
import { ChatExportTooLargeError } from "@/services/chat-transcript-export"
import { ChatTranscriptDownloadError } from "@/utils/chat-transcript"

const t = (_key: string, fallback: string) => fallback

describe("runChatExport (CS-09 review)", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("shows it is exporting, then that it worked", async () => {
    const announce = vi.fn()
    await runChatExport({ chatId: "chat-1", t, run: async () => {}, announce })
    expect(antdMessage.loading).toHaveBeenCalledWith(expect.objectContaining({ key: "chat-export:chat-1", content: "Exporting chat…" }))
    expect(antdMessage.success).toHaveBeenCalledWith(expect.objectContaining({ key: "chat-export:chat-1", content: "Chat exported." }))
    expect(announce).toHaveBeenCalledOnce()
    expect(announce).toHaveBeenCalledWith("Chat exported.", "polite")
  })

  it("ignores a second click while the same chat is still exporting", async () => {
    let release!: () => void
    const run = vi.fn(() => new Promise<void>((resolve) => { release = resolve }))
    const first = runChatExport({ chatId: "chat-1", t, run })
    await runChatExport({ chatId: "chat-1", t, run })
    expect(run).toHaveBeenCalledTimes(1)
    release()
    await first
    await runChatExport({ chatId: "chat-1", t, run: async () => {} })
    expect(antdMessage.success).toHaveBeenCalledTimes(2)
  })

  it("says a chat over the reading limit is too large to export here, without Try again", async () => {
    await runChatExport({ chatId: "chat-1", t, run: async () => { throw new ChatExportTooLargeError() } })
    const content = String(antdMessage.error.mock.calls[0][0].content)
    expect(content).toMatch(/too large to export here/)
    expect(content).not.toMatch(/Try again/)
  })

  it("does not block another account from exporting a chat with the same ID", async () => {
    const config = { serverUrl: "https://chat.test", authMode: "multi-user" as const }
    let release!: () => void
    const first = runChatExport({
      chatId: "chat-1", t, requestScope: { config, userId: "first" },
      run: () => new Promise<void>((resolve) => { release = resolve })
    })
    const run = vi.fn(async () => {})
    try {
      await runChatExport({ chatId: "chat-1", t, requestScope: { config, userId: "second" }, run })
      expect(run).toHaveBeenCalledOnce()
      expect(antdMessage.loading.mock.calls[0][0].key).not.toBe(antdMessage.loading.mock.calls[1][0].key)
    } finally {
      release()
      await first
    }
  })

  it.each([
    [401, "Sign in again or check your API key in Settings."],
    [404, "Check whether the chat is still in History."],
    [429, "Wait a moment and try again."],
    [503, "Try again."]
  ])("shows shared recovery for a refused transcript read (%s)", async (status, hint) => {
    await runChatExport({ chatId: "chat-1", t, run: async () => { throw { status, message: "internal details" } } })
    expect(antdMessage.error).toHaveBeenCalledWith(expect.objectContaining({ content: `Could not export this chat. ${hint}` }))
  })

  it("suggests checking device history when its copy cannot be read", async () => {
    const announce = vi.fn()
    await runChatExport({ chatId: "chat-1", t, run: async () => false, announce })
    const content = "Could not read this chat on this device. Check device history and try again."
    expect(antdMessage.error).toHaveBeenCalledWith(expect.objectContaining({
      content
    }))
    expect(announce).toHaveBeenCalledExactlyOnceWith(content, "assertive")
  })

  it("suggests checking browser settings after a download handoff failure", async () => {
    await runChatExport({ chatId: "chat-1", t, run: async () => { throw new ChatTranscriptDownloadError() } })
    expect(antdMessage.error).toHaveBeenCalledWith(expect.objectContaining({
      content: "Could not start the download. Check your browser download settings and try again."
    }))
  })

  it("dismisses progress when the export is canceled", async () => {
    await runChatExport({ chatId: "chat-1", t, run: async () => { throw new DOMException("Canceled", "AbortError") } })
    expect(antdMessage.destroy).toHaveBeenCalledWith("chat-export:chat-1")
    expect(antdMessage.error).not.toHaveBeenCalled()
  })

  it.each([true, false])("drops feedback for a retired export (success: %s)", async (success) => {
    const announce = vi.fn()
    let current = true
    await runChatExport({
      chatId: "chat-1",
      t,
      run: async () => {
        current = false
        return success
      },
      isCurrent: () => current,
      announce
    })
    expect(antdMessage.destroy).toHaveBeenCalledWith("chat-export:chat-1")
    expect(antdMessage.success).not.toHaveBeenCalled()
    expect(antdMessage.error).not.toHaveBeenCalled()
    expect(announce).not.toHaveBeenCalled()
  })
})
