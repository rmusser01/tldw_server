// @vitest-environment jsdom
/**
 * G17 follow-up: the compact row's Copy says when the clipboard refused the
 * write instead of leaving an uncaught rejection and no feedback.
 */
import React from "react"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { CompactMessage } from "../CompactMessage"

const clipboard = vi.hoisted(() => ({ copy: vi.fn() }))
vi.mock("@/utils/clipboard", () => ({ copyToClipboard: clipboard.copy }))
vi.mock("@/hooks/useTTS", () => ({
  useTTS: () => ({ cancel: vi.fn(), isSpeaking: false, speak: vi.fn() })
}))
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) => React.useState(defaultValue)
}))

afterEach(() => clipboard.copy.mockReset())

const renderRow = () =>
  render(
    <CompactMessage message="Saved question" isBot={false} name="You" currentMessageIndex={0} totalMessages={1} />
  )

describe("CompactMessage Copy feedback", () => {
  it("announces Copied once the message is on the clipboard", async () => {
    clipboard.copy.mockResolvedValue(undefined)
    renderRow()
    fireEvent.click(screen.getByRole("button", { name: "Copy" }))
    expect((await screen.findByText("Copied")).closest('[role="status"]')).not.toBeNull()
    expect(clipboard.copy).toHaveBeenCalledWith({ text: "Saved question", formatted: false })
  })

  it("clears feedback when an edited message or another row replaces the copied question", async () => {
    clipboard.copy.mockResolvedValue(undefined)
    const row = (message: string, index: number) => (
      <CompactMessage message={message} isBot={false} name="You" currentMessageIndex={index} totalMessages={2} />
    )
    const { rerender } = render(row("First", 0))
    for (const next of [row("Edited", 0), row("Edited", 1)]) {
      fireEvent.click(screen.getByRole("button", { name: "Copy" }))
      expect(await screen.findByText("Copied")).toBeInTheDocument()
      rerender(next)
      expect(screen.queryByText("Copied")).toBeNull()
    }
  })

  it("says the copy failed instead of confirming it", async () => {
    clipboard.copy.mockRejectedValue(new Error("Denied"))
    renderRow()
    fireEvent.click(screen.getByRole("button", { name: "Copy" }))
    expect(await screen.findByText("Couldn't copy")).toBeInTheDocument()
    expect(screen.queryByText("Copied")).toBeNull()
    expect(screen.getByRole("button", { name: "Copy" })).toBeInTheDocument()
  })
})

describe("CompactMessage recovery", () => {
  it("keeps the draft and gives one safe edit warning until the author types again", async () => {
    const edit = vi.fn().mockRejectedValue(
      Object.assign(new Error("private edit detail"), { code: "version_conflict" })
    )
    render(
      <CompactMessage message="Original" isBot={false} name="You" currentMessageIndex={0}
        totalMessages={1} onEditFormSubmit={edit} />
    )
    fireEvent.click(screen.getByRole("button", { name: "Edit" }))
    const draft = screen.getByRole("textbox")
    fireEvent.change(draft, { target: { value: "Revision" } })
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("The saved message has changed")
    expect(document.body).not.toHaveTextContent("private edit detail")
    expect(draft).toHaveValue("Revision")
    fireEvent.change(draft, { target: { value: "New revision" } })
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("shows account guidance for a wrapped deletion failure", async () => {
    const remove = vi.fn().mockRejectedValue(
      Object.assign(new Error("private deletion detail"), {
        cause: { status: 412, details: { code: "request_config_scope_changed" } }
      })
    )
    render(
      <CompactMessage message="Original" isBot={false} name="You" currentMessageIndex={0}
        totalMessages={1} onDelete={remove} />
    )
    fireEvent.click(screen.getByRole("button", { name: "Delete" }))
    const dialog = await screen.findByRole("dialog")
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete" }))
    const guidance = await screen.findByText(/server or signed-in account changed/)
    await waitFor(() => expect(guidance).toBeVisible())
    expect(document.body).not.toHaveTextContent("private deletion detail")
  })
})
