import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { createInstance } from "i18next"
import { I18nextProvider } from "react-i18next"
import { beforeAll, expect, it, vi } from "vitest"
import { PlaygroundSelectionSideChat } from "../PlaygroundSelectionSideChat"

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, fallback: unknown) => [
    key === "chatUserTextSize" ? "lg" : key === "chatAssistantTextSize" ? "sm" : fallback
  ]
}))
vi.mock("@/utils/resolve-api-provider", () => ({
  parseProviderQualifiedModelSelection: (modelId: string) => ({ modelId }),
  resolveApiProviderForModel: async () => "example"
}))

const account = vi.hoisted(() => ({ reset: () => {} }))
vi.mock("@/services/chat-account-boundary", () => ({
  watchChatAccountChanges: (reset: () => void) => {
    account.reset = reset
    return () => {}
  }
}))

const i18n = createInstance()
beforeAll(async () => {
  await import("@/components/Common/Markdown")
  await i18n.init({ lng: "en", resources: {}, interpolation: { escapeValue: false } })
})

it("navigates isolated turns, retains the original speaker and saves Markdown source", async () => {
  let finish!: () => void
  const pending = new Promise<void>(resolve => { finish = resolve })
  const source = "## Details\n\n[Reference](https://example.org)"
  const service = {
    streamMessage: async function* (_history: unknown, _options: unknown, observe?: (frame: { model: string }) => void) {
      yield source
      await pending
      yield "\n\nDone"
      observe?.({ model: "tldw:responding" })
    },
    cancelStream: vi.fn()
  }
  const save = vi.fn()
  const view = (model: string) => (
    <I18nextProvider i18n={i18n}>
      <PlaygroundSelectionSideChat
        seed={{ excerpt: "Excerpt", role: "assistant", messageId: "m", serverMessageId: null, surroundingText: "" }}
        selectedModel={model}
        chatService={service}
        onSaveTurnToNote={save}
        onDiscard={vi.fn()}
      />
    </I18nextProvider>
  )
  const { rerender } = render(view("tldw:original"))
  const log = screen.getByRole("log", { name: "Selection Side-Chat" })
  expect(log).not.toHaveAttribute("tabindex")
  const input = screen.getByTestId("sidechat-input")
  fireEvent.change(input, { target: { value: "# My question" } })
  fireEvent.keyDown(input, { key: "Enter" })
  expect(await screen.findByRole("heading", { name: "Details", level: 3 })).toBeVisible()
  expect(log).toHaveAttribute("aria-keyshortcuts", "Alt+ArrowUp Alt+ArrowDown")
  expect(log).toHaveAttribute("aria-busy", "true")
  expect(screen.getAllByRole("heading", { level: 2 })).toHaveLength(2)
  expect(screen.queryByRole("heading", { level: 1 })).toBeNull()
  const [first, last] = screen.getAllByRole("article")
  expect(screen.getByText("# My question", { selector: "p" })).toHaveClass("text-xl")
  expect(last.querySelector(".prose")).toHaveClass("text-body")
  expect(last.querySelector(".prose")).not.toHaveClass("prose-sm")
  expect(first).toHaveAccessibleName(/You, .*1 of 2/)
  expect(last).toHaveAccessibleName(/Reply from original, .*2 of 2/)
  const up = { key: "ArrowUp", altKey: true }
  log.focus()
  fireEvent.keyDown(log, up)
  expect(last).toHaveFocus()
  const link = screen.getByRole("link", { name: "Reference" })
  link.focus()
  fireEvent.keyDown(link, up)
  expect(link).toHaveFocus()
  last.focus()
  fireEvent.keyDown(last, up)
  expect(first).toHaveFocus()
  log.scrollTo = vi.fn()
  rerender(view("tldw:replacement"))
  await act(async () => { finish(); await pending })
  await waitFor(() => expect(log).not.toHaveAttribute("aria-busy"))
  expect(first).toHaveFocus()
  expect(log.scrollTo).not.toHaveBeenCalled()
  expect(last).toHaveAccessibleName(/Reply from responding, .*2 of 2/)
  expect(screen.getByRole("heading", { level: 2, name: /Reply from responding/ })).toBeInTheDocument()
  fireEvent.click(screen.getByTestId("sidechat-save-note-button"))
  expect(save).toHaveBeenCalledWith(expect.objectContaining({ excerpt: source + "\n\nDone" }))
  fireEvent.change(input, { target: { value: "Unsent question" } })
  act(() => account.reset())
  expect(input).toHaveValue("")
  expect(screen.queryByRole("article")).toBeNull()
  expect(log).not.toHaveAttribute("aria-keyshortcuts")
})
