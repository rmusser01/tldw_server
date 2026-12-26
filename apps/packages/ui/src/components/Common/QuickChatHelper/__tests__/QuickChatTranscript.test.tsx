import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { createInstance } from "i18next"
import { I18nextProvider } from "react-i18next"
import { beforeAll, expect, it, vi } from "vitest"
import { QuickChatTranscript } from "../QuickChatTranscript"
import type { QuickChatMessage } from "@/store/quick-chat"

const storage = vi.hoisted(() => ({ loading: false }))
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, fallback: unknown) => [
    storage.loading ? fallback : key === "chatUserTextSize" ? "lg" : key === "chatAssistantTextSize" ? "sm" : fallback
  ]
}))

const i18n = createInstance()
beforeAll(async () => {
  await import("@/components/Common/Markdown")
  await i18n.init({ lng: "en", resources: {}, interpolation: { escapeValue: false } })
})

const turns: QuickChatMessage[] = [
  { id: "1", timestamp: 1000, role: "user", content: "Question" },
  { id: "2", timestamp: 2000, role: "assistant", content: "## Answer\n\n[Source](https://example.org)", model: "tldw:example" }
]
const view = (messages: QuickChatMessage[], isStreaming = false) => (
  <I18nextProvider i18n={i18n}>
    <QuickChatTranscript messages={messages} isStreaming={isStreaming} className="test">
      Empty
    </QuickChatTranscript>
  </I18nextProvider>
)

it.each(["tldw:auto", "unknown"])("omits the %s placeholder from reply labels", model => {
  render(view([{ ...turns[1], model, content: "" }]))
  expect(screen.getByRole("article")).toHaveAccessibleName(/Reply from Assistant, .*1 of 1/)
})

it("offers one log tab stop, both directions, explicit bounds and nested control ownership", async () => {
  const { rerender } = render(view([]))
  const log = screen.getByRole("log")
  expect(log).not.toHaveAttribute("tabindex")
  expect(log).not.toHaveAttribute("aria-keyshortcuts")
  rerender(view(turns))
  expect(log).toHaveAttribute("tabindex", "0")
  expect(log).toHaveAttribute("aria-keyshortcuts", "Alt+ArrowUp Alt+ArrowDown")
  const [first, last] = screen.getAllByRole("article")
  expect(first).toHaveAccessibleName(/You.*1 of 2/)
  expect(last).toHaveAccessibleName(/example.*2 of 2/)
  expect(last).toHaveAttribute("tabindex", "-1")
  expect(screen.getAllByRole("heading", { level: 2 })).toHaveLength(2)
  expect(screen.getByRole("heading", { name: /Reply from example,/ })).toBeInTheDocument()
  expect(await screen.findByRole("heading", { level: 3, name: "Answer" })).toBeVisible()
  expect(screen.getByText("Question")).toHaveClass("text-xl")
  expect(last.querySelector(".prose")).toHaveClass("text-body")
  expect(last.querySelector(".prose")).not.toHaveClass("prose-sm")
  const link = screen.getByRole("link", { name: /Source/ })
  const up = { key: "ArrowUp", altKey: true }
  const down = { key: "ArrowDown", altKey: true }
  log.focus()
  expect(fireEvent.keyDown(log, { ...up, keyCode: 229 })).toBe(true)
  expect(log).toHaveFocus()
  fireEvent.keyDown(log, up)
  expect(last).toHaveFocus()
  fireEvent.keyDown(last, down)
  expect(last).toHaveFocus()
  fireEvent.keyDown(last, up)
  expect(first).toHaveFocus()
  fireEvent.keyDown(first, { ...down, shiftKey: true })
  expect(first).toHaveFocus()
  fireEvent.keyDown(first, down)
  expect(last).toHaveFocus()
  link.focus()
  expect(fireEvent.keyDown(link, up)).toBe(true)
  expect(link).toHaveFocus()
  log.focus()
  fireEvent.keyDown(log, down)
  expect(first).toHaveFocus()
})

it("applies saved sizes without moving focus when preferences load", async () => {
  storage.loading = true
  try {
    const { rerender } = render(view(turns))
    const [user, assistant] = screen.getAllByRole("article")
    await screen.findByRole("heading", { level: 3, name: "Answer" })
    expect(screen.getByText("Question")).toHaveClass("text-message")
    expect(assistant.querySelector(".prose")).toHaveClass("text-message")
    user.focus()
    storage.loading = false
    rerender(view(turns))
    expect(screen.getByText("Question")).toHaveClass("text-xl")
    expect(assistant.querySelector(".prose")).toHaveClass("text-body")
    expect(user).toHaveFocus()
  } finally {
    storage.loading = false
  }
})

it("keeps reading focus and scroll position as a documentation reply streams", () => {
  const { rerender } = render(view(turns))
  const log = screen.getByRole("log")
  const first = screen.getAllByRole("article")[0]
  const scroll = vi.fn()
  log.scrollTo = scroll
  first.focus()
  const docs = [turns[0], { ...turns[1], model: null }]
  rerender(view(docs, true))
  expect(log).toHaveAttribute("aria-busy", "true")
  expect(first).toHaveFocus()
  expect(scroll).not.toHaveBeenCalled()
  expect(screen.getByRole("article", { name: /Docs Q&A/ })).toBeVisible()
  first.blur()
  rerender(view(docs))
  expect(log).not.toHaveAttribute("aria-busy")
  expect(scroll).toHaveBeenCalled()
})

it("follows a streaming reply until the reader scrolls up, and again at the bottom or on a send", () => {
  vi.spyOn(window, "matchMedia").mockReturnValue({ matches: false } as MediaQueryList)
  const { rerender } = render(view(turns, true))
  const log = screen.getByRole("log")
  const box = { scrollTop: 600, scrollHeight: 1000, clientHeight: 400 }
  for (const key of Object.keys(box) as (keyof typeof box)[]) {
    Object.defineProperty(log, key, { configurable: true, get: () => box[key] })
  }
  const follow = vi.fn()
  log.scrollTo = follow
  const scrollTo = (top: number) => { box.scrollTop = top; fireEvent.scroll(log) }
  const stream = (messages: QuickChatMessage[], added = 200) => {
    follow.mockClear()
    box.scrollHeight += added
    rerender(view([...messages], true))
  }
  scrollTo(600)
  stream(turns)
  // Chromium ignores the wheel during a smooth scroll, so the reader could not leave.
  expect(follow).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ behavior: "auto" }))
  // A smooth scroll still far from the new bottom keeps following.
  scrollTo(650)
  stream(turns)
  expect(follow).toHaveBeenCalledTimes(1)

  scrollTo(500)
  stream(turns)
  scrollTo(550)
  stream(turns)
  expect(follow).not.toHaveBeenCalled()

  scrollTo(box.scrollHeight - box.clientHeight)
  stream(turns)
  expect(follow).toHaveBeenCalledTimes(1)

  scrollTo(500)
  // A retry replaces the last question, so the turn count stays the same.
  stream([{ ...turns[0], id: "3" }, { ...turns[1], id: "4" }])
  expect(follow).toHaveBeenCalledTimes(1)
})
