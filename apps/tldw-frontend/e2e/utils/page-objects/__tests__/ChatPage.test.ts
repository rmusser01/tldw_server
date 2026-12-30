import type { Locator } from "@playwright/test"
import { describe, expect, it } from "vitest"
import { ChatPage } from "../ChatPage"

const domLocator = (elements: Element[]): Locator => ({
  allTextContents: async () => elements.map((element) => element.textContent ?? ""),
  count: async () => elements.length,
  getAttribute: async (name: string) => elements[0]?.getAttribute(name) ?? null,
  textContent: async () => elements[0]?.textContent ?? null,
  nth: (index: number) => domLocator(elements.slice(index, index + 1)),
  first: () => domLocator(elements.slice(0, 1)),
  filter: () => domLocator(elements),
  or: () => domLocator(elements),
  locator: (selector: string) =>
    domLocator(elements.flatMap((element) => [...element.querySelectorAll(selector)])),
  getByTestId: (id: string) =>
    domLocator(elements.flatMap((element) => [...element.querySelectorAll('[data-testid="' + id + '"]')])),
} as unknown as Locator)

describe("ChatPage transcript", () => {
  it("counts each message article, not its nested role marker or unique text", async () => {
    const transcript = document.createElement("div")
    transcript.innerHTML = [
      '<article data-testid="chat-message" data-role="user" aria-label="User message 1 of 3"><div data-message-role="user"><p>Question</p></div></article>',
      '<article data-testid="chat-message" data-role="assistant" aria-label="Assistant message 2 of 3"><div data-message-role="assistant"><p>Answer</p></div></article>',
      '<article data-testid="chat-message" data-role="assistant" aria-label="Assistant message 3 of 3"><div data-message-role="assistant"><p>Answer</p></div></article>',
    ].join("")
    const root = domLocator([transcript])
    const chat = new ChatPage({
      locator: root.locator,
      getByTestId: root.getByTestId,
      getByRole: () => root,
    } as never)

    await expect(chat.getMessages()).resolves.toEqual([
      { role: "user", content: "Question" },
      { role: "assistant", content: "Answer" },
      { role: "assistant", content: "Answer" },
    ])
  })

  it("reads the message body separately from accessible speaker headings", async () => {
    const transcript = document.createElement("div")
    transcript.innerHTML = [
      '<article data-testid="chat-message" data-role="user"><h2 class="sr-only">You</h2><div data-message-body="true">Plain question</div></article>',
      '<article data-testid="chat-message" data-role="assistant"><h2 class="sr-only">Reply from Mira</h2><div data-message-body="true"><h2>Reply from Mira</h2><p>Answer</p></div></article>',
    ].join("")
    const root = domLocator([transcript])
    const chat = new ChatPage({
      locator: root.locator,
      getByTestId: root.getByTestId,
      getByRole: () => root,
    } as never)

    await expect(chat.getMessages()).resolves.toEqual([
      { role: "user", content: "Plain question" },
      { role: "assistant", content: "Reply from Mira\nAnswer" },
    ])
  })
})
