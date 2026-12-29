import React from "react"
import { render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { MarkdownPreview } from "@/components/Common/MarkdownPreview"
import { buildExcerptMarkdown } from "../excerpt-markdown"

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) => React.useState(defaultValue)
}))

const href = "/document-workspace?open=12&page=3"

// RN-SRC-01 (Review Focus 4): rendered through the real preview, because the
// preview's LaTeX preprocessor reads backslash-escaped brackets as math.
describe("buildExcerptMarkdown", { timeout: 60_000 }, () => {
  it("quotes every line and links the escaped citation to its page", async () => {
    const md = buildExcerptMarkdown({ text: "one\ntwo", docTitle: "Notes [draft] *v2*", locLabel: "Page 3", href })
    expect(md.startsWith("> one\n> two\n\n— [")).toBe(true)

    render(React.createElement(MarkdownPreview, { content: md }))

    expect(
      await screen.findByRole("link", { name: /Notes \[draft\] \*v2\* \(Page 3\)/ }, { timeout: 15_000 })
    ).toHaveAttribute("href", href)
  })

  it("keeps the citation link whole when the passage holds Markdown, brackets or parentheses", async () => {
    const text = "# not a heading\n- not a list\nsee [x](/elsewhere) then ]) and \\[ open\n```"
    const md = buildExcerptMarkdown({
      text,
      docTitle: "Book\nTitle",
      locLabel: "Chapter_1 \\ [intro]",
      href
    })
    expect(md.split("\n\n")[0].split("\n").every((line) => line.startsWith("> "))).toBe(true)

    const { container } = render(React.createElement(MarkdownPreview, { content: md }))

    const citation = await screen.findByRole(
      "link",
      { name: "Book Title (Chapter_1 \\ [intro])" },
      { timeout: 15_000 }
    )
    expect(citation).toHaveAttribute("href", href)
    // The passage stays inside the quote and the citation stays outside it.
    const quote = container.querySelector("blockquote") as HTMLElement
    expect(quote.textContent).toContain("not a heading")
    expect(quote.textContent).toContain("not a list")
    expect(quote.contains(citation)).toBe(false)
  })
})
