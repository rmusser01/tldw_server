// @vitest-environment jsdom
import React from "react"
import { render, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import Markdown from "../Markdown"

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) => [defaultValue]
}))

const markdown = "# Reply summary\n\nSection details\n---------------\n\n##### Caveat\n\n###### Footnote"
const richTextModes = ["safe_markdown", "st_compat"] as const

describe.each(richTextModes)("Markdown heading outline in %s mode", (richTextModeOverride) => {
  it("nests reply headings under the turn and caps them at level six", () => {
    const { container } = render(
      <Markdown message={markdown} richTextModeOverride={richTextModeOverride} nestHeadings />
    )
    const reply = within(container)

    const summary = reply.getByRole("heading", { name: "Reply summary", level: 3 })
    expect(summary.tagName).toBe("H3")
    expect(summary).toHaveAttribute("data-chat-markdown-heading", "h1")
    expect(reply.getByRole("heading", { name: "Section details", level: 4 }).tagName).toBe("H4")
    expect(reply.getByRole("heading", { name: "Caveat", level: 6 })).toBeInTheDocument()
    expect(reply.getByRole("heading", { name: "Footnote", level: 6 })).toBeInTheDocument()
  })

  it("keeps the original levels in a standalone document", () => {
    const { container } = render(
      <Markdown message={markdown} richTextModeOverride={richTextModeOverride} />
    )
    const document = within(container)

    expect(document.getByRole("heading", { name: "Reply summary", level: 1 })).toBeInTheDocument()
    expect(document.getByRole("heading", { name: "Section details", level: 2 })).toBeInTheDocument()
    expect(document.getByRole("heading", { name: "Caveat", level: 5 })).toBeInTheDocument()
  })
})

it("nests HTML headings in compatibility mode while keeping safe attributes and text", () => {
  const { container } = render(
    <Markdown
      message={'<h2 id="topic">Raw <em>topic</em></h2>\n<h6 aria-level="1">Raw detail</h6>'}
      richTextModeOverride="st_compat"
      nestHeadings
    />
  )

  const heading = within(container).getByRole("heading", { name: "Raw topic", level: 4 })
  expect(heading).toHaveAttribute("id", "topic")
  expect(heading.querySelector("em")).toHaveTextContent("topic")
  expect(within(container).getByRole("heading", { name: "Raw detail", level: 6 })).toBeInTheDocument()
})
