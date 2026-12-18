// @vitest-environment jsdom
import React from "react"
import { fireEvent, render, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import Markdown from "../Markdown"

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) => [defaultValue]
}))

const markdown = "# Reply summary\n\nSection details\n---------------\n\n### Context\n\n#### Detail\n\n##### Caveat\n\n###### Footnote"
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

  it("starts at h3 and closes skipped ranks independently for each reply", () => {
    const reply = (message: string) => (
      <Markdown message={message} richTextModeOverride={richTextModeOverride} nestHeadings />
    )
    const { container, rerender } = render(
      reply("## Evidence\n\n##### Source\n\n### Details\n\n## Next\n\n# End")
    )
    const headings = () => within(container).getAllByRole("heading")
    expect(headings().map(element => element.tagName)).toEqual([
      "H3", "H4", "H4", "H3", "H3"
    ])
    expect(headings()[0]).toHaveAttribute("data-chat-markdown-heading", "h2")
    expect(headings()[1]).toHaveAttribute("data-chat-markdown-heading", "h5")

    rerender(reply("###### New reply"))
    expect(headings()[0].tagName).toBe("H3")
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

  const heading = within(container).getByRole("heading", { name: "Raw topic", level: 3 })
  expect(heading).toHaveAttribute("id", "topic")
  expect(heading.querySelector("em")).toHaveTextContent("topic")
  expect(within(container).getByRole("heading", { name: "Raw detail", level: 4 })).toBeInTheDocument()
})

it("keeps repeated footnotes and their accessible labels local to each reply", () => {
  const message = "One[^a] and two[^a]. [Study](https://example.org)\n\n[^a]: Study details"
  const { container } = render(
    <>
      <Markdown message={message} nestHeadings />
      <Markdown message={message} nestHeadings />
    </>
  )

  const ids = Array.from(container.querySelectorAll("[id]"), element => element.id)
  expect(new Set(ids).size).toBe(ids.length)
  const refs = container.querySelectorAll<HTMLAnchorElement>("[data-footnote-ref]")
  const backs = container.querySelectorAll<HTMLAnchorElement>("[data-footnote-backref]")
  const labels = container.querySelectorAll("[data-footnotes] h3")
  expect(refs).toHaveLength(4)
  expect(backs).toHaveLength(4)
  expect(labels).toHaveLength(2)
  refs.forEach((ref, index) => {
    const note = backs[index].closest("li")!
    expect(ref).toHaveAttribute("aria-describedby", labels[Math.floor(index / 2)].id)
    expect(ref.hash).toBe("#" + note.id)
    expect(backs[index].hash).toBe("#" + ref.id)
    expect(ref).not.toHaveAttribute("target")
    expect(fireEvent.click(ref)).toBe(false)
    expect(note).toHaveFocus()
    expect(fireEvent.click(backs[index])).toBe(false)
    expect(ref).toHaveFocus()
  })
  for (const link of within(container).getAllByRole("link", { name: "Study" })) {
    expect(link).toHaveAttribute("target", "_blank")
    expect(link).toHaveAttribute("rel", "noopener noreferrer")
  }
})
