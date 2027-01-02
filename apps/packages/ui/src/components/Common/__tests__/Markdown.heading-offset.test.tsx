import React from "react"
import { render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import Markdown from "../Markdown"

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) => [defaultValue]
}))

const headings = "# Title *emphasis*\n\nSubtitle\n---\n\n### Three\n\n#### Four\n\n##### Five\n\n###### Six"

describe.each(["safe_markdown", "st_compat"] as const)("Markdown %s heading offset", mode => {
  it("keeps default heading levels on other surfaces", () => {
    render(<Markdown message={headings} richTextModeOverride={mode} />)
    expect(screen.getAllByRole("heading").map(node => node.tagName)).toEqual([
      "H1", "H2", "H3", "H4", "H5", "H6"
    ])
  })

  it("offsets parsed headings and clamps at H6 without changing content", () => {
    const { container } = render(
      <Markdown message={headings} richTextModeOverride={mode} headingOffset={1} />
    )
    expect(screen.getAllByRole("heading").map(node => node.tagName)).toEqual([
      "H2", "H3", "H4", "H5", "H6", "H6"
    ])
    expect(container.querySelector("h2 em")).toHaveTextContent("emphasis")
  })

  it("does not rewrite heading-looking text in code or links", () => {
    const { container } = render(
      <Markdown
        message={'```text\n# literal\n<h1>code</h1>\n```\n\n[Link](https://example.test/#heading)'}
        richTextModeOverride={mode}
        headingOffset={1}
        codeBlockVariant="plain"
      />
    )
    expect(screen.queryByRole("heading")).not.toBeInTheDocument()
    expect(container).toHaveTextContent("# literal")
    expect(container).toHaveTextContent("<h1>code</h1>")
    expect(screen.getByRole("link", { name: "Link" })).toHaveAttribute("href", "https://example.test/#heading")
  })
})

it("preserves ReactMarkdown anchors and highlighting after the offset", () => {
  const { container } = render(
    <Markdown message="# Title" headingOffset={1} headingAnchorIds={["section-title"]} searchQuery="Title" />
  )
  expect(screen.getByRole("heading", { level: 2 })).toHaveAttribute("id", "section-title")
  expect(container.querySelector("h2 mark")).toHaveTextContent("Title")
})

it("offsets sanitized raw headings in ST mode without weakening sanitization", () => {
  const { container } = render(
    <Markdown
      message={'<h1 id="raw-title" onclick="bad()">Raw <em>title</em></h1><script>bad()</script>'}
      richTextModeOverride="st_compat"
      headingOffset={1}
    />
  )
  expect(screen.getByRole("heading", { level: 2 })).toHaveAttribute("id", "raw-title")
  expect(container.querySelector("[onclick],script")).toBeNull()
})

it("uses the offset level for accessible ST headings with an explicit aria-level", () => {
  render(
    <>
      <h1>Chat Workspace</h1>
      <Markdown
        message={'<h1 role="heading" aria-level="1">Raw title</h1>'}
        richTextModeOverride="st_compat"
        headingOffset={1}
      />
    </>
  )
  expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1)
  expect(screen.getByRole("heading", { name: "Raw title", level: 2 })).toHaveProperty("tagName", "H2")
})

it("keeps ARIA and native headings in one compatibility reply outline", () => {
  const message = [
    '<div role="heading" aria-level="1" id="summary">Reply <em>summary</em></div>',
    "#### Evidence",
    '<div role="heading" aria-level="6">Detail</div>',
    '<div role="heading">Next</div>',
    '<div role="list"><div role="listitem" aria-level="1">Item</div></div>'
  ].join("\n\n")
  render(<Markdown message={message} richTextModeOverride="st_compat" nestHeadings headingOffset={1} />)
  const summary = screen.getByRole("heading", { name: "Reply summary", level: 4 })
  expect(summary).toHaveAttribute("id", "summary")
  expect(summary.querySelector("em")).toHaveTextContent("summary")
  expect(screen.getByRole("heading", { name: "Evidence", level: 5 })).toBeVisible()
  expect(screen.getByRole("heading", { name: "Detail", level: 6 })).toBeVisible()
  expect(screen.getByRole("heading", { name: "Next", level: 5 })).toBeVisible()
  expect(screen.getByRole("listitem")).toHaveAttribute("aria-level", "1")
})

it("applies standalone offsets to ARIA headings only when requested", () => {
  const message = '<div role="heading" aria-level="1">Title</div><div role="heading" aria-level="9">Deep</div>'
  const { rerender } = render(<Markdown message={message} richTextModeOverride="st_compat" />)
  expect(screen.getByRole("heading", { name: "Title", level: 1 })).toBeVisible()
  expect(screen.getByRole("heading", { name: "Deep" })).toHaveAttribute("aria-level", "9")
  rerender(<Markdown message={message} richTextModeOverride="st_compat" headingOffset={1} />)
  expect(screen.getByRole("heading", { name: "Title", level: 2 })).toBeVisible()
  expect(screen.getByRole("heading", { name: "Deep", level: 6 })).toBeVisible()
})
