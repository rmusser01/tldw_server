import React from "react"
import { render, screen, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { toChatTurnPreview, toPlainPreview } from "@/utils/plain-text-preview"
import Markdown, { type MarkdownVariant } from "../Markdown"
import { MarkdownPreview } from "../MarkdownPreview"

const settings = vi.hoisted(() => ({ richTextMode: "safe_markdown" }))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, fallback: unknown) =>
    React.useState(key === "chatRichTextMode" ? settings.richTextMode : fallback)
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | { defaultValue?: string }) =>
      typeof fallback === "string" ? fallback : fallback?.defaultValue ?? key
  })
}))

const mixedMarkdown = [
  "Use `total` to keep track.",
  "",
  "1. Count the results",
  "2. Review the total",
  "",
  "- [x] Results checked",
  "- [ ] Summary checked",
  "",
  "| Result | Status |",
  "| --- | --- |",
  "| Count | Ready |",
  "",
  "```python",
  "def total():",
  "    return 2",
  "```",
  "",
  "The square is $x^2$."
].join("\n")

function readMixedMarkdownStructure(variant: MarkdownVariant) {
  const { container, getByRole, unmount } = render(<Markdown message={mixedMarkdown} variant={variant} />)
  const table = getByRole("table")
  const structure = {
    checked: Array.from(container.querySelectorAll<HTMLInputElement>('input[type="checkbox"]'), item => item.checked),
    code: container.querySelector("pre")?.textContent?.includes("    return 2"),
    columns: within(table).getAllByRole("columnheader").map(header => header.textContent),
    equation: container.querySelector('math annotation[encoding="application/x-tex"]')?.textContent,
    inlineCode: container.querySelector("p code")?.textContent,
    ordered: Array.from(container.querySelectorAll("ol li"), item => item.textContent),
    stackable: table.hasAttribute("data-stackable")
  }
  unmount()
  return structure
}

describe("shared Markdown surfaces", () => {
  beforeEach(() => {
    settings.richTextMode = "safe_markdown"
  })

  it("renders the same mixed Markdown structure in message, document, and compact variants", () => {
    const message = readMixedMarkdownStructure("message")
    expect(message).toMatchInlineSnapshot(`
      {
        "checked": [
          true,
          false,
        ],
        "code": true,
        "columns": [
          "Result",
          "Status",
        ],
        "equation": "x^2",
        "inlineCode": "total",
        "ordered": [
          "Count the results",
          "Review the total",
        ],
        "stackable": true,
      }
    `)
    expect(readMixedMarkdownStructure("document")).toEqual(message)
    expect(readMixedMarkdownStructure("compact")).toEqual(message)
  })

  it("uses the rendered cell text in compact table previews", () => {
    const source = "**Result** | Status\n:- | -:\nCount | [Ready](https://example.test)"
    render(<Markdown message={source} variant="compact" />)
    const rows = within(screen.getByRole("table")).getAllByRole("row").map(row =>
      Array.from(row.querySelectorAll("th, td"), cell => cell.textContent).join(" · ")
    )
    expect(rows).toEqual(["Result · Status", "Count · Ready"])
    expect(toPlainPreview(source)).toBe(rows[0])
    expect(toChatTurnPreview(source, "assistant")).toBe(rows.join(" "))
  })

  it("keeps document preview controls and checklist markup with Chat compatibility enabled", async () => {
    settings.richTextMode = "st_compat"
    render(<MarkdownPreview content={mixedMarkdown} variant="document" />)

    expect(await screen.findByRole("table")).toHaveAttribute("data-stackable")
    expect(screen.getByRole("button", { name: "Copy as CSV" })).toBeInTheDocument()
    expect(screen.getAllByRole("checkbox")).toHaveLength(2)
  })

  it.each(["message", "compact"] as const)("retains the selected Chat compatibility mode for %s", (variant) => {
    settings.richTextMode = "st_compat"
    render(<Markdown message="This is a ||hidden detail||." variant={variant} />)

    const message = screen.getByRole("region", { name: "Message content" })
    expect(within(message).getByText("hidden detail")).toHaveClass("st-inline-spoiler")
  })

  it("uses compact paragraph formatting and the slim code toolbar by default in the compact variant", () => {
    render(<Markdown message={mixedMarkdown} variant="compact" />)

    expect(screen.getByText(/^Use /)).toHaveClass("whitespace-pre-wrap")
    expect(screen.getByRole("button", { name: "Copy code" })).toBeInTheDocument()
  })
})

describe("Chat compatibility tables", () => {
  const source = "| Name | Status |\n| --- | --- |\n| **Ada** | [Ready](https://example.test) |"
  const renderMessage = (message: string, variant: MarkdownVariant = "message") => (
    <React.StrictMode>
      <Markdown message={message} variant={variant} richTextModeOverride="st_compat" allowExternalImages={false} enableTableArtifactActions={false} />
    </React.StrictMode>
  )

  it.each(["message", "compact"] as const)("shares responsive controls and keeps rich content in %s", variant => {
    const { container } = render(renderMessage(`Before ||hidden detail||.\n\n${source}\n\nAfter $x^2$.`, variant))
    const table = screen.getByRole("table")
    expect(table).toHaveAttribute("data-stackable")
    expect(screen.getByTestId("table-scroll-region")).toHaveAttribute("tabindex", "0")
    expect(within(table).getByText("Ada").closest("td")).toHaveAttribute("data-column-label", "Name")
    expect(within(table).getByRole("link")).toHaveAttribute("rel", expect.stringContaining("noopener"))
    expect(screen.getByRole("button", { name: "Copy as CSV" })).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "View" })).toBeNull()
    expect(screen.getByText("hidden detail")).toHaveClass("st-inline-spoiler")
    expect(container.querySelector(".katex")).toBeInTheDocument()
  })

  it("updates multiple tables as the message streams and clears stale controls", () => {
    const { rerender } = render(renderMessage(`${source}\n\nBetween\n\n${source}`))
    expect(screen.getAllByTestId("table-scroll-region")).toHaveLength(2)
    rerender(renderMessage(source.replace("**Ada**", "![avatar](https://example.test/img.png)")))
    expect(screen.getAllByTestId("table-scroll-region")).toHaveLength(1)
    expect(screen.getByRole("table").querySelector(".st-external-image-blocked")).toBeInTheDocument()
    expect(screen.queryByText("Ada")).toBeNull()
    rerender(renderMessage("Finished"))
    expect(screen.queryByTestId("table-scroll-region")).toBeNull()
    rerender(renderMessage(source))
    expect(screen.getByRole("table")).toHaveTextContent("Ada")
  })
})
