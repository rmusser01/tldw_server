import React from "react"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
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

  it("keeps literal backticks in code across compact Markdown and plain previews", () => {
    const source = "Type ``use `x` and **y**`` then **save**."
    const { container } = render(<Markdown message={source} variant="compact" />)
    const rendered = container.querySelector("p")?.textContent
    expect(rendered).toBe("Type use `x` and **y** then save.")
    expect(toPlainPreview(source)).toBe(rendered)
    expect(toChatTurnPreview(source, "assistant")).toBe(rendered)
  })

  it.each(["", "> ", "> > "])("uses the rendered cell text in compact table previews with prefix %j", prefix => {
    const source = ["**Result** | Status", ":- | -:", "Count | [Ready](https://example.test)"]
      .map(line => prefix + line).join("\n")
    render(<Markdown message={source} variant="compact" />)
    const rows = within(screen.getByRole("table")).getAllByRole("row").map(row =>
      Array.from(row.querySelectorAll("th, td"), cell => cell.textContent).join(" · ")
    )
    expect(rows).toEqual(["Result · Status", "Count · Ready"])
    expect(toPlainPreview(source)).toBe(rows[0])
    expect(toChatTurnPreview(source, "assistant")).toBe(rows.join(" "))
  })

  it.each(["message", "document", "compact"] as const)("matches escaped pipes in %s table code and previews", variant => {
    const source = "| `a\\|b` | Value |\n| --- | --- |\n| `cat \\| sort` | **Ready** |"
    render(<Markdown message={source} variant={variant} />)
    const table = screen.getByRole("table")
    const rows = within(table).getAllByRole("row").map(row =>
      Array.from(row.querySelectorAll("th, td"), cell => cell.textContent).join(" · ")
    )
    expect(rows).toEqual(["a|b · Value", "cat | sort · Ready"])
    expect(within(table).getByRole("cell", { name: "cat | sort" })).toHaveAttribute("data-column-label", "a|b")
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

  it("keeps the focused control of a code block that is still being written", () => {
    const { rerender } = render(renderMessage("```js\nconst a = 1"))
    const copy = screen.getByRole("button", { name: "Copy to clipboard" })
    copy.focus()
    for (const more of ["\nconst b = 2", "\nconst b = 2\nconst c = 3\n```\n\nDone"]) {
      rerender(renderMessage(`\`\`\`js\nconst a = 1${more}`))
      expect(screen.getByRole("button", { name: "Copy to clipboard" })).toBe(copy)
      expect(copy).toHaveFocus()
    }
    expect(document.body).toHaveTextContent("const c = 3")
  })

  it("keeps finished tables and code blocks mounted while later text streams", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText } })
    const finished = `${source}\n\n\`\`\`js\nconst a = 1\n\`\`\``
    const { rerender } = render(renderMessage(finished))
    const table = screen.getByRole("table")
    const codeCopy = screen.getByRole("button", { name: "Copy to clipboard" })
    fireEvent.click(screen.getByRole("button", { name: "Copy as CSV" }))
    expect(await screen.findByText("Copied")).toBeInTheDocument()
    for (const more of ["\n\nNext", "\n\nNext words\n\n| A |\n| --- |\n| 1 |"]) {
      rerender(renderMessage(finished + more))
      expect(screen.getAllByRole("table")[0]).toBe(table)
      expect(screen.getByRole("button", { name: "Copy to clipboard" })).toBe(codeCopy)
      expect(screen.getByText("Copied")).toBeInTheDocument()
    }
    // A block that changed starts again instead of showing the old confirmation.
    rerender(renderMessage(finished.replace("Ada", "Grace")))
    expect(screen.getByRole("table")).toHaveTextContent("Grace")
    expect(screen.queryByText("Copied")).toBeNull()
  })
})

describe("Chat compatibility code", () => {
  afterEach(() => vi.unstubAllGlobals())

  const source = [
    "Use `||value||` with ||hidden||.",
    "",
    "~~~python",
    "if a < b:",
    "    print('||value||')",
    "~~~",
    "",
    "| Name |",
    "| --- |",
    "| `Ada` |",
    "",
    "```",
    "last",
    "```"
  ].join("\n")

  it.each(["compact", "github", "default"] as const)("shares %s controls and preserves literal code", async variant => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText } })
    const { rerender } = render(
      <Markdown message={source} richTextModeOverride="st_compat" codeBlockVariant={variant} enableCodeArtifactActions={false} />
    )
    const copyLabel = variant === "default" ? "Copy to clipboard" : "Copy code"
    expect(screen.getAllByRole("button", { name: copyLabel })).toHaveLength(2)
    expect(screen.getByText("hidden")).toHaveClass("st-inline-spoiler")
    expect(screen.getByText("||value||")).toHaveClass("not-prose", "font-mono")
    expect(screen.getByText("Ada")).toHaveClass("font-mono")
    expect(screen.getByRole("table")).toHaveAttribute("data-stackable")
    fireEvent.click(screen.getAllByRole("button", { name: copyLabel })[0])
    await waitFor(() => expect(writeText).toHaveBeenCalledWith("if a < b:\n    print('||value||')"))
    expect(screen.getByText("python")).toBeInTheDocument()
    rerender(<Markdown message={"```js\nnext\n```"} richTextModeOverride="st_compat" codeBlockVariant={variant} />)
    expect(screen.getAllByRole("button", { name: copyLabel })).toHaveLength(1)
    fireEvent.click(screen.getByRole("button", { name: copyLabel }))
    await waitFor(() => expect(writeText).toHaveBeenLastCalledWith("next"))
    expect(screen.queryByRole("table")).toBeNull()
  })

  it("keeps plain blocks quiet and leaves authored rich preformatted markup intact", () => {
    const { container } = render(
      <Markdown message={"<pre><code><em>Example</em></code></pre>\n\n```\n  plain\n```"} richTextModeOverride="st_compat" codeBlockVariant="plain" />
    )
    expect(screen.getByText("Example").tagName).toBe("EM")
    expect(container.querySelector("pre.font-mono")?.textContent).toBe("  plain")
    expect(screen.queryByRole("button", { name: "Copy code" })).toBeNull()
  })
})
