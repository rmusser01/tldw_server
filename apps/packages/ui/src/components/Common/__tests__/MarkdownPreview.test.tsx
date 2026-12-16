import React from "react"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { beforeAll, describe, expect, it, vi } from "vitest"
import Markdown from "../Markdown"
import { useUiModeStore } from "@/store/ui-mode"
import { useArtifactsStore } from "@/store/artifacts"
import { toPlainPreview } from "@/utils/plain-text-preview"
import { MarkdownPreview } from "../MarkdownPreview"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string) => fallback || _key
  })
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) =>
    React.useState(defaultValue)
}))

beforeAll(async () => {
  await import("../Markdown")
})

it("preserves authored heading levels outside a nested preview", async () => {
  render(<MarkdownPreview content="# Title" variant="document" />)
  expect(await screen.findByRole("heading", { level: 1, name: "Title" })).toBeInTheDocument()
})

it("keeps the same Markdown semantics in Chat and Notes previews", async () => {
  const content = [
    "```c",
    "#include <stdio.h>",
    "```",
    "",
    "Run `main()` after the check.",
    "",
    "| Input | Expected |",
    "| --- | --- |",
    "| Sample | Pass |",
    "",
    "- [x] Complete",
    "- [ ] Pending",
    "",
    "1. Prepare",
    "2. Run",
    "",
    "The formula is $x^2 + y^2$."
  ].join("\n")
  render(
    <>
      <section aria-label="Chat reply">
        <Markdown message={content} />
      </section>
      <section aria-label="Notes preview">
        <MarkdownPreview content={content} />
      </section>
    </>
  )

  const chat = screen.getByRole("region", { name: "Chat reply" })
  const notes = screen.getByRole("region", { name: "Notes preview" })
  await within(notes).findByRole("columnheader", { name: "Input" })

  const semantics = (pane: HTMLElement) => ({
    table: within(within(pane).getByRole("table")).getAllByRole("row").map((row) =>
      Array.from(row.children, (cell) => cell.textContent)
    ),
    fencedCode: pane.querySelector("pre .whitespace-pre")?.textContent,
    inlineCode: pane.querySelector("p code")?.textContent,
    checklist: Array.from(
      pane.querySelectorAll<HTMLInputElement>('input[type="checkbox"]'),
      ({ checked, disabled }) => ({ checked, disabled })
    ),
    ordered: Array.from(pane.querySelectorAll("ol li"), (item) => item.textContent),
    math: pane.querySelector('math annotation[encoding="application/x-tex"]')?.textContent
  })

  const chatSemantics = semantics(chat)
  expect(chatSemantics).toMatchInlineSnapshot(`
    {
      "checklist": [
        {
          "checked": true,
          "disabled": true,
        },
        {
          "checked": false,
          "disabled": true,
        },
      ],
      "fencedCode": "#include <stdio.h>",
      "inlineCode": "main()",
      "math": "x^2 + y^2",
      "ordered": [
        "Prepare",
        "Run",
      ],
      "table": [
        [
          "Input",
          "Expected",
        ],
        [
          "Sample",
          "Pass",
        ],
      ],
    }
  `)
  expect(semantics(notes)).toEqual(chatSemantics)
  expect(toPlainPreview(content)).toBe("#include <stdio.h>")
})

describe("MarkdownPreview typography", () => {
  it.each(["xs", "sm", "base"] as const)(
    "keeps base prose for %s lists",
    async (size) => {
      const { container } = render(
        <MarkdownPreview
          size={size}
          content={
            "- Parent\n  - Nested\n\n1. Ordered\n\n- [x] Done\n- [ ] Pending"
          }
        />
      )
      await screen.findByText("Parent")
      expect(container.querySelector(".prose")).not.toBeNull()
      expect(container.querySelector("ul ul li")).toHaveTextContent("Nested")
      expect(container.querySelector("ol li")).toHaveTextContent("Ordered")
      expect(container.querySelectorAll('input[type="checkbox"]')).toHaveLength(
        2
      )
      expect(container.querySelector(".prose")).toHaveClass(
        "[&_.task-list-item]:list-none"
      )
    }
  )
})

it("does not offer artifacts in a hostless MarkdownPreview", async () => {
  render(<MarkdownPreview content={"```python\npreview_code = 1\n```"} />)
  await screen.findByText("preview_code")
  expect(
    screen.queryByRole("button", { name: /view code/i })
  ).not.toBeInTheDocument()
})

it("keeps preview tables out of the artifact panel even in Pro mode", async () => {
  const previous = useUiModeStore.getState().mode
  const openArtifact = vi.spyOn(useArtifactsStore.getState(), "openArtifact").mockImplementation(() => {})
  useUiModeStore.setState({ mode: "pro" })
  try {
    const { unmount } = render(<MarkdownPreview content={"| Column |\n| --- |\n| Value |"} />)
    await screen.findByRole("table")
    expect(openArtifact).not.toHaveBeenCalled()
    expect(screen.queryByRole("button", { name: "View" })).toBeNull()
    expect(screen.getByRole("button", { name: "Copy as CSV" })).toBeVisible()
    unmount()
  } finally {
    openArtifact.mockRestore()
    useUiModeStore.setState({ mode: previous })
  }
})

it("preserves default Markdown manual code artifacts", () => {
  const source = "chat_code = 1"
  render(<Markdown message={"```python\n" + source + "\n```"} />)
  fireEvent.click(screen.getByRole("button", { name: "View code" }))
  expect(useArtifactsStore.getState().active).toEqual(
    expect.objectContaining({
      kind: "code",
      language: "python",
      content: source
    })
  )
  useArtifactsStore.getState().closeArtifact()
})
