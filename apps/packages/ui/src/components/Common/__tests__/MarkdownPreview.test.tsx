import React from "react"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { beforeAll, describe, expect, it, vi } from "vitest"
import Markdown from "../Markdown"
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

describe("MarkdownPreview task toggles (RN-TSK-01)", () => {
  it("keeps task checkboxes disabled without onTaskToggle", async () => {
    render(<MarkdownPreview content={"- [ ] a"} />)
    expect(await screen.findByRole("checkbox")).toBeDisabled()
  })

  it("reports the source line when onTaskToggle is given", async () => {
    const onTaskToggle = vi.fn()
    render(<MarkdownPreview content={"x\n\n- [ ] a\n- [x] b"} onTaskToggle={onTaskToggle} />)
    fireEvent.click((await screen.findAllByRole("checkbox"))[1])
    expect(onTaskToggle).toHaveBeenCalledWith(4, false)
  })

  // A loose list puts the checkbox inside a <p>; a nested item has its own line.
  it("reports the line of loose and nested task items", async () => {
    const onTaskToggle = vi.fn()
    render(
      <MarkdownPreview
        content={"- [ ] a\n\n- [ ] b\n  - [x] c"}
        onTaskToggle={onTaskToggle}
      />
    )
    const boxes = await screen.findAllByRole("checkbox")
    boxes.forEach((box) => fireEvent.click(box))
    expect(onTaskToggle.mock.calls).toEqual([
      [1, true],
      [3, true],
      [4, false]
    ])
  })

  // The checklist list's label format, from the item's own text only.
  it("names each task box from its own text, leaving out nested items", async () => {
    render(
      <MarkdownPreview
        content={"- [ ] a\n  - [x] b\n- [ ] ![](https://example.com/x.png)"}
        onTaskToggle={vi.fn()}
      />
    )
    expect(await screen.findByRole("checkbox", { name: "Task: a" })).toBeEnabled()
    expect(screen.getByRole("checkbox", { name: "Task: b" })).toBeChecked()
    expect(screen.getByRole("checkbox", { name: "Task on line 3" })).toBeEnabled()
  })

  it("names task boxes with the caller's translated label", async () => {
    render(
      <MarkdownPreview
        content={"- [ ] a\n- [ ] ![](https://example.com/x.png)"}
        onTaskToggle={vi.fn()}
        taskLabel={(text, line) => (text ? `Tâche : ${text}` : `Tâche ligne ${line}`)}
      />
    )
    expect(await screen.findByRole("checkbox", { name: "Tâche : a" })).toBeEnabled()
    expect(screen.getByRole("checkbox", { name: "Tâche ligne 2" })).toBeEnabled()
  })

  it("disables a box the caller says a click cannot change", async () => {
    render(
      <MarkdownPreview
        content={"- [ ] a\n- [ ] b"}
        onTaskToggle={vi.fn()}
        isTaskToggleEnabled={(sourceLine) => sourceLine === 1}
      />
    )
    expect(await screen.findByRole("checkbox", { name: "Task: a" })).toBeEnabled()
    expect(screen.getByRole("checkbox", { name: "Task: b" })).toBeDisabled()
  })

  // A literal LaTeX placeholder makes preprocessLaTeX add lines, and remark
  // counts a lone "\r" as a line: either would report the wrong line.
  it.each([
    ["a placeholder clash", "<<LATEX_0>>\n\n$$\na\n$$\n\n- [ ] a"],
    ["a lone carriage return", "x\r- [ ] a"]
  ])("keeps task checkboxes disabled after %s", async (_case, content) => {
    render(<MarkdownPreview content={content} onTaskToggle={vi.fn()} />)
    expect(await screen.findByRole("checkbox")).toBeDisabled()
  })
})

it("does not offer artifacts in a hostless MarkdownPreview", async () => {
  render(<MarkdownPreview content={"```python\npreview_code = 1\n```"} />)
  await screen.findByText("preview_code")
  expect(
    screen.queryByRole("button", { name: /view code/i })
  ).not.toBeInTheDocument()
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
