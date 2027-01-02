import { afterEach, describe, expect, it } from "vitest"
import {
  getEditableCaretOffset,
  getEditableSelectionBlock,
  syncEditableCheckboxes,
  makeEditableChecklist,
  removeEditableTaskControls,
  continueEditableChecklist,
  extractMarkdownHeadings,
  markdownToWysiwygHtml,
  NOTE_TEMPLATES,
  replaceEditableHtml,
  richEditKeepsMarkdown,
  setEditableCaretOffset,
  unwrapListsFromBlocks,
  wysiwygHtmlToMarkdown
} from "../notes-manager-utils"

const mountEditor = (html: string): HTMLDivElement => {
  const editor = document.createElement("div")
  editor.contentEditable = "true"
  editor.tabIndex = 0
  editor.innerHTML = html
  document.body.appendChild(editor)
  return editor
}

it("keeps outline targets aligned when an earlier heading has no plain label", () => {
  const source = "## ***\n##    \n## Section\n## Section 2\n## Section"
  const outline = extractMarkdownHeadings(source)
  const editor = mountEditor(markdownToWysiwygHtml(source))
  const headings = Array.from(editor.querySelectorAll("h2"))
  expect(outline.map(entry => entry.text)).toEqual(["Section", "Section 2", "Section"])
  expect(headings).toHaveLength(4)
  expect(outline.map(entry => entry.id)).toEqual(headings.slice(1).map(node => node.dataset.mdSlug))
})

it.each(["\n", "\r\n"])("keeps heading positions aligned across fenced examples and table headers with %j", newline => {
  const source = [
    "## Section", "~~~md", "## Section", "~~~", "",
    "## Column | Value", "--- | ---", "A | B", "",
    "## Section 2", "## Section"
  ].join(newline)
  const outline = extractMarkdownHeadings(source)
  const editor = mountEditor(markdownToWysiwygHtml(source))
  const headings = Array.from(editor.querySelectorAll("h2"))
  expect(outline.map(entry => entry.id)).toEqual(["section", "section-2", "section-3"])
  expect(outline.map(entry => headings[entry.headingIndex].dataset.mdSlug)).toEqual(
    outline.map(entry => entry.id)
  )
  expect(outline[2].offset).toBe(source.lastIndexOf("## Section"))
})

const placeCaret = (node: Node, offset: number) => {
  const range = document.createRange()
  range.setStart(node, offset)
  range.collapse(true)
  const selection = window.getSelection()
  selection?.removeAllRanges()
  selection?.addRange(range)
}

const firstText = (element: Element | null): Text => {
  const walker = document.createTreeWalker(element as Node, NodeFilter.SHOW_TEXT)
  return walker.nextNode() as Text
}

afterEach(() => {
  window.getSelection()?.removeAllRanges()
  document.body.innerHTML = ""
})

describe("edited list roundtrip", () => {
  it("changes only a selected nested task while preserving parent and siblings", () => {
    const editor = mountEditor(
      '<ul><li><input type="checkbox" checked>parent<ul><li><input type="checkbox" checked>child</li><li><input type="checkbox">sibling</li></ul></li><li>outside</li></ul>'
    )
    const parent = editor.querySelector("li")!
    const nested = parent.querySelectorAll("li")
    const parentBox = parent.querySelector("input")!
    const sibling = nested[1]
    const outside = editor.querySelectorAll(":scope > ul > li")[1]
    const text = nested[0].lastChild!
    const range = document.createRange()
    range.setStart(text, 0)
    range.setEnd(text, text.textContent!.length)
    window.getSelection()?.removeAllRanges()
    window.getSelection()?.addRange(range)
    removeEditableTaskControls(editor)
    expect(nested[0].querySelector("input")).toBeNull()
    expect(parent.querySelector("input")).toBe(parentBox)
    expect(parentBox.checked).toBe(true)
    expect(parent.querySelectorAll("li")[1]).toBe(sibling)
    expect(sibling.querySelector("input")?.checked).toBe(false)
    makeEditableChecklist(editor)
    expect(nested[0].querySelector("input")?.checked).toBe(false)
    expect(editor.querySelectorAll(":scope > ul > li")[1]).toBe(outside)
    expect(wysiwygHtmlToMarkdown(editor.innerHTML)).toBe(
      "- [x] parent\n    - [ ] child\n    - [ ] sibling\n- outside"
    )
  })

  it("adds direct controls to selected parent and nested child bodies", () => {
    const editor = mountEditor(
      '<ul><li>parent<ul><li>child</li><li><input type="checkbox" checked>sibling</li></ul></li></ul>'
    )
    const parent = editor.querySelector("li")!
    const child = parent.querySelector("li")!
    const sibling = parent.querySelectorAll("li")[1]
    const siblingBox = sibling.querySelector("input")!
    const parentText = parent.firstChild!
    const childText = child.firstChild!
    const range = document.createRange()
    range.setStart(parentText, 0)
    range.setEnd(childText, childText.textContent!.length)
    window.getSelection()?.removeAllRanges()
    window.getSelection()?.addRange(range)
    expect(range.startContainer).toBe(parentText)
    expect(range.endContainer).toBe(childText)
    expect(range.toString()).toBe("parentchild")
    expect(siblingBox.checked).toBe(true)
    makeEditableChecklist(editor)
    expect(parent.querySelectorAll(":scope > input[type=checkbox]")).toHaveLength(
      1
    )
    expect(child.querySelectorAll(":scope > input[type=checkbox]")).toHaveLength(
      1
    )
    expect(parent.firstChild?.nextSibling).toBe(parentText)
    expect(child.firstChild?.nextSibling).toBe(childText)
    expect(parent.querySelectorAll("li")[1]).toBe(sibling)
    expect(sibling.querySelector("input")).toBe(siblingBox)
    expect(siblingBox.checked).toBe(true)
    expect(wysiwygHtmlToMarkdown(editor.innerHTML)).toBe(
      "- [ ] parent\n    - [ ] child\n    - [x] sibling"
    )
  })

  it("removes direct controls from selected parent and nested child bodies", () => {
    const editor = mountEditor(
      '<ul><li><input type="checkbox" checked>parent<ul><li><input type="checkbox" checked>child</li><li><input type="checkbox" checked>sibling</li></ul></li></ul>'
    )
    const parent = editor.querySelector("li")!
    const child = parent.querySelector("li")!
    const sibling = parent.querySelectorAll("li")[1]
    const parentBox = parent.querySelector(":scope > input") as HTMLInputElement
    const childBox = child.querySelector(":scope > input") as HTMLInputElement
    const siblingBox = sibling.querySelector("input")!
    const parentText = parentBox.nextSibling!
    const childText = childBox.nextSibling!
    const range = document.createRange()
    range.setStart(parentText, 0)
    range.setEnd(childText, childText.textContent!.length)
    window.getSelection()?.removeAllRanges()
    window.getSelection()?.addRange(range)
    expect(range.startContainer).toBe(parentText)
    expect(range.endContainer).toBe(childText)
    expect(range.toString()).toBe("parentchild")
    expect([parentBox.checked, childBox.checked, siblingBox.checked]).toEqual([
      true,
      true,
      true
    ])
    removeEditableTaskControls(editor)
    expect(parent.querySelectorAll(":scope > input[type=checkbox]")).toHaveLength(
      0
    )
    expect(child.querySelectorAll(":scope > input[type=checkbox]")).toHaveLength(
      0
    )
    expect(parent.firstChild).toBe(parentText)
    expect(child.firstChild).toBe(childText)
    expect(parent.querySelectorAll("li")[1]).toBe(sibling)
    expect(sibling.querySelector("input")).toBe(siblingBox)
    expect(siblingBox.checked).toBe(true)
    expect(wysiwygHtmlToMarkdown(editor.innerHTML)).toBe(
      "- parent\n    - child\n    - [x] sibling"
    )
  })

  it.each([
    ["add", "start", "plain"],
    ["add", "end", "plain"],
    ["remove", "start", "plain"],
    ["remove", "end", "plain"],
    ["add", "start", "inline"],
    ["add", "end", "inline"],
    ["remove", "start", "inline"],
    ["remove", "end", "inline"]
  ])(
    "%s excludes zero-content %s boundary in %s bodies",
    (action, direction, shape) => {
      const body = (text: string) =>
        shape === "inline" ? `<span>${text}</span>` : text
      // Keep the checked control outside the actual Range in each direction.
      const neighbourControl =
        action === "remove" ? '<input type="checkbox" checked>' : ""
      const neighbourHtml = `<li>${direction === "start" ? neighbourControl : ""}${body("neighbour")}${direction === "end" ? neighbourControl : ""}</li>`
      const targetHtml = `<li>${action === "remove" ? '<input type="checkbox" checked>' : ""}${body("target")}</li>`
      const editor = mountEditor(
        `<ul>${direction === "start" ? neighbourHtml + targetHtml : targetHtml + neighbourHtml}<li>ordinary</li><li><input type="checkbox" checked>checked sibling</li></ul>`
      )
      const items = editor.querySelectorAll("li")
      const target = items[direction === "start" ? 1 : 0]
      const neighbour = items[direction === "start" ? 0 : 1]
      const ordinary = items[2]
      const checkedSibling = items[3]
      const checkedSiblingBox = checkedSibling.querySelector("input")!
      const targetText = firstText(target)
      const neighbourText = firstText(neighbour)
      const neighbourBody =
        shape === "inline" ? neighbour.querySelector("span")! : neighbourText
      const neighbourBox = neighbour.querySelector("input")
      const neighbourHtmlBefore = neighbour.innerHTML
      const ordinaryText = ordinary.firstChild
      const range = document.createRange()
      if (direction === "start") {
        range.setStart(neighbourText, neighbourText.length)
        range.setEnd(targetText, 3)
      } else {
        range.setStart(targetText, 3)
        range.setEnd(neighbourText, 0)
      }
      window.getSelection()?.removeAllRanges()
      window.getSelection()?.addRange(range)
      expect(range.startContainer).toBe(
        direction === "start" ? neighbourText : targetText
      )
      expect(range.startOffset).toBe(
        direction === "start" ? neighbourText.length : 3
      )
      expect(range.endContainer).toBe(
        direction === "start" ? targetText : neighbourText
      )
      expect(range.endOffset).toBe(direction === "start" ? 3 : 0)
      expect(range.toString()).toBe(direction === "start" ? "tar" : "get")
      if (action === "remove") {
        expect(neighbourBox).not.toBeNull()
        expect(neighbourBox!.checked).toBe(true)
      } else expect(neighbourBox).toBeNull()
      expect(checkedSiblingBox.checked).toBe(true)
      if (action === "add") makeEditableChecklist(editor)
      else removeEditableTaskControls(editor)
      expect(
        target.querySelectorAll(":scope > input[type=checkbox]")
      ).toHaveLength(action === "add" ? 1 : 0)
      expect(neighbour.querySelector("input")).toBe(neighbourBox)
      if (action === "remove") {
        expect(neighbourBox).not.toBeNull()
        expect(neighbourBox!.checked).toBe(true)
      } else expect(neighbourBox).toBeNull()
      expect(checkedSiblingBox.checked).toBe(true)
      expect(neighbour.innerHTML).toBe(neighbourHtmlBefore)
      expect(firstText(neighbour)).toBe(neighbourText)
      expect(
        shape === "inline"
          ? neighbour.querySelector("span")
          : firstText(neighbour)
      ).toBe(neighbourBody)
      expect(firstText(target)).toBe(targetText)
      expect(editor.querySelectorAll("li")[2]).toBe(ordinary)
      expect(ordinary.firstChild).toBe(ordinaryText)
      expect(ordinary.querySelector("input")).toBeNull()
      expect(ordinary.textContent).toBe("ordinary")
      expect(editor.querySelectorAll("li")[3]).toBe(checkedSibling)
      expect(checkedSibling.querySelector("input")).toBe(checkedSiblingBox)
      expect(checkedSiblingBox.checked).toBe(true)
    }
  )

  it("adds a control to an explicitly selected empty item without changing its neighbour", () => {
    const editor = mountEditor(
      '<ul><li><br></li><li><input type="checkbox" checked>next</li></ul>'
    )
    const item = editor.querySelector("li")!
    const emptyBody = item.firstChild
    const neighbour = editor.querySelectorAll("li")[1]
    const box = neighbour.querySelector("input")!
    const range = document.createRange()
    range.selectNode(item)
    window.getSelection()?.removeAllRanges()
    window.getSelection()?.addRange(range)
    expect(range.collapsed).toBe(false)
    expect(range.toString()).toBe("")
    expect(range.startContainer).toBe(item.parentNode)
    expect(range.endOffset - range.startOffset).toBe(1)
    makeEditableChecklist(editor)
    expect(item.querySelectorAll(":scope > input")).toHaveLength(1)
    expect(item.lastChild).toBe(emptyBody)
    expect(neighbour.querySelector("input")).toBe(box)
    expect(box.checked).toBe(true)
  })

  it("removes an explicitly selected empty task control while preserving its body and neighbour", () => {
    const editor = mountEditor(
      '<ul><li><input type="checkbox" checked><br></li><li><input type="checkbox" checked>next</li></ul>'
    )
    const item = editor.querySelector("li")!
    const control = item.querySelector("input")!
    const emptyBody = item.lastChild
    const neighbour = editor.querySelectorAll("li")[1]
    const box = neighbour.querySelector("input")!
    const range = document.createRange()
    range.selectNode(control)
    window.getSelection()?.removeAllRanges()
    window.getSelection()?.addRange(range)
    expect(range.collapsed).toBe(false)
    expect(range.toString()).toBe("")
    expect(range.startContainer).toBe(item)
    expect(range.startOffset).toBe(0)
    expect(range.endOffset).toBe(1)
    removeEditableTaskControls(editor)
    expect(item.querySelector("input")).toBeNull()
    expect(item.firstChild).toBe(emptyBody)
    expect(neighbour.querySelector("input")).toBe(box)
    expect(box.checked).toBe(true)
  })

  it("retains ordinal starts, nested list structure and checked tasks after a body edit", () => {
    const editor = mountEditor(
      markdownToWysiwygHtml(
        "3. first\n4. second\n    - [x] child\n\n- [ ] next"
      )
    )
    const item = editor.querySelector("li")
    expect(item).not.toBeNull()
    item!.append(document.createTextNode(" edited"))
    expect(wysiwygHtmlToMarkdown(editor.innerHTML)).toBe(
      "3. first edited\n4. second\n    - [x] child\n\n- [ ] next"
    )
  })

  it("keeps a nonsequential explicit ordinal value", () => {
    const editor = mountEditor(markdownToWysiwygHtml("3. first\n8. next"))
    expect(wysiwygHtmlToMarkdown(editor.innerHTML)).toBe("3. first\n8. next")
  })
  it("records live checkbox state rather than its stale checked attribute", () => {
    const editor = mountEditor(markdownToWysiwygHtml("- [x] done\n- [ ] open"))
    const boxes = editor.querySelectorAll<HTMLInputElement>("input")
    boxes[0].checked = false
    boxes[1].checked = true
    syncEditableCheckboxes(editor)
    const paragraph = document.createElement("p")
    paragraph.textContent = "Edited"
    editor.append(paragraph)
    expect(wysiwygHtmlToMarkdown(editor.innerHTML)).toBe(
      "- [ ] done\n- [x] open\n\nEdited"
    )
  })

  it("adds a checkbox only to the selected list item without replacing text nodes", () => {
    const editor = mountEditor("<ul><li>first</li><li>second</li></ul>")
    const text = firstText(editor.querySelector("li"))
    placeCaret(text, 3)
    makeEditableChecklist(editor)
    expect(editor.querySelectorAll("input")).toHaveLength(1)
    expect(window.getSelection()?.anchorNode).toBe(text)
    expect(window.getSelection()?.anchorOffset).toBe(3)
  })

  it("continues a checked rich task unchecked and moves its inline suffix intact", () => {
    const editor = mountEditor(
      '<ul><li><input type="checkbox" checked contenteditable="false">hello <a href="https://example.com">suffix</a></li><li>next</li></ul>'
    )
    const link = editor.querySelector("a")
    const neighbour = editor.querySelectorAll("li")[1]
    placeCaret(firstText(editor.querySelector("li")), 6)
    expect(continueEditableChecklist(editor)).toBe(true)
    syncEditableCheckboxes(editor)
    expect(wysiwygHtmlToMarkdown(editor.innerHTML)).toBe(
      "- [x] hello\n- [ ] [suffix](https://example.com)\n- next"
    )
    expect(editor.querySelector("a")).toBe(link)
    expect(editor.querySelectorAll("li")[2]).toBe(neighbour)
    expect(window.getSelection()?.anchorNode).toBe(
      editor.querySelectorAll("li")[1]
    )
  })

  it("exits an empty task between two tasks without losing either neighbour", () => {
    const editor = mountEditor(
      '<ul><li>before</li><li><input type="checkbox"><br></li><li>after</li></ul>'
    )
    const empty = editor.querySelectorAll("li")[1]
    placeCaret(empty, 1)
    expect(continueEditableChecklist(editor)).toBe(true)
    expect(wysiwygHtmlToMarkdown(editor.innerHTML)).toBe("- before\n\n- after")
    expect(editor.children[1].tagName).toBe("P")
  })
})

describe("WYSIWYG caret helpers", () => {
  it("reads and restores the caret as a text offset across blocks", () => {
    const editor = mountEditor("<p>Hello</p><p>wide world</p>")
    placeCaret(firstText(editor.querySelectorAll("p")[1]), 4)

    expect(getEditableCaretOffset(editor)).toBe("Hello".length + 4)

    setEditableCaretOffset(editor, 2)
    expect(getEditableCaretOffset(editor)).toBe(2)
    expect(window.getSelection()?.anchorNode).toBe(firstText(editor.querySelector("p")))
  })

  it("clamps an offset past the end to the end of the text", () => {
    const editor = mountEditor("<p>Short</p>")
    setEditableCaretOffset(editor, 99)
    expect(getEditableCaretOffset(editor)).toBe("Short".length)
  })

  it("returns null when the selection is outside the editor", () => {
    const editor = mountEditor("<p>Inside</p>")
    const outside = document.createElement("p")
    outside.textContent = "Outside"
    document.body.appendChild(outside)
    placeCaret(outside.firstChild as Text, 3)
    expect(getEditableCaretOffset(editor)).toBeNull()
  })

  it("keeps the caret offset when replacing the HTML of the focused editor", () => {
    const editor = mountEditor("<p>Hello</p>")
    editor.focus()
    placeCaret(firstText(editor), 5)

    replaceEditableHtml(editor, "<p>Hello</p>")

    expect(getEditableCaretOffset(editor)).toBe(5)
  })

  it("leaves the selection alone when the editor does not have focus", () => {
    const editor = mountEditor("<p>Hello</p>")
    const outside = document.createElement("input")
    document.body.appendChild(outside)
    outside.focus()

    replaceEditableHtml(editor, "<p>Replaced</p>")

    expect(editor.innerHTML).toBe("<p>Replaced</p>")
    expect(getEditableCaretOffset(editor)).toBeNull()
  })
})

describe("getEditableSelectionBlock", () => {
  it("finds the paragraph, heading or list item that holds the caret", () => {
    const editor = mountEditor("<p>Para</p><h2>Head</h2><ul><li><strong>Item</strong></li></ul>")

    placeCaret(firstText(editor.querySelector("p")), 1)
    expect(getEditableSelectionBlock(editor)?.tagName).toBe("P")

    placeCaret(firstText(editor.querySelector("h2")), 1)
    expect(getEditableSelectionBlock(editor)?.tagName).toBe("H2")

    placeCaret(firstText(editor.querySelector("li")), 1)
    expect(getEditableSelectionBlock(editor)?.tagName).toBe("LI")
  })

  it("returns null for text directly under the editor or outside it", () => {
    const editor = mountEditor("Loose text")
    placeCaret(editor.firstChild as Text, 2)
    expect(getEditableSelectionBlock(editor)).toBeNull()

    window.getSelection()?.removeAllRanges()
    expect(getEditableSelectionBlock(editor)).toBeNull()
  })
})

describe("unwrapListsFromBlocks", () => {
  it("moves a list Chrome built inside a paragraph to the top level", () => {
    // The HTML parser would close the <p> before the <ul>, so build the nested
    // shape Chrome's insertUnorderedList produces with DOM calls.
    const editor = mountEditor("")
    const paragraph = document.createElement("p")
    paragraph.innerHTML = "<ul><li>First line</li></ul>"
    const second = document.createElement("p")
    second.textContent = "Second"
    editor.append(paragraph, second)
    const itemText = firstText(editor.querySelector("li"))
    placeCaret(itemText, 5)

    unwrapListsFromBlocks(editor)

    expect(editor.innerHTML).toBe("<ul><li>First line</li></ul><p>Second</p>")
    expect(window.getSelection()?.anchorNode).toBe(itemText)
    expect(window.getSelection()?.anchorOffset).toBe(5)
    expect(wysiwygHtmlToMarkdown(editor.innerHTML)).toBe("- First line\n\nSecond")
  })

  it("moves a list out of a heading", () => {
    const editor = mountEditor("")
    const heading = document.createElement("h2")
    heading.innerHTML = "<ul><li>Heading</li></ul>"
    editor.append(heading)

    unwrapListsFromBlocks(editor)

    expect(editor.innerHTML).toBe("<ul><li>Heading</li></ul>")
    expect(wysiwygHtmlToMarkdown(editor.innerHTML)).toBe("- Heading")
  })

  it("splits a paragraph around a list in its middle", () => {
    const editor = mountEditor("")
    const paragraph = document.createElement("p")
    paragraph.innerHTML = "before<ul><li>item</li></ul>after"
    editor.append(paragraph)

    unwrapListsFromBlocks(editor)

    expect(editor.innerHTML).toBe("<p>before</p><ul><li>item</li></ul><p>after</p>")
  })

  it("leaves top-level and nested sub-lists alone", () => {
    const html = "<ul><li>one<ul><li>nested</li></ul></li></ul><p>text</p>"
    const editor = mountEditor(html)

    unwrapListsFromBlocks(editor)

    expect(editor.innerHTML).toBe(html)
  })
})

describe("richEditKeepsMarkdown (ADR-031 lossless guard)", () => {
  it("accepts notes the Rich bridge reproduces byte for byte", () => {
    expect(richEditKeepsMarkdown("")).toBe(true)
    expect(richEditKeepsMarkdown("# Title\n\nA **bold** line with [[Other note]].\n\n- one\n- two")).toBe(true)
  })

  it("accepts text straight after a heading, which only gains a blank line", () => {
    expect(richEditKeepsMarkdown("# Intro\n\n## Middle\nbody\n\n## End\nlast")).toBe(true)
  })

  it.each(NOTE_TEMPLATES.map((template) => [template.id, template.content]))(
    "keeps the %s template editable in Rich",
    (_id, content) => {
      expect(richEditKeepsMarkdown(content)).toBe(true)
    }
  )

  it.each(["    print(1)", "\tprint(1)", "\n    print(1)\n", " \tprint(1)", " \r\n    print(1)\r\n"])(
    "keeps indented code in Markdown when Rich drops the indent for %j",
    (source) => {
      expect(richEditKeepsMarkdown(source)).toBe(false)
    }
  )

  it("allows blank lines before ordinary Markdown", () => {
    expect(richEditKeepsMarkdown(" \r\n\nHello\n")).toBe(true)
  })

  it("accepts a table, now that the bridge keeps its rows (TASK-16452)", () => {
    expect(richEditKeepsMarkdown("| a | b |\n| --- | --- |\n| 1 | 2 |")).toBe(true)
  })

  it("accepts a trailing space inside a code fence, now that the bridge preserves it (TASK-16452)", () => {
    const source = "## Run\n```sh\nls \n```"
    expect(wysiwygHtmlToMarkdown(markdownToWysiwygHtml(source))).toBe(source)
    expect(richEditKeepsMarkdown(source)).toBe(true)
  })

  it("accepts a fenced code block, now that the bridge keeps its spacing (TASK-16452)", () => {
    expect(richEditKeepsMarkdown("```python\nprint(1)  \n```")).toBe(true)
  })

  it("accepts a hard line break, now that the bridge keeps it (TASK-16452)", () => {
    expect(richEditKeepsMarkdown("first line  \nsecond line")).toBe(true)
  })

  it.each(["- item\n  continued on an indented line", "- [X] upper-case check"])(
    "keeps %j in Markdown, which the bridge does not reproduce yet",
    (source) => {
      expect(richEditKeepsMarkdown(source)).toBe(false)
    }
  )
})

// TASK-16452 / R2-WRI-01: a Rich edit re-serializes the whole note, so the bridge
// must reproduce the Markdown byte for byte (ADR-031).
const AUDIT_LOSSLESS_NOTE = [
  "# Heading", "", "Text with **bold**, _italic_, `code` and a [[Long-form manuscript draft (10k words)]] link.", "",
  "- [ ] open task", "- [x] done task", "  - nested item", "", "1. one", "2. two", "",
  "| a | b |", "| --- | --- |", "| 1 | 2 |", "", "```python", "print(\"hi\")  # trailing  ", "```", "",
  "> quote", "", "Line with trailing spaces  ", "next line", "", "$E=mc^2$", ""
].join("\n")

const richRoundTrip = (markdown: string) => wysiwygHtmlToMarkdown(markdownToWysiwygHtml(markdown))

describe("Rich bridge round trip (TASK-16452)", () => {
  it.each([
    ["padded table", "| a | b |\n| --- | --- |\n| 1 | 2 |"],
    ["unpadded aligned table", "|a|b|\n|:-|-:|\n|1|2|"],
    ["table without outer pipes", "a | b\n--- | ---\n1 | 2"],
    ["table with uneven padding", "| Name  | Qty |\n| :---- | --: |\n| apple |   3 |"],
    ["table with escaped pipe and inline marks", "| `x\\|y` | **b** |\n| --- | --- |\n| [[Note]] | 2 |"],
    ["header-only table", "| a | b |\n| - | - |"]
  ])("keeps a %s", (_name, markdown) => {
    expect(richRoundTrip(markdown)).toBe(markdown)
  })

  it.each([
    ["trailing spaces inside a fence", "```python\nprint(1)  \n```"],
    ["blank lines inside a fence", "```\na\n\n\nb\n```"],
    ["a tilde fence", "~~~\nx\n~~~"],
    ["an empty fence", "```\n```"],
    ["a fence holding one blank line", "```\n\n```"],
    ["a longer fence around backticks", "````md\n```\ninner\n```\n````"],
    ["an info string with attributes", "```js title=\"x\"\nlet a = 1\n```"],
    ["HTML inside a fence", "```html\n<div>&amp; <b>x</b></div>\n```"],
    ["markup inside a fence", "```\n# not a heading\n- not a list\n| a | b |\n```"]
  ])("keeps %s", (_name, markdown) => {
    expect(richRoundTrip(markdown)).toBe(markdown)
  })

  it.each([
    ["a two-space hard break", "first line  \nsecond line"],
    ["a backslash hard break", "first line\\\nsecond line"],
    ["a soft line break", "first line\nsecond line"],
    ["mixed breaks in one paragraph", "one\ntwo   \nthree\\\nfour"]
  ])("keeps %s", (_name, markdown) => {
    expect(richRoundTrip(markdown)).toBe(markdown)
  })

  it.each([
    ["two-space nesting", "- a\n  - b\n    - c"],
    ["four-space nesting", "- a\n    - b"],
    ["tab nesting", "- a\n\t- b"],
    ["star markers", "* a\n* b"],
    ["plus markers", "+ a\n  + b"],
    ["a list nested under a numbered item", "1. one\n   - sub\n2. two"],
    ["a checklist with a nested item", "- [ ] open\n- [x] done\n  - nested"]
  ])("keeps %s", (_name, markdown) => {
    expect(richRoundTrip(markdown)).toBe(markdown)
  })

  it.each([
    ["a list right under a paragraph", "Intro:\n- a\n- b"],
    ["a fence right under a paragraph", "Text\n```\ncode\n```"],
    ["text right under headings", "# A\n## B\nbody"],
    ["two blank lines between paragraphs", "a\n\n\nb"],
    ["a final newline", "x\n"],
    ["two final newlines", "x\n\n"]
  ])("keeps %s", (_name, markdown) => {
    expect(richRoundTrip(markdown)).toBe(markdown)
  })

  it("keeps the audit's table-and-code note (08-lossless)", () => {
    expect(richRoundTrip(AUDIT_LOSSLESS_NOTE)).toBe(AUDIT_LOSSLESS_NOTE)
  })

  it.each(NOTE_TEMPLATES.map((template) => [template.id, template.content]))(
    "keeps the %s template",
    (_id, content) => {
      expect(richRoundTrip(content)).toBe(content)
    }
  )

  const editAndSave = (markdown: string, edit: (editor: HTMLDivElement) => void) => {
    const editor = mountEditor(markdownToWysiwygHtml(markdown))
    edit(editor)
    const saved = wysiwygHtmlToMarkdown(editor.innerHTML)
    editor.remove()
    return saved
  }
  const lastText = (root: Node): Text => {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
    let last: Text | null = null
    while (walker.nextNode()) last = walker.currentNode as Text
    return last as Text
  }

  it("changes only the typed character when the audit note gets one at its end", () => {
    const saved = editAndSave(AUDIT_LOSSLESS_NOTE, (editor) => { lastText(editor).appendData("Z") })
    expect(saved).toBe(AUDIT_LOSSLESS_NOTE.replace(/\n$/, "Z\n"))
  })

  it("changes only the edited table cell", () => {
    const saved = editAndSave(AUDIT_LOSSLESS_NOTE, (editor) => {
      firstText(editor.querySelector("tbody td")).appendData("0")
    })
    expect(saved).toBe(AUDIT_LOSSLESS_NOTE.replace("| 1 | 2 |", "| 10 | 2 |"))
  })

  it("changes only the edited line inside a code fence", () => {
    const saved = editAndSave(AUDIT_LOSSLESS_NOTE, (editor) => {
      firstText(editor.querySelector("pre")).insertData(0, "#")
    })
    expect(saved).toBe(AUDIT_LOSSLESS_NOTE.replace('print("hi")', '#print("hi")'))
  })

  it("keeps a table row whole when a cell gains a pipe or a line break", () => {
    const saved = editAndSave("| a | b |\n| --- | --- |\n| 1 | 2 |", (editor) => {
      const cell = editor.querySelector("tbody td") as HTMLElement
      cell.innerHTML = "x|y<br>z"
    })
    expect(saved).toBe("| a | b |\n| --- | --- |\n| x\\|y z | 2 |")
  })

  it.each(["th", "td"])("preserves an unpadded %s ending in a backslash", (selector) => {
    const saved = editAndSave("|a|b|\n|---|---|\n|1|2|", (editor) => {
      firstText(editor.querySelector(selector)).appendData("\\")
    })
    const reopened = mountEditor(markdownToWysiwygHtml(saved))
    expect(Array.from(reopened.querySelectorAll(selector), cell => cell.textContent))
      .toEqual(selector === "th" ? ["a\\", "b"] : ["1\\", "2"])
    reopened.remove()
    expect(richRoundTrip(saved)).toBe(saved)
  })

  it.each([0, 1, 2, 3])("keeps a typed pipe inside a cell after %i backslashes", (count) => {
    const saved = editAndSave("a|b\n---|---\n1|2", (editor) => {
      firstText(editor.querySelector("td")).appendData("\\".repeat(count) + "|x")
    })
    expect(saved).toBe("a|b\n---|---\n1" + "\\".repeat(count % 2 ? count : count + 1) + "|x|2")
    expect(richRoundTrip(saved)).toBe(saved)
  })

  it.each(["td:first-child", "td:last-child"])("retains an emptied %s without outer pipes", (selector) => {
    const saved = editAndSave("a|b\n---|---\n1|2", (editor) => {
      firstText(editor.querySelector(selector)).data = ""
    })
    const reopened = mountEditor(markdownToWysiwygHtml(saved))
    expect(Array.from(reopened.querySelectorAll("td"), cell => cell.textContent))
      .toEqual(selector === "td:first-child" ? ["", "2"] : ["1", ""])
    reopened.remove()
    expect(richRoundTrip(saved)).toBe(saved)
  })

  it.each(["~~~", "```"])("keeps a typed %s closing line inside the code", (marker) => {
    const saved = editAndSave("  " + marker + "md\nx\nnext\n " + marker + "  \n\nafter", (editor) => {
      firstText(editor.querySelector("pre")).replaceData(0, 1, " " + marker + marker + " ")
    })
    const longer = marker.repeat(2) + marker[0]
    expect(saved).toBe("  " + longer + "md\n " + marker + marker + " \nnext\n " + longer + "  \n\nafter")
    expect(richRoundTrip(saved)).toBe(saved)
  })

  it("reads a line break the browser put inside a code block as a newline", () => {
    const saved = editAndSave("```\nab\n```", (editor) => {
      const code = editor.querySelector("pre code") as HTMLElement
      code.innerHTML = "a<br>b\n"
    })
    expect(saved).toBe("```\na\nb\n```")
  })

  it("keeps a code block closed when the edit removed its last newline", () => {
    const saved = editAndSave("```\nab\n```", (editor) => {
      const code = editor.querySelector("pre code") as HTMLElement
      code.textContent = "ab"
    })
    expect(saved).toBe("```\nab\n```")
  })

  it("still saves paragraphs typed in Rich as separate Markdown paragraphs", () => {
    expect(wysiwygHtmlToMarkdown("<p>one</p><p>two</p>")).toBe("one\n\ntwo")
  })

  it("does not join a paragraph split by Enter to the one it came from", () => {
    // Pressing Enter clones the paragraph's attributes onto the new paragraph.
    const html = markdownToWysiwygHtml("# A\nbody")
    const editor = mountEditor(html)
    const body = editor.querySelector("p") as HTMLParagraphElement
    const clone = body.cloneNode(false) as HTMLParagraphElement
    clone.textContent = "new paragraph"
    body.after(clone)
    expect(wysiwygHtmlToMarkdown(editor.innerHTML)).toBe("# A\nbody\n\nnew paragraph")
    editor.remove()
  })
})
