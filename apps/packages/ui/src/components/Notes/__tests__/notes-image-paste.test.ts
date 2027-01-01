import { describe, expect, it } from "vitest"

import {
  draftTitleFromText,
  getPastedImageFiles,
  makeUploadPlaceholder,
  remapCaretAfterEdit,
  replacePlaceholder,
  replacePlaceholderInHtml,
  screenshotFileName
} from "../notes-image-paste"

const dt = (files: File[], text = "") =>
  ({ files, getData: (type: string) => (type === "text/plain" ? text : "") }) as unknown as DataTransfer
const png = new File(["x"], "image.png", { type: "image/png" })

describe("getPastedImageFiles", () => {
  it("image-only clipboard → files", () => {
    expect(getPastedImageFiles(dt([png]))).toEqual([png])
  })
  it("image + text (spreadsheet copy) → none", () => {
    expect(getPastedImageFiles(dt([png], "A1\tB1"))).toEqual([])
  })
  it("whitespace-only text still counts as image paste", () => {
    expect(getPastedImageFiles(dt([png], "  \n"))).toEqual([png])
  })
  it("non-image files are ignored", () => {
    expect(getPastedImageFiles(dt([new File(["x"], "a.pdf", { type: "application/pdf" })]))).toEqual([])
  })
  it("null clipboard → none", () => {
    expect(getPastedImageFiles(null)).toEqual([])
  })
})

describe("screenshotFileName", () => {
  const now = new Date(2026, 11, 11, 14, 30, 22)
  it("renames generic clipboard images", () => {
    expect(screenshotFileName(png, now, 0)).toBe("screenshot-20261211-143022.png")
  })
  it("suffixes later files in one paste", () => {
    expect(screenshotFileName(png, now, 1)).toBe("screenshot-20261211-143022-2.png")
  })
  it("uses the mime type for the extension", () => {
    expect(screenshotFileName(new File(["x"], "image.png", { type: "image/jpeg" }), now, 0)).toBe(
      "screenshot-20261211-143022.jpg"
    )
  })
  it("renames nameless files", () => {
    expect(screenshotFileName(new File(["x"], "", { type: "image/webp" }), now, 0)).toBe(
      "screenshot-20261211-143022.webp"
    )
  })
  it("keeps real file names", () => {
    expect(screenshotFileName(new File(["x"], "diagram.png", { type: "image/png" }), now, 0)).toBe("diagram.png")
  })
})

describe("upload placeholders", () => {
  it("placeholder shape", () => {
    expect(makeUploadPlaceholder()).toMatch(/^\[Uploading image… #[a-z0-9]{6}\]$/)
  })
  it("placeholders are unique", () => {
    expect(makeUploadPlaceholder()).not.toBe(makeUploadPlaceholder())
  })
  it("replaces the placeholder", () => {
    expect(replacePlaceholder("a [P] b", "[P]", "![x](u)")).toBe("a ![x](u) b")
  })
  it("removes the placeholder line", () => {
    expect(replacePlaceholder("a\n[P]\nb", "[P]", "")).toBe("a\nb")
  })
  it("null when the placeholder is gone", () => {
    expect(replacePlaceholder("a b", "[P]", "x")).toBeNull()
  })
})

describe("remapCaretAfterEdit", () => {
  it("keeps a caret before the edit", () => {
    expect(remapCaretAfterEdit("ab[P]cd", "ab![x](u)cd", 1)).toBe(1)
  })
  it("shifts a caret after the edit by the length change", () => {
    expect(remapCaretAfterEdit("ab[P]cd", "ab![x](u)cd", 6)).toBe(10)
  })
  it("moves a caret right at the placeholder end to after the replacement", () => {
    expect(remapCaretAfterEdit("ab[P]", "ab![x](u)", 5)).toBe(9)
  })
  it("moves a caret inside the replaced text to after the replacement", () => {
    expect(remapCaretAfterEdit("ab[P]cd", "ab![x](u)cd", 3)).toBe(9)
  })
  it("handles a removal that also takes a newline", () => {
    expect(remapCaretAfterEdit("a\n[P]\nb", "a\nb", 6)).toBe(2)
  })
  it("is unchanged when nothing changed", () => {
    expect(remapCaretAfterEdit("abc", "abc", 2)).toBe(2)
  })
})

describe("draftTitleFromText", () => {
  it.each([
    ["plain text", "plain text"],
    ["\n\n## Meeting notes\nsecond", "Meeting notes"],
    ["- [link](https://x.test) item", "link item"],
    ["First sentence. Second one.", "First sentence"],
    ["version 1.2 shipped", "version 1.2 shipped"],
    ["```js\ncode\n```\nafter code", "after code"],
    ["---", ""],
    ["   \n", ""]
  ])("%j -> %j", (text, title) => {
    expect(draftTitleFromText(text)).toBe(title)
  })

  it("caps the length at the server's 250", () => {
    expect(draftTitleFromText("a".repeat(400))).toHaveLength(250)
  })
})

describe("replacePlaceholderInHtml", () => {
  const ph = "[Uploading image… #abc123]"
  it("keeps the rest of the rich text as it is, trailing spaces included", () => {
    expect(replacePlaceholderInHtml(`<p>a ${ph} the fox&nbsp;</p>`, ph, "!<a>x</a>")).toBe("<p>a !<a>x</a> the fox&nbsp;</p>")
  })
  it("drops a paragraph that only held a removed placeholder", () => {
    expect(replacePlaceholderInHtml(`<p>a&nbsp;</p><p>${ph}</p>`, ph, "")).toBe("<p>a&nbsp;</p>")
  })
  it("returns null when the placeholder is gone", () => {
    expect(replacePlaceholderInHtml("<p>a</p>", ph, "x")).toBeNull()
  })
})
