import { describe, expect, it } from "vitest"
import { buildDocumentWorkspacePath } from "../route-paths"

// RN-SRC-01: an excerpt note links back to the page or EPUB location it came from.
describe("buildDocumentWorkspacePath", () => {
  it("adds a page only when it is a positive integer", () => {
    expect(buildDocumentWorkspacePath({ mediaId: 12, page: 142 })).toBe("/document-workspace?open=12&page=142")
    expect(buildDocumentWorkspacePath({ mediaId: 12, page: 0 })).toBe("/document-workspace?open=12")
    expect(buildDocumentWorkspacePath({ mediaId: 12, page: 2.5 })).toBe("/document-workspace?open=12")
  })

  it("encodes an EPUB CFI so the href has no parentheses", () => {
    const cfi = "epubcfi(/6/4!/4/2,/1:0,/3:5)"
    const href = buildDocumentWorkspacePath({ mediaId: 7, cfi })
    expect(href).not.toMatch(/[()]/)
    expect(new URLSearchParams(href.split("?")[1]).get("cfi")).toBe(cfi)
  })

  it("drops a location that is not an EPUB CFI", () => {
    expect(buildDocumentWorkspacePath({ mediaId: 7, cfi: "chapter-3" })).toBe("/document-workspace?open=7")
  })
})
