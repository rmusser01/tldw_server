import fs from "node:fs"
import path from "node:path"
import { describe, expect, it } from "vitest"

describe("MentionsDropdown guard", () => {
  it("keeps keyboard selection in the textarea and preserves empty-result guidance", () => {
    const sourcePath = path.resolve(__dirname, "../MentionsDropdown.tsx")
    const source = fs.readFileSync(sourcePath, "utf8")

    expect(source).not.toContain('document.addEventListener("keydown"')
    expect(source).toContain("playground:mentions.noTabsHint")
    expect(source).toContain('role="listbox"')
  })
})
