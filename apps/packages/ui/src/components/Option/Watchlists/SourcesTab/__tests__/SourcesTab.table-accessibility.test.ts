import { readFileSync } from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"
import { describe, expect, it } from "vitest"

const source = readFileSync(
  path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../SourcesTab.tsx"),
  "utf8"
)

describe("Feeds table accessibility", () => {
  it("names every selection checkbox and filter", () => {
    expect(source).toContain("getCheckboxProps")
    expect(source).toContain("getTitleCheckboxProps")
    expect(source).toContain('aria-label={t("watchlists:sources.filterByTag", "Filter by tag")}')
    expect(source).toContain('aria-label={t("watchlists:sources.filterByType", "Filter by type")}')
  })

  it("announces a next check only while it is still ahead", () => {
    expect(source).toContain("Date.parse(deferUntil) > Date.now()")
  })

  it("does not use antd horizontal scroll, whose hidden measure row holds focusable controls", () => {
    expect(source).not.toContain('scroll={{ x: "max-content" }}')
  })
})
