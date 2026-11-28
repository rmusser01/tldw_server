import { readFileSync } from "node:fs"
import path from "node:path"
import { describe, expect, it } from "vitest"

const source = readFileSync(path.join(process.cwd(), "src/components/Option/Watchlists/SourcesTab/SourcesTab.tsx"), "utf8")

describe("Feeds table accessibility", () => {
  it("names every selection checkbox and filter", () => {
    expect(source).toContain("getCheckboxProps")
    expect(source).toContain("getTitleCheckboxProps")
    expect(source).toContain('aria-label={t("watchlists:sources.filterByTag", "Filter by tag")}')
    expect(source).toContain('aria-label={t("watchlists:sources.filterByType", "Filter by type")}')
  })

  it("does not use antd horizontal scroll, whose hidden measure row holds focusable controls", () => {
    expect(source).not.toContain('scroll={{ x: "max-content" }}')
  })
})
