import fs from "node:fs"
import path from "node:path"
import { describe, expect, it } from "vitest"

describe("PlaygroundChat compare continuation contract guard", () => {
  it("uses shared sizes and allows narrow model replies and usage rows to wrap", () => {
    const source = fs.readFileSync(path.resolve(__dirname, "../PlaygroundCompareCluster.tsx"), "utf8")
    expect(source.match(/text-\[[\d.]+px\]/g)).toBeNull()
    expect(source).toMatch(/<input\s+className="[^"]*min-w-0[^"]*text-control/)
    expect(source).toContain('aria-label={placeholder}')
    expect(source).toContain("flex flex-wrap items-center justify-between gap-2 text-caption text-text-muted")
  })

  it("keeps explicit continuation and resume notices for compare flow", () => {
    const sourcePath = path.resolve(__dirname, "../PlaygroundCompareCluster.tsx")
    const source = fs.readFileSync(sourcePath, "utf8")

    expect(source).toContain("playground:composer.compareContinueContract")
    expect(source).toContain("playground:composer.compareResumeContract")
    expect(source).toContain("setCompareMode(false)")
    expect(source).toContain("setCompareContinuationModeForCluster")
    expect(source).toContain("playground:composer.compareContinuationLabel")
  })
})
