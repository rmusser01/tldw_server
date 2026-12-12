import { readFileSync } from "node:fs"
import { fileURLToPath } from "node:url"
import path from "node:path"
import { describe, expect, it } from "vitest"

const testDir = path.dirname(fileURLToPath(import.meta.url))
const sourcePath = path.resolve(testDir, "../HighlightedCode.tsx")

describe("HighlightedCode Prism keys", () => {
  it("passes Prism keys directly instead of spreading them through JSX props", () => {
    const source = readFileSync(sourcePath, "utf8")

    expect(source).toContain("key={lineIndex}")
    expect(source).toContain("key={tokenIndex}")
    expect(source).toContain("getLineProps({ line })")
    expect(source).toContain("getTokenProps({ token })")
  })
})
