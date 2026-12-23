import fs from "node:fs"
import path from "node:path"
import { describe, expect, it } from "vitest"

describe("annotation rail container guard", () => {
  it("gives every row that holds the rail an inline-size container", () => {
    // Without the container, the rail's container query never matches and the
    // rail stays hidden at every width.
    const source = fs.readFileSync(path.resolve(__dirname, "../index.tsx"), "utf8")
    const rails = source.split("{annotationMarginRail}").length - 1
    const containers = source.split("[container-type:inline-size]").length - 1
    expect(rails).toBeGreaterThan(0)
    expect(containers).toBe(rails)
  })
})
