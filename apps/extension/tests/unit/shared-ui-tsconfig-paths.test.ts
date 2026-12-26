import { readFileSync } from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"

import { describe, expect, it } from "vitest"

const testDir = path.dirname(fileURLToPath(import.meta.url))
const sharedTsconfig = path.resolve(testDir, "../../../packages/ui/tsconfig.json")

type Paths = Record<string, string | string[]>

const pathTargets = (): { mapping: string; target: string }[] => {
  const { compilerOptions } = JSON.parse(
    readFileSync(sharedTsconfig, "utf8")
  ) as { compilerOptions: { paths?: Paths } }
  return Object.entries(compilerOptions.paths ?? {}).flatMap(
    ([mapping, targets]) =>
      [targets].flat().map((target) => ({ mapping, target }))
  )
}

describe("shared UI tsconfig paths", () => {
  it("never point at a declaration file", () => {
    // Bun honors tsconfig paths at run time. A mapping to a .d.ts file makes every module under
    // packages/ui/src import that file instead of the package, and it has no run-time exports.
    const toDeclarations = pathTargets().filter(({ target }) =>
      target.endsWith(".d.ts")
    )

    expect(toDeclarations).toEqual([])
  })
})
