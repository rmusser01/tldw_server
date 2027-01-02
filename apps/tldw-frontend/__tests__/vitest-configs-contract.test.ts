// @vitest-environment node
// The test loads the vitest configs themselves, which bring Vite's own globals; under jsdom the
// two disagree about what a Uint8Array is.
import path from "node:path"
import { fileURLToPath } from "node:url"
import { describe, expect, it } from "vitest"

import extensionConfig from "../vitest.extension.config"
import webConfig from "../vitest.config"
import sharedConfig from "../../packages/ui/vitest.config"
import { sharedUiTestFiles } from "../../scripts/vitest-shared.mjs"

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..")

type VitestConfig = {
  resolve?: { alias?: Record<string, string> }
  test?: { include?: string[] }
}

const aliasesOf = (config: VitestConfig): Record<string, string> =>
  config.resolve?.alias ?? {}

const configs: [string, VitestConfig][] = [
  ["packages/ui", sharedConfig],
  ["tldw-frontend", webConfig],
  ["tldw-frontend extension variant", extensionConfig]
]

describe("the three vitest configs", () => {
  it("point @ and ~ at one directory, the shared UI source", () => {
    const expected = path.resolve(frontendRoot, "../packages/ui/src")

    for (const [name, config] of configs) {
      expect(aliasesOf(config)["@"], name).toBe(expected)
      expect(aliasesOf(config)["~"], name).toBe(expected)
    }
  })

  it("both WebUI configs say which files are the shared UI tests the same way", () => {
    expect(extensionConfig.test?.include).toEqual(sharedUiTestFiles)

    const sharedPatterns = (webConfig.test?.include ?? []).filter((pattern) =>
      pattern.startsWith("../packages/ui/")
    )
    expect(sharedPatterns).toEqual(sharedUiTestFiles)
  })

  it("pins @tanstack/react-virtual to its ESM entrypoint in both configs (TASK-16954)", () => {
    const expected = path.resolve(
      frontendRoot,
      "node_modules/@tanstack/react-virtual/dist/esm/index.js"
    )

    expect(aliasesOf(sharedConfig)["@tanstack/react-virtual"]).toBe(expected)
    expect(aliasesOf(webConfig)["@tanstack/react-virtual"]).toBe(expected)
  })
})
