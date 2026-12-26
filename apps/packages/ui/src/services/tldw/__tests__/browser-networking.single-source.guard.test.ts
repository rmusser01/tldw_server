import fs from "node:fs"
import path from "node:path"
import { expect, it } from "vitest"

// Both helpers read the same window and environment from every caller, so each has one
// definition. A private copy in a consumer can drift the next time the detection rules change.
const HOME_FILE = "packages/ui/src/services/tldw/browser-networking.ts"
const HELPERS = ["getCurrentBrowserSurface", "getQuickstartWebUiServerUrl"]

const srcRoot = path.resolve(__dirname, "../../..")
const appsRoot = path.resolve(srcRoot, "../../..")
const roots = [srcRoot, path.join(appsRoot, "tldw-frontend/extension/shims")]

const SKIPPED_DIRS = ["node_modules", "__tests__", "public", "dist", ".output"]

const sourceFiles = (dir: string): string[] =>
  fs.readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) {
      return SKIPPED_DIRS.includes(entry.name) ? [] : sourceFiles(full)
    }
    return /\.(ts|tsx)$/.test(entry.name) && !/\.(test|spec)\.(ts|tsx)$/.test(entry.name) ? [full] : []
  })

const definitionCount = (file: string, helper: string) =>
  [...fs.readFileSync(file, "utf8").matchAll(new RegExp(`(?:const|function)\\s+${helper}\\b`, "g"))].length

const toRepoPath = (file: string) => path.relative(appsRoot, file).split(path.sep).join("/")

it.each(HELPERS)("%s has exactly one definition", (helper) => {
  const files = roots.flatMap(sourceFiles)
  const defining = files
    .map((file) => ({ file: toRepoPath(file), count: definitionCount(file, helper) }))
    .filter(({ count }) => count > 0)
    .map(({ file, count }) => `${file} (${count})`)
  expect(defining).toEqual([`${HOME_FILE} (1)`])
})
