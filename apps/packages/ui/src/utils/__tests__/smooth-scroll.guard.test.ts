import fs from "node:fs"
import path from "node:path"
import { describe, expect, it } from "vitest"

// AX-19 (#3124): a behaviour passed from script ("smooth") wins over the CSS
// reduced-motion block, so scripted scrolls must ask smoothScrollBehavior().
// That helper is the one place that may name "smooth" for a scroll; every
// other scanned file is converted, and there are no exceptions. Caught:
//  - a smooth literal anywhere in a `behavior:` value, conditional or not
//    (`behavior: reduce ? "auto" : "smooth"`);
//  - a smooth literal in a ScrollBehavior-typed helper or value, which
//    re-implements smoothScrollBehavior() instead of asking it.

const LITERAL_SMOOTH = [
  /behavior:[^,}\n]*["']smooth["']/,
  /:\s*ScrollBehavior\b[^}]*?["']smooth["']/
]
const HELPER = "utils/reduced-motion.ts"

const srcRoot = path.resolve(__dirname, "../..")
// The web app's extension routes (the quick chat popout) use the same shared
// UI but live outside packages/ui; they are reported relative to apps/.
const appsRoot = path.resolve(srcRoot, "../../..")
const extraRoots = [path.join(appsRoot, "tldw-frontend/extension/routes")]

const relativeName = (file: string) => {
  const root = file.startsWith(srcRoot + path.sep) ? srcRoot : appsRoot
  return path.relative(root, file).split(path.sep).join("/")
}

function collect(dir: string, out: string[]) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === "__tests__" || entry.name === "node_modules") continue
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) collect(full, out)
    else if (/\.(tsx?|jsx?)$/.test(entry.name) && !/\.(test|spec)\./.test(entry.name)) out.push(full)
  }
}

describe("scripted smooth scrolling", () => {
  it("asks smoothScrollBehavior() instead of passing a literal smooth behaviour", () => {
    const files: string[] = []
    collect(srcRoot, files)
    for (const root of extraRoots) collect(root, files)
    expect(files.some((file) => file.startsWith(extraRoots[0]))).toBe(true)
    const offenders = files
      .filter((file) => relativeName(file) !== HELPER)
      .filter((file) => {
        const source = fs.readFileSync(file, "utf8")
        return LITERAL_SMOOTH.some((pattern) => pattern.test(source))
      })
      .map(relativeName)
    expect(offenders).toEqual([])
  })

  it("catches a conditional literal and a ScrollBehavior helper", () => {
    const caught = (source: string) =>
      LITERAL_SMOOTH.some((pattern) => pattern.test(source))
    expect(caught(`node.scrollIntoView({ behavior: smooth ? "smooth" : "auto" })`)).toBe(true)
    expect(caught(`el.scrollIntoView({\n  behavior: reduce ? 'auto' : 'smooth',\n})`)).toBe(true)
    expect(
      caught(`const pick = (): ScrollBehavior => {\n  if (x) {\n    return 'smooth'\n  }\n  return 'auto'\n}`)
    ).toBe(true)
    expect(caught(`node.scrollIntoView({ behavior: smoothScrollBehavior(), block: "start" })`)).toBe(false)
    expect(caught(`type Options = { behavior: ScrollBehavior }\nconst word = "smooth"`)).toBe(false)
  })
})
