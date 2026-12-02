import { readdirSync, readFileSync } from "node:fs"
import path from "node:path"
import ts from "typescript"
import { describe, expect, it } from "vitest"
import locale from "@/assets/locale/en/watchlists.json"

const root = path.join(process.cwd(), "src/components/Option/Watchlists")

const resolveString = (key: string): string | undefined => {
  const value = key
    .split(".")
    .reduce<unknown>((node, part) => (node as Record<string, unknown> | undefined)?.[part], locale)
  return typeof value === "string" ? value : undefined
}

const placeholders = (value: string): string[] =>
  [...value.matchAll(/{{\s*(\w+)\s*}}/g)].map((match) => match[1])

const sourceFiles = readdirSync(root, { recursive: true, encoding: "utf8" })
  .filter((file) => /\.tsx?$/.test(file) && !file.includes("__tests__"))

/** Names passed to t(), or null when they cannot be read statically. */
const providedNames = (options: ts.Expression | undefined): Set<string> | null => {
  if (!options) return new Set()
  if (!ts.isObjectLiteralExpression(options)) return null
  const names = new Set<string>()
  for (const property of options.properties) {
    if (!property.name || ts.isSpreadAssignment(property)) return null
    names.add(property.name.getText().replace(/["']/g, ""))
  }
  return names
}

describe("shipped Watchlists strings", () => {
  it("only use placeholders the component supplies", () => {
    const problems: string[] = []
    for (const file of sourceFiles) {
      const text = readFileSync(path.join(root, file), "utf8")
      const tree = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX)
      const visit = (node: ts.Node): void => {
        if (
          ts.isCallExpression(node) &&
          node.expression.getText() === "t" &&
          node.arguments[0] &&
          ts.isStringLiteralLike(node.arguments[0]) &&
          node.arguments[0].text.startsWith("watchlists:")
        ) {
          const key = node.arguments[0].text.slice("watchlists:".length)
          const shipped = resolveString(key)
          const second = node.arguments[1]
          const options = second && ts.isObjectLiteralExpression(second) ? second : node.arguments[2]
          const names = providedNames(options)
          if (shipped && names) {
            const missing = placeholders(shipped).filter((name) => !names.has(name))
            if (missing.length > 0) problems.push(`${file} ${key}: ${missing.join(", ")}`)
          }
        }
        ts.forEachChild(node, visit)
      }
      visit(tree)
    }
    expect(problems).toEqual([])
  })
})
