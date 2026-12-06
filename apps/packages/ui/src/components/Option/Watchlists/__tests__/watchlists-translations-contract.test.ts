import { readdirSync, readFileSync } from "node:fs"
import path from "node:path"
import { describe, expect, it } from "vitest"

const root = path.join(process.cwd(), "src/assets/locale")

const flatten = (value: unknown, prefix = ""): Array<[string, string]> =>
  typeof value === "string"
    ? [[prefix, value]]
    : Object.entries(value as Record<string, unknown>).flatMap(([key, nested]) =>
        flatten(nested, prefix ? `${prefix}.${key}` : key)
      )

const read = (language: string): Map<string, string> =>
  new Map(flatten(JSON.parse(readFileSync(path.join(root, language, "watchlists.json"), "utf8"))))

const english = read("en")
const languages = readdirSync(root).filter((language) => language !== "en")

const sourceFiles = (dir: string): string[] =>
  readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) return entry.name === "__tests__" ? [] : sourceFiles(full)
    return /\.tsx?$/.test(entry.name) ? [full] : []
  })

const withoutPlural = (key: string): string => key.replace(/_(zero|one|two|few|many|other)$/, "")

it("has English copy for every Watchlists key the page uses", () => {
  const families = new Set([...english.keys()].map(withoutPlural))
  const used = sourceFiles(path.join(process.cwd(), "src/components/Option/Watchlists")).flatMap((file) =>
    [...readFileSync(file, "utf8").matchAll(/"watchlists:([\w.-]+[\w-])"/g)].map((match) => match[1])
  )
  expect(used.length).toBeGreaterThan(1000)
  expect([...new Set(used)].filter((key) => !english.has(key) && !families.has(key))).toEqual([])
})
const placeholders = (text: string): string[] =>
  [...new Set([...text.matchAll(/{{\s*(\w+)\s*}}/g)].map((match) => match[1]))].sort()

describe.each(languages)("Watchlists copy in %s", (language) => {
  const copy = read(language)

  it("has every English string", () => {
    expect([...english.keys()].filter((key) => !copy.has(key))).toEqual([])
  })

  it("uses the placeholders English uses", () => {
    const problems = [...copy].filter(([key, text]) => {
      const source = english.get(key) ?? english.get(withoutPlural(key)) ?? english.get(`${withoutPlural(key)}_one`)
      if (source === undefined) return false
      const wanted = placeholders(source)
      const found = placeholders(text)
      // A form for zero, one or two may say the number in words.
      const optional = /_(zero|one|two)$/.test(key) ? wanted.filter((name) => name !== "count") : wanted
      return String(found) !== String(wanted) && String(found) !== String(optional)
    })
    expect(problems).toEqual([])
  })

  it("does not build plurals by adding a letter", () => {
    expect([...copy].filter(([, text]) => /{{\w*plural}}/i.test(text))).toEqual([])
  })
})
