import fs from "node:fs"
import path from "node:path"
import { describe, expect, it } from "vitest"
import enOption from "@/assets/locale/en/option.json"

const REQUIRED_KEYS = [
  "repo2txt.nav",
  "repo2txt.title",
  "repo2txt.description",
  "repo2txt.generate",
  "repo2txt.providerTitle",
  "repo2txt.providerGithub",
  "repo2txt.providerLocal",
  "repo2txt.loadSource",
  "repo2txt.chooseDirectory",
  "repo2txt.chooseZip",
  "repo2txt.filters",
  "repo2txt.filterFiles",
  "repo2txt.output",
  "repo2txt.copy",
  "repo2txt.download",
  "repo2txt.outputPreviewAria",
  "header.modeRepo2txt"
] as const

const getPathValue = (source: unknown, key: string): unknown =>
  key.split(".").reduce<unknown>((value, segment) => {
    if (!value || typeof value !== "object") return undefined
    return (value as Record<string, unknown>)[segment]
  }, source)

describe("repo2txt locale keys", () => {
  it("has required English option locale keys", () => {
    for (const key of REQUIRED_KEYS) {
      const value = getPathValue(enOption as unknown, key)
      expect(typeof value).toBe("string")
      expect(String(value).trim().length).toBeGreaterThan(0)
    }
  })

  it("keeps repo2txt option keys present across locale directories", () => {
    const localeRoot = path.resolve(import.meta.dirname, "../../assets/locale")
    for (const locale of fs.readdirSync(localeRoot)) {
      const optionPath = path.join(localeRoot, locale, "option.json")
      expect(fs.existsSync(optionPath), `Missing locale file: ${locale}/option.json`).toBe(true)
      const parsed = JSON.parse(fs.readFileSync(optionPath, "utf8")) as unknown
      for (const key of REQUIRED_KEYS) {
        const value = getPathValue(parsed, key)
        expect(typeof value, `Missing or non-string locale key: ${locale}.${key}`).toBe("string")
      }
    }
  })
})
