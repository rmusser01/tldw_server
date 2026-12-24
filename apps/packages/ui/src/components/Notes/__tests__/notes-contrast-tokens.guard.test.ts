import { readdirSync, readFileSync } from "node:fs"
import { dirname, resolve } from "node:path"
import { fileURLToPath } from "node:url"
import { describe, expect, it } from "vitest"

// jsdom cannot measure contrast, so these pin the token choices that keep
// Notes controls at WCAG AA in both themes (R2-VIS-01). Live axe is the check.
const notesDir = resolve(dirname(fileURLToPath(import.meta.url)), "..")

describe("Notes contrast tokens (R2-VIS-01)", () => {
  it("puts primary-foreground, not white, on primary fills", () => {
    const offenders = readdirSync(notesDir)
      .filter((name) => name.endsWith(".tsx"))
      .filter((name) => /bg-primary text-white/.test(readFileSync(resolve(notesDir, name), "utf8")))
    expect(offenders).toEqual([])
  })

  it("colours dangerous default buttons with the AA-safe danger text token", () => {
    const css = readFileSync(resolve(notesDir, "../../assets/tailwind-shared.css"), "utf8")
    const rules = css.match(/\.ant-btn-default\.ant-btn-dangerous[^{]*\{[^}]*\}/g) ?? []
    expect(rules.length).toBeGreaterThan(0)
    for (const rule of rules) expect(rule).toContain("color: rgb(var(--color-danger-text))")
  })
})
