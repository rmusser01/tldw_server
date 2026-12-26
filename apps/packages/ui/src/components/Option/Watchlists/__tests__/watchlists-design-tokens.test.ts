import { readdirSync, readFileSync } from "node:fs"
import path from "node:path"
import { describe, expect, it } from "vitest"

const collectSourceFiles = (dir: string): string[] =>
  readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) return entry.name === "__tests__" ? [] : collectSourceFiles(full)
    return /\.tsx?$/.test(entry.name) ? [full] : []
  })

const WATCHLISTS_DIR = path.join(process.cwd(), "src/components/Option/Watchlists")

describe("Watchlists design token & dark-mode contrast hygiene", () => {
  it("uses only defined Tailwind semantic tokens (no bg-surface-hover, bg-background, or text-warning)", () => {
    const violations: string[] = []
    const forbidden = /\b(?:(?:hover|focus|dark|sm|md|lg|xl):)*(?:bg-surface-hover(?:\/\d+)?|bg-background(?:\/\d+)?|text-warning(?:\/\d+)?)\b/g

    for (const file of collectSourceFiles(WATCHLISTS_DIR)) {
      const lines = readFileSync(file, "utf8").split("\n")
      lines.forEach((line, idx) => {
        const matches = line.match(forbidden)
        if (matches) {
          violations.push(`${path.relative(process.cwd(), file)}:${idx + 1} (${matches.join(", ")})`)
        }
      })
    }

    expect(violations).toEqual([])
  })

  it("avoids low-contrast text-white on light-in-dark semantic fills (bg-primary, bg-danger, bg-warn)", () => {
    const violations: string[] = []
    const lowContrast = /\bbg-(?:primary|danger|warn)\b[^\n"']*?\btext-white\b|\btext-white\b[^\n"']*?\bbg-(?:primary|danger|warn)\b/

    for (const file of collectSourceFiles(WATCHLISTS_DIR)) {
      const lines = readFileSync(file, "utf8").split("\n")
      lines.forEach((line, idx) => {
        if (lowContrast.test(line)) {
          violations.push(`${path.relative(process.cwd(), file)}:${idx + 1}`)
        }
      })
    }

    expect(violations).toEqual([])
  })

  it("uses useAntdMessage instead of static antd message imports", () => {
    const violations: string[] = []
    const staticMessageImport = /import\s*\{[^}]*\bmessage\b[^}]*\}\s*from\s*["']antd["']/s

    for (const file of collectSourceFiles(WATCHLISTS_DIR)) {
      const text = readFileSync(file, "utf8")
      if (staticMessageImport.test(text)) {
        violations.push(path.relative(process.cwd(), file))
      }
    }

    expect(violations).toEqual([])
  })
})
