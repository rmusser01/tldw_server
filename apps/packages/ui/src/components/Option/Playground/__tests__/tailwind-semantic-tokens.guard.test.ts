import { readdirSync, readFileSync, statSync } from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"
import { describe, expect, it } from "vitest"

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const uiSrcRoot = path.resolve(__dirname, "../../../..")
const tailwindSharedCssPath = path.join(uiSrcRoot, "assets/tailwind-shared.css")

const CHAT_SCAN_TARGETS = [
  "components/Option/Playground",
  "components/Layouts",
  "components/Common/ChatSidebar",
  "components/Common/Playground",
  "components/Sidepanel/Chat/ArtifactsPanel.tsx",
]

const UNDEFINED_TOKEN_REGEX =
  /\b(?:hover:|focus:|focus-visible:|active:|dark:|group-hover:|sm:|md:|lg:|xl:)*(?:bg|text|border|ring|from|to|via)-(?:destructive|warning|error|info|background|surface-hover|surface3)(?:\/\d+)?\b/g

const PRIMARY_WHITE_REGEX =
  /(?:\bbg-primary\b[^"'`\n]*\btext-white\b|\btext-white\b[^"'`\n]*\bbg-primary\b)/g

function collectSourceFiles(targetPath: string): string[] {
  const stat = statSync(targetPath)
  if (stat.isFile()) return [targetPath]
  const results: string[] = []
  for (const entry of readdirSync(targetPath, { withFileTypes: true })) {
    if (entry.name === "__tests__" || entry.name === "node_modules") continue
    const fullPath = path.join(targetPath, entry.name)
    if (entry.isDirectory()) {
      results.push(...collectSourceFiles(fullPath))
    } else if (
      entry.isFile() &&
      /\.(ts|tsx)$/.test(entry.name) &&
      !/\.test\.(ts|tsx)$/.test(entry.name)
    ) {
      results.push(fullPath)
    }
  }
  return results
}

describe("Chat semantic Tailwind tokens & AntD v6 dark bridge guard (Horizon 0B)", () => {
  const chatFiles = CHAT_SCAN_TARGETS.flatMap((rel) =>
    collectSourceFiles(path.join(uiSrcRoot, rel))
  )

  it("uses only semantic palette tokens defined in tailwind.config.js across /chat surfaces", () => {
    const violations: string[] = []
    for (const filePath of chatFiles) {
      const content = readFileSync(filePath, "utf8")
      const lines = content.split(/\r?\n/)
      lines.forEach((line, index) => {
        const matches = line.match(UNDEFINED_TOKEN_REGEX)
        if (matches) {
          violations.push(
            `${path.relative(uiSrcRoot, filePath)}:${index + 1}: ${matches.join(", ")}`
          )
        }
      })
    }
    expect(violations).toEqual([])
  })

  it("pairs bg-primary with text-primary-foreground instead of text-white on /chat surfaces", () => {
    const violations: string[] = []
    for (const filePath of chatFiles) {
      const content = readFileSync(filePath, "utf8")
      const lines = content.split(/\r?\n/)
      lines.forEach((line, index) => {
        if (PRIMARY_WHITE_REGEX.test(line)) {
          violations.push(`${path.relative(uiSrcRoot, filePath)}:${index + 1}: ${line.trim()}`)
        }
        PRIMARY_WHITE_REGEX.lastIndex = 0
      })
    }
    expect(violations).toEqual([])
  })

  it("bridges AntD v6 Select dropdowns, modals, InputNumber, color-scheme, and valid rgb() warn syntax in tailwind-shared.css", () => {
    const css = readFileSync(tailwindSharedCssPath, "utf8")
    expect(css).toContain("color-scheme: light;")
    expect(css).toContain("color-scheme: dark;")
    expect(css).toContain(".ant-select-dropdown")
    expect(css).toContain(".ant-select-item-option")
    expect(css).toContain(".ant-select-input")
    expect(css).toContain(".ant-select:not(.ant-select-borderless)")
    expect(css).toContain(".ant-modal-confirm-title")
    expect(css).toContain(".ant-input-number-actions")
    expect(css).not.toMatch(/rgba\(var\(--color-/)
  })
})
