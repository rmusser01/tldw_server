import { existsSync, readFileSync, readdirSync } from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"
import { describe, expect, it } from "vitest"

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..")
const packagesUiRoot = path.resolve(frontendRoot, "../packages/ui/src")
const sharedPublicFonts = path.join(packagesUiRoot, "public/fonts")
const webPublicFonts = path.join(frontendRoot, "public/fonts")
const FONT_FILE = /\.(?:ttf|otf|woff2?)$/

const sharedCss = readFileSync(
  path.join(packagesUiRoot, "assets/tailwind-shared.css"),
  "utf8"
)
// The rules use root-relative URLs, so each shell serves them from its own public directory.
const referencedFonts = [
  ...new Set(
    [...sharedCss.matchAll(/url\(["']?\/fonts\/([^"')]+)["']?\)/g)].map(
      (match) => match[1].replace(/[?#].*$/, "")
    )
  )
].sort()

describe("self-hosted fonts contract", () => {
  it("serves every font the shared stylesheet names from both shells", () => {
    expect(referencedFonts.length).toBeGreaterThan(0)
    for (const font of referencedFonts) {
      expect(existsSync(path.join(sharedPublicFonts, font)), font).toBe(true)
      expect(existsSync(path.join(webPublicFonts, font)), font).toBe(true)
    }
  })

  it("keeps the WebUI's copy of each font byte-identical to the shared package's", () => {
    for (const font of referencedFonts) {
      const shared = readFileSync(path.join(sharedPublicFonts, font))
      const web = readFileSync(path.join(webPublicFonts, font))
      expect(web.equals(shared), font).toBe(true)
    }
  })

  it("ships WOFF2 only", () => {
    const shipped = [...readdirSync(sharedPublicFonts), ...readdirSync(webPublicFonts)]
      .filter((file) => FONT_FILE.test(file))
      .filter((file) => !file.endsWith(".woff2"))

    expect(shipped).toEqual([])
  })

  it("keeps no third copy under the shared package's source", () => {
    expect(existsSync(path.join(packagesUiRoot, "assets/fonts"))).toBe(false)
  })
})
