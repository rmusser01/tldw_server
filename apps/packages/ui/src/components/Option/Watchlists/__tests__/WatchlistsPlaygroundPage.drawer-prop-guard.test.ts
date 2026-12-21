import { readFileSync } from "node:fs"
import { fileURLToPath } from "node:url"
import path from "node:path"
import { describe, expect, it } from "vitest"

const testDir = path.dirname(fileURLToPath(import.meta.url))
const watchlistsDir = path.resolve(testDir, "..")
const sourcePath = path.resolve(watchlistsDir, "WatchlistsPlaygroundPage.tsx")

const watchlistsDrawerFiles = [
  "WatchlistsPlaygroundPage.tsx",
  "JobsTab/JobFormModal.tsx",
  "AlertsTab/AlertRuleDrawer.tsx",
  "SourcesTab/SourceSeenDrawer.tsx",
  "OutputsTab/ReportBuilderDrawer.tsx",
  "OutputsTab/OutputPreviewDrawer.tsx",
  "RunsTab/RunDetailDrawer.tsx",
  "DiscoveryChat/WatchlistsDiscoveryChatDrawer.tsx",
  "shared/WatchlistsMobileNavigation.tsx",
  "ItemsTab/ItemsTab.tsx"
]

const extractDrawerOpeningTags = (source: string): string[] => {
  const tags: string[] = []
  let idx = 0
  while ((idx = source.indexOf("<Drawer", idx)) !== -1) {
    let braceDepth = 0
    let pos = idx + "<Drawer".length
    while (pos < source.length) {
      const ch = source[pos]
      if (ch === "{") braceDepth += 1
      else if (ch === "}") braceDepth = Math.max(0, braceDepth - 1)
      else if (ch === ">" && braceDepth === 0) {
        tags.push(source.slice(idx, pos + 1))
        pos += 1
        break
      }
      pos += 1
    }
    idx = pos
  }
  return tags
}

describe("WatchlistsPlaygroundPage drawer prop guard", () => {
  it("uses Drawer size instead of the deprecated width prop", () => {
    const source = readFileSync(sourcePath, "utf8")
    const drawerMarkup = source.match(/<Drawer[\s\S]*?<\/Drawer>/)?.[0]

    expect(drawerMarkup).toContain("size={isConstrained ? \"100%\" : 520}")
    expect(drawerMarkup).not.toContain("width=")
  })

  it("ensures no Watchlists Drawer uses the deprecated AntD v6 width prop", () => {
    for (const relPath of watchlistsDrawerFiles) {
      const fullPath = path.resolve(watchlistsDir, relPath)
      const source = readFileSync(fullPath, "utf8")
      const openingTags = extractDrawerOpeningTags(source)

      expect(openingTags.length, `expected <Drawer> in ${relPath}`).toBeGreaterThan(0)
      for (const tag of openingTags) {
        expect(tag, `${relPath} should use size instead of deprecated width prop`).not.toMatch(
          /\swidth\s*=/
        )
      }
    }
  })
})
