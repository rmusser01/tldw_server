import { readdirSync, readFileSync, statSync } from "node:fs"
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

const collectWatchlistsSourceFiles = (dir: string, acc: string[] = []): string[] => {
  for (const entry of readdirSync(dir)) {
    if (entry === "__tests__") continue
    const fullPath = path.join(dir, entry)
    const stat = statSync(fullPath)
    if (stat.isDirectory()) {
      collectWatchlistsSourceFiles(fullPath, acc)
    } else if (entry.endsWith(".tsx") || entry.endsWith(".ts")) {
      if (!entry.endsWith(".test.ts") && !entry.endsWith(".test.tsx")) {
        acc.push(fullPath)
      }
    }
  }
  return acc
}

const extractOpeningTags = (source: string, tagName: string): string[] => {
  const tags: string[] = []
  const needle = `<${tagName}`
  let idx = 0
  while ((idx = source.indexOf(needle, idx)) !== -1) {
    const nextChar = source[idx + needle.length]
    if (nextChar && !/[\s/>]/.test(nextChar)) {
      idx += needle.length
      continue
    }
    let braceDepth = 0
    let pos = idx + needle.length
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

const extractConfirmCallConfigs = (source: string): string[] => {
  const calls: string[] = []
  const re = /\.confirm\(\s*\{/g
  let match: RegExpExecArray | null
  while ((match = re.exec(source)) !== null) {
    let braceDepth = 1
    let pos = match.index + match[0].length
    while (pos < source.length && braceDepth > 0) {
      const ch = source[pos]
      if (ch === "{") braceDepth += 1
      else if (ch === "}") braceDepth -= 1
      pos += 1
    }
    calls.push(source.slice(match.index, pos))
  }
  return calls
}

describe("WatchlistsPlaygroundPage drawer prop guard", () => {
  it("uses Drawer size instead of the deprecated width prop", () => {
    const source = readFileSync(sourcePath, "utf8")
    const drawerMarkup = source.match(/<Drawer[\s\S]*?<\/Drawer>/)?.[0]

    expect(drawerMarkup).toContain("size={isConstrained ? \"100%\" : 520}")
    expect(drawerMarkup).not.toContain("width=")
  })

  it("ensures no Watchlists Drawer uses the deprecated AntD v6 width prop and all carry watchlists-portal", () => {
    for (const relPath of watchlistsDrawerFiles) {
      const fullPath = path.resolve(watchlistsDir, relPath)
      const source = readFileSync(fullPath, "utf8")
      const openingTags = extractOpeningTags(source, "Drawer")

      expect(openingTags.length, `expected <Drawer> in ${relPath}`).toBeGreaterThan(0)
      for (const tag of openingTags) {
        expect(tag, `${relPath} should use size instead of deprecated width prop`).not.toMatch(
          /\swidth\s*=/
        )
        expect(tag, `${relPath} should attach watchlists-portal rootClassName for coarse-pointer touch targets`).toContain(
          'rootClassName="watchlists-portal"'
        )
      }
    }
  })

  it("ensures every Watchlists Modal and modal.confirm carries watchlists-portal rootClassName and no static Modal.confirm remains", () => {
    const files = collectWatchlistsSourceFiles(watchlistsDir)
    let modalTagCount = 0
    let confirmCallCount = 0

    for (const fullPath of files) {
      const relPath = path.relative(watchlistsDir, fullPath)
      const source = readFileSync(fullPath, "utf8")

      expect(source, `${relPath} should use useAntdModal() instead of static Modal.confirm`).not.toMatch(
        /\bModal\.confirm\s*\(/
      )

      for (const tag of extractOpeningTags(source, "Modal")) {
        modalTagCount += 1
        expect(tag, `${relPath} <Modal> should attach rootClassName="watchlists-portal"`).toContain(
          'rootClassName="watchlists-portal"'
        )
      }

      for (const call of extractConfirmCallConfigs(source)) {
        confirmCallCount += 1
        expect(call, `${relPath} confirm() should attach rootClassName: "watchlists-portal"`).toMatch(
          /rootClassName\s*:\s*["']watchlists-portal["']/
        )
      }
    }

    expect(modalTagCount).toBeGreaterThan(0)
    expect(confirmCallCount).toBeGreaterThan(0)
  })
})
