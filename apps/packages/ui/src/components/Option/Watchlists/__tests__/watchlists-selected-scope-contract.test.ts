import { readFileSync } from "node:fs"
import { join } from "node:path"
import { describe, expect, it } from "vitest"

const watchlistsRoot = join(process.cwd(), "src/components/Option/Watchlists")

const readWatchlistsFile = (relativePath: string): string =>
  readFileSync(join(watchlistsRoot, relativePath), "utf8")

describe("Watchlists selected container scoping contract", () => {
  it.each([
    ["OverviewTab/OverviewTab.tsx", "fetchWatchlistsOverviewData"],
    ["SourcesTab/SourcesTab.tsx", "fetchWatchlistSources"],
    ["JobsTab/JobsTab.tsx", "fetchWatchlistJobs"],
    ["RunsTab/RunsTab.tsx", "fetchWatchlistRuns"],
    ["ItemsTab/ItemsTab.tsx", "fetchScrapedItems"],
    ["OutputsTab/OutputsTab.tsx", "fetchWatchlistOutputs"]
  ])("%s threads selectedWatchlistId into its primary fetch path", (relativePath, fetchName) => {
    const source = readWatchlistsFile(relativePath)

    expect(source).toContain("selectedWatchlistId")
    expect(source).toContain(fetchName)
    expect(source).toContain("watchlist_id: selectedWatchlistId ?? undefined")
  })

  it.each(["WatchlistsPlaygroundPage.tsx", "shared/WatchlistsHealthBar.tsx"])(
    "%s reads health for the selected Watchlist, never all of them",
    (relativePath) => {
      const source = readWatchlistsFile(relativePath)

      expect(source).not.toContain("fetchWatchlistsOverviewData({}, signal)")
    }
  )

  it("creation forms attach newly created feeds and monitors to the selected Watchlist", () => {
    const sourcesTab = readWatchlistsFile("SourcesTab/SourcesTab.tsx")
    const jobForm = readWatchlistsFile("JobsTab/JobFormModal.tsx")
    const briefingContract = readWatchlistsFile("shared/briefing-contract.ts")

    expect(sourcesTab).toContain("createWatchlistSource({")
    expect(sourcesTab).toContain("watchlist_id: selectedWatchlistId ?? undefined")
    expect(jobForm).toContain("watchlistId?: number | null")
    expect(jobForm).toMatch(/toCanonicalWatchlistJobPayload\(\{[\s\S]*?\bwatchlistId\s*\}\)/)
    expect(briefingContract).toContain("watchlist_id: Math.floor(watchlistId)")
  })

  it("contains child tab width inside the Watchlists page shell for constrained viewports", () => {
    const page = readWatchlistsFile("WatchlistsPlaygroundPage.tsx")

    expect(page).toContain('data-testid="watchlists-tab-content-shell"')
    expect(page).toContain("min-w-0 max-w-full")
    // w-screen ignores the app sidebar and made the whole page scroll sideways.
    expect(page).not.toContain("w-screen")
  })
})
