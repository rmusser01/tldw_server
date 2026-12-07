import { existsSync, readFileSync } from "node:fs"
import { describe, expect, it } from "vitest"

const loadSource = (...candidates: string[]) => {
  const path = candidates.find((candidate) => existsSync(candidate))
  if (!path) {
    throw new Error(`Missing admin watchlists runs page shim: ${candidates.join(" | ")}`)
  }
  return readFileSync(path, "utf8")
}

describe("admin watchlists runs Next.js page shim", () => {
  it("dynamically loads the WatchlistsOversightPage runs route instead of a Coming Soon placeholder", () => {
    const pageSource = loadSource(
      "pages/admin/watchlists-runs.tsx",
      "tldw-frontend/pages/admin/watchlists-runs.tsx",
      "apps/tldw-frontend/pages/admin/watchlists-runs.tsx"
    )
    const routeSource = loadSource(
      "../packages/ui/src/routes/option-admin-watchlists-runs.tsx",
      "packages/ui/src/routes/option-admin-watchlists-runs.tsx",
      "apps/packages/ui/src/routes/option-admin-watchlists-runs.tsx"
    )

    expect(pageSource).toContain("@/routes/option-admin-watchlists-runs")
    expect(pageSource).not.toContain("RoutePlaceholder")
    expect(pageSource).not.toContain("Coming Soon")
    expect(routeSource).toContain("WatchlistsOversightPage")
    expect(routeSource).toContain('initialView="runs"')
    expect(routeSource).not.toContain("Coming Soon")
  })
})
