import { readdirSync } from "node:fs"
import path from "node:path"
import { getRouteMatcher } from "next/dist/shared/lib/router/utils/route-matcher"
import { getRouteRegex } from "next/dist/shared/lib/router/utils/route-regex"
import { getSortedRoutes } from "next/dist/shared/lib/router/utils/sorted-routes"
import { describe, expect, it } from "vitest"
import { ROUTE_METADATA } from "../../../packages/ui/src/routes/route-metadata"
import { PAGES } from "../../e2e/smoke/page-inventory"

const pageFiles = readdirSync(path.resolve(__dirname, "../../pages"), {
  recursive: true, encoding: "utf8"
}).map((name) => name.split(path.sep).join("/"))
const patterns = getSortedRoutes(pageFiles
  .filter((name) => /\.[jt]sx?$/.test(name) && !name.startsWith("api/"))
  .filter((name) => !/^_(app|document|error)\.[jt]sx?$/.test(name))
  .map((name) => ("/" + name.replace(/\.[jt]sx?$/, "")).replace(/\/index$/, "") || "/"))
const routes = patterns.map((pattern) => ({
  pattern, matches: getRouteMatcher(getRouteRegex(pattern))
}))
const resolvePage = (url: string) => routes.find(({ matches }) => matches(url))?.pattern

describe("shipping Next pages and the effective smoke inventory", () => {
  it("gives every page one concrete smoke sample or a deliberate exclusion", () => {
    const samples = PAGES.map((entry) => entry.path)
    expect(samples.filter((url) => url.includes(":") || url.includes("["))).toEqual([])
    const excluded = ROUTE_METADATA
      .filter((route) => route.availability.includes("web") && route.smoke === "exclude")
      .map((route) => route.path)
    const claims = [...samples, ...excluded].map((url) => ({ url, pattern: resolvePage(url) }))
    expect(claims.filter(({ pattern }) => !pattern)).toEqual([])
    expect(claims.map(({ pattern }) => pattern).sort()).toEqual([...patterns].sort())
  })

  it.each(["/calendar", "/chat/agent"])("keeps %s in active smoke coverage", (route) => {
    const entry = PAGES.find((row) => row.path === route)
    expect(entry).toBeDefined()
    expect(entry?.skip).toBeUndefined()
  })

  it("does not count a static sibling as a dynamic detail sample", () => {
    for (const [sibling, detail] of [
      ["/sources/new", "/sources/[sourceId]"],
      ["/presentation-studio/new", "/presentation-studio/[projectId]"]
    ]) {
      expect(resolvePage(sibling)).toBe(sibling)
      const samples = PAGES.filter((entry) => resolvePage(entry.path) === detail)
      expect(samples).toHaveLength(1)
      expect(samples[0].skip).toBeTruthy()
    }
  })

  it("keeps operator, settings and extension-only policies intact", () => {
    expect(PAGES.find((row) => row.path === "/admin/mlx")?.skip).toMatch(/manual/i)
    expect(PAGES.find((row) => row.path === "/settings/image-generation")).toHaveProperty("path")
    expect(PAGES.find((row) => row.path === "/settings/image-generation")?.skip).toBeUndefined()
    const extensionOnly = ROUTE_METADATA.filter((route) => !route.availability.includes("web"))
    expect(extensionOnly.length).toBeGreaterThan(0)
    expect(PAGES.filter((row) => extensionOnly.some((route) => route.path === row.path))).toEqual([])
  })
})
