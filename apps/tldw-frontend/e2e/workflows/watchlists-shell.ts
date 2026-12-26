import type { Page, Route } from "@playwright/test"

const respond = (route: Route, json: unknown) => route.fulfill({ json })

export const stubWatchlistsShell = async (page: Page) => {
  // Stub only shell discovery. Each suite owns the Watchlists API fixtures.
  await page.route(/^https?:\/\/[^/]+\/(?:api\/v1\/(?:audio\/(?:transcriptions\/)?)?)?health(?:\?.*)?$/, route =>
    respond(route, { status: "ok", auth_mode: "single_user", version: "demo" }))
  await page.route("**/api/v1/watchlists/academic/monitors?*", route =>
    route.fulfill({ status: 404, json: { detail: "research_radar_disabled" } }))
  await page.route("**/openapi.json", route => respond(route, {
    openapi: "3.1.0",
    info: { title: "Watchlists demo", version: "1" },
    paths: { "/api/v1/watchlists": { get: {}, post: {} } }
  }))
  await page.route("**/api/v1/config/docs-info", route => respond(route, { capabilities: {} }))
  await page.route("**/api/v1/ingestion-sources/capabilities", route => respond(route, { sources: [] }))
}
