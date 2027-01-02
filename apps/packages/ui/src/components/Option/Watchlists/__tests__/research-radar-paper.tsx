import React from "react"
import { fireEvent, screen } from "@testing-library/react"
import { vi } from "vitest"
import { render } from "../shared/__tests__/render-with-watchlists-query"
import { AcademicBriefings, AcademicUpdates } from "../ItemsTab/AcademicPaperCard"
import fixture from "./research-radar-setup"

type Request = { path: string; method: string; body?: unknown; abortSignal?: AbortSignal }
const request = vi.hoisted(() => vi.fn<(req: Request) => Promise<unknown>>())
export { request }
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/services/service-prompts", () => ({
  resolveServicePromptScope: async () => ({ config: { authMode: "multi-user" }, userId: 71 })
}))
vi.mock("react-i18next", async () => {
  const { watchlistsT } = await import("../shared/__tests__/watchlists-test-t")
  return { useTranslation: () => ({ t: watchlistsT }) }
})

export const match = "a".repeat(64)
export const live = "b".repeat(64)
export const frozen = "c".repeat(64)
export const observationPath = (id: string) => `/api/v1/watchlists/academic/matches/${match}/observations/${id}`
export const posts = () => request.mock.calls.map(([req]) => req).filter(r => r.method === "POST")
export const button = (name: string) => screen.getByRole("button", { name })

export async function showPaper(saved: boolean, settings: Record<string, boolean>, aliases?: Record<string, string>) {
  const id = saved ? frozen : live
  const observation = { id, aliases, provider: "openalex", abstract: "Private abstract" }
  const paper = {
    id: match, title: "Maize", first_seen: "2026-12-20", reason: "Private saved search", observation,
    card: { status: "metadata", observation_id: id, claims: [], suggestions: [] }
  }
  request.mockReset().mockImplementation(async ({ path }) => {
    if (path.includes("/monitors?")) return {
      ...fixture.monitors, settings: { ...fixture.monitors.settings, ...settings }
    }
    if (path.endsWith("/briefing")) return {
      id: "brief", watchlist_id: 12, providers: {}, occurrence: { slot: "2026-12-20" }, selected: [paper]
    }
    if (path.includes("/cards?")) return { pending: 0, failed: 0, deferred: 0 }
    if (path.includes("/matches?")) return { items: [paper], pagination: { next_cursor: null } }
    if (path === observationPath(id)) return { id, record: observation }
    if (path.endsWith("/matches/" + match)) return { ...paper, observations: [observation] }
    throw new Error("Unexpected request")
  })
  render(saved ? <AcademicBriefings watchlistId={12} /> : <AcademicUpdates watchlistId={12} />)
  if (!saved) fireEvent.click(await screen.findByRole("button", { name: "Maize" }))
  await screen.findByText(saved ? "Saved at briefing time" : "Live card")
}
