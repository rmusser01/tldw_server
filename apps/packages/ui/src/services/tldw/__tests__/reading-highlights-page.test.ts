import { beforeEach, describe, expect, it, vi } from "vitest"
import { isServicePromptRequestPath } from "../service-prompt-scope-error"
import { collectionsMethods } from "../domains/collections"

const { request } = vi.hoisted(() => ({ request: vi.fn() }))
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))

const options = {
  signal: new AbortController().signal,
  requestScope: {
    config: { serverUrl: "https://fixture.invalid", authMode: "multi-user" as const },
    userId: 17
  }
}
const row = {
  id: 3,
  item_id: 2,
  item_title: "My article",
  quote: "x",
  color: null,
  state: null,
  created_at: "2026-11-01"
}
const normalized = {
  ...row,
  id: "3",
  item_id: "2",
  color: "yellow",
  state: "active",
  anchor_strategy: "fuzzy_quote"
}
const ownerFields = {
  abortSignal: options.signal,
  servicePromptConfig: { ...options.requestScope.config, expectedUserId: 17 },
  headers: { "X-TLDW-Expected-User-ID": "17" }
}
beforeEach(() => request.mockReset())

describe("reading highlight transports", () => {
  it("accepts the four owner-scoped reading operations through the browser transport", () => {
    for (const [path, method] of [
      ["/api/v1/reading/highlights?page=2&size=20", "GET"],
      ["/api/v1/reading/items?page=1&size=200", "GET"],
      ["/api/v1/reading/items/12/highlights", "GET"],
      ["/api/v1/reading/highlights/17", "DELETE"]
    ])
      expect(isServicePromptRequestPath(path, method)).toBe(true)
    expect(isServicePromptRequestPath("/api/v1/reading/highlights", "DELETE")).toBe(false)
    expect(isServicePromptRequestPath("/api/v1/reading/items/12/highlights", "POST")).toBe(false)
    expect(isServicePromptRequestPath("/api/v1/reading/highlights/17/other", "DELETE")).toBe(false)
  })
  it("encodes a literal filter, forwards the owner and signal, and normalizes the page", async () => {
    request.mockResolvedValue({ items: [row], page: 2, size: 20, total: 21 })
    const result = await collectionsMethods.listHighlightsPage(
      { page: 2, size: 20, q: "100%_ + café", color: "yellow" },
      options
    )
    expect(request).toHaveBeenCalledWith({
      ...ownerFields,
      path: "/api/v1/reading/highlights?page=2&size=20&q=100%25_+%2B+caf%C3%A9&color=yellow",
      method: "GET"
    })
    expect(result).toEqual({ items: [normalized], page: 2, size: 20, total: 21 })
  })
  it("preserves article response normalization and scopes every compatibility and delete request", async () => {
    request
      .mockResolvedValueOnce([row])
      .mockResolvedValueOnce({ items: [], total: 0 })
      .mockResolvedValueOnce(undefined)
    expect(await collectionsMethods.getHighlights("a/b", options)).toEqual([normalized])
    await collectionsMethods.getReadingList({ page: 1, size: 200 }, options)
    await collectionsMethods.deleteHighlight("3", options)
    expect(request.mock.calls.map(([args]) => args)).toEqual([
      { ...ownerFields, path: "/api/v1/reading/items/a%2Fb/highlights", method: "GET" },
      { ...ownerFields, path: "/api/v1/reading/items?page=1&size=200", method: "GET" },
      { ...ownerFields, path: "/api/v1/reading/highlights/3", method: "DELETE" }
    ])
  })
})
