import { beforeEach, describe, expect, it, vi } from "vitest"
import { createDefaultPipelineWizardDraft } from "../pipeline-wizard-state"
import {
  parseSourceUrls,
  syncPipelineWizardSources,
  testPipelineWizardSources,
  toPipelineWizardSourcePayloads
} from "../pipeline-wizard-sources"

const api = vi.hoisted(() => ({
  testWatchlistSourceDraft: vi.fn(),
  deleteWatchlistSource: vi.fn()
}))
vi.mock("@/services/watchlists", () => api)

const newDraft = (sourceUrl: string, sourceName = "") => ({
  ...createDefaultPipelineWizardDraft(),
  sourceMode: "new" as const,
  sourceName,
  sourceUrl
})

describe("parseSourceUrls", () => {
  it("reads one URL per line, adds a missing scheme and drops repeats", () => {
    expect(parseSourceUrls(" theverge.com/rss \nhttps://example.com/feed.xml\n\nhttps://theverge.com/rss")).toEqual({
      urls: ["https://theverge.com/rss", "https://example.com/feed.xml"],
      invalid: []
    })
  })

  it("accepts URLs separated by spaces or commas", () => {
    expect(parseSourceUrls("https://a.example/x, https://b.example/y https://c.example").urls).toHaveLength(3)
  })

  it.each(["not-a-host", "ftp://example.com", "javascript:alert(1)", "https://"])("rejects %s", (value) => {
    expect(parseSourceUrls(value)).toEqual({ urls: [], invalid: [value] })
  })

  it("is empty for blank text", () => {
    expect(parseSourceUrls(" \n ")).toEqual({ urls: [], invalid: [] })
  })
})

describe("toPipelineWizardSourcePayloads", () => {
  it("uses the given name for a single source", () => {
    expect(toPipelineWizardSourcePayloads(newDraft("example.com/feed", " My feed "), 42)).toEqual([
      { name: "My feed", url: "https://example.com/feed", source_type: "rss", active: true, watchlist_id: 42 }
    ])
  })

  it("names several sources after their sites, keeping names distinct", () => {
    const payloads = toPipelineWizardSourcePayloads(
      newDraft("https://www.example.com/a\nhttps://example.com/b\nhttps://news.example.org", "Ignored"),
      null
    )
    expect(payloads.map((payload) => payload.name)).toEqual(["example.com", "example.com 2", "news.example.org"])
    expect(payloads[0]).not.toHaveProperty("watchlist_id")
  })

  it("has nothing to create for existing sources", () => {
    expect(toPipelineWizardSourcePayloads({ ...newDraft("https://a.example"), sourceMode: "existing" }, 1)).toEqual([])
  })
})

describe("testPipelineWizardSources", () => {
  beforeEach(() => vi.resetAllMocks())

  it("reports each source on its own, so one failure does not hide the rest", async () => {
    const ok = { total: 2, ingestable: 2, filtered: 0, items: [] }
    api.testWatchlistSourceDraft.mockImplementation(({ url }: { url: string }) =>
      url.includes("bad") ? Promise.reject(new Error("Timed out")) : Promise.resolve(ok)
    )

    const result = await testPipelineWizardSources(newDraft("good.example\nbad.example"), [])

    expect(result.sourceTests).toEqual([
      { name: "good.example", url: "https://good.example", result: ok },
      { name: "bad.example", url: "https://bad.example", error: "Timed out" }
    ])
  })

  it("tests the chosen existing sources", async () => {
    api.testWatchlistSourceDraft.mockResolvedValue({ total: 0, ingestable: 0, filtered: 0, items: [] })
    const sources = [
      { id: 1, name: "A", url: "https://a.example", source_type: "rss" as const },
      { id: 2, name: "B", url: "https://b.example", source_type: "site" as const }
    ]
    await testPipelineWizardSources({ ...newDraft(""), sourceMode: "existing", sourceIds: [2] }, sources)

    expect(api.testWatchlistSourceDraft.mock.calls).toEqual([
      [{ url: "https://b.example", source_type: "site" }, { limit: 6 }]
    ])
  })
})

describe("syncPipelineWizardSources", () => {
  const create = vi.fn()
  const update = vi.fn()
  beforeEach(() => {
    vi.resetAllMocks()
    create.mockImplementation(async (payloads: unknown[]) => payloads.map((_payload, index) => 100 + index))
  })
  const sync = (draft: ReturnType<typeof newDraft>, binding: Parameters<typeof syncPipelineWizardSources>[0]["binding"]) =>
    syncPipelineWizardSources({ draft, watchlistId: 9, sessionKey: "s", binding, create, update })

  it("creates every new source once", async () => {
    const binding = await sync(newDraft("a.example\nb.example"), null)
    expect(binding.ids).toEqual([100, 101])
    expect(binding.createdByWizard).toBe(true)

    expect((await sync(newDraft("a.example\nb.example"), binding)).ids).toEqual([100, 101])
    expect(create).toHaveBeenCalledTimes(1)
  })

  it("reuses sources saved before a rejection and removes those dropped on retry", async () => {
    const savePartial = vi.fn()
    create.mockImplementationOnce(async (
      _payloads: unknown[],
      recordCreated: (index: number, id: number) => void
    ) => {
      recordCreated(1, 101)
      recordCreated(2, 102)
      throw new Error("A webpage cannot be saved as RSS")
    })
    await expect(syncPipelineWizardSources({
      draft: newDraft("bad.example\nb.example\nc.example"),
      watchlistId: 9,
      sessionKey: "s",
      binding: null,
      create,
      update,
      savePartial
    })).rejects.toThrow("A webpage cannot be saved as RSS")
    const partial = savePartial.mock.calls[0]?.[0]
    expect(partial?.ids).toEqual([101, 102])

    const binding = await sync(newDraft("c.example\nfixed.example"), partial)
    expect(create.mock.calls[1][0]).toMatchObject([{ url: "https://fixed.example" }])
    expect(binding.ids).toEqual([102, 100])
    expect(api.deleteWatchlistSource.mock.calls).toEqual([[101]])
  })

  it("updates, adds and removes the sources it created as the list changes", async () => {
    const binding = await sync(newDraft("a.example\nb.example"), null)

    const more = await sync(newDraft("a.example\nc.example\nd.example"), binding)
    expect(update.mock.calls.map(([id, payload]) => [id, payload.url])).toEqual([
      [100, "https://a.example"],
      [101, "https://c.example"]
    ])
    expect(update.mock.calls[0][1]).not.toHaveProperty("watchlist_id")
    expect(more.ids).toEqual([100, 101, 100])

    const fewer = await sync(newDraft("a.example"), binding)
    expect(api.deleteWatchlistSource).toHaveBeenCalledWith(101)
    expect(fewer.ids).toEqual([100])
  })

  it("never edits sources it did not create", async () => {
    const binding = await sync({ ...newDraft(""), sourceMode: "existing", sourceIds: [12] }, null)
    expect(binding).toMatchObject({ ids: [12], createdByWizard: false })

    await sync(newDraft("a.example"), binding)
    expect(update).not.toHaveBeenCalled()
    expect(create).toHaveBeenCalledTimes(1)
  })
})
