import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const harness = vi.hoisted(() => ({
  parseTweet: vi.fn(() => "tweet extract"),
  parseTwitterTimeline: vi.fn(() => "timeline extract"),
  defaultExtractContent: vi.fn(() => "generic extract")
}))

const refusedModules = new Set<string>()

const parserMockFactories: Record<string, () => Record<string, unknown>> = {
  "@/parser/twitter": () => ({
    parseTweet: harness.parseTweet,
    parseTwitterTimeline: harness.parseTwitterTimeline
  })
}

// Makes the next import of the parser fail. A module already loaded in this file would come
// from the cache, so the registry is reset first and the factory has to run again.
const refuseToLoad = (module: string) => {
  refusedModules.add(module)
  vi.resetModules()
  vi.doMock(module, () => {
    throw new Error(`${module} was loaded`)
  })
}

vi.mock("@/config/platform", () => ({ isChromiumTarget: true, isFirefoxTarget: false }))
vi.mock("@/parser/google-docs", () => ({ isGoogleDocs: () => false, parseGoogleDocs: vi.fn() }))
vi.mock("@/parser/twitter", () => ({
  parseTweet: harness.parseTweet,
  parseTwitterTimeline: harness.parseTwitterTimeline
}))
vi.mock("@/parser/default", () => ({ defaultExtractContent: harness.defaultExtractContent }))

import { getDataFromCurrentTab } from "@/libs/get-html"

const readActiveTab = async (url: string) => {
  Object.defineProperty(globalThis, "chrome", {
    configurable: true,
    value: {
      tabs: {
        query: (_query: unknown, callback: (tabs: Array<{ id: number }>) => void) =>
          callback([{ id: 1 }])
      },
      scripting: {
        executeScript: async () => [{ result: { url, content: "<html/>", type: "html" } }]
      }
    }
  })
  return await getDataFromCurrentTab()
}

describe("getDataFromCurrentTab parser choice", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  afterEach(() => {
    Reflect.deleteProperty(globalThis, "chrome")
    if (refusedModules.size > 0) {
      vi.resetModules()
      for (const module of refusedModules) {
        const factory = parserMockFactories[module]
        if (factory) vi.doMock(module, factory)
      }
      refusedModules.clear()
    }
  })

  it("extracts the home timeline with the timeline parser", async () => {
    expect(await readActiveTab("https://x.com/home")).toEqual({
      url: "https://x.com/home",
      content: "timeline extract",
      type: "html",
      pdf: []
    })
    expect(harness.parseTwitterTimeline).toHaveBeenCalledWith("<html/>")
  })

  it("extracts a tweet with the tweet parser", async () => {
    expect(await readActiveTab("https://x.com/alice/status/123456")).toEqual({
      url: "https://x.com/alice/status/123456",
      content: "tweet extract",
      type: "html",
      pdf: []
    })
    expect(harness.parseTweet).toHaveBeenCalledWith("<html/>")
  })

  it("uses no specialized parser for an ordinary page", async () => {
    refuseToLoad("@/parser/twitter")
    expect(await readActiveTab("https://example.com/post/1")).toEqual({
      url: "https://example.com/post/1",
      content: "generic extract",
      type: "html",
      pdf: []
    })
  })

  it("does not load the Twitter parser for a twitter.com profile", async () => {
    refuseToLoad("@/parser/twitter")
    expect(await readActiveTab("https://twitter.com/alice")).toEqual({
      url: "https://twitter.com/alice",
      content: "generic extract",
      type: "html",
      pdf: []
    })
  })
})
