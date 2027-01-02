import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const harness = vi.hoisted(() => ({
  parseWikipedia: vi.fn(() => "wikipedia extract"),
  parseAmazonWebsite: vi.fn(() => "amazon extract"),
  parseTweetProfile: vi.fn(() => "profile extract"),
  parseTwitterTimeline: vi.fn(() => "timeline extract"),
  defaultExtractContent: vi.fn(() => "generic extract")
}))

const refusedModules = new Set<string>()

const parserMockFactories: Record<string, () => Record<string, unknown>> = {
  "@/parser/wiki": () => ({ parseWikipedia: harness.parseWikipedia }),
  "@/parser/amazon": () => ({ parseAmazonWebsite: harness.parseAmazonWebsite }),
  "@/parser/twitter": () => ({
    parseTweetProfile: harness.parseTweetProfile,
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

vi.mock("@/parser/wiki", () => ({ parseWikipedia: harness.parseWikipedia }))
vi.mock("@/parser/amazon", () => ({ parseAmazonWebsite: harness.parseAmazonWebsite }))
vi.mock("@/parser/twitter", () => ({
  parseTweetProfile: harness.parseTweetProfile,
  parseTwitterTimeline: harness.parseTwitterTimeline
}))
vi.mock("@/parser/default", () => ({ defaultExtractContent: harness.defaultExtractContent }))
vi.mock("@/services/kb", () => ({ getMaxContextSize: async () => 1_000_000 }))

import { getTabContents } from "@/libs/get-tab-contents"

const readTab = async (url: string) => {
  vi.stubGlobal("browser", {
    scripting: {
      executeScript: async () => [{ result: { html: "<html/>", title: "Page", url, isPDF: false } }]
    }
  })
  return await getTabContents([{ tabId: 7, title: "Page", url } as never])
}

describe("getTabContents parser choice", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    if (refusedModules.size > 0) {
      vi.resetModules()
      for (const module of refusedModules) {
        const factory = parserMockFactories[module]
        if (factory) vi.doMock(module, factory)
      }
      refusedModules.clear()
    }
  })

  it("extracts a Wikipedia article with the Wikipedia parser", async () => {
    expect(await readTab("https://en.wikipedia.org/wiki/Recursion")).toBe(
      "# Page (en.wikipedia.org) \n\nwikipedia extract"
    )
    expect(harness.parseWikipedia).toHaveBeenCalledWith("<html/>")
    expect(harness.defaultExtractContent).not.toHaveBeenCalled()
  })

  it("extracts an Amazon product page with the Amazon parser", async () => {
    expect(await readTab("https://www.amazon.co.uk/dp/B000")).toBe(
      "# Page (www.amazon.co.uk) \n\namazon extract"
    )
    expect(harness.parseAmazonWebsite).toHaveBeenCalledWith("<html/>")
  })

  it("extracts an x.com profile with the profile parser", async () => {
    expect(await readTab("https://x.com/alice")).toBe("# Page (x.com) \n\nprofile extract")
    expect(harness.parseTweetProfile).toHaveBeenCalledWith("<html/>")
  })

  // The profile check matches every x.com path and is asked first, so the home timeline and
  // even a tweet go to the profile parser.
  it("extracts the x.com home timeline with the profile parser", async () => {
    expect(await readTab("https://x.com/home")).toBe("# Page (x.com) \n\nprofile extract")
    expect(harness.parseTwitterTimeline).not.toHaveBeenCalled()
  })

  it("extracts an x.com tweet with the profile parser", async () => {
    expect(await readTab("https://x.com/alice/status/123456")).toBe(
      "# Page (x.com) \n\nprofile extract"
    )
    expect(harness.parseTwitterTimeline).not.toHaveBeenCalled()
  })

  it("extracts the twitter.com home timeline with the timeline parser", async () => {
    expect(await readTab("https://twitter.com/home")).toBe("# Page (twitter.com) \n\ntimeline extract")
    expect(harness.parseTwitterTimeline).toHaveBeenCalledWith("<html/>")
  })

  it("uses no specialized parser for an ordinary page", async () => {
    for (const name of ["wiki", "amazon", "twitter"]) refuseToLoad(`@/parser/${name}`)
    expect(await readTab("https://example.com/post/1")).toBe(
      "# Page (example.com) \n\ngeneric extract"
    )
    expect(harness.defaultExtractContent).toHaveBeenCalledWith("<html/>")
  })

  it("does not load the Twitter parser for a twitter.com profile", async () => {
    refuseToLoad("@/parser/twitter")
    expect(await readTab("https://twitter.com/alice")).toBe(
      "# Page (twitter.com) \n\ngeneric extract"
    )
    expect(harness.defaultExtractContent).toHaveBeenCalledWith("<html/>")
  })
})
