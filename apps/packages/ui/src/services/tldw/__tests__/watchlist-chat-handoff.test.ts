import { beforeEach, describe, expect, it, vi } from "vitest"

const settingsMocks = vi.hoisted(() => ({
  setSetting: vi.fn()
}))

vi.mock("@/services/settings", () => ({
  setSetting: (...args: unknown[]) => settingsMocks.setSetting(...args)
}))

import {
  buildWatchlistChatHint,
  dispatchWatchlistChatHandoff,
  getWatchlistChatMediaIds,
  getWatchlistChatTotalChars,
  normalizeWatchlistChatHandoffPayload,
  sanitizeWatchlistReturnPath,
  stripHtmlForChatContext,
  WATCHLIST_CHAT_CONTENT_WARN_THRESHOLD,
  type WatchlistChatArticle,
  type WatchlistChatHandoffPayload
} from "../watchlist-chat-handoff"

describe("normalizeWatchlistChatHandoffPayload", () => {
  it("returns undefined for null", () => {
    expect(normalizeWatchlistChatHandoffPayload(null)).toBeUndefined()
  })

  it("returns undefined for non-object", () => {
    expect(normalizeWatchlistChatHandoffPayload("string")).toBeUndefined()
  })

  it("returns undefined for empty articles array", () => {
    expect(normalizeWatchlistChatHandoffPayload({ articles: [] })).toBeUndefined()
  })

  it("normalizes a single-article payload", () => {
    const input = {
      articles: [{ title: " My Title ", content: "Body text" }]
    }
    const result = normalizeWatchlistChatHandoffPayload(input)
    expect(result).toEqual({
      articles: [{ title: "My Title", content: "Body text" }]
    })
  })

  it("filters out articles with no content and no title", () => {
    const input = {
      articles: [
        { title: "Good", content: "Has content" },
        { content: "  " } // empty after trim
      ]
    }
    const result = normalizeWatchlistChatHandoffPayload(input)
    if (!result || !("articles" in result)) {
      throw new Error("Expected articles handoff payload")
    }
    expect(result.articles).toHaveLength(1)
    expect(result.articles[0].title).toBe("Good")
  })

  it("keeps articles that have title but no content", () => {
    const input = {
      articles: [{ title: "Title Only", url: "https://example.com" }]
    }
    const result = normalizeWatchlistChatHandoffPayload(input)
    if (!result || !("articles" in result)) {
      throw new Error("Expected articles handoff payload")
    }
    expect(result.articles).toHaveLength(1)
  })

  it("preserves sourceType and mediaId fields", () => {
    const input = {
      articles: [{ title: "X", sourceType: "item", mediaId: 42 }]
    }
    const result = normalizeWatchlistChatHandoffPayload(input)
    if (!result || !("articles" in result)) {
      throw new Error("Expected articles handoff payload")
    }
    expect(result.articles[0].sourceType).toBe("item")
    expect(result.articles[0].mediaId).toBe(42)
  })

  it("normalizes a discovery handoff payload with trimmed fields and deduplicated http(s) URLs", () => {
    const result = normalizeWatchlistChatHandoffPayload({
      kind: "discovery",
      customPrompt: "  Track AI safety blogs  ",
      sessionTitle: "  Safety Discovery  ",
      watchlistName: "  AI Safety  ",
      verifiedUrls: [
        " https://example.com/feed.xml ",
        "http://blog.example.org/rss",
        "https://example.com/feed.xml",
        "javascript:alert(1)",
        "ftp://files.example.com/feed",
        "not-a-url",
        "   ",
        123
      ]
    })

    expect(result).toEqual({
      kind: "discovery",
      customPrompt: "Track AI safety blogs",
      sessionTitle: "Safety Discovery",
      watchlistName: "AI Safety",
      verifiedUrls: [
        "https://example.com/feed.xml",
        "http://blog.example.org/rss"
      ]
    })
  })

  it("returns undefined for discovery payload with blank or missing customPrompt", () => {
    expect(
      normalizeWatchlistChatHandoffPayload({
        kind: "discovery",
        customPrompt: "   ",
        verifiedUrls: ["https://example.com/feed.xml"]
      })
    ).toBeUndefined()
    expect(
      normalizeWatchlistChatHandoffPayload({
        kind: "discovery"
      })
    ).toBeUndefined()
  })

  it("omits empty optional discovery fields and empty/invalid verifiedUrls", () => {
    const result = normalizeWatchlistChatHandoffPayload({
      kind: "discovery",
      customPrompt: "Discover sources",
      sessionTitle: "   ",
      watchlistName: "",
      verifiedUrls: ["ftp://example.com", "invalid"]
    })

    expect(result).toEqual({
      kind: "discovery",
      customPrompt: "Discover sources"
    })
  })
})

describe("buildWatchlistChatHint", () => {
  it("builds hint for single article with content", () => {
    const payload: WatchlistChatHandoffPayload = {
      articles: [
        { title: "My Article", content: "Article body here", sourceType: "item" }
      ]
    }
    const hint = buildWatchlistChatHint(payload)
    expect(hint).toContain("I'd like to discuss this article:")
    expect(hint).toContain('--- "My Article" ---')
    expect(hint).toContain("Article body here")
  })

  it("builds hint for multiple articles", () => {
    const payload: WatchlistChatHandoffPayload = {
      articles: [
        { title: "First", content: "Body 1", sourceType: "item" },
        { title: "Second", content: "Body 2", sourceType: "item" }
      ]
    }
    const hint = buildWatchlistChatHint(payload)
    expect(hint).toContain("I'd like to discuss these articles:")
    expect(hint).toContain('--- Article 1: "First" ---')
    expect(hint).toContain('--- Article 2: "Second" ---')
  })

  it("includes URL when available", () => {
    const payload: WatchlistChatHandoffPayload = {
      articles: [
        { title: "With URL", url: "https://example.com", content: "Body", sourceType: "item" }
      ]
    }
    const hint = buildWatchlistChatHint(payload)
    expect(hint).toContain("URL: https://example.com")
  })

  it("handles article with no content — uses title and url fallback", () => {
    const payload: WatchlistChatHandoffPayload = {
      articles: [
        { title: "No Content", url: "https://example.com", sourceType: "item" }
      ]
    }
    const hint = buildWatchlistChatHint(payload)
    expect(hint).toContain("No Content")
    expect(hint).toContain("https://example.com")
    expect(hint).toContain("Full content not available")
  })

  it("returns empty string for empty articles", () => {
    expect(buildWatchlistChatHint({ articles: [] })).toBe("")
  })

  it("builds hint for discovery payload with header and deduplicated verifiedUrls", () => {
    const payload: WatchlistChatHandoffPayload = {
      kind: "discovery",
      watchlistName: "AI Safety",
      sessionTitle: "Policy Feeds",
      customPrompt: "Review https://example.com/already.xml and suggest additions.",
      verifiedUrls: [
        "https://example.com/already.xml",
        "https://example.com/new.xml"
      ]
    }
    const hint = buildWatchlistChatHint(payload)
    expect(hint).toContain("Watchlist: AI Safety")
    expect(hint).toContain("Session: Policy Feeds")
    expect(hint).toContain("Review https://example.com/already.xml and suggest additions.")
    expect(hint).toContain("- https://example.com/new.xml")
    expect(hint).not.toContain("- https://example.com/already.xml")
  })

  it("builds hint for minimal discovery payload without optional header or URLs", () => {
    const payload: WatchlistChatHandoffPayload = {
      kind: "discovery",
      customPrompt: "Help me expand my robotics watchlist."
    }
    expect(buildWatchlistChatHint(payload)).toBe(
      "Help me expand my robotics watchlist."
    )
  })

  it("uses concise grounded reference instead of pasting massive body when RAG mediaId is attached", () => {
    const payload: WatchlistChatHandoffPayload = {
      articles: [
        {
          title: "Huge Report",
          url: "https://example.com/huge",
          content: "A".repeat(85_000),
          sourceType: "output",
          mediaId: 99
        }
      ],
      mediaId: 99
    }
    const hint = buildWatchlistChatHint(payload, { ragAttachedMediaIds: [99] })
    expect(hint).toContain("Huge Report")
    expect(hint).toContain("media #99")
    expect(hint).not.toContain("AAAA")
    expect(hint.length).toBeLessThan(400)
  })
})

describe("getWatchlistChatTotalChars", () => {
  it("sums content lengths across articles", () => {
    const payload: WatchlistChatHandoffPayload = {
      articles: [
        { title: "A", content: "12345" },
        { title: "B", content: "67890ab" }
      ]
    }
    expect(getWatchlistChatTotalChars(payload)).toBe(12)
  })

  it("returns 0 when articles have no content", () => {
    const payload: WatchlistChatHandoffPayload = {
      articles: [{ title: "No body" }]
    }
    expect(getWatchlistChatTotalChars(payload)).toBe(0)
  })

  it("sums customPrompt and verifiedUrls lengths for discovery payloads", () => {
    const payload: WatchlistChatHandoffPayload = {
      kind: "discovery",
      customPrompt: "12345",
      verifiedUrls: ["https://a.test", "https://b.test"]
    }
    expect(getWatchlistChatTotalChars(payload)).toBe(5 + 14 + 14)
  })

  it("returns customPrompt length when discovery verifiedUrls are omitted", () => {
    const payload: WatchlistChatHandoffPayload = {
      kind: "discovery",
      customPrompt: "12345678"
    }
    expect(getWatchlistChatTotalChars(payload)).toBe(8)
  })
})

describe("WATCHLIST_CHAT_CONTENT_WARN_THRESHOLD", () => {
  it("equals 80000", () => {
    expect(WATCHLIST_CHAT_CONTENT_WARN_THRESHOLD).toBe(80_000)
  })
})

describe("stripHtmlForChatContext", () => {
  it("strips HTML markup, scripts, styles, and decodes entities into plain text", () => {
    const html =
      "<html><head><style>.a{color:red}</style></head><body><h1>Daily Brief</h1><p>Breaking &amp; <b>important</b> news<br/>Line two</p><script>alert(1)</script><ul><li>Point A</li><li>Point B</li></ul></body></html>"
    const cleaned = stripHtmlForChatContext(html)
    expect(cleaned).not.toContain("<")
    expect(cleaned).not.toContain("alert(1)")
    expect(cleaned).not.toContain("color:red")
    expect(cleaned).toContain("Daily Brief")
    expect(cleaned).toContain("Breaking & important news")
    expect(cleaned).toContain("Line two")
    expect(cleaned).toContain("- Point A")
    expect(cleaned).toContain("- Point B")
  })

  it("leaves plain Markdown without HTML tags intact", () => {
    const markdown = "# Heading\n\nSee <https://example.com> where x < 5 and y > 2."
    expect(stripHtmlForChatContext(markdown)).toBe(markdown)
  })
})

describe("report wording and mediaId helpers", () => {
  it("refers to sourceType === 'output' as report instead of article", () => {
    const single = buildWatchlistChatHint({
      articles: [{ title: "Weekly Digest", content: "Key points", sourceType: "output" }]
    })
    expect(single).toContain("I'd like to discuss this report:")
    expect(single).not.toContain("this article")

    const noContent = buildWatchlistChatHint({
      articles: [{ title: "Empty Report", sourceType: "output" }]
    })
    expect(noContent).toContain("(Full content not available for this report)")

    const multi = buildWatchlistChatHint({
      articles: [
        { title: "Report A", content: "A", sourceType: "output" },
        { title: "Report B", content: "B", sourceType: "output" }
      ]
    })
    expect(multi).toContain("I'd like to discuss these reports:")
    expect(multi).toContain('--- Report 1: "Report A" ---')
    expect(multi).toContain('--- Report 2: "Report B" ---')
  })

  it("extracts deduplicated positive integer mediaIds and sanitizes returnPath", () => {
    expect(
      getWatchlistChatMediaIds({
        mediaId: 10,
        articles: [
          { title: "A", mediaId: 10 },
          { title: "B", mediaId: 22 }
        ]
      })
    ).toEqual([10, 22])

    expect(sanitizeWatchlistReturnPath("/watchlists?watchlist=3&tab=updates")).toBe(
      "/watchlists?watchlist=3&tab=updates"
    )
    expect(sanitizeWatchlistReturnPath("//evil.example")).toBeUndefined()
    expect(sanitizeWatchlistReturnPath("https://evil.example")).toBeUndefined()
  })
})

describe("dispatchWatchlistChatHandoff", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    settingsMocks.setSetting.mockResolvedValue(undefined)
  })

  it("persists normalized payload, navigates to /chat, and dispatches custom event", async () => {
    const navigate = vi.fn()
    const dispatched: CustomEvent[] = []
    const originalWindow = globalThis.window
    const dispatchEvent = vi.fn((evt: Event) => {
      dispatched.push(evt as CustomEvent)
      return true
    })
    Object.defineProperty(globalThis, "window", {
      value: {
        dispatchEvent,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        location: { hash: "" }
      },
      configurable: true
    })

    try {
      const result = await dispatchWatchlistChatHandoff(
        {
          articles: [
            {
              title: "Daily Brief",
              content: "<p>Top <b>story</b></p>",
              sourceType: "output",
              mediaId: 77
            }
          ]
        },
        navigate
      )

      expect(result).toBeDefined()
      expect(result?.handoffId).toBeTruthy()
      expect(result?.createdAt).toBeTypeOf("number")
      expect(result?.returnPath).toBe("/watchlists")
      expect(result && "articles" in result ? result.articles[0].content : undefined).toBe("Top story")
      expect(settingsMocks.setSetting).toHaveBeenCalledTimes(1)
      expect(navigate).toHaveBeenCalledWith("/chat")
      expect(dispatched).toHaveLength(1)
      expect(dispatched[0].type).toBe("tldw:discuss-watchlist")
      expect(dispatched[0].detail).toEqual(result)
    } finally {
      Object.defineProperty(globalThis, "window", {
        value: originalWindow,
        configurable: true
      })
    }
  })
})
