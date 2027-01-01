import { describe, expect, it } from "vitest"

import type { JobPreviewResult } from "@/types/watchlists"
import {
  deriveFallbackFeedName,
  extractUntestedProseUrls,
  extractVerifiedFeedsFromDraftPreview,
  extractVerifiedFeedsFromToolResult,
  mergeVerifiedFeedCandidates,
  normalizeFeedUrlForComparison,
  sanitizeHttpUrl
} from "../verified-feed-extractor"

describe("verified-feed-extractor", () => {
  describe("sanitizeHttpUrl", () => {
    it("accepts and trims http/https URLs with hostnames and rejects unsafe/invalid schemes", () => {
      expect(sanitizeHttpUrl("  https://example.com/rss.xml  ")).toBe(
        "https://example.com/rss.xml"
      )
      expect(sanitizeHttpUrl("http://news.ycombinator.com/rss")).toBe(
        "http://news.ycombinator.com/rss"
      )

      expect(sanitizeHttpUrl("javascript:alert(1)")).toBeNull()
      expect(sanitizeHttpUrl("JavaScript:alert(1)")).toBeNull()
      expect(sanitizeHttpUrl("java\tscript:alert(1)")).toBeNull()
      expect(sanitizeHttpUrl("file:///etc/passwd")).toBeNull()
      expect(sanitizeHttpUrl("ftp://example.com/feed.xml")).toBeNull()
      expect(sanitizeHttpUrl("data:text/html,<script>1</script>")).toBeNull()
      expect(sanitizeHttpUrl("/relative/rss.xml")).toBeNull()
      expect(sanitizeHttpUrl("https://")).toBeNull()
      expect(sanitizeHttpUrl("")).toBeNull()
      expect(sanitizeHttpUrl(null)).toBeNull()
      expect(sanitizeHttpUrl(123)).toBeNull()
    })
  })

  describe("normalizeFeedUrlForComparison", () => {
    it("lowercases scheme+host, strips fragments and non-root trailing slashes, and preserves query params", () => {
      expect(normalizeFeedUrlForComparison("HTTPS://Example.COM/feed/")).toBe(
        "https://example.com/feed"
      )
      expect(normalizeFeedUrlForComparison("https://Example.COM")).toBe(
        "https://example.com/"
      )
      expect(normalizeFeedUrlForComparison("https://example.com/")).toBe(
        "https://example.com/"
      )
      expect(
        normalizeFeedUrlForComparison(
          "HTTPS://WWW.YouTube.com/feeds/videos.xml/?channel_id=UC_AbCdEf123#fragment"
        )
      ).toBe("https://www.youtube.com/feeds/videos.xml?channel_id=UC_AbCdEf123")
    })
  })

  describe("deriveFallbackFeedName", () => {
    it("strips www. and generic feed paths while preserving meaningful first path segment", () => {
      expect(deriveFallbackFeedName("https://www.krebsonsecurity.com/feed/")).toBe(
        "krebsonsecurity.com"
      )
      expect(deriveFallbackFeedName("https://www.example.com/rss.xml")).toBe(
        "example.com"
      )
      expect(deriveFallbackFeedName("https://example.com/atom.xml")).toBe(
        "example.com"
      )
      expect(deriveFallbackFeedName("https://example.com/index.xml")).toBe(
        "example.com"
      )
      expect(deriveFallbackFeedName("https://example.com/rss")).toBe(
        "example.com"
      )
      expect(deriveFallbackFeedName("https://example.com/security/feed.xml")).toBe(
        "example.com/security"
      )
      expect(deriveFallbackFeedName("https://github.com/rust-lang/rust/releases.atom")).toBe(
        "github.com/rust-lang"
      )
    })
  })

  describe("extractVerifiedFeedsFromToolResult", () => {
    it("extracts verified candidate, headlines, alreadyTracked, and discoveredFeeds from MCP wrapped payload", () => {
      const mcpPayload = {
        result: {
          content: [
            {
              type: "text",
              text: JSON.stringify({
                resolved_url: "https://www.example.com/security/rss.xml",
                source_type: "rss",
                feed_title: "  Security Advisories  ",
                discovered_feeds: [
                  "https://www.example.com/all/feed.xml",
                  "https://WWW.EXAMPLE.COM/all/feed.xml/",
                  "javascript:alert(1)"
                ],
                items: [
                  {
                    title: "  Zero-day fixed  ",
                    url: "https://www.example.com/post-1",
                    published_at: "2026-12-01"
                  },
                  {
                    title: "",
                    url: "https://www.example.com/empty"
                  },
                  {
                    title: "Second post",
                    url: "javascript:evil()",
                    published: "2026-12-02"
                  },
                  {
                    title: "Third post",
                    url: "https://www.example.com/post-3"
                  },
                  {
                    title: "Fourth post (capped from headlines)"
                  }
                ],
                diagnostics: {
                  fetch_error: null,
                  suggested_feed_urls: ["https://www.example.com/atom.xml"]
                }
              })
            }
          ]
        }
      }

      const extracted = extractVerifiedFeedsFromToolResult(mcpPayload, [
        "HTTPS://www.example.com/security/rss.xml/#top"
      ])

      expect(extracted.discoveredFeeds).toEqual([
        "https://www.example.com/all/feed.xml",
        "https://www.example.com/atom.xml"
      ])
      expect(extracted.verified).toEqual([
        {
          resolvedUrl: "https://www.example.com/security/rss.xml",
          sourceType: "rss",
          suggestedName: "Security Advisories",
          feedTitle: "Security Advisories",
          itemCount: 5,
          headlines: [
            {
              title: "Zero-day fixed",
              url: "https://www.example.com/post-1",
              published: "2026-12-01"
            },
            {
              title: "Second post",
              url: null,
              published: "2026-12-02"
            },
            {
              title: "Third post",
              url: "https://www.example.com/post-3",
              published: null
            }
          ],
          alreadyTracked: true
        }
      ])
    })

    it("uses fallback name when feed_title is missing and rejects candidates with fetch_error, empty items, or unsafe URLs", () => {
      const noTitle = extractVerifiedFeedsFromToolResult(
        JSON.stringify({
          resolved_url: "https://www.blog.org/feed/",
          items: [{ title: "Hello" }]
        }),
        []
      )
      expect(noTitle.verified[0]).toMatchObject({
        feedTitle: null,
        suggestedName: "blog.org",
        sourceType: "rss",
        alreadyTracked: false
      })

      const withError = extractVerifiedFeedsFromToolResult(
        {
          resolved_url: "https://example.com",
          items: [{ title: "Stale" }],
          diagnostics: {
            fetch_error: "Timeout fetching feed",
            suggested_feed_urls: ["https://example.com/rss.xml"]
          }
        },
        []
      )
      expect(withError.verified).toEqual([])
      expect(withError.discoveredFeeds).toEqual(["https://example.com/rss.xml"])

      const emptyItems = extractVerifiedFeedsFromToolResult(
        { resolved_url: "https://example.com/rss.xml", items: [] },
        []
      )
      expect(emptyItems.verified).toEqual([])

      const unsafeUrl = extractVerifiedFeedsFromToolResult(
        { resolved_url: "file:///etc/passwd", items: [{ title: "secret" }] },
        []
      )
      expect(unsafeUrl.verified).toEqual([])
    })
  })

  describe("extractVerifiedFeedsFromDraftPreview", () => {
    it("normalizes JobPreviewResult into VerifiedFeedCandidate and discoveredFeeds", () => {
      const preview: JobPreviewResult = {
        items: [
          {
            source_id: 0,
            source_type: "site",
            title: "Release Notes",
            url: "https://docs.example.com/releases/1",
            published_at: "2026-12-05",
            decision: "ingest"
          }
        ],
        total: 1,
        ingestable: 1,
        filtered: 0,
        feed_title: "Example Docs",
        diagnostics: {
          fetch_error: null,
          suggested_feed_urls: ["https://docs.example.com/rss.xml"]
        }
      }

      const result = extractVerifiedFeedsFromDraftPreview(
        "https://docs.example.com/releases",
        "site",
        preview,
        []
      )

      expect(result.discoveredFeeds).toEqual(["https://docs.example.com/rss.xml"])
      expect(result.verified).toEqual([
        {
          resolvedUrl: "https://docs.example.com/releases",
          sourceType: "site",
          suggestedName: "Example Docs",
          feedTitle: "Example Docs",
          itemCount: 1,
          headlines: [
            {
              title: "Release Notes",
              url: "https://docs.example.com/releases/1",
              published: "2026-12-05"
            }
          ],
          alreadyTracked: false
        }
      ])
    })
  })

  describe("mergeVerifiedFeedCandidates", () => {
    it("deduplicates by normalized resolvedUrl, preserves added/adding flags, and updates alreadyTracked", () => {
      const existing = [
        {
          resolvedUrl: "https://example.com/rss/",
          sourceType: "rss" as const,
          suggestedName: "Example",
          feedTitle: "Example",
          itemCount: 3,
          headlines: [{ title: "Old" }],
          alreadyTracked: false,
          added: true,
          adding: false
        }
      ]
      const incoming = [
        {
          resolvedUrl: "HTTPS://example.com/rss",
          sourceType: "rss" as const,
          suggestedName: "Example Updated",
          feedTitle: "Example Updated",
          itemCount: 5,
          headlines: [{ title: "New" }],
          alreadyTracked: false
        },
        {
          resolvedUrl: "https://other.org/feed.xml",
          sourceType: "rss" as const,
          suggestedName: "Other",
          feedTitle: "Other",
          itemCount: 2,
          headlines: [{ title: "Item" }],
          alreadyTracked: false
        }
      ]

      const merged = mergeVerifiedFeedCandidates(existing, incoming, [
        "https://example.com/rss"
      ])

      expect(merged).toHaveLength(2)
      expect(merged[0]).toMatchObject({
        resolvedUrl: "HTTPS://example.com/rss",
        itemCount: 5,
        alreadyTracked: true,
        added: true,
        adding: false
      })
      expect(merged[1]).toMatchObject({
        resolvedUrl: "https://other.org/feed.xml",
        alreadyTracked: false
      })
    })
  })

  describe("extractUntestedProseUrls", () => {
    it("extracts markdown and bare http/https URLs, strips trailing punctuation, deduplicates, and filters excluded URLs", () => {
      const text = `
        Check out [Example Blog](https://example.com/rss.xml),
        [https://already.org/feed.xml](https://already.org/feed.xml),
        and also visit (https://news.site.org/feed/), <https://clean.dev/atom.xml>.,
        or [Wiki](https://en.wikipedia.org/wiki/RSS_(protocol)).
        Ignore javascript:alert(1) and file:///tmp/feed.xml and "https://quoted.org/rss.xml"!
      `

      const urls = extractUntestedProseUrls(text, [
        "HTTPS://ALREADY.ORG/feed.xml/",
        "https://example.com/rss.xml#section"
      ])

      expect(urls).toEqual([
        "https://news.site.org/feed/",
        "https://clean.dev/atom.xml",
        "https://en.wikipedia.org/wiki/RSS_(protocol)",
        "https://quoted.org/rss.xml"
      ])
    })
  })
})
