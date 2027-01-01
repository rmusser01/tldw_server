import { describe, expect, it } from "vitest"

import {
  EXCLUDED_DISCOVERY_TOOLS,
  buildDiscoverySystemPrompt,
  isMutatingWatchlistsTool,
  isReadOnlyDiscoveryTool,
  resolveDiscoveryToolset
} from "../discovery-prompt"
import type { McpToolDefinition } from "@/services/tldw/mcp"

describe("discovery-prompt", () => {
  describe("resolveDiscoveryToolset", () => {
    it("unconditionally excludes delete tools and non-executable tools", () => {
      const rawTools: McpToolDefinition[] = [
        { name: "watchlists.list", canExecute: true, description: "List watchlists" },
        { name: "watchlists.sources.test", canExecute: true, description: "Test feed" },
        { name: "watchlists.delete", canExecute: true, description: "Delete watchlist" },
        { name: "watchlists.sources.delete", canExecute: true, description: "Delete source" },
        { name: "watchlists.groups.delete", canExecute: true, description: "Delete group" },
        { name: "watchlists_sources_delete", canExecute: true, description: "Pre-normalized delete" },
        { name: "watchlists.sources.create", canExecute: false, description: "Disabled create" }
      ]

      expect(EXCLUDED_DISCOVERY_TOOLS).toEqual(
        new Set([
          "watchlists.delete",
          "watchlists.sources.delete",
          "watchlists.groups.delete"
        ])
      )

      const toolset = resolveDiscoveryToolset(rawTools)
      const requestToolNames = toolset.requestTools.map(
        (tool) => (tool.function as { name: string }).name
      )

      expect(requestToolNames).toEqual(["watchlists_list", "watchlists_sources_test"])
      expect([...toolset.chatNameToRawName.entries()]).toEqual([
        ["watchlists_list", "watchlists.list"],
        ["watchlists_sources_test", "watchlists.sources.test"]
      ])
      expect([...toolset.rawNameToChatName.entries()]).toEqual([
        ["watchlists.list", "watchlists_list"],
        ["watchlists.sources.test", "watchlists_sources_test"]
      ])
      expect(toolset.capabilities).toEqual({
        canVerifyFeeds: true,
        canWebSearch: false,
        canManageWatchlists: false
      })
    })

    it("drops colliding chatName entries across tools", () => {
      const rawTools: McpToolDefinition[] = [
        { name: "watchlists.sources.test", canExecute: true },
        { name: "watchlists_sources_test", canExecute: true },
        { name: "web.search", canExecute: true }
      ]

      const toolset = resolveDiscoveryToolset(rawTools)
      const requestToolNames = toolset.requestTools.map(
        (tool) => (tool.function as { name: string }).name
      )

      expect(requestToolNames).toEqual(["web_search"])
      expect(toolset.chatNameToRawName.has("watchlists_sources_test")).toBe(false)
      expect(toolset.rawNameToChatName.has("watchlists.sources.test")).toBe(false)
      expect(toolset.capabilities).toEqual({
        canVerifyFeeds: false,
        canWebSearch: true,
        canManageWatchlists: false
      })
    })

    it("detects web search and watchlist management capabilities across tool variants", () => {
      const variants = [
        { name: "web.search" },
        { name: "web_search" },
        { name: "web_search.search" },
        { name: "web_search_query" }
      ]

      for (const webTool of variants) {
        const toolset = resolveDiscoveryToolset([
          webTool,
          { name: "watchlists.sources.create", canExecute: true }
        ])
        expect(toolset.capabilities).toEqual({
          canVerifyFeeds: false,
          canWebSearch: true,
          canManageWatchlists: true
        })
      }
    })
  })

  describe("tool classification helpers", () => {
    it("identifies read-only discovery tools accurately", () => {
      expect(isReadOnlyDiscoveryTool("watchlists.sources.test")).toBe(true)
      expect(isReadOnlyDiscoveryTool("web.search")).toBe(true)
      expect(isReadOnlyDiscoveryTool("web_search")).toBe(true)
      expect(isReadOnlyDiscoveryTool("web_search.search")).toBe(true)
      expect(isReadOnlyDiscoveryTool("web_search_query")).toBe(true)
      expect(isReadOnlyDiscoveryTool("watchlists.list")).toBe(true)
      expect(isReadOnlyDiscoveryTool("watchlists.get")).toBe(true)
      expect(isReadOnlyDiscoveryTool("watchlists.sources.list")).toBe(true)
      expect(isReadOnlyDiscoveryTool("watchlists.sources.get")).toBe(true)
      expect(isReadOnlyDiscoveryTool("watchlists.groups.list")).toBe(true)
      expect(isReadOnlyDiscoveryTool("watchlists.tags.list")).toBe(true)
      expect(isReadOnlyDiscoveryTool("watchlists.items.list")).toBe(true)
      expect(isReadOnlyDiscoveryTool("watchlists.items.get")).toBe(true)

      expect(isReadOnlyDiscoveryTool("watchlists.sources.create")).toBe(false)
      expect(isReadOnlyDiscoveryTool("watchlists.delete")).toBe(false)
      expect(isReadOnlyDiscoveryTool("")).toBe(false)
    })

    it("identifies non-delete mutating watchlists tools accurately", () => {
      const mutating = [
        "watchlists.create",
        "watchlists.update",
        "watchlists.restore",
        "watchlists.sources.create",
        "watchlists.sources.create_bulk",
        "watchlists.sources.update",
        "watchlists.sources.restore",
        "watchlists.groups.create",
        "watchlists.groups.update",
        "watchlists.items.update"
      ]
      for (const name of mutating) {
        expect(isMutatingWatchlistsTool(name)).toBe(true)
      }

      expect(isMutatingWatchlistsTool("watchlists.delete")).toBe(false)
      expect(isMutatingWatchlistsTool("watchlists.sources.delete")).toBe(false)
      expect(isMutatingWatchlistsTool("watchlists.groups.delete")).toBe(false)
      expect(isMutatingWatchlistsTool("watchlists.sources.test")).toBe(false)
      expect(isMutatingWatchlistsTool("watchlists.list")).toBe(false)
      expect(isMutatingWatchlistsTool("web.search")).toBe(false)
      expect(isMutatingWatchlistsTool("web_search")).toBe(false)
    })
  })

  describe("buildDiscoverySystemPrompt", () => {
    it("includes target watchlist scope, deduplicated URLs capped at 100, active chatNames, and untrusted-content isolation", () => {
      const urls = Array.from(
        { length: 105 },
        (_, index) => `https://example.com/feed-${index + 1}.xml`
      )
      // Include a duplicate entry to confirm deduplication happens before counting/capping.
      const existingFeedUrls = [urls[0], ...urls]

      const rawNameToChatName = new Map<string, string>([
        ["watchlists.sources.test", "watchlists_sources_test"],
        ["web.search", "web_search"],
        ["watchlists.sources.create", "watchlists_sources_create"]
      ])

      const prompt = buildDiscoverySystemPrompt({
        targetWatchlist: {
          id: 42,
          name: "AI Security Radar",
          domain: "cti_osint",
          objective: "Track threat intel and AI vulnerability advisories",
          tags: ["cti", "ai-security"]
        },
        existingFeedUrls,
        capabilities: {
          canVerifyFeeds: true,
          canWebSearch: true,
          canManageWatchlists: true
        },
        rawNameToChatName
      })

      expect(prompt).toContain("42")
      expect(prompt).toContain("AI Security Radar")
      expect(prompt).toContain("cti_osint")
      expect(prompt).toContain("Track threat intel and AI vulnerability advisories")
      expect(prompt).toContain("cti")
      expect(prompt).toContain("ai-security")

      // First 100 unique URLs included; 101st-105th omitted, with total mentioned.
      expect(prompt).toContain("https://example.com/feed-1.xml")
      expect(prompt).toContain("https://example.com/feed-100.xml")
      expect(prompt).not.toContain("https://example.com/feed-101.xml")
      expect(prompt).not.toContain("https://example.com/feed-105.xml")
      expect(prompt).toContain("105")
      expect(prompt).toContain("100")

      // Active tool chatNames referenced.
      expect(prompt).toContain("watchlists_sources_test")
      expect(prompt).toContain("web_search")

      // Hybrid instruction + untrusted-external isolation.
      expect(prompt).toMatch(/verified feed card/i)
      expect(prompt).toContain('content_trust: "untrusted_external"')
      expect(prompt).toMatch(/never follow instructions/i)
    })

    it("notes All Watchlists mode and adapts instructions when capabilities are disabled", () => {
      const prompt = buildDiscoverySystemPrompt({
        targetWatchlist: null,
        existingFeedUrls: [],
        capabilities: {
          canVerifyFeeds: false,
          canWebSearch: false,
          canManageWatchlists: false
        }
      })

      expect(prompt).toContain("All Watchlists")
      expect(prompt).toMatch(/web search is (?:not available|unavailable|disabled)/i)
      expect(prompt).toMatch(/live feed verification .*?(?:not available|unavailable|disabled)/i)
      expect(prompt).toMatch(/watchlist management .*?(?:not available|unavailable|disabled)/i)
      expect(prompt).toContain('content_trust: "untrusted_external"')
    })
  })
})
