import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  bgRequestClient: vi.fn()
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequestClient: (...args: unknown[]) => mocks.bgRequestClient(...args)
}))

import {
  fetchMcpModulesViaDiscovery,
  fetchMcpToolCatalogsViaDiscovery,
  fetchMcpTools,
  fetchMcpToolsViaDiscovery,
  unwrapMcpToolResult
} from "../mcp"

const contentJsonResult = (json: Record<string, unknown>) => ({
  result: {
    content: [
      {
        type: "json",
        json
      }
    ]
  }
})

describe("mcp service client", () => {
  beforeEach(() => {
    mocks.bgRequestClient.mockReset()
  })

  it("normalizes discovery tools returned as MCP content JSON", async () => {
    mocks.bgRequestClient.mockResolvedValueOnce(
      contentJsonResult({
        tools: [{ name: "media.search" }]
      })
    )

    await expect(fetchMcpToolsViaDiscovery()).resolves.toEqual([
      { name: "media.search" }
    ])
  })

  it("normalizes discovery catalogs returned as MCP content JSON", async () => {
    mocks.bgRequestClient.mockResolvedValueOnce(
      contentJsonResult({
        catalogs: {
          global: [{ id: 1, name: "Research" }],
          user: [{ id: 2, name: "Personal" }]
        }
      })
    )

    await expect(fetchMcpToolCatalogsViaDiscovery()).resolves.toEqual([
      { id: 1, name: "Research" },
      { id: 2, name: "Personal" }
    ])
  })

  it("normalizes discovery modules returned as MCP content JSON", async () => {
    mocks.bgRequestClient.mockResolvedValueOnce(
      contentJsonResult({
        modules: [{ module_id: "media" }]
      })
    )

    await expect(fetchMcpModulesViaDiscovery()).resolves.toEqual(["media"])
  })

  it("normalizes discovery tools returned as plain result payloads", async () => {
    mocks.bgRequestClient.mockResolvedValueOnce({
      result: {
        tools: [{ name: "media.search" }]
      }
    })

    await expect(fetchMcpToolsViaDiscovery()).resolves.toEqual([
      { name: "media.search" }
    ])
  })

  it("normalizes discovery catalogs returned as plain result payloads", async () => {
    mocks.bgRequestClient.mockResolvedValueOnce({
      result: {
        catalogs: {
          global: [{ id: 1, name: "Research" }],
          user: [{ id: 2, name: "Personal" }]
        }
      }
    })

    await expect(fetchMcpToolCatalogsViaDiscovery()).resolves.toEqual([
      { id: 1, name: "Research" },
      { id: 2, name: "Personal" }
    ])
  })

  it("normalizes discovery modules returned as plain result payloads", async () => {
    mocks.bgRequestClient.mockResolvedValueOnce({
      result: {
        modules: [{ module_id: "media" }]
      }
    })

    await expect(fetchMcpModulesViaDiscovery()).resolves.toEqual(["media"])
  })

  it("swallows fetchMcpTools errors by default and rethrows when throwOnError is true", async () => {
    mocks.bgRequestClient.mockRejectedValueOnce(new Error("503 Unavailable"))
    await expect(fetchMcpTools({ module: "watchlists" })).resolves.toEqual([])

    mocks.bgRequestClient.mockRejectedValueOnce(new Error("503 Unavailable"))
    await expect(
      fetchMcpTools({ module: "watchlists", throwOnError: true })
    ).rejects.toThrow("503 Unavailable")
  })

  it("unwraps JSON embedded inside MCP text content blocks", () => {
    const unwrapped = unwrapMcpToolResult({
      result: {
        content: [
          {
            type: "text",
            text: JSON.stringify({
              resolved_url: "https://example.com/rss.xml",
              items: [{ title: "Story" }]
            })
          }
        ]
      }
    })

    expect(unwrapped).toEqual({
      resolved_url: "https://example.com/rss.xml",
      items: [{ title: "Story" }]
    })
  })
})
