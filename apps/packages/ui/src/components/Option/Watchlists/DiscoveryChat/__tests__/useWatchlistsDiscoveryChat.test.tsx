import { act, renderHook, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import type { ChatMessage } from "@/services/tldw/TldwApiClient"
import type { McpToolDefinition } from "@/services/tldw/mcp"
import type {
  JobPreviewResult,
  SourcesBulkCreateResponse,
  WatchlistSource,
  WatchlistSourceCreate
} from "@/types/watchlists"
import type { VerifiedFeedCandidate } from "../types"
import {
  useWatchlistsDiscoveryChat,
  type UseWatchlistsDiscoveryChatOptions
} from "../useWatchlistsDiscoveryChat"

const mocks = vi.hoisted(() => ({
  streamMessage: vi.fn(),
  fetchMcpTools: vi.fn(),
  executeMcpTool: vi.fn(),
  createWatchlistSource: vi.fn(),
  bulkCreateSources: vi.fn(),
  testWatchlistSourceDraft: vi.fn(),
  invalidateWatchlists: vi.fn(),
  resolveApiProviderForModel: vi.fn(),
  accountGeneration: 1,
  boundaryGeneration: 1,
  selectedModel: "openai:gpt-4o" as string | null,
  storeApiProvider: undefined as string | undefined,
  maxToolCallsPerTurn: 250 as number | undefined,
  catalogModels: [
    {
      id: "gpt-4o",
      model: "tldw:gpt-4o",
      provider: "openai",
      provider_health: "working",
      details: { capabilities: ["tools", "vision"] }
    },
    {
      id: "vision-only",
      model: "tldw:vision-only",
      provider: "openai",
      details: { capabilities: ["vision"] }
    },
    {
      id: "empty-caps",
      model: "tldw:empty-caps",
      provider: "openai",
      details: { capabilities: [] }
    }
  ] as Array<Record<string, unknown>>
}))

vi.mock("@/services/tldw/TldwChat", () => ({
  tldwChat: {
    streamMessage: (...args: unknown[]) => mocks.streamMessage(...args)
  }
}))

vi.mock("@/services/tldw/mcp", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/services/tldw/mcp")>()
  return {
    ...actual,
    fetchMcpTools: (...args: unknown[]) => mocks.fetchMcpTools(...args),
    executeMcpTool: (...args: unknown[]) => mocks.executeMcpTool(...args)
  }
})

vi.mock("@/services/watchlists", () => ({
  createWatchlistSource: (...args: unknown[]) =>
    mocks.createWatchlistSource(...args),
  bulkCreateSources: (...args: unknown[]) => mocks.bulkCreateSources(...args),
  testWatchlistSourceDraft: (...args: unknown[]) =>
    mocks.testWatchlistSourceDraft(...args)
}))

vi.mock("@/hooks/useWatchlistsQuery", () => ({
  useWatchlistsAccountGeneration: () => mocks.accountGeneration,
  useInvalidateWatchlists: () => mocks.invalidateWatchlists
}))

vi.mock("@/services/watchlists-account-boundary", () => ({
  getWatchlistsAccountGeneration: () => mocks.boundaryGeneration
}))

vi.mock("@/hooks/chat/useSelectedModel", () => ({
  useSelectedModel: () => ({
    selectedModel: mocks.selectedModel,
    setSelectedModel: vi.fn(),
    selectedModelIsLoading: false
  })
}))

vi.mock("@/hooks/useChatModelCatalog", () => ({
  useChatModelCatalog: () => ({
    data: mocks.catalogModels,
    isLoading: false,
    isFetching: false,
    isSuccess: true,
    isError: false
  })
}))

vi.mock("@/hooks/useChatSettings", () => ({
  useChatSettings: () => ({
    maxToolCallsPerTurn: mocks.maxToolCallsPerTurn
  })
}))

vi.mock("@/store/model", () => ({
  useStoreChatModelSettings: (selector: (s: { apiProvider?: string }) => unknown) =>
    selector({ apiProvider: mocks.storeApiProvider })
}))

vi.mock("@/utils/resolve-api-provider", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/utils/resolve-api-provider")>()
  return {
    ...actual,
    resolveApiProviderForModel: (...args: unknown[]) =>
      mocks.resolveApiProviderForModel(...args)
  }
})

const DEFAULT_TOOLS: McpToolDefinition[] = [
  {
    name: "web.search",
    description: "Search the web",
    canExecute: true,
    input_schema: { type: "object", properties: { query: { type: "string" } } }
  },
  {
    name: "watchlists.sources.test",
    description: "Test a feed URL",
    canExecute: true,
    input_schema: { type: "object", properties: { url: { type: "string" } } }
  },
  {
    name: "watchlists.sources.create",
    description: "Create a watchlist source",
    canExecute: true,
    input_schema: { type: "object", properties: { name: { type: "string" }, url: { type: "string" } } }
  },
  {
    name: "watchlists.groups.create",
    description: "Create a watchlist group",
    canExecute: true,
    input_schema: { type: "object", properties: { name: { type: "string" } } }
  },
  {
    name: "watchlists.sources.update",
    description: "Update a watchlist source",
    canExecute: true,
    input_schema: { type: "object", properties: { source_id: { type: "number" } } }
  },
  {
    name: "watchlists.delete",
    description: "Delete watchlist",
    canExecute: true
  },
  {
    name: "watchlists.sources.delete",
    description: "Delete source",
    canExecute: true
  },
  {
    name: "watchlists.groups.delete",
    description: "Delete group",
    canExecute: true
  }
]

const TARGET_WATCHLIST = {
  id: 7,
  name: "AI Security",
  domain: "cti_osint",
  objective: "Track AI security advisories",
  tags: ["security", "ai"]
}

const createDeferred = <T,>() => {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

async function* emitStreamChunks(
  chunks: Array<{ chunk?: unknown; yieldToken?: string }>,
  onChunk?: (chunk: unknown) => void | Promise<void>
): AsyncGenerator<string, void, unknown> {
  for (const step of chunks) {
    if (step.chunk !== undefined && onChunk) {
      await onChunk(step.chunk)
    }
    if (typeof step.yieldToken === "string" && step.yieldToken.length > 0) {
      yield step.yieldToken
    }
  }
}

describe("useWatchlistsDiscoveryChat", () => {
  beforeEach(() => {
    window.sessionStorage.clear()
    mocks.accountGeneration = 1
    mocks.boundaryGeneration = 1
    mocks.selectedModel = "openai:gpt-4o"
    mocks.storeApiProvider = undefined
    mocks.maxToolCallsPerTurn = 250
    mocks.catalogModels = [
      {
        id: "gpt-4o",
        model: "tldw:gpt-4o",
        provider: "openai",
        provider_health: "working",
        details: { capabilities: ["tools", "vision"] }
      },
      {
        id: "vision-only",
        model: "tldw:vision-only",
        provider: "openai",
        details: { capabilities: ["vision"] }
      },
      {
        id: "empty-caps",
        model: "tldw:empty-caps",
        provider: "openai",
        details: { capabilities: [] }
      }
    ]

    mocks.fetchMcpTools.mockReset()
    mocks.fetchMcpTools.mockResolvedValue(DEFAULT_TOOLS)
    mocks.executeMcpTool.mockReset()
    mocks.streamMessage.mockReset()
    mocks.createWatchlistSource.mockReset()
    mocks.createWatchlistSource.mockImplementation(
      async (payload: WatchlistSourceCreate): Promise<WatchlistSource> => ({
        id: 101,
        name: payload.name,
        url: payload.url,
        source_type: payload.source_type,
        active: payload.active ?? true,
        tags: payload.tags ?? [],
        created_at: "2026-12-07T00:00:00Z"
      })
    )
    mocks.bulkCreateSources.mockReset()
    mocks.bulkCreateSources.mockResolvedValue({
      items: [],
      total: 0,
      created: 0,
      errors: 0
    } satisfies SourcesBulkCreateResponse)
    mocks.testWatchlistSourceDraft.mockReset()
    mocks.invalidateWatchlists.mockReset()
    mocks.invalidateWatchlists.mockResolvedValue(undefined)
    mocks.resolveApiProviderForModel.mockReset()
    mocks.resolveApiProviderForModel.mockResolvedValue("openai")
  })

  it("discovers MCP tools lazily on open, caches per accountGeneration, excludes delete tools, and prevents stale writes across generation changes", async () => {
    const deferredOld = createDeferred<McpToolDefinition[]>()
    const deferredNew = createDeferred<McpToolDefinition[]>()
    mocks.fetchMcpTools
      .mockReturnValueOnce(deferredOld.promise)
      .mockReturnValueOnce(deferredNew.promise)

    const initialProps: UseWatchlistsDiscoveryChatOptions = {
      open: false,
      targetWatchlist: TARGET_WATCHLIST,
      existingSources: [{ url: "https://already.example.com/rss.xml" }]
    }

    const { result, rerender } = renderHook(
      (props: UseWatchlistsDiscoveryChatOptions) => useWatchlistsDiscoveryChat(props),
      { initialProps }
    )

    expect(mocks.fetchMcpTools).not.toHaveBeenCalled()
    expect(result.current.toolsLoaded).toBe(false)

    // Open triggers fetch for generation 1
    rerender({ ...initialProps, open: true })
    await waitFor(() => expect(mocks.fetchMcpTools).toHaveBeenCalledTimes(1))
    expect(mocks.fetchMcpTools).toHaveBeenCalledWith({
      module: ["watchlists", "web_search"],
      throwOnError: true
    })
    expect(result.current.toolsLoading).toBe(true)

    // Account changes to generation 2 while gen 1 fetch is still in flight
    mocks.accountGeneration = 2
    mocks.boundaryGeneration = 2
    rerender({ ...initialProps, open: true })

    await waitFor(() => expect(mocks.fetchMcpTools).toHaveBeenCalledTimes(2))

    // Stale gen 1 resolves with full capabilities — must be ignored!
    await act(async () => {
      deferredOld.resolve(DEFAULT_TOOLS)
    })
    expect(result.current.toolsLoaded).toBe(false)

    // Current gen 2 resolves with read-only subset only
    await act(async () => {
      deferredNew.resolve([
        { name: "watchlists.sources.test", canExecute: true },
        { name: "watchlists.delete", canExecute: true }
      ])
    })

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))
    expect(result.current.toolsLoading).toBe(false)
    expect(result.current.capabilities).toEqual({
      canVerifyFeeds: true,
      canWebSearch: false,
      canManageWatchlists: false
    })

    // Toggling close -> open on same generation reuses cached tools
    rerender({ ...initialProps, open: false })
    rerender({ ...initialProps, open: true })
    expect(mocks.fetchMcpTools).toHaveBeenCalledTimes(2)
  })

  it("derives modelSupportsTools and modelReadiness from catalog and omits tools when model lacks tool capability", async () => {
    mocks.selectedModel = "openai:vision-only"

    mocks.streamMessage.mockImplementation(
      (_messages: ChatMessage[], _opts: unknown, onChunk?: (c: unknown) => Promise<void>) =>
        emitStreamChunks(
          [
            {
              chunk: { choices: [{ delta: { content: "Try " } }] },
              yieldToken: "Try "
            },
            {
              chunk: { choices: [{ delta: { content: "https://example.com/rss.xml" } }] },
              yieldToken: "https://example.com/rss.xml"
            }
          ],
          onChunk
        )
    )

    const { result, rerender } = renderHook(
      (props: UseWatchlistsDiscoveryChatOptions) => useWatchlistsDiscoveryChat(props),
      {
        initialProps: {
          open: true,
          targetWatchlist: TARGET_WATCHLIST,
          existingSources: []
        }
      }
    )

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))
    expect(result.current.activeModel).toBe("openai:vision-only")
    expect(result.current.modelSupportsTools).toBe(false)
    expect(result.current.modelReadiness).toBe("not_checked")

    await act(async () => {
      await result.current.sendMessage("Find AI blogs")
    })

    expect(mocks.streamMessage).toHaveBeenCalledTimes(1)
    const streamOpts = mocks.streamMessage.mock.calls[0][1] as Record<string, unknown>
    expect(streamOpts.tools).toBeUndefined()
    expect(streamOpts.toolChoice).toBeUndefined()
    // Must not double-append tokens when both onChunk and generator yield text
    expect(result.current.messages[1].content).toBe("Try https://example.com/rss.xml")

    // Empty capabilities or unknown custom models default to modelSupportsTools = true
    mocks.selectedModel = "openai:empty-caps"
    rerender({
      open: true,
      targetWatchlist: TARGET_WATCHLIST,
      existingSources: []
    })
    expect(result.current.modelSupportsTools).toBe(true)

    mocks.selectedModel = "custom:my-local-model"
    rerender({
      open: true,
      targetWatchlist: TARGET_WATCHLIST,
      existingSources: []
    })
    expect(result.current.modelSupportsTools).toBe(true)

    // Catalog model with tools + provider_health working
    mocks.selectedModel = "openai:gpt-4o"
    rerender({
      open: true,
      targetWatchlist: TARGET_WATCHLIST,
      existingSources: []
    })
    expect(result.current.modelSupportsTools).toBe(true)
    expect(result.current.modelReadiness).toBe("working")
  })

  it("runs multi-round web.search -> watchlists.sources.test -> final reply, reverse-maps chatName->rawName, echoes chatName in tool messages, and attaches VerifiedFeedCandidate[]", async () => {
    const capturedRoundMessages: ChatMessage[][] = []
    let roundIndex = 0

    mocks.streamMessage.mockImplementation(
      (messages: ChatMessage[], opts: Record<string, unknown>, onChunk?: (c: unknown) => Promise<void>) => {
        capturedRoundMessages.push(messages.map((m) => ({ ...m })))
        const current = roundIndex++
        if (current === 0) {
          // Verify delete tools are excluded from request tools
          const toolNames = (opts.tools as Array<{ function: { name: string } }>).map(
            (t) => t.function.name
          )
          expect(toolNames).not.toContain("watchlists_delete")
          expect(toolNames).not.toContain("watchlists_sources_delete")
          expect(toolNames).not.toContain("watchlists_groups_delete")
          expect(toolNames).toContain("web_search")
          expect(toolNames).toContain("watchlists_sources_test")

          return emitStreamChunks(
            [
              {
                chunk: {
                  choices: [
                    {
                      delta: {
                        tool_calls: [
                          {
                            index: 0,
                            id: "call_search",
                            function: {
                              name: "web_search",
                              arguments: '{"query":"ai security rss"}'
                            }
                          }
                        ]
                      }
                    }
                  ]
                }
              }
            ],
            onChunk
          )
        }
        if (current === 1) {
          return emitStreamChunks(
            [
              {
                chunk: {
                  choices: [
                    {
                      delta: {
                        tool_calls: [
                          {
                            index: 0,
                            id: "call_verify",
                            function: {
                              name: "watchlists_sources_test",
                              arguments: '{"url":"https://blog.example.com/rss.xml"}'
                            }
                          }
                        ]
                      }
                    }
                  ]
                }
              }
            ],
            onChunk
          )
        }
        return emitStreamChunks(
          [
            {
              chunk: {
                choices: [{ delta: { content: "Found 1 verified feed for you." } }]
              },
              yieldToken: "Found 1 verified feed for you."
            }
          ],
          onChunk
        )
      }
    )

    mocks.executeMcpTool.mockImplementation(async (payload: { tool_name: string }) => {
      if (payload.tool_name === "web.search") {
        return {
          result: {
            results: [{ title: "Example Blog", url: "https://blog.example.com" }]
          }
        }
      }
      if (payload.tool_name === "watchlists.sources.test") {
        return {
          result: {
            content: [
              {
                type: "text",
                text: JSON.stringify({
                  resolved_url: "https://blog.example.com/rss.xml",
                  source_type: "rss",
                  feed_title: "Example Security Blog",
                  discovered_feeds: [
                    "https://blog.example.com/rss.xml",
                    "https://blog.example.com/atom.xml"
                  ],
                  items: [
                    { title: "Advisory 1", url: "https://blog.example.com/p1" }
                  ]
                })
              }
            ]
          }
        }
      }
      throw new Error(`Unexpected tool ${payload.tool_name}`)
    })

    const { result } = renderHook(() =>
      useWatchlistsDiscoveryChat({
        open: true,
        targetWatchlist: TARGET_WATCHLIST,
        existingSources: [{ url: "https://tracked.example.com/feed.xml" }]
      })
    )

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))

    await act(async () => {
      await result.current.sendMessage("Find AI security RSS feeds")
    })

    expect(mocks.streamMessage).toHaveBeenCalledTimes(3)
    expect(mocks.executeMcpTool).toHaveBeenNthCalledWith(1, {
      tool_name: "web.search",
      arguments: { query: "ai security rss" }
    })
    expect(mocks.executeMcpTool).toHaveBeenNthCalledWith(2, {
      tool_name: "watchlists.sources.test",
      arguments: { url: "https://blog.example.com/rss.xml" }
    })

    // Round 1 messages include assistant tool_calls + role: "tool" echoing chatName "web_search"
    const round1ToolMsg = capturedRoundMessages[1].find((m) => m.role === "tool")
    expect(round1ToolMsg).toMatchObject({
      role: "tool",
      tool_call_id: "call_search",
      name: "web_search"
    })
    // Round 2 messages include role: "tool" echoing chatName "watchlists_sources_test"
    const round2ToolMsg = capturedRoundMessages[2].find(
      (m) => m.role === "tool" && m.tool_call_id === "call_verify"
    )
    expect(round2ToolMsg).toMatchObject({
      role: "tool",
      tool_call_id: "call_verify",
      name: "watchlists_sources_test"
    })

    // Read-only tools must NOT invalidate watchlists cache
    expect(mocks.invalidateWatchlists).not.toHaveBeenCalled()

    const assistantMsg = result.current.messages[1]
    expect(assistantMsg.role).toBe("assistant")
    expect(assistantMsg.content).toBe("Found 1 verified feed for you.")
    expect(assistantMsg.verifiedFeeds).toHaveLength(1)
    expect(assistantMsg.verifiedFeeds?.[0]).toMatchObject({
      resolvedUrl: "https://blog.example.com/rss.xml",
      feedTitle: "Example Security Blog",
      alreadyTracked: false
    })
    // Unverified discoveredFeeds retains atom.xml while removing already-verified rss.xml
    expect(assistantMsg.discoveredFeeds).toEqual([
      "https://blog.example.com/atom.xml"
    ])
    expect(assistantMsg.toolActivities?.map((a) => [a.rawName, a.status])).toEqual([
      ["web.search", "success"],
      ["watchlists.sources.test", "success"]
    ])

    // sessionStorage must never contain raw role:"tool" messages
    const storedRaw = window.sessionStorage.getItem(
      "watchlists:discovery-chat:v1:gen-1:7"
    )
    expect(storedRaw).toBeTruthy()
    expect(storedRaw).not.toContain('"role":"tool"')
  })

  it("caps looping tool rounds at MAX_DISCOVERY_ROUNDS = 6 and adds concise fallback text when content is empty", async () => {
    let callCounter = 0
    mocks.streamMessage.mockImplementation(
      (_messages: ChatMessage[], _opts: unknown, onChunk?: (c: unknown) => Promise<void>) => {
        const idx = callCounter++
        return emitStreamChunks(
          [
            {
              chunk: {
                choices: [
                  {
                    delta: {
                      tool_calls: [
                        {
                          index: 0,
                          id: `call_loop_${idx}`,
                          function: {
                            name: "web_search",
                            arguments: JSON.stringify({ query: `q${idx}` })
                          }
                        }
                      ]
                    }
                  }
                ]
              }
            }
          ],
          onChunk
        )
      }
    )

    mocks.executeMcpTool.mockResolvedValue({ result: { results: [] } })

    const { result } = renderHook(() =>
      useWatchlistsDiscoveryChat({
        open: true,
        targetWatchlist: TARGET_WATCHLIST,
        existingSources: []
      })
    )

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))

    await act(async () => {
      await result.current.sendMessage("Keep searching forever")
    })

    expect(mocks.streamMessage).toHaveBeenCalledTimes(6)
    expect(result.current.isStreaming).toBe(false)
    expect(result.current.messages[1].content.trim().length).toBeGreaterThan(0)
  })

  it("reuses server tool_results when ok:true or rawName===chatName, and falls back to executeMcpTool on normalized dotted failure", async () => {
    let round = 0
    mocks.streamMessage.mockImplementation(
      (_messages: ChatMessage[], _opts: unknown, onChunk?: (c: unknown) => Promise<void>) => {
        if (round++ === 0) {
          return emitStreamChunks(
            [
              {
                chunk: {
                  choices: [
                    {
                      delta: {
                        tool_calls: [
                          {
                            index: 0,
                            id: "srv_ok_test",
                            function: {
                              name: "watchlists_sources_test",
                              arguments: '{"url":"https://srv-ok.example/rss.xml"}'
                            }
                          },
                          {
                            index: 1,
                            id: "srv_fail_dotted",
                            function: {
                              name: "watchlists_sources_test",
                              arguments: '{"url":"https://fallback.example/rss.xml"}'
                            }
                          },
                          {
                            index: 2,
                            id: "srv_fail_exact",
                            function: {
                              name: "web_search",
                              arguments: '{"query":"test"}'
                            }
                          }
                        ]
                      }
                    }
                  ]
                }
              },
              {
                chunk: {
                  tool_results: [
                    {
                      tool_call_id: "srv_ok_test",
                      name: "watchlists_sources_test",
                      ok: true,
                      result: {
                        resolved_url: "https://srv-ok.example/rss.xml",
                        feed_title: "Server Verified Feed",
                        items: [{ title: "Story 1" }]
                      }
                    },
                    {
                      tool_call_id: "srv_fail_dotted",
                      name: "watchlists_sources_test",
                      ok: false,
                      error: "Unknown tool watchlists_sources_test"
                    },
                    {
                      tool_call_id: "srv_fail_exact",
                      name: "web_search",
                      ok: false,
                      error: "Web search disabled on server"
                    }
                  ]
                }
              }
            ],
            onChunk
          )
        }
        return emitStreamChunks(
          [{ chunk: { choices: [{ delta: { content: "Done." } }] }, yieldToken: "Done." }],
          onChunk
        )
      }
    )

    // Give web_search an exact matching rawName === chatName ("web_search")
    mocks.fetchMcpTools.mockResolvedValueOnce([
      { name: "web_search", canExecute: true },
      { name: "watchlists.sources.test", canExecute: true }
    ])

    mocks.executeMcpTool.mockResolvedValueOnce({
      result: {
        resolved_url: "https://fallback.example/rss.xml",
        feed_title: "Client Fallback Feed",
        items: [{ title: "Fallback Story" }]
      }
    })

    const { result } = renderHook(() =>
      useWatchlistsDiscoveryChat({
        open: true,
        targetWatchlist: TARGET_WATCHLIST,
        existingSources: []
      })
    )

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))

    await act(async () => {
      await result.current.sendMessage("Verify feeds")
    })

    // Only srv_fail_dotted (rawName !== chatName and ok: false) falls through to client executeMcpTool!
    expect(mocks.executeMcpTool).toHaveBeenCalledTimes(1)
    expect(mocks.executeMcpTool).toHaveBeenCalledWith({
      tool_name: "watchlists.sources.test",
      arguments: { url: "https://fallback.example/rss.xml" }
    })

    const verifiedUrls = result.current.messages[1].verifiedFeeds?.map(
      (f) => f.resolvedUrl
    )
    expect(verifiedUrls).toEqual([
      "https://srv-ok.example/rss.xml",
      "https://fallback.example/rss.xml"
    ])
  })

  it("executes parallel read-only tools with bounded concurrency <= 3 and executes mutating tools strictly sequentially while invalidating watchlists", async () => {
    let round = 0
    mocks.streamMessage.mockImplementation(
      (_messages: ChatMessage[], _opts: unknown, onChunk?: (c: unknown) => Promise<void>) => {
        if (round++ === 0) {
          // Round 0: 5 read-only calls
          const deltas = Array.from({ length: 5 }, (_, idx) => ({
            index: idx,
            id: `ro_${idx}`,
            function: {
              name: "watchlists_sources_test",
              arguments: JSON.stringify({ url: `https://feed-${idx}.example/rss.xml` })
            }
          }))
          return emitStreamChunks(
            [{ chunk: { choices: [{ delta: { tool_calls: deltas } }] } }],
            onChunk
          )
        }
        if (round === 2) {
          // Round 1: 3 mutating calls
          return emitStreamChunks(
            [
              {
                chunk: {
                  choices: [
                    {
                      delta: {
                        tool_calls: [
                          {
                            index: 0,
                            id: "mut_0",
                            function: {
                              name: "watchlists_groups_create",
                              arguments: '{"name":"Security"}'
                            }
                          },
                          {
                            index: 1,
                            id: "mut_1",
                            function: {
                              name: "watchlists_sources_create",
                              arguments: '{"name":"Feed 0","url":"https://feed-0.example/rss.xml"}'
                            }
                          },
                          {
                            index: 2,
                            id: "mut_2",
                            function: {
                              name: "watchlists_sources_update",
                              arguments: '{"source_id":1,"active":true}'
                            }
                          }
                        ]
                      }
                    }
                  ]
                }
              }
            ],
            onChunk
          )
        }
        return emitStreamChunks(
          [{ chunk: { choices: [{ delta: { content: "All set!" } }] }, yieldToken: "All set!" }],
          onChunk
        )
      }
    )

    let activeReads = 0
    let maxConcurrentReads = 0
    let activeMutations = 0
    let maxConcurrentMutations = 0
    const mutationOrder: string[] = []

    mocks.executeMcpTool.mockImplementation(
      async (payload: { tool_name: string; arguments: Record<string, unknown> }) => {
        if (payload.tool_name === "watchlists.sources.test") {
          activeReads += 1
          maxConcurrentReads = Math.max(maxConcurrentReads, activeReads)
          await new Promise((r) => setTimeout(r, 15))
          activeReads -= 1
          return {
            result: {
              resolved_url: payload.arguments.url,
              items: [{ title: "Item" }]
            }
          }
        }
        activeMutations += 1
        maxConcurrentMutations = Math.max(maxConcurrentMutations, activeMutations)
        mutationOrder.push(`start:${payload.tool_name}`)
        await new Promise((r) => setTimeout(r, 10))
        mutationOrder.push(`end:${payload.tool_name}`)
        activeMutations -= 1
        return { result: { ok: true, id: 1 } }
      }
    )

    const { result } = renderHook(() =>
      useWatchlistsDiscoveryChat({
        open: true,
        targetWatchlist: TARGET_WATCHLIST,
        existingSources: []
      })
    )

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))

    await act(async () => {
      await result.current.sendMessage("Test 5 feeds then create them")
    })

    expect(maxConcurrentReads).toBeLessThanOrEqual(3)
    expect(maxConcurrentReads).toBe(3)
    expect(maxConcurrentMutations).toBe(1)
    expect(mutationOrder).toEqual([
      "start:watchlists.groups.create",
      "end:watchlists.groups.create",
      "start:watchlists.sources.create",
      "end:watchlists.sources.create",
      "start:watchlists.sources.update",
      "end:watchlists.sources.update"
    ])
    expect(mocks.invalidateWatchlists).toHaveBeenCalledTimes(1)
  })

  it("blocks hallucinated delete tools, malformed JSON arguments, and calls exceeding maxToolCallsPerTurn budget", async () => {
    mocks.maxToolCallsPerTurn = 1
    const round1Messages: ChatMessage[] = []
    let round = 0

    mocks.streamMessage.mockImplementation(
      (messages: ChatMessage[], _opts: unknown, onChunk?: (c: unknown) => Promise<void>) => {
        if (round === 1) {
          round1Messages.push(...messages)
        }
        if (round++ === 0) {
          return emitStreamChunks(
            [
              {
                chunk: {
                  choices: [
                    {
                      delta: {
                        tool_calls: [
                          {
                            index: 0,
                            id: "call_delete",
                            function: {
                              name: "watchlists_delete",
                              arguments: '{"watchlist_id":7}'
                            }
                          },
                          {
                            index: 1,
                            id: "call_bad_json",
                            function: {
                              name: "watchlists_sources_test",
                              arguments: '{"url":'
                            }
                          },
                          {
                            index: 2,
                            id: "call_within_budget",
                            function: {
                              name: "web_search",
                              arguments: '{"query":"ok"}'
                            }
                          },
                          {
                            index: 3,
                            id: "call_over_budget",
                            function: {
                              name: "web_search",
                              arguments: '{"query":"over"}'
                            }
                          }
                        ]
                      }
                    }
                  ]
                }
              }
            ],
            onChunk
          )
        }
        return emitStreamChunks(
          [{ chunk: { choices: [{ delta: { content: "Handled safely." } }] }, yieldToken: "Handled safely." }],
          onChunk
        )
      }
    )

    mocks.executeMcpTool.mockResolvedValue({ result: { results: [] } })

    const { result } = renderHook(() =>
      useWatchlistsDiscoveryChat({
        open: true,
        targetWatchlist: TARGET_WATCHLIST,
        existingSources: []
      })
    )

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))

    await act(async () => {
      await result.current.sendMessage("Run dangerous and over-budget tools")
    })

    // Only call_within_budget should execute!
    expect(mocks.executeMcpTool).toHaveBeenCalledTimes(1)
    expect(mocks.executeMcpTool).toHaveBeenCalledWith({
      tool_name: "web.search",
      arguments: { query: "ok" }
    })

    const toolMessages = round1Messages.filter((m) => m.role === "tool")
    expect(toolMessages.map((m) => m.tool_call_id)).toEqual([
      "call_delete",
      "call_bad_json",
      "call_within_budget",
      "call_over_budget"
    ])
    expect(JSON.parse(toolMessages[0].content)).toMatchObject({ ok: false })
    expect(JSON.parse(toolMessages[1].content)).toMatchObject({ ok: false })
    expect(JSON.parse(toolMessages[3].content)).toEqual({
      ok: false,
      error: "Tool call limit reached for this turn."
    })
  })

  it("aborts streaming on stopStreaming, isolates sessionStorage by accountKey & watchlist, syncs alreadyTracked, and enforces 40-message / 200 KiB bounds", async () => {
    const streamGate = createDeferred<void>()
    let capturedSignal: AbortSignal | undefined

    mocks.streamMessage.mockImplementation(
      async function* (
        _messages: ChatMessage[],
        opts: { signal?: AbortSignal },
        onChunk?: (c: unknown) => Promise<void>
      ) {
        capturedSignal = opts.signal
        const chunk1 = { choices: [{ delta: { content: "Partial " } }] }
        if (onChunk) await onChunk(chunk1)
        yield "Partial "
        await streamGate.promise
        if (!opts.signal?.aborted) {
          const chunk2 = { choices: [{ delta: { content: "Ignored" } }] }
          if (onChunk) await onChunk(chunk2)
          yield "Ignored"
        }
      }
    )

    const { result, rerender } = renderHook(
      (props: UseWatchlistsDiscoveryChatOptions) => useWatchlistsDiscoveryChat(props),
      {
        initialProps: {
          open: true,
          targetWatchlist: TARGET_WATCHLIST,
          existingSources: [],
          accountKey: "acct-a"
        }
      }
    )

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))

    let sendPromise!: Promise<void>
    act(() => {
      sendPromise = result.current.sendMessage("Start stream")
    })

    await waitFor(() => expect(result.current.isStreaming).toBe(true))
    expect(capturedSignal?.aborted).toBe(false)

    act(() => {
      result.current.stopStreaming()
    })

    expect(capturedSignal?.aborted).toBe(true)
    expect(result.current.isStreaming).toBe(false)

    streamGate.resolve()
    await act(async () => {
      await sendPromise
    })
    expect(result.current.messages[1].content).toBe("Partial ")

    // Test pre-populated sessionStorage bounds & sanitization when switching watchlist
    const oversizedList = Array.from({ length: 45 }, (_, index) => ({
      id: `m-${index}`,
      role: index % 2 === 0 ? "user" : "assistant",
      content: `Message ${index} ` + "x".repeat(6000),
      createdAt: index + 1,
      toolActivities: [
        {
          id: `t-${index}`,
          chatName: "web_search",
          rawName: "web.search",
          label: "web.search",
          status: "running"
        },
        {
          id: `t-done-${index}`,
          chatName: "web_search",
          rawName: "web.search",
          label: "web.search",
          status: "success"
        }
      ],
      verifiedFeeds: [
        {
          resolvedUrl: "https://tracked-later.example/rss.xml",
          sourceType: "rss",
          suggestedName: "Tracked Later",
          feedTitle: "Tracked Later",
          itemCount: 3,
          headlines: [],
          alreadyTracked: false,
          adding: true
        }
      ]
    }))

    // Add a bogus raw role:"tool" entry into storage to ensure loader drops it too
    window.sessionStorage.setItem(
      "watchlists:discovery-chat:v1:acct-a:all",
      JSON.stringify([
        ...oversizedList,
        { id: "tool-blob", role: "tool", content: "secret", createdAt: 999 }
      ])
    )

    rerender({
      open: true,
      targetWatchlist: null,
      existingSources: [{ url: "https://tracked-later.example/rss.xml" }],
      accountKey: "acct-a"
    })

    expect(result.current.messages.every((m) => m.role !== ("tool" as string))).toBe(
      true
    )
    expect(
      result.current.messages[0]?.verifiedFeeds?.[0]?.alreadyTracked
    ).toBe(true)

    const persistedAll = window.sessionStorage.getItem(
      "watchlists:discovery-chat:v1:acct-a:all"
    )
    expect(persistedAll).toBeTruthy()
    const parsedAll = JSON.parse(persistedAll!) as Array<{
      role: string
      toolActivities?: Array<{ status: string }>
      verifiedFeeds?: Array<{ adding?: boolean }>
    }>
    expect(parsedAll.length).toBeLessThanOrEqual(40)
    expect(new TextEncoder().encode(persistedAll!).length).toBeLessThanOrEqual(
      200 * 1024
    )
    expect(
      parsedAll.every(
        (m) =>
          (m.role === "user" || m.role === "assistant") &&
          (m.toolActivities ?? []).every((a) => a.status !== "running") &&
          (m.verifiedFeeds ?? []).every((f) => f.adding !== true)
      )
    ).toBe(true)

    // Switch accountKey -> isolated storage
    rerender({
      open: true,
      targetWatchlist: null,
      existingSources: [],
      accountKey: "acct-b"
    })
    expect(result.current.messages).toEqual([])

    // Clear chat removes storage key cleanly
    rerender({
      open: true,
      targetWatchlist: TARGET_WATCHLIST,
      existingSources: [],
      accountKey: "acct-a"
    })
    expect(result.current.messages.length).toBeGreaterThan(0)
    act(() => {
      result.current.clearChat()
    })
    expect(result.current.messages).toEqual([])
    expect(
      window.sessionStorage.getItem("watchlists:discovery-chat:v1:acct-a:7")
    ).toBeNull()
  })

  it("supports addVerifiedFeed (including omitting watchlist_id when targetWatchlist is null), addAllVerifiedFeeds, testUrlInline, and buildOpenInChatPayload", async () => {
    const candidateA: VerifiedFeedCandidate = {
      resolvedUrl: "https://alpha.example/rss.xml",
      sourceType: "rss",
      suggestedName: "Alpha Feed",
      feedTitle: "Alpha Feed",
      itemCount: 4,
      headlines: [{ title: "Alpha Post" }],
      alreadyTracked: false
    }
    const candidateB: VerifiedFeedCandidate = {
      resolvedUrl: "https://beta.example/atom.xml",
      sourceType: "rss",
      suggestedName: "Beta Feed",
      feedTitle: "Beta Feed",
      itemCount: 2,
      headlines: [{ title: "Beta Post" }],
      alreadyTracked: false
    }
    const candidateTracked: VerifiedFeedCandidate = {
      resolvedUrl: "https://existing.example/rss.xml",
      sourceType: "rss",
      suggestedName: "Already Tracked",
      feedTitle: "Already Tracked",
      itemCount: 1,
      headlines: [],
      alreadyTracked: true
    }

    // Seed an assistant message in sessionStorage with candidateA + untested discovered feed
    window.sessionStorage.setItem(
      "watchlists:discovery-chat:v1:gen-1:all",
      JSON.stringify([
        {
          id: "u1",
          role: "user",
          content: "Find news feeds",
          createdAt: 100
        },
        {
          id: "a1",
          role: "assistant",
          content: "Check https://beta.example/atom.xml",
          createdAt: 200,
          verifiedFeeds: [candidateA, candidateTracked],
          discoveredFeeds: ["https://beta.example/atom.xml"]
        }
      ])
    )

    const previewBeta: JobPreviewResult = {
      items: [
        {
          source_id: 0,
          source_type: "rss",
          title: "Beta Headline",
          url: "https://beta.example/post-1",
          decision: "ingest"
        }
      ],
      total: 1,
      ingestable: 1,
      filtered: 0,
      feed_title: "Beta Feed",
      diagnostics: {
        fetch_error: null,
        suggested_feed_urls: ["https://beta.example/extra.xml"]
      }
    }
    mocks.testWatchlistSourceDraft.mockResolvedValueOnce(previewBeta)

    const { result, rerender } = renderHook(
      (props: UseWatchlistsDiscoveryChatOptions) => useWatchlistsDiscoveryChat(props),
      {
        initialProps: {
          open: true,
          targetWatchlist: null,
          existingSources: [{ url: "https://existing.example/rss.xml" }]
        }
      }
    )

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))

    // 1) testUrlInline promotes beta.example/atom.xml from discoveredFeeds into verifiedFeeds
    await act(async () => {
      await result.current.testUrlInline("https://beta.example/atom.xml", "a1", "rss")
    })

    expect(mocks.testWatchlistSourceDraft).toHaveBeenCalledWith(
      { url: "https://beta.example/atom.xml", source_type: "rss" },
      { limit: 10 }
    )
    expect(
      result.current.messages[1].verifiedFeeds?.map((f) => f.resolvedUrl)
    ).toEqual([
      "https://alpha.example/rss.xml",
      "https://existing.example/rss.xml",
      "https://beta.example/atom.xml"
    ])
    expect(result.current.messages[1].discoveredFeeds).toEqual([
      "https://beta.example/extra.xml"
    ])

    // 2) addVerifiedFeed with targetWatchlist === null omits watchlist_id
    let addedOne = false
    await act(async () => {
      addedOne = await result.current.addVerifiedFeed(candidateA, "  Custom Alpha  ")
    })
    expect(addedOne).toBe(true)
    expect(mocks.createWatchlistSource).toHaveBeenCalledTimes(1)
    const createPayload = mocks.createWatchlistSource.mock.calls[0][0] as Record<
      string,
      unknown
    >
    expect(createPayload).toEqual({
      name: "Custom Alpha",
      url: "https://alpha.example/rss.xml",
      source_type: "rss",
      active: true
    })
    expect("watchlist_id" in createPayload).toBe(false)
    expect(mocks.invalidateWatchlists).toHaveBeenCalledTimes(1)
    expect(result.current.messages[1].verifiedFeeds?.[0]).toMatchObject({
      added: true,
      alreadyTracked: true
    })

    // 3) Switch to specific targetWatchlist and test addAllVerifiedFeeds
    window.sessionStorage.setItem(
      "watchlists:discovery-chat:v1:gen-1:7",
      JSON.stringify([
        { id: "u2", role: "user", content: "More feeds", createdAt: 100 },
        {
          id: "a2",
          role: "assistant",
          content: "Verified two more",
          createdAt: 200,
          verifiedFeeds: [candidateA, candidateB, candidateTracked]
        }
      ])
    )
    rerender({
      open: true,
      targetWatchlist: TARGET_WATCHLIST,
      existingSources: [{ url: "https://existing.example/rss.xml" }]
    })

    mocks.bulkCreateSources.mockResolvedValueOnce({
      items: [
        {
          id: 201,
          name: "Alpha Override",
          url: "https://alpha.example/rss.xml",
          status: "created"
        },
        {
          id: 202,
          name: "Beta Feed",
          url: "https://beta.example/atom.xml",
          status: "created"
        }
      ],
      total: 2,
      created: 2,
      errors: 0
    })

    let batchResult!: { created: number; existing: number; failed: number }
    await act(async () => {
      batchResult = await result.current.addAllVerifiedFeeds(
        [candidateA, candidateB, candidateTracked],
        { "https://alpha.example/rss.xml": "Alpha Override" }
      )
    })

    expect(mocks.bulkCreateSources).toHaveBeenCalledWith([
      {
        name: "Alpha Override",
        url: "https://alpha.example/rss.xml",
        source_type: "rss",
        active: true,
        watchlist_id: 7
      },
      {
        name: "Beta Feed",
        url: "https://beta.example/atom.xml",
        source_type: "rss",
        active: true,
        watchlist_id: 7
      }
    ])
    expect(batchResult).toEqual({ created: 2, existing: 1, failed: 0 })
    expect(mocks.invalidateWatchlists).toHaveBeenCalledTimes(2)
    expect(
      result.current.messages[1].verifiedFeeds?.every(
        (f) => f.alreadyTracked === true
      )
    ).toBe(true)

    // 4) buildOpenInChatPayload summarizes context and verified URLs
    const handoff = result.current.buildOpenInChatPayload()
    expect(handoff).toMatchObject({
      kind: "discovery",
      watchlistName: "AI Security",
      verifiedUrls: [
        "https://alpha.example/rss.xml",
        "https://beta.example/atom.xml",
        "https://existing.example/rss.xml"
      ]
    })
    expect(handoff?.customPrompt).toContain("More feeds")
  })

  it("guards against empty input, missing activeModel, concurrent sends, unsafe inline URLs, and handles stream/storage/action errors gracefully", async () => {
    mocks.selectedModel = null
    const { result, rerender } = renderHook(
      (props: UseWatchlistsDiscoveryChatOptions) => useWatchlistsDiscoveryChat(props),
      {
        initialProps: {
          open: true,
          targetWatchlist: TARGET_WATCHLIST,
          existingSources: []
        }
      }
    )

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))
    expect(result.current.buildOpenInChatPayload()).toBeNull()

    // Missing activeModel guard
    await act(async () => {
      await result.current.sendMessage("Find feeds")
    })
    expect(mocks.streamMessage).not.toHaveBeenCalled()
    expect(result.current.messages).toEqual([])

    // Empty / whitespace input guard
    mocks.selectedModel = "tldw:gpt-4o"
    rerender({
      open: true,
      targetWatchlist: TARGET_WATCHLIST,
      existingSources: []
    })
    await act(async () => {
      await result.current.sendMessage("   \n\t  ")
    })
    expect(mocks.streamMessage).not.toHaveBeenCalled()

    // Concurrent sendMessage guard & tldw: prefix normalization
    const firstTurnGate = createDeferred<void>()
    mocks.streamMessage.mockImplementationOnce(
      async function* (
        _messages: ChatMessage[],
        opts: { model: string },
        onChunk?: (c: unknown) => Promise<void>
      ) {
        expect(opts.model).toBe("gpt-4o")
        await firstTurnGate.promise
        const chunk = { choices: [{ delta: { content: "First reply" } }] }
        if (onChunk) await onChunk(chunk)
        yield "First reply"
      }
    )

    let firstPromise!: Promise<void>
    act(() => {
      firstPromise = result.current.sendMessage("First query")
    })
    await waitFor(() => expect(result.current.isStreaming).toBe(true))

    await act(async () => {
      await result.current.sendMessage("Concurrent query should be ignored")
    })
    expect(mocks.streamMessage).toHaveBeenCalledTimes(1)

    firstTurnGate.resolve()
    await act(async () => {
      await firstPromise
    })
    expect(result.current.messages).toHaveLength(2)

    // Unsafe URL in testUrlInline is ignored
    await act(async () => {
      await result.current.testUrlInline("javascript:alert(1)", result.current.messages[1].id)
    })
    expect(mocks.testWatchlistSourceDraft).not.toHaveBeenCalled()

    // Non-abort stream error sets error on hook and assistant message
    mocks.streamMessage.mockImplementationOnce(async function* () {
      yield ""
      throw new Error("Upstream LLM timeout")
    })
    await act(async () => {
      await result.current.sendMessage("Trigger failure")
    })
    expect(result.current.error).toBe("Upstream LLM timeout")
    expect(result.current.messages[3].error).toBe("Upstream LLM timeout")
    expect(result.current.isStreaming).toBe(false)

    // Storage QuotaExceededError / SecurityError fails silently
    const setItemSpy = vi
      .spyOn(Storage.prototype, "setItem")
      .mockImplementation(() => {
        throw new DOMException("Quota exceeded", "QuotaExceededError")
      })
    mocks.streamMessage.mockImplementationOnce(
      (_m: ChatMessage[], _o: unknown, onChunk?: (c: unknown) => Promise<void>) =>
        emitStreamChunks(
          [{ chunk: { choices: [{ delta: { content: "Still works" } }] }, yieldToken: "Still works" }],
          onChunk
        )
    )
    await act(async () => {
      await result.current.sendMessage("After storage error")
    })
    expect(result.current.error).toBeNull()
    expect(result.current.messages[5].content).toBe("Still works")
    setItemSpy.mockRestore()

    // accountGeneration change aborts active stream cleanly
    const genAbortGate = createDeferred<void>()
    let genAbortSignal: AbortSignal | undefined
    mocks.streamMessage.mockImplementationOnce(
      async function* (
        _m: ChatMessage[],
        opts: { signal?: AbortSignal }
      ) {
        genAbortSignal = opts.signal
        await genAbortGate.promise
        yield "Should not attach"
      }
    )
    let genTurnPromise!: Promise<void>
    act(() => {
      genTurnPromise = result.current.sendMessage("Before account switch")
    })
    await waitFor(() => expect(result.current.isStreaming).toBe(true))

    mocks.accountGeneration = 99
    mocks.boundaryGeneration = 99
    rerender({
      open: true,
      targetWatchlist: TARGET_WATCHLIST,
      existingSources: []
    })
    expect(genAbortSignal?.aborted).toBe(true)
    expect(result.current.isStreaming).toBe(false)
    expect(result.current.messages).toEqual([])
    genAbortGate.resolve()
    await act(async () => {
      await genTurnPromise
    })
    expect(result.current.messages).toEqual([])

    // addVerifiedFeed & addAllVerifiedFeeds error paths & watchlist_id omitted when null
    const candidate: VerifiedFeedCandidate = {
      resolvedUrl: "https://fail.example/rss.xml",
      sourceType: "rss",
      suggestedName: "Fail Feed",
      feedTitle: "Fail Feed",
      itemCount: 1,
      headlines: [],
      alreadyTracked: false
    }
    mocks.createWatchlistSource.mockRejectedValueOnce(new Error("Server error 500"))
    let addOk = true
    await act(async () => {
      addOk = await result.current.addVerifiedFeed(candidate)
    })
    expect(addOk).toBe(false)
    expect(result.current.error).toBe("Server error 500")

    // Re-switch to null targetWatchlist and verify addAllVerifiedFeeds omits watchlist_id
    rerender({
      open: true,
      targetWatchlist: null,
      existingSources: []
    })
    mocks.bulkCreateSources.mockResolvedValueOnce({
      items: [
        {
          url: "https://fail.example/rss.xml",
          status: "error",
          error: "duplicate_source"
        }
      ],
      total: 1,
      created: 0,
      errors: 1
    })
    let bulkRes!: { created: number; existing: number; failed: number }
    await act(async () => {
      bulkRes = await result.current.addAllVerifiedFeeds([candidate])
    })
    expect(mocks.bulkCreateSources).toHaveBeenCalledWith([
      {
        name: "Fail Feed",
        url: "https://fail.example/rss.xml",
        source_type: "rss",
        active: true
      }
    ])
    expect(bulkRes).toEqual({ created: 0, existing: 1, failed: 0 })
  })

  it("caps persisted sessionStorage history at MAX_PERSISTED_MESSAGES = 40 even for small messages", async () => {
    const smallMessages = Array.from({ length: 45 }, (_, index) => ({
      id: `small-${index}`,
      role: index % 2 === 0 ? "user" : "assistant",
      content: `msg-${index}`,
      createdAt: index + 1
    }))
    window.sessionStorage.setItem(
      "watchlists:discovery-chat:v1:gen-1:7",
      JSON.stringify(smallMessages)
    )

    const { result } = renderHook(() =>
      useWatchlistsDiscoveryChat({
        open: true,
        targetWatchlist: TARGET_WATCHLIST,
        existingSources: []
      })
    )

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))
    expect(result.current.messages).toHaveLength(40)
    expect(result.current.messages[0].id).toBe("small-5")
    expect(result.current.messages[39].id).toBe("small-44")
  })

  it("preserves provider-qualified model prefix over stale storeApiProvider and inline model namespaces using real resolveApiProviderForModel", async () => {
    const actualResolveApiProvider = await vi.importActual<
      typeof import("@/utils/resolve-api-provider")
    >("@/utils/resolve-api-provider")
    mocks.resolveApiProviderForModel.mockImplementation((...args: unknown[]) =>
      actualResolveApiProvider.resolveApiProviderForModel(
        ...(args as Parameters<
          typeof actualResolveApiProvider.resolveApiProviderForModel
        >)
      )
    )

    mocks.streamMessage.mockImplementation(
      (_messages: ChatMessage[], _opts: unknown, onChunk?: (c: unknown) => Promise<void>) =>
        emitStreamChunks(
          [{ chunk: { choices: [{ delta: { content: "Ok." } }] }, yieldToken: "Ok." }],
          onChunk
        )
    )

    // Case 1: openrouter:anthropic/claude-3.5-sonnet must route to openrouter (not anthropic)
    mocks.selectedModel = "openrouter:anthropic/claude-3.5-sonnet"
    mocks.storeApiProvider = undefined

    const { result, rerender } = renderHook(
      (props: UseWatchlistsDiscoveryChatOptions) => useWatchlistsDiscoveryChat(props),
      {
        initialProps: {
          open: true,
          targetWatchlist: TARGET_WATCHLIST,
          existingSources: []
        }
      }
    )

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))

    await act(async () => {
      await result.current.sendMessage("Test OpenRouter routing")
    })

    expect(mocks.streamMessage).toHaveBeenCalledTimes(1)
    expect(mocks.streamMessage.mock.calls[0][1]).toMatchObject({
      model: "anthropic/claude-3.5-sonnet",
      apiProvider: "openrouter"
    })

    // Case 2: openai:gpt-4o with stale storeApiProvider = "ollama" must route to openai (not ollama)
    mocks.selectedModel = "openai:gpt-4o"
    mocks.storeApiProvider = "ollama"
    rerender({
      open: true,
      targetWatchlist: TARGET_WATCHLIST,
      existingSources: []
    })

    await act(async () => {
      await result.current.sendMessage("Test OpenAI precedence over storeApiProvider")
    })

    expect(mocks.streamMessage).toHaveBeenCalledTimes(2)
    expect(mocks.streamMessage.mock.calls[1][1]).toMatchObject({
      model: "gpt-4o",
      apiProvider: "openai"
    })
  })

  it("unwraps server tool_results MCP content/result envelopes before storing role:tool payloads and checking extractToolErrorText", async () => {
    const capturedRoundMessages: ChatMessage[][] = []
    let round = 0
    mocks.streamMessage.mockImplementation(
      (messages: ChatMessage[], _opts: unknown, onChunk?: (c: unknown) => Promise<void>) => {
        capturedRoundMessages.push(messages.map((m) => ({ ...m })))
        if (round++ === 0) {
          return emitStreamChunks(
            [
              {
                chunk: {
                  choices: [
                    {
                      delta: {
                        tool_calls: [
                          {
                            index: 0,
                            id: "srv_mcp_404",
                            function: {
                              name: "watchlists_sources_test",
                              arguments: '{"url":"https://missing.example/rss.xml"}'
                            }
                          }
                        ]
                      }
                    }
                  ]
                }
              },
              {
                chunk: {
                  tool_results: [
                    {
                      tool_call_id: "srv_mcp_404",
                      name: "watchlists.sources.test",
                      ok: true,
                      result: {
                        content: [
                          {
                            type: "json",
                            json: {
                              resolved_url: "https://missing.example/rss.xml",
                              items: [],
                              diagnostics: { fetch_error: "404 Not Found" }
                            }
                          }
                        ],
                        module: "watchlists"
                      }
                    }
                  ]
                }
              }
            ],
            onChunk
          )
        }
        return emitStreamChunks(
          [{ chunk: { choices: [{ delta: { content: "Feed returned 404." } }] }, yieldToken: "Feed returned 404." }],
          onChunk
        )
      }
    )

    const { result } = renderHook(() =>
      useWatchlistsDiscoveryChat({
        open: true,
        targetWatchlist: TARGET_WATCHLIST,
        existingSources: []
      })
    )

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))

    await act(async () => {
      await result.current.sendMessage("Verify https://missing.example/rss.xml")
    })

    expect(mocks.executeMcpTool).not.toHaveBeenCalled()

    const activity = result.current.messages[1]?.toolActivities?.[0]
    expect(activity).toMatchObject({
      rawName: "watchlists.sources.test",
      status: "error",
      error: "404 Not Found"
    })
    expect(result.current.messages[1]?.verifiedFeeds).toBeUndefined()

    const toolMsg = capturedRoundMessages[1]?.find((m) => m.role === "tool")
    expect(toolMsg).toBeDefined()
    const parsedToolMsg = JSON.parse(toolMsg!.content) as Record<string, unknown>
    expect(parsedToolMsg).toEqual({
      resolved_url: "https://missing.example/rss.xml",
      items: [],
      diagnostics: { fetch_error: "404 Not Found" }
    })
    expect("content" in parsedToolMsg).toBe(false)
    expect("module" in parsedToolMsg).toBe(false)
  })

  it("does not poison per-account toolset cache when fetchMcpTools rejects or returns empty, and retries cleanly on reopen", async () => {
    mocks.fetchMcpTools
      .mockRejectedValueOnce(new Error("Network offline"))
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce(DEFAULT_TOOLS)

    const { result, rerender } = renderHook(
      (props: UseWatchlistsDiscoveryChatOptions) => useWatchlistsDiscoveryChat(props),
      {
        initialProps: {
          open: true,
          targetWatchlist: TARGET_WATCHLIST,
          existingSources: []
        }
      }
    )

    // 1) Initial fetch rejects -> toolsLoaded stays false, cache is not poisoned
    await waitFor(() => expect(mocks.fetchMcpTools).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(result.current.toolsLoading).toBe(false))
    expect(result.current.toolsLoaded).toBe(false)

    // 2) Close and reopen -> retries; empty [] response is not cached either
    rerender({
      open: false,
      targetWatchlist: TARGET_WATCHLIST,
      existingSources: []
    })
    rerender({
      open: true,
      targetWatchlist: TARGET_WATCHLIST,
      existingSources: []
    })
    await waitFor(() => expect(mocks.fetchMcpTools).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(result.current.toolsLoading).toBe(false))

    // 3) Close and reopen again -> retries and loads full tools cleanly
    rerender({
      open: false,
      targetWatchlist: TARGET_WATCHLIST,
      existingSources: []
    })
    rerender({
      open: true,
      targetWatchlist: TARGET_WATCHLIST,
      existingSources: []
    })
    await waitFor(() => expect(mocks.fetchMcpTools).toHaveBeenCalledTimes(3))
    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))
    expect(result.current.capabilities).toEqual({
      canVerifyFeeds: true,
      canWebSearch: true,
      canManageWatchlists: true
    })
  })

  it("surfaces diagnostics.fetch_error in testUrlInline when preview has no verified or discovered feeds, while still merging discoveredFeeds if present", async () => {
    window.sessionStorage.setItem(
      "watchlists:discovery-chat:v1:gen-1:7",
      JSON.stringify([
        { id: "u1", role: "user", content: "Check URL", createdAt: 100 },
        {
          id: "a1",
          role: "assistant",
          content: "Try https://broken.example/rss.xml or https://site.example",
          createdAt: 200
        }
      ])
    )

    mocks.testWatchlistSourceDraft.mockResolvedValueOnce({
      items: [],
      total: 0,
      ingestable: 0,
      filtered: 0,
      diagnostics: { fetch_error: "404 Not Found" }
    } satisfies JobPreviewResult)

    const { result } = renderHook(() =>
      useWatchlistsDiscoveryChat({
        open: true,
        targetWatchlist: TARGET_WATCHLIST,
        existingSources: []
      })
    )

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))

    await act(async () => {
      await result.current.testUrlInline("https://broken.example/rss.xml", "a1")
    })

    expect(result.current.error).toContain("404 Not Found")

    // When diagnostics includes suggested_feed_urls alongside fetch_error, still merge discoveredFeeds
    mocks.testWatchlistSourceDraft.mockResolvedValueOnce({
      items: [],
      total: 0,
      ingestable: 0,
      filtered: 0,
      diagnostics: {
        fetch_error: "HTML page, not a feed",
        suggested_feed_urls: ["https://site.example/feed.xml"]
      }
    } satisfies JobPreviewResult)

    await act(async () => {
      await result.current.testUrlInline("https://site.example", "a1")
    })

    expect(result.current.error).toBeNull()
    expect(result.current.messages[1].discoveredFeeds).toEqual([
      "https://site.example/feed.xml"
    ])
  })

  it("does not fall back across providers in findCatalogModelForSelection when targetProvider does not match", async () => {
    mocks.selectedModel = "openai:gpt-4o"
    mocks.catalogModels = [
      {
        model: "gpt-4o",
        provider: "ollama",
        details: { capabilities: ["chat"] }
      }
    ]

    const { result } = renderHook(() =>
      useWatchlistsDiscoveryChat({
        open: true,
        targetWatchlist: TARGET_WATCHLIST,
        existingSources: []
      })
    )

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))
    expect(result.current.modelSupportsTools).toBe(true)
  })

  it("migrates active :all session to materialized default watchlist when adding the first feed for a 0-watchlist user", async () => {
    const feed1: VerifiedFeedCandidate = {
      resolvedUrl: "https://one.example/rss.xml",
      sourceType: "rss",
      suggestedName: "Feed One",
      feedTitle: "Feed One",
      itemCount: 3,
      headlines: [{ title: "Story 1" }],
      alreadyTracked: false
    }
    const feed2: VerifiedFeedCandidate = {
      resolvedUrl: "https://two.example/atom.xml",
      sourceType: "rss",
      suggestedName: "Feed Two",
      feedTitle: "Feed Two",
      itemCount: 2,
      headlines: [{ title: "Story 2" }],
      alreadyTracked: false
    }

    let round = 0
    mocks.streamMessage.mockImplementation(
      (_m: ChatMessage[], _o: unknown, onChunk?: (c: unknown) => Promise<void>) => {
        if (round++ === 0) {
          return emitStreamChunks(
            [
              {
                chunk: {
                  choices: [
                    {
                      delta: {
                        tool_calls: [
                          {
                            index: 0,
                            id: "test_1",
                            function: {
                              name: "watchlists_sources_test",
                              arguments: '{"url":"https://one.example/rss.xml"}'
                            }
                          },
                          {
                            index: 1,
                            id: "test_2",
                            function: {
                              name: "watchlists_sources_test",
                              arguments: '{"url":"https://two.example/atom.xml"}'
                            }
                          }
                        ]
                      }
                    }
                  ]
                }
              }
            ],
            onChunk
          )
        }
        return emitStreamChunks(
          [
            {
              chunk: { choices: [{ delta: { content: "Verified 2 feeds." } }] },
              yieldToken: "Verified 2 feeds."
            }
          ],
          onChunk
        )
      }
    )

    mocks.executeMcpTool.mockImplementation(
      async (payload: { arguments: { url: string } }) => {
        const isOne = payload.arguments.url === feed1.resolvedUrl
        return {
          result: {
            resolved_url: isOne ? feed1.resolvedUrl : feed2.resolvedUrl,
            feed_title: isOne ? feed1.feedTitle : feed2.feedTitle,
            items: [{ title: isOne ? "Story 1" : "Story 2" }]
          }
        }
      }
    )

    const { result, rerender } = renderHook(
      (props: UseWatchlistsDiscoveryChatOptions) => useWatchlistsDiscoveryChat(props),
      {
        initialProps: {
          open: true,
          targetWatchlist: null,
          existingSources: []
        }
      }
    )

    await waitFor(() => expect(result.current.toolsLoaded).toBe(true))

    await act(async () => {
      await result.current.sendMessage("Find two feeds")
    })

    expect(result.current.messages).toHaveLength(2)
    expect(result.current.messages[1].verifiedFeeds).toHaveLength(2)
    expect(result.current.messages[1].toolActivities?.[0].summary).toBe(
      "Verified 1 feed"
    )

    // User clicks Add on feed #1 while in 0-watchlist (:all) mode
    await act(async () => {
      await result.current.addVerifiedFeed(feed1)
    })

    // Watchlist invalidation materializes Default Watchlist { id: 1 }
    rerender({
      open: true,
      targetWatchlist: { id: 1, name: "Default Watchlist" },
      existingSources: [{ url: feed1.resolvedUrl }]
    })

    await waitFor(() => expect(result.current.messages).toHaveLength(2))
    expect(result.current.messages[0].content).toBe("Find two feeds")
    expect(result.current.messages[1].content).toBe("Verified 2 feeds.")
    expect(result.current.messages[1].verifiedFeeds).toHaveLength(2)
    expect(result.current.messages[1].verifiedFeeds?.[0]).toMatchObject({
      resolvedUrl: feed1.resolvedUrl,
      added: true,
      alreadyTracked: true
    })
    expect(result.current.messages[1].verifiedFeeds?.[1]).toMatchObject({
      resolvedUrl: feed2.resolvedUrl,
      alreadyTracked: false
    })
    expect(result.current.messages[1].verifiedFeeds?.[1].added).not.toBe(true)

    // Migrated session is persisted under the new watchlist storageKey
    const migratedStored = window.sessionStorage.getItem(
      "watchlists:discovery-chat:v1:gen-1:1"
    )
    expect(migratedStored).toBeTruthy()
    expect(migratedStored).toContain(feed2.resolvedUrl)
  })
})
