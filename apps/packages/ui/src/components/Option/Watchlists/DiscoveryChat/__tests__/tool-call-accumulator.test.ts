import { describe, expect, it } from "vitest"

import { ToolCallDeltaAccumulator } from "../tool-call-accumulator"

describe("ToolCallDeltaAccumulator", () => {
  it("merges OpenAI incremental deltas across multiple chunks and parallel indices", () => {
    const accumulator = new ToolCallDeltaAccumulator()
    expect(accumulator.hasCalls()).toBe(false)

    accumulator.feedChunk({
      choices: [
        {
          delta: {
            tool_calls: [
              {
                index: 0,
                id: "call_search_1",
                type: "function",
                function: { name: "web_search", arguments: '{"query":' }
              }
            ]
          }
        }
      ]
    })

    accumulator.feedChunk({
      choices: [
        {
          delta: {
            tool_calls: [
              {
                index: 1,
                id: "call_test_2",
                type: "function",
                function: { name: "watchlists_sources_test", arguments: '{"url":' }
              },
              {
                index: 0,
                function: { arguments: '"security rss"}' }
              }
            ]
          }
        }
      ]
    })

    accumulator.feedChunk({
      choices: [
        {
          delta: {
            tool_calls: [
              {
                index: 1,
                function: { arguments: '"https://example.com/feed.xml"}' }
              }
            ]
          }
        }
      ]
    })

    expect(accumulator.hasCalls()).toBe(true)
    expect(accumulator.finalize()).toEqual([
      {
        id: "call_search_1",
        chatName: "web_search",
        rawArguments: '{"query":"security rss"}',
        parsedArguments: { query: "security rss" },
        parseError: null,
        assistantToolCall: {
          id: "call_search_1",
          type: "function",
          function: {
            name: "web_search",
            arguments: '{"query":"security rss"}'
          }
        }
      },
      {
        id: "call_test_2",
        chatName: "watchlists_sources_test",
        rawArguments: '{"url":"https://example.com/feed.xml"}',
        parsedArguments: { url: "https://example.com/feed.xml" },
        parseError: null,
        assistantToolCall: {
          id: "call_test_2",
          type: "function",
          function: {
            name: "watchlists_sources_test",
            arguments: '{"url":"https://example.com/feed.xml"}'
          }
        }
      }
    ])
  })

  it("handles non-stream choices[0].message.tool_calls without duplicating delta calls", () => {
    const accumulator = new ToolCallDeltaAccumulator()

    accumulator.feedChunk({
      choices: [
        {
          delta: {
            tool_calls: [
              {
                index: 0,
                id: "call_first",
                function: { name: "watchlists_list", arguments: "" }
              }
            ]
          }
        }
      ]
    })

    accumulator.feedChunk({
      choices: [
        {
          message: {
            tool_calls: [
              {
                id: "call_first",
                type: "function",
                function: { name: "watchlists_list", arguments: '{"limit":10}' }
              },
              {
                type: "function",
                function: { name: "watchlists_tags_list", arguments: "" }
              }
            ]
          }
        }
      ]
    })

    expect(accumulator.finalize()).toEqual([
      {
        id: "call_first",
        chatName: "watchlists_list",
        rawArguments: '{"limit":10}',
        parsedArguments: { limit: 10 },
        parseError: null,
        assistantToolCall: {
          id: "call_first",
          type: "function",
          function: {
            name: "watchlists_list",
            arguments: '{"limit":10}'
          }
        }
      },
      {
        id: "call_1",
        chatName: "watchlists_tags_list",
        rawArguments: "",
        parsedArguments: {},
        parseError: null,
        assistantToolCall: {
          id: "call_1",
          type: "function",
          function: {
            name: "watchlists_tags_list",
            arguments: "{}"
          }
        }
      }
    ])
  })

  it("assigns synthetic call_<index> fallback ids when id is missing", () => {
    const accumulator = new ToolCallDeltaAccumulator()

    accumulator.feedChunk({
      choices: [
        {
          message: {
            tool_calls: [
              {
                type: "function",
                function: { name: "watchlists_list", arguments: "" }
              },
              {
                type: "function",
                function: { name: "watchlists_tags_list", arguments: "{}" }
              }
            ]
          }
        }
      ]
    })

    const finalized = accumulator.finalize()
    expect(finalized.map((entry) => entry.id)).toEqual(["call_0", "call_1"])
    expect(finalized[0].parsedArguments).toEqual({})
    expect(finalized[0].assistantToolCall.function.arguments).toBe("{}")
  })

  it("accumulates Anthropic content_block_start and content_block_delta tool_use events", () => {
    const accumulator = new ToolCallDeltaAccumulator()

    accumulator.feedChunk({
      type: "content_block_start",
      index: 0,
      content_block: { type: "text", text: "" }
    })
    accumulator.feedChunk({
      type: "content_block_delta",
      index: 0,
      delta: { type: "text_delta", text: "Searching..." }
    })
    accumulator.feedChunk({
      type: "content_block_start",
      index: 1,
      content_block: {
        type: "tool_use",
        id: "toolu_01",
        name: "web_search",
        input: {}
      }
    })
    accumulator.feedChunk({
      type: "content_block_delta",
      index: 1,
      delta: { type: "input_json_delta", partial_json: '{"query":' }
    })
    accumulator.feedChunk({
      type: "content_block_delta",
      index: 1,
      delta: { type: "input_json_delta", partial_json: '"cve feeds"}' }
    })

    expect(accumulator.finalize()).toEqual([
      {
        id: "toolu_01",
        chatName: "web_search",
        rawArguments: '{"query":"cve feeds"}',
        parsedArguments: { query: "cve feeds" },
        parseError: null,
        assistantToolCall: {
          id: "toolu_01",
          type: "function",
          function: {
            name: "web_search",
            arguments: '{"query":"cve feeds"}'
          }
        }
      }
    ])
  })

  it("handles Gemini functionCall parts and preserves valid thoughtSignature / extra_content", () => {
    const accumulator = new ToolCallDeltaAccumulator()

    accumulator.feedChunk({
      candidates: [
        {
          content: {
            parts: [
              { text: "Let me verify that feed." },
              {
                functionCall: {
                  name: "watchlists_sources_test",
                  args: { url: "https://example.com/rss.xml", source_type: "rss" }
                },
                thoughtSignature: "sig-gemini-1"
              }
            ]
          }
        }
      ]
    })

    // Also verify OpenAI-wrapped Gemini delta signature + oversized signature ignored.
    accumulator.feedChunk({
      choices: [
        {
          delta: {
            tool_calls: [
              {
                index: 1,
                id: "call_gem_2",
                function: { name: "web_search", arguments: '{"query":"ai"}' },
                extra_content: { google: { thought_signature: "sig-gemini-2" } }
              }
            ]
          }
        }
      ]
    })

    accumulator.feedChunk({
      choices: [
        {
          delta: {
            tool_calls: [
              {
                index: 1,
                extra_content: { google: { thought_signature: "x".repeat(100_001) } }
              }
            ]
          }
        }
      ]
    })

    const calls = accumulator.finalize()
    expect(calls).toHaveLength(2)
    expect(calls[0]).toEqual({
      id: "call_0",
      chatName: "watchlists_sources_test",
      rawArguments: '{"url":"https://example.com/rss.xml","source_type":"rss"}',
      parsedArguments: {
        url: "https://example.com/rss.xml",
        source_type: "rss"
      },
      parseError: null,
      assistantToolCall: {
        id: "call_0",
        type: "function",
        function: {
          name: "watchlists_sources_test",
          arguments: '{"url":"https://example.com/rss.xml","source_type":"rss"}'
        },
        extra_content: {
          google: { thought_signature: "sig-gemini-1" }
        }
      }
    })
    expect(calls[1].assistantToolCall.extra_content).toEqual({
      google: { thought_signature: "sig-gemini-2" }
    })
  })

  it("surfaces parse errors for malformed JSON or non-object JSON values", () => {
    const accumulator = new ToolCallDeltaAccumulator()

    accumulator.feedChunk({
      choices: [
        {
          delta: {
            tool_calls: [
              {
                index: 0,
                id: "call_bad_json",
                function: { name: "watchlists_sources_test", arguments: '{"url":' }
              },
              {
                index: 1,
                id: "call_array_json",
                function: { name: "watchlists_sources_test", arguments: '["https://a.com"]' }
              }
            ]
          }
        }
      ]
    })

    const calls = accumulator.finalize()
    expect(calls[0].parsedArguments).toBeNull()
    expect(calls[0].parseError).toBeTruthy()
    expect(calls[0].rawArguments).toBe('{"url":')

    expect(calls[1].parsedArguments).toBeNull()
    expect(calls[1].parseError).toMatch(/object/i)
  })
})
