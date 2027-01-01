import { describe, expect, it, vi } from "vitest"
import { AIMessage, HumanMessage } from "@/types/messages"
import { ChatTldw } from "@/models/ChatTldw"
import { tldwChat } from "@/services/tldw/TldwChat"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { consumeStreamingChunk } from "../streaming-chunks"
import { generateHistory } from "../generate-history"
import {
  PROVIDER_CONTINUATION_KEY,
  RETAINED_THINKING_KEY,
  isRetainedThinkingReplayEligible,
  sanitizeRetainedThinking,
  stripProviderContinuationForFork
} from "../retained-thinking"

describe("D03 retained thinking & provider continuation replay", () => {
  it("captures structured thinking blocks and provider continuation handles from streamed chunks", () => {
    let state = consumeStreamingChunk(
      { fullText: "", contentToSave: "", apiReasoning: false },
      {
        id: "resp_stream_42",
        choices: [
          {
            delta: {
              thinking: "Analyze constraints. ",
              thinking_signature: "sig_99"
            }
          }
        ]
      }
    )
    state = consumeStreamingChunk(state, {
      choices: [{ delta: { content: "Final answer." } }]
    })

    expect(state.fullText).toBe("<think>Analyze constraints. </think>Final answer.")
    expect(state.thinkingBlocks).toEqual([
      { type: "thinking", text: "Analyze constraints. ", signature: "sig_99" }
    ])
    expect(state.providerContinuation).toEqual({
      response_id: "resp_stream_42",
      run_scoped: true
    })
  })

  it("replays retained thinking only on compatible provider/model with intact signatures", () => {
    const retained = {
      blocks: [
        { type: "thinking" as const, text: "Check proofs", signature: "sig_1" }
      ],
      provider: "anthropic",
      model_id: "claude-3-7-sonnet",
      signature_intact: true
    }

    expect(
      isRetainedThinkingReplayEligible(retained, {
        targetProvider: "anthropic",
        targetModel: "anthropic/claude-3-7-sonnet"
      })
    ).toBe(true)

    expect(
      isRetainedThinkingReplayEligible(retained, {
        targetProvider: "openai",
        targetModel: "gpt-5"
      })
    ).toBe(false)

    const sameProviderHistory = generateHistory(
      [
        {
          role: "assistant",
          content: "<think>Check proofs</think>Verified.",
          metadataExtra: {
            [RETAINED_THINKING_KEY]: retained,
            [PROVIDER_CONTINUATION_KEY]: {
              provider: "anthropic",
              response_id: "resp_1",
              run_scoped: true
            }
          }
        }
      ],
      "claude-3-7-sonnet",
      { targetProvider: "anthropic", targetModel: "claude-3-7-sonnet" }
    )
    expect(sameProviderHistory[0]?.additional_kwargs?.reasoning_content).toBe(
      "Check proofs"
    )
    expect(sameProviderHistory[0]?.additional_kwargs?.reasoning_details).toEqual(
      retained.blocks
    )
    expect(
      sameProviderHistory[0]?.additional_kwargs?.[PROVIDER_CONTINUATION_KEY]
    ).toBeUndefined()

    const crossProviderHistory = generateHistory(
      [
        {
          role: "assistant",
          content: "<think>Check proofs</think>Verified.",
          metadataExtra: { [RETAINED_THINKING_KEY]: retained }
        }
      ],
      "gpt-5",
      { targetProvider: "openai", targetModel: "gpt-5" }
    )
    expect(
      crossProviderHistory[0]?.additional_kwargs?.reasoning_content
    ).toBeUndefined()
  })

  it("strips run-bound provider continuation across fork boundaries", () => {
    const cleaned = stripProviderContinuationForFork({
      [RETAINED_THINKING_KEY]: {
        blocks: [{ type: "reasoning", text: "Keep me" }],
        signature_intact: true
      },
      [PROVIDER_CONTINUATION_KEY]: {
        provider: "openai",
        response_id: "resp_parent",
        run_scoped: true
      }
    })
    expect(cleaned?.[RETAINED_THINKING_KEY]).toBeDefined()
    expect(cleaned?.[PROVIDER_CONTINUATION_KEY]).toBeUndefined()
  })

  it("attaches trailing signature-only delta onto preceding unsigned thinking block so signature_intact is true across multi-chunk SSE streams", () => {
    let state = consumeStreamingChunk(
      { fullText: "", contentToSave: "", apiReasoning: false },
      { choices: [{ delta: { thinking: "First step. " } }] }
    )
    state = consumeStreamingChunk(state, {
      choices: [{ delta: { thinking: "Second step." } }]
    })
    // Trailing Anthropic-style signature_delta with empty thinking text
    state = consumeStreamingChunk(state, {
      choices: [{ delta: { thinking_signature: "sig_multi_chunk_ok" } }]
    })
    state = consumeStreamingChunk(state, {
      choices: [{ delta: { content: "Answer." } }]
    })

    expect(state.thinkingBlocks).toEqual([
      {
        type: "thinking",
        text: "First step. Second step.",
        signature: "sig_multi_chunk_ok"
      }
    ])
    const retained = sanitizeRetainedThinking({
      blocks: state.thinkingBlocks,
      provider: "anthropic",
      model_id: "claude-3-7-sonnet",
      signature_intact: Boolean(
        state.thinkingBlocks?.every((b) => Boolean(b.signature?.trim()))
      )
    })
    expect(retained?.signature_intact).toBe(true)
    expect(
      isRetainedThinkingReplayEligible(retained, {
        targetProvider: "anthropic",
        targetModel: "claude-3-7-sonnet"
      })
    ).toBe(true)
  })

  it("forwards reasoning_content and reasoning_details through ChatTldw + TldwChat and yields raw thinking/signature/continuation chunks", async () => {
    vi.spyOn(tldwClient, "initialize").mockResolvedValue(undefined)
    vi.spyOn(tldwClient, "getConfig").mockResolvedValue({} as never)

    const capturedRequests: Array<Record<string, unknown>> = []
    vi.spyOn(tldwClient, "streamChatCompletion").mockImplementation(
      (req) => {
        capturedRequests.push(req as unknown as Record<string, unknown>)
        return (async function* () {
          yield {
            id: "resp_e2e_1",
            choices: [{ delta: { thinking: "Verify invariant. " } }]
          }
          yield {
            choices: [{ delta: { thinking_signature: "sig_e2e_ok" } }]
          }
          yield {
            choices: [{ delta: { content: "Done." } }]
          }
        })() as never
      }
    )

    const model = new ChatTldw({
      model: "anthropic/claude-3-7-sonnet",
      apiProvider: "anthropic",
      streaming: true
    })
    const historyMsgs = [
      new HumanMessage("Check proof"),
      new AIMessage({
        content: "Prior verified reply",
        additional_kwargs: {
          reasoning_content: "Prior thinking",
          reasoning_details: [
            { type: "thinking", text: "Prior thinking", signature: "sig_prior" }
          ]
        }
      }),
      new HumanMessage("Follow up")
    ]

    const stream = await model.stream(historyMsgs)
    let state: {
      fullText: string
      contentToSave: string
      apiReasoning: boolean
      thinkingBlocks?: Array<{ type: string; text?: string; signature?: string }>
      providerContinuation?: Record<string, unknown> | null
    } = { fullText: "", contentToSave: "", apiReasoning: false }
    for await (const frame of stream) {
      state = consumeStreamingChunk(state as never, frame)
    }

    const outboundMessages = (capturedRequests[0]?.messages ?? []) as Array<
      Record<string, unknown>
    >
    const replayedAssistant = outboundMessages.find(
      (m) => m.role === "assistant"
    )
    expect(replayedAssistant?.reasoning_content).toBe("Prior thinking")
    expect(replayedAssistant?.reasoning_details).toEqual([
      { type: "thinking", text: "Prior thinking", signature: "sig_prior" }
    ])
    expect(state.thinkingBlocks).toEqual([
      {
        type: "thinking",
        text: "Verify invariant. ",
        signature: "sig_e2e_ok"
      }
    ])
    expect(state.providerContinuation).toEqual({
      response_id: "resp_e2e_1",
      run_scoped: true
    })
    expect(state.fullText).toBe("<think>Verify invariant. </think>Done.")

    // Verify TldwChat.streamMessage directly yields provider_continuation_v1 frames too
    vi.spyOn(tldwClient, "streamChatCompletion").mockReturnValueOnce(
      (async function* () {
        yield {
          provider_continuation_v1: {
            provider: "openai",
            response_id: "resp_direct_9",
            run_scoped: true
          }
        }
      })() as never
    )
    const yielded: unknown[] = []
    for await (const item of tldwChat.streamMessage(
      [{ role: "user", content: "hi" }],
      { model: "gpt-5" },
      undefined,
      true
    )) {
      yielded.push(item)
    }
    expect(yielded).toHaveLength(1)
    expect((yielded[0] as Record<string, unknown>).provider_continuation_v1).toEqual(
      {
        provider: "openai",
        response_id: "resp_direct_9",
        run_scoped: true
      }
    )
  })
})
