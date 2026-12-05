import { describe, expect, it } from "vitest"
import { consumeStreamingChunk } from "../streaming-chunks"
import { generateHistory } from "../generate-history"
import {
  PROVIDER_CONTINUATION_KEY,
  RETAINED_THINKING_KEY,
  isRetainedThinkingReplayEligible,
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
})
