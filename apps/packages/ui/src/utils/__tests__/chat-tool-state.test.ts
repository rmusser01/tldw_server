import { describe, expect, it } from "vitest"
import { chatToolValuesFrom, legacyChatToolValues } from "../chat-tool-state"

describe("chatToolValuesFrom", () => {
  it("gives each malformed field its default and keeps the well-formed ones", () => {
    expect(chatToolValuesFrom({ webSearch: "yes", style: { temperature: "hot", topP: 0.5 } } as never)).toEqual({
      ...legacyChatToolValues(null),
      style: { topP: 0.5 }
    })
  })

  it("drops a Style value that isn't a finite number", () => {
    expect(chatToolValuesFrom({ style: { temperature: Number.NaN, topP: Number.POSITIVE_INFINITY, topK: 2 } } as never).style)
      .toEqual({ topK: 2 })
  })

  it("keeps a well-formed record as it is", () => {
    const values = {
      webSearch: true,
      toolChoice: "required" as const,
      instructions: { systemPrompt: "Be brief", templateId: "research", selectedSystemPrompt: "p1" },
      style: { temperature: 0.2 }
    }
    expect(chatToolValuesFrom(values)).toEqual(values)
  })
})
