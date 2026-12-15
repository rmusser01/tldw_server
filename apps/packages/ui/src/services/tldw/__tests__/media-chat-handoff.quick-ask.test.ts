// @vitest-environment jsdom

import { describe, expect, it } from "vitest"

import {
  buildDiscussMediaHint,
  normalizeMediaChatHandoffPayload
} from "../media-chat-handoff"

describe("media-chat-handoff Quick-Ask persona support", () => {
  it("preserves personaId and personaName and returns plain prompt text for Quick-Ask payloads", () => {
    const normalized = normalizeMediaChatHandoffPayload({
      ownerScope: "user:42",
      content: "Summarize my reading queue from this week",
      personaId: "archivist",
      personaName: "Archivist",
      mode: "normal"
    })

    expect(normalized).toEqual({
      ownerScope: "user:42",
      content: "Summarize my reading queue from this week",
      personaId: "archivist",
      personaName: "Archivist",
      mode: "normal"
    })
    expect(buildDiscussMediaHint(normalized!)).toBe(
      "Summarize my reading queue from this week"
    )
  })
})
