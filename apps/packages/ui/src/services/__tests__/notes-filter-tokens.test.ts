import { describe, expect, it } from "vitest"
import {
  NOTES_MAX_FILTER_TOKENS,
  capSavedFilterKeywords,
  limitNotesFilterTokens
} from "../notes-filter-tokens"

/**
 * W7-4 (decision 40, #3101): a notes search takes at most 20 tag tokens
 * (`_NOTES_KEYWORD_TOKEN_MAX_COUNT` on the server), so the client caps the
 * combined list of the Inbox tag, the saved filter's tags and picked tags.
 */
const tags = (count: number, prefix = "t") =>
  Array.from({ length: count }, (_value, index) => `${prefix}${index + 1}`)

describe("notes filter token cap", () => {
  it("matches the server's cap of 20 tokens", () => {
    expect(NOTES_MAX_FILTER_TOKENS).toBe(20)
  })

  it("keeps a saved filter's first 20 tags and the names of the ones it leaves out", () => {
    expect(capSavedFilterKeywords([" T1 ", "", ...tags(23)])).toEqual({
      keywords: tags(20),
      droppedKeywords: ["t21", "t22", "t23"]
    })
  })

  it("keeps the left-out names when a trimmed filter is read again", () => {
    expect(capSavedFilterKeywords(tags(20), ["t21", "t22", "t23"])).toEqual({
      keywords: tags(20),
      droppedKeywords: ["t21", "t22", "t23"]
    })
  })

  it("keeps a saved filter of 20 tags or fewer whole", () => {
    expect(capSavedFilterKeywords(tags(20))).toEqual({
      keywords: tags(20),
      droppedKeywords: []
    })
  })

  it("keeps the required tags first, then picked tags, up to 20", () => {
    const limit = limitNotesFilterTokens({
      required: ["captured", ...tags(15, "s")],
      picked: tags(6, "p")
    })

    expect(limit.tokens).toEqual(["captured", ...tags(15, "s"), ...tags(4, "p")])
    expect(limit.omitted).toEqual(["p5", "p6"])
    expect(limit.room).toBe(0)
  })

  it("counts a picked tag that is also required once", () => {
    const limit = limitNotesFilterTokens({
      required: tags(19, "s"),
      picked: ["S1", "p1"]
    })

    expect(limit.tokens).toEqual([...tags(19, "s"), "p1"])
    expect(limit.omitted).toEqual([])
    expect(limit.room).toBe(0)
  })

  it("reports the room left under the cap", () => {
    const limit = limitNotesFilterTokens({ required: ["captured"], picked: tags(3) })

    expect(limit.tokens).toHaveLength(4)
    expect(limit.omitted).toEqual([])
    expect(limit.room).toBe(16)
    expect(limit.pickedApplied).toBe(3)
  })

  it("counts no picked tags when the required ones fill the cap", () => {
    const limit = limitNotesFilterTokens({ required: ["captured", ...tags(19, "s")], picked: [] })

    expect(limit.room).toBe(0)
    expect(limit.pickedApplied).toBe(0)
  })

  it("drops a saved filter's last tag when Inbox makes 21", () => {
    const limit = limitNotesFilterTokens({ required: ["captured", ...tags(20, "s")], picked: [] })

    expect(limit.tokens).toEqual(["captured", ...tags(19, "s")])
    expect(limit.omitted).toEqual(["s20"])
    expect(limit.room).toBe(0)
  })
})
