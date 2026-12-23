import { describe, expect, it } from "vitest"
import { formatRecipe, isMixVoiceId, makeBase, parseRecipe, percentages, randomMix } from "../voice-mix"

describe("voice-mix", () => {
  it("percentages always total 100", () => {
    expect(percentages([{ id: "a", weight: 1 }, { id: "b", weight: 1 }, { id: "c", weight: 1 }])).toEqual([34, 33, 33])
  })
  it("percentages of an empty list is empty", () => {
    expect(percentages([])).toEqual([])
  })
  it("formats recipes relative to the strongest voice", () => {
    expect(formatRecipe([{ id: "af_nicole", weight: 100 }, { id: "af_aoede", weight: 20 }])).toBe("af_nicole+af_aoede(0.2)")
  })
  it("parses recipes back to 1-100 weights", () => {
    expect(parseRecipe("af_nicole+af_aoede(0.2)")).toEqual([{ id: "af_nicole", weight: 100 }, { id: "af_aoede", weight: 20 }])
  })
  it("round-trips a 3-voice mix", () => {
    const voices = [
      { id: "af_nicole", weight: 100 },
      { id: "af_aoede", weight: 40 },
      { id: "bm_lewis", weight: 15 }
    ]
    expect(parseRecipe(formatRecipe(voices))).toEqual(voices)
  })
  it("makeBase moves a voice to the front", () => {
    expect(makeBase([{ id: "a", weight: 1 }, { id: "b", weight: 2 }], 1).map((v) => v.id)).toEqual(["b", "a"])
  })
  it("randomMix uses 2-3 distinct voices with a strong base", () => {
    const mix = randomMix(["af_bella", "af_sky", "bm_lewis", "am_onyx"])
    expect(mix.voices.length).toBeGreaterThanOrEqual(2)
    expect(mix.voices.length).toBeLessThanOrEqual(3)
    expect(new Set(mix.voices.map((v) => v.id)).size).toBe(mix.voices.length)
    expect(mix.voices[0].weight).toBeGreaterThanOrEqual(70)
  })
  it("recognises mix ids", () => {
    expect(isMixVoiceId("mix:starter-grace")).toBe(true)
    expect(isMixVoiceId("af_bella")).toBe(false)
  })
})
