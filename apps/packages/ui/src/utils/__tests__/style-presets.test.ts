import type { TFunction } from "i18next"
import { describe, expect, it } from "vitest"
import { chatStyleIsSet, matchStylePreset, styleValueLine } from "../style-presets"

const t = ((_key: string, fallback: string, vars?: Record<string, unknown>) =>
  fallback.replace(/\{\{(\w+)\}\}/g, (_match, name: string) => String(vars?.[name]))) as unknown as TFunction

describe("Style presets", () => {
  it("matches Balanced from this chat's values", () => {
    expect(matchStylePreset({ temperature: 0.7, topP: 0.9, topK: 40 })).toBe("balanced")
  })

  it("matches Balanced without top-k", () => {
    expect(matchStylePreset({ temperature: 0.7, topP: 0.9 })).toBe("balanced")
  })

  it("matches no preset when top-k differs", () => {
    expect(matchStylePreset({ temperature: 0.7, topP: 0.9, topK: 5 })).toBeNull()
  })

  it("matches no preset for the model default", () => {
    expect(matchStylePreset({})).toBeNull()
  })

  it("knows whether this chat set its own style", () => {
    expect(chatStyleIsSet({})).toBe(false)
    expect(chatStyleIsSet({ temperature: 0 })).toBe(true)
  })

  it("reads Model default with the values actually sent", () => {
    expect(styleValueLine({}, { temperature: 0.5, topP: 0.8 }, t)).toBe("Model default · temperature 0.5 · top-p 0.8")
  })

  it("reads Custom for values that match no preset", () => {
    expect(styleValueLine({ temperature: 0.4 }, { temperature: 0.4, topP: 1 }, t)).toBe("Custom: temperature 0.4 · top-p 1")
  })

  it("reads the values for a matched preset", () => {
    expect(styleValueLine({ temperature: 0.2, topP: 0.8, topK: 20 }, { temperature: 0.2, topP: 0.8 }, t)).toBe(
      "Temperature 0.2 · top-p 0.8"
    )
  })
})
