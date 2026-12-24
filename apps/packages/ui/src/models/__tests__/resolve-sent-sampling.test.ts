import { describe, expect, it } from "vitest"
import { resolveInheritedSampling } from "../chat-sampling-defaults"

describe("resolveInheritedSampling with this chat's layers", () => {
  it("uses this chat's value before saved model settings, device defaults and built-in defaults", () => {
    const device = { temperature: 0.9 }
    expect(resolveInheritedSampling(device, { chat: { temperature: 0.2 }, perModel: { temperature: 0.5 } }).temperature).toBe(0.2)
    expect(resolveInheritedSampling(device, { chat: {}, perModel: { temperature: 0.5 } }).temperature).toBe(0.5)
    expect(resolveInheritedSampling(device, { chat: {}, perModel: null }).temperature).toBe(0.9)
  })

  it("keeps a saved 0 instead of skipping it", () => {
    expect(resolveInheritedSampling({ temperature: 0.9 }, { chat: {}, perModel: { temperature: 0 } }).temperature).toBe(0)
  })

  it("falls back to temperature 0.7 and top-p 1", () => {
    expect(resolveInheritedSampling(null, { chat: {}, perModel: null })).toMatchObject({ temperature: 0.7, topP: 1 })
  })

  it("resolves as before without layers", () => {
    expect(resolveInheritedSampling({ temperature: 0.4, topP: 0.5 })).toEqual({
      temperature: 0.4,
      topP: 0.5,
      frequencyPenalty: 0,
      presencePenalty: 0
    })
  })
})
