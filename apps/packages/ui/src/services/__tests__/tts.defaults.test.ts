import { beforeEach, describe, expect, it, vi } from "vitest"

const storageState = vi.hoisted(() => ({
  values: new Map<string, unknown>()
}))

vi.mock("@/services/settings/registry", async () => {
  const actual = await vi.importActual<typeof import("@/services/settings/registry")>(
    "@/services/settings/registry"
  )

  return {
    ...actual,
    getSetting: vi.fn(async (setting: { key: string; defaultValue: unknown }) => {
      return storageState.values.has(setting.key)
        ? storageState.values.get(setting.key)
        : setting.defaultValue
    }),
    setSetting: vi.fn(async (setting: { key: string }, value: unknown) => {
      storageState.values.set(setting.key, value)
    })
  }
})

vi.mock("@/services/tts-providers", () => ({
  TTS_PROVIDER_VALUES: ["browser", "elevenlabs", "openai", "tldw"]
}))

import {
  DEFAULT_TLDW_TTS_MODEL,
  DEFAULT_TLDW_TTS_VOICE,
  DEFAULT_TTS_PROVIDER,
  getTTSSettings,
  setTTSSettings
} from "@/services/tts"

describe("tts defaults service", () => {
  beforeEach(() => {
    storageState.values.clear()
  })

  it("materializes the canonical fresh-profile Kitten baseline", async () => {
    const settings = await getTTSSettings()

    expect(settings.ttsProvider).toBe(DEFAULT_TTS_PROVIDER)
    expect(settings.tldwTtsBackend).toBe("")
    expect(settings.tldwTtsModel).toBe(DEFAULT_TLDW_TTS_MODEL)
    expect(settings.tldwTtsVoice).toBe(DEFAULT_TLDW_TTS_VOICE)
  })

  it("preserves the provider but ignores unowned model and voice selections", async () => {
    storageState.values.set("ttsProvider", "browser")
    storageState.values.set("tldwTtsModel", "kokoro")
    storageState.values.set("tldwTtsVoice", "af_heart")

    const settings = await getTTSSettings()

    expect(settings.ttsProvider).toBe("browser")
    expect(settings.tldwTtsModel).toBe(DEFAULT_TLDW_TTS_MODEL)
    expect(settings.tldwTtsVoice).toBe(DEFAULT_TLDW_TTS_VOICE)
  })

  it("does not publish a backend selection through the global settings writer", async () => {
    const baseSettings = await getTTSSettings()

    await setTTSSettings({
      ...baseSettings,
      ttsProvider: "browser",
      tldwTtsBackend: "gateway:company-proxy",
      tldwTtsModel: "Vendor/Exact",
      tldwTtsVoice: "Guide"
    })

    expect(await getTTSSettings()).toMatchObject({
      ttsProvider: "browser",
      tldwTtsBackend: "",
      tldwTtsModel: DEFAULT_TLDW_TTS_MODEL,
      tldwTtsVoice: DEFAULT_TLDW_TTS_VOICE
    })
    for (const key of ["tldwTtsBackend", "tldwTtsModel", "tldwTtsVoice", "tldwTtsResponseFormat"]) {
      expect(storageState.values.has(key)).toBe(false)
    }
  })

  it("round-trips provider validation status metadata", async () => {
    const baseSettings = await getTTSSettings()

    await setTTSSettings({
      ...baseSettings,
      elevenLabsKeyValid: false,
      elevenLabsKeyTestedAt: "2026-04-30T12:00:00.000Z",
      openAITTSKeyValid: true,
      openAITTSKeyTestedAt: "2026-04-30T13:00:00.000Z"
    })

    const settings = await getTTSSettings()

    expect(settings.elevenLabsKeyValid).toBe(false)
    expect(settings.elevenLabsKeyTestedAt).toBe("2026-04-30T12:00:00.000Z")
    expect(settings.openAITTSKeyValid).toBe(true)
    expect(settings.openAITTSKeyTestedAt).toBe("2026-04-30T13:00:00.000Z")
  })

  it("keeps credentials separate from provider preferences", async () => {
    storageState.values.set("elevenLabsApiKey", "elevenlabs-secret-sentinel")
    storageState.values.set("openAITTSApiKey", "openai-secret-sentinel")
    storageState.values.set("tldwTtsBackend", "gateway:company-proxy")
    storageState.values.set("tldwTtsModel", "kokoro")

    const { elevenLabsApiKey, openAITTSApiKey, ...preferences } = await getTTSSettings()

    expect(elevenLabsApiKey).toBe("elevenlabs-secret-sentinel")
    expect(openAITTSApiKey).toBe("openai-secret-sentinel")
    expect(preferences.tldwTtsBackend).toBe("")
    expect(preferences.tldwTtsModel).toBe(DEFAULT_TLDW_TTS_MODEL)
    expect(JSON.stringify(preferences)).not.toContain("secret-sentinel")
  })

  it("starts credential and preference reads before waiting for storage", async () => {
    let releasePreferences!: (value: string) => void
    let releaseElevenLabs!: (value: string) => void
    let releaseOpenAI!: (value: string) => void
    storageState.values.set("ttsProvider", new Promise<string>((resolve) => {
      releasePreferences = resolve
    }))
    storageState.values.set("elevenLabsApiKey", new Promise<string>((resolve) => {
      releaseElevenLabs = resolve
    }))
    storageState.values.set("openAITTSApiKey", new Promise<string>((resolve) => {
      releaseOpenAI = resolve
    }))

    const pendingSettings = getTTSSettings()
    // Removing values after invocation detects a read deferred behind another
    // storage promise: it would observe defaults instead of the captured values.
    storageState.values.clear()
    releaseOpenAI("openai-concurrent-sentinel")
    releasePreferences("browser")
    releaseElevenLabs("elevenlabs-concurrent-sentinel")

    expect(await pendingSettings).toMatchObject({
      ttsProvider: "browser",
      elevenLabsApiKey: "elevenlabs-concurrent-sentinel",
      openAITTSApiKey: "openai-concurrent-sentinel"
    })
  })

  it("propagates credential failures while preferences are still pending", async () => {
    let releasePreferences!: (value: string) => void
    storageState.values.set("ttsProvider", new Promise<string>((resolve) => {
      releasePreferences = resolve
    }))
    storageState.values.set("openAITTSApiKey", Promise.reject(new Error("storage unavailable")))

    try {
      await expect(getTTSSettings()).rejects.toThrow("storage unavailable")
    } finally {
      releasePreferences("")
    }
  })
})
