import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  bgRequestClient: vi.fn()
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequestClient: (...args: unknown[]) => mocks.bgRequestClient(...args)
}))

import { fetchTtsProviders, normalizeTtsProvidersResponse } from "../audio-providers"

const livePrice = {
  currency: "USD", basis: "input_character", rate: "0", per: 1,
  status: "comparable", source: "openrouter", freshness: "fresh",
  fetched_at: 100, fresh_until: 110, stale_until: 130
}

describe("fetchTtsProviders", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("preserves legacy provider and voice parsing without advertising explicit backends", async () => {
    mocks.bgRequestClient.mockResolvedValue({
      providers: {
        openai: { models: ["tts-1"], voices: [{ id: "alloy" }] }
      },
      voices: { kokoro: [{ id: "af" }] }
    })

    await expect(fetchTtsProviders()).resolves.toEqual({
      providers: {
        openai: { models: ["tts-1"], voices: [{ id: "alloy" }] }
      },
      voices: {
        openai: [{ id: "alloy" }],
        kokoro: [{ id: "af" }]
      },
      supports_explicit_backend: false
    })
  })

  it("exposes only an exact boolean explicit-backend support flag", async () => {
    mocks.bgRequestClient.mockResolvedValueOnce({
      providers: { "gateway:company": { models: ["Vendor/Exact"] } },
      voices: {},
      supports_explicit_backend: true
    })

    await expect(fetchTtsProviders()).resolves.toMatchObject({
      supports_explicit_backend: true
    })

    mocks.bgRequestClient.mockResolvedValueOnce({
      providers: { openai: { models: ["tts-1"] } },
      voices: {},
      supports_explicit_backend: "true"
    })

    await expect(fetchTtsProviders()).resolves.toMatchObject({
      supports_explicit_backend: false
    })
  })

  it("keeps discovery status and advisory voices separate from configured voices", async () => {
    mocks.bgRequestClient.mockResolvedValue({
      supports_explicit_backend: true,
      providers: {
        openrouter: {
          models: ["Vendor/Exact"],
          discovery: {
            status: "unavailable", source: "static", stale: false,
            fetched_at: null, fresh_until: null, stale_until: null, discovered_model_count: null
          },
          model_capabilities: {
            "Vendor/Exact": {
              voices: ["Default"], requires_freeform_voice: false, allows_manual_voice: true,
              suggested_voices: ["Guide", "guide", "Guide", "Cafe\u202fFR", " ", 3, "bad\n", "x".repeat(513)],
              voice_catalog: { source: "openrouter", freshness: "stale", fetched_at: 123, extra: "ignore" }
            }
          }
        }
      }
    })

    const provider = (await fetchTtsProviders())?.providers.openrouter
    expect(provider?.discovery).toEqual({
      status: "unavailable", source: "static", stale: false,
      fetched_at: null, fresh_until: null, stale_until: null, discovered_model_count: null
    })
    expect(provider?.model_capabilities?.["Vendor/Exact"]).toEqual({
      voices: ["Default"], requires_freeform_voice: false, allows_manual_voice: true,
      suggested_voices: ["Guide", "guide", "Cafe\u202fFR"],
      voice_catalog: { source: "openrouter", freshness: "stale", fetched_at: 123 }
    })
  })

  it("keeps typed quotes without forwarding upstream fields or turning missing rates into zero", async () => {
    const unavailable = {
      source: "unavailable", freshness: "unavailable", status: "unknown", reason: "suppressed",
      fetched_at: null, fresh_until: null, stale_until: null
    }
    mocks.bgRequestClient.mockResolvedValue({
      providers: { openrouter: { model_capabilities: {
        "Vendor/Zero": { pricing: { ...livePrice, vendor_detail: "ignore", reason: "raw" } },
        "Vendor/Unknown": { pricing: unavailable }
      } } }
    })
    expect((await fetchTtsProviders())?.providers.openrouter?.model_capabilities).toEqual({
      "Vendor/Zero": { pricing: livePrice },
      "Vendor/Unknown": { pricing: unavailable }
    })
  })

  it.each([
    { rate: 0 }, { rate: "NaN" }, { rate: "0\n" }, { rate: "1e-6" }, { rate: "-0.01" },
    { rate: "1000.000000000001" }, { rate: "0.0000000000001" }, { rate: "0".repeat(33) },
    { rate: "0.0000001", per: 1_000_000 }, { per: true },
    { per: 10 }, { currency: "EUR" }, { basis: "input_token" },
    { freshness: "configured" }, { status: "free" }, { fresh_until: null },
    { stale_until: 99 }, { fetched_at: -1 }, { rate: undefined }
  ])("drops a malformed tariff without dropping voice or capability data: %j", async (invalid) => {
    mocks.bgRequestClient.mockResolvedValue({
      providers: { openrouter: { model_capabilities: {
        "Vendor/Exact": { voices: ["Guide"], pricing: { ...livePrice, ...invalid } }
      } } }
    })
    expect((await fetchTtsProviders())?.providers.openrouter?.model_capabilities).toEqual({
      "Vendor/Exact": { voices: ["Guide"] }
    })
  })

  it("does not drop fresh quotes when the server config disables stale fallback", async () => {
    const pricing = { ...livePrice, stale_until: livePrice.fetched_at }
    mocks.bgRequestClient.mockResolvedValue({
      providers: { openrouter: { model_capabilities: { "Vendor/Exact": { pricing } } } }
    })
    expect((await fetchTtsProviders())?.providers.openrouter?.model_capabilities).toEqual({
      "Vendor/Exact": { pricing }
    })
  })

  it("normalizes a declared non-character tariff only as incomparable", async () => {
    const configured = {
      currency: "USD", basis: "audio_second", rate: "0.005", per: 1,
      status: "incomparable", source: "configuration", freshness: "configured",
      fetched_at: null, fresh_until: null, stale_until: null
    }
    mocks.bgRequestClient.mockResolvedValue({
      providers: { "gateway:exact": { model_capabilities: {
        "Vendor/Exact": { pricing: configured }
      } } }
    })
    expect((await fetchTtsProviders())?.providers["gateway:exact"]?.model_capabilities).toEqual({
      "Vendor/Exact": { pricing: configured }
    })
  })

  it("normalizes malformed provider capability shapes at the API boundary", async () => {
    mocks.bgRequestClient.mockResolvedValue({
      providers: {
        "gateway:safe": {
          provider_name: "gateway:safe",
          display_name: { unsafe: true },
          models: ["Vendor/Good", null, 42, "   ", "Vendor/Other"],
          default_model: ["Vendor/Good"],
          formats: "mp3",
          languages: ["en", null, 7],
          supports_streaming: "true",
          model_capabilities: {
            "Vendor/Good": {
              formats: { mp3: true },
              native_formats: ["wav", null],
              converted_formats: ["mp3", false],
              default_format: "wav",
              voices: { Narrator: true },
              default_voice: 9,
              requires_freeform_voice: "false",
              base_url: "https://model-authority.invalid"
            },
            "Vendor/Other": null
          },
          fallback: {
            available: "yes",
            targets: ["openrouter", 12, "gateway:backup"],
            admin_url: "https://gateway-authority.invalid/admin"
          },
          voices: [
            { id: "Narrator", name: 7, language: "en" },
            "LegacyVoice",
            null
          ],
          base_url: "https://gateway-authority.invalid",
          credential_source: "user-api-key"
        },
        "gateway:broken": {
          display_name: 11,
          models: { unsafe: true },
          default_model: { unsafe: true },
          model_capabilities: "not-a-mapping",
          fallback: ["openrouter"]
        }
      },
      voices: {
        broken: { id: "not-an-array" }
      },
      supports_explicit_backend: true
    })

    const result = await fetchTtsProviders()

    expect(result).toEqual({
      providers: {
        "gateway:safe": {
          provider_name: "gateway:safe",
          models: ["Vendor/Good", "Vendor/Other"],
          formats: [],
          languages: ["en"],
          model_capabilities: {
            "Vendor/Good": {
              formats: [],
              native_formats: ["wav"],
              converted_formats: ["mp3"],
              default_format: "wav",
              voices: []
            }
          },
          fallback: {
            targets: ["openrouter", "gateway:backup"]
          },
          voices: [
            { id: "Narrator", language: "en" },
            { id: "LegacyVoice", name: "LegacyVoice" }
          ]
        },
        "gateway:broken": {
          models: [],
          model_capabilities: {}
        }
      },
      voices: {
        "gateway:safe": [
          { id: "Narrator", language: "en" },
          { id: "LegacyVoice", name: "LegacyVoice" }
        ],
        broken: []
      },
      supports_explicit_backend: true
    })
    expect(JSON.stringify(result)).not.toMatch(
      /gateway-authority|model-authority|credential_source|admin_url|base_url/
    )
  })

  it("bounds discovery arrays before exposing them to settings consumers", async () => {
    mocks.bgRequestClient.mockResolvedValue({
      providers: {
        "gateway:bounded": {
          models: Array.from({ length: 1_050 }, (_, index) => `Model/${index}`),
          model_capabilities: {
            "Model/0": {
              formats: Array.from(
                { length: 80 },
                (_, index) => `format-${index}`
              ),
              voices: Array.from(
                { length: 1_050 },
                (_, index) => `Voice/${index}`
              )
            }
          },
          fallback: {
            targets: Array.from(
              { length: 80 },
              (_, index) => `gateway:target-${index}`
            )
          }
        }
      },
      voices: {}
    })

    const result = await fetchTtsProviders()
    const provider = result?.providers["gateway:bounded"]
    const model = provider?.model_capabilities?.["Model/0"]

    expect(provider?.models).toHaveLength(1_000)
    expect(model?.formats).toHaveLength(64)
    expect(model?.voices).toHaveLength(1_000)
    expect(provider?.fallback?.targets).toHaveLength(64)
  })
})

describe("normalizeTtsProvidersResponse mix fields", () => {
  it("keeps mix fields with type guards and adds none to plain voices", () => {
    const out = normalizeTtsProvidersResponse({
      providers: {},
      voices: {
        kokoro: [
          { id: "mix:starter-grace", name: "Grace", kind: "mix", starter: true, recipe: "af_nicole+af_aoede(0.2)", speed: 0.9 },
          { id: "mix:bad", name: "Bad", kind: 3, starter: "yes", recipe: 1, speed: "fast" },
          { id: "af_nicole", name: "Nicole" }
        ]
      }
    })
    const [mix, bad, plain] = out!.voices.kokoro
    expect(mix).toMatchObject({ kind: "mix", starter: true, recipe: "af_nicole+af_aoede(0.2)", speed: 0.9 })
    for (const v of [bad, plain]) {
      for (const k of ["kind", "starter", "recipe", "speed"]) expect(k in v).toBe(false)
    }
  })
})
