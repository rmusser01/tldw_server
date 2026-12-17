import React from "react"
import { describe, expect, it, vi, beforeEach } from "vitest"
import { act, renderHook, waitFor } from "@testing-library/react"
import { focusManager, onlineManager, QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { useTtsProviderData } from "@/hooks/useTtsProviderData"
import { getModels, getVoices } from "@/services/elevenlabs"
import { fetchTldwTtsModels } from "@/services/tldw/audio-models"
import {
  fetchTtsProviders,
  type TldwTtsProvidersInfo
} from "@/services/tldw/audio-providers"
import { fetchTldwVoiceCatalog } from "@/services/tldw/audio-voices"
import { resolveRecipePersistenceOwnerView } from "@/services/recipe-persistence-uncertainty"

vi.mock("@/services/recipe-persistence-uncertainty", () => ({
  resolveRecipePersistenceOwnerView: vi.fn().mockResolvedValue(null)
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: { hasAudio: true },
    loading: false
  })
}))

vi.mock("@/hooks/useServerOnline", () => ({
  useServerOnline: () => true
}))

vi.mock("@/services/elevenlabs", () => ({
  getVoices: vi.fn(),
  getModels: vi.fn()
}))

vi.mock("@/services/tldw/audio-providers", () => ({
  fetchTtsProviders: vi.fn()
}))

vi.mock("@/services/tldw/audio-models", () => ({
  fetchTldwTtsModels: vi.fn()
}))

vi.mock("@/services/tldw/audio-voices", () => ({
  fetchTldwVoiceCatalog: vi.fn()
}))

const buildHarness = () => {
  const client = new QueryClient({
    defaultOptions: {
      queries: { retry: false, refetchOnWindowFocus: false, refetchOnReconnect: false }
    }
  })
  return {
    client,
    wrapper: ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )
  }
}

describe("useTtsProviderData", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.mocked(fetchTtsProviders).mockResolvedValue(null)
    vi.mocked(fetchTldwTtsModels).mockResolvedValue([])
    vi.mocked(fetchTldwVoiceCatalog).mockResolvedValue([])
    vi.mocked(resolveRecipePersistenceOwnerView).mockResolvedValue(null)
  })

  it.each(["principal", "connection"])(
    "rejects a retired provider response on a %s change, even with no owner view",
    async (change) => {
      let resolveOld!: (value: TldwTtsProvidersInfo) => void
      vi.mocked(fetchTtsProviders)
        .mockImplementationOnce(() => new Promise((resolve) => { resolveOld = resolve }))
        .mockResolvedValue({ providers: { openrouter: { models: ["B/Only"] } }, voices: {} })
      const { wrapper } = buildHarness()
      const { result } = renderHook(() => useTtsProviderData({ provider: "tldw" }), { wrapper })
      await waitFor(() => expect(fetchTtsProviders).toHaveBeenCalledTimes(1))

      act(() => {
        window.dispatchEvent(change === "principal"
          ? new Event("tldw:auth-principal-changed")
          : new CustomEvent("tldw:config-updated", { detail: { authorityChanged: true } }))
      })
      await waitFor(() => expect(result.current.providersInfo?.providers.openrouter.models).toEqual(["B/Only"]))

      await act(async () => resolveOld({ providers: { openrouter: { models: ["A/Only"] } }, voices: {} }))
      expect(result.current.providersInfo?.providers.openrouter.models).toEqual(["B/Only"])
    }
  )

  it.each(["focus", "reconnect"])("refreshes the scoped prices on %s", async (event) => {
    const pricingAt = (rate: string): TldwTtsProvidersInfo => ({
      supports_explicit_backend: true, voices: {},
      providers: { openrouter: { models: ["Model"], model_capabilities: { Model: { pricing: {
        currency: "USD", basis: "input_character", rate, per: 1,
        status: "comparable", source: "openrouter", freshness: "fresh",
        fetched_at: 100, fresh_until: 160, stale_until: 220
      } } } } }
    })
    vi.mocked(fetchTtsProviders).mockResolvedValueOnce(pricingAt("0.016")).mockResolvedValue(pricingAt("0.021"))
    const { result } = renderHook(() => useTtsProviderData({ provider: "tldw" }), { wrapper: buildHarness().wrapper })
    const rate = () => result.current.providersInfo?.providers.openrouter.model_capabilities?.Model.pricing?.rate

    await waitFor(() => expect(rate()).toBe("0.016"))
    try {
      const setAvailability = (available: boolean) => event === "focus"
        ? focusManager.setFocused(available)
        : onlineManager.setOnline(available)
      act(() => setAvailability(false))
      act(() => setAvailability(true))
      await waitFor(() => expect(rate()).toBe("0.021"))
    } finally {
      focusManager.setFocused(undefined)
      onlineManager.setOnline(true)
    }
  })

  it("retries an unverified catalog owner on reconnect without an auth revision change", async () => {
    const owner = { ownerId: "verified-owner", authorizationRevision: "verified-authority" }
    vi.mocked(resolveRecipePersistenceOwnerView).mockResolvedValueOnce(null).mockResolvedValue(owner)
    const { result } = renderHook(() => useTtsProviderData({ provider: "tldw" }), { wrapper: buildHarness().wrapper })

    await waitFor(() => expect(result.current.catalogScope.ready).toBe(true))
    const revision = result.current.catalogScope.revision
    expect(result.current.catalogScope.key).toEqual([revision, null, null])

    try {
      act(() => onlineManager.setOnline(false))
      act(() => onlineManager.setOnline(true))
      await waitFor(() => expect(result.current.catalogScope.key).toEqual([
        revision, owner.ownerId, owner.authorizationRevision
      ]))
    } finally {
      onlineManager.setOnline(true)
    }
  })

  it("reports a failed provider load and clears the error after a retry", async () => {
    const unavailable = new Error("Server unavailable")
    const recovered = { providers: { openrouter: { models: ["Vendor/Model"] } }, voices: {} }
    vi.mocked(fetchTtsProviders).mockRejectedValueOnce(unavailable).mockResolvedValue(recovered)
    const { result } = renderHook(() => useTtsProviderData({ provider: "tldw" }), { wrapper: buildHarness().wrapper })

    await waitFor(() => expect(result.current.providersError).toBe(unavailable))
    expect(result.current.providersLoading).toBe(false)
    await act(async () => { await result.current.refetchTtsProviders() })
    await waitFor(() => expect(result.current.providersInfo).toEqual(recovered))
    expect(result.current.providersError).toBeNull()
  })

  it("loads ElevenLabs metadata with a bounded timeout", async () => {
    vi.mocked(getVoices).mockResolvedValue([
      { voice_id: "voice-1", name: "Voice 1" }
    ])
    vi.mocked(getModels).mockResolvedValue([
      { model_id: "model-1", name: "Model 1" }
    ])

    const { wrapper } = buildHarness()
    const { result } = renderHook(
      () =>
        useTtsProviderData({
          provider: "elevenlabs",
          elevenLabsApiKey: "test-key"
        }),
      { wrapper }
    )

    await waitFor(() => {
      expect(result.current.elevenLabsLoading).toBe(false)
      expect(result.current.elevenLabsData?.voices).toHaveLength(1)
      expect(result.current.elevenLabsData?.models).toHaveLength(1)
    })

    expect(getVoices).toHaveBeenCalledWith("test-key", { timeoutMs: 10_000 })
    expect(getModels).toHaveBeenCalledWith("test-key", { timeoutMs: 10_000 })
    expect(result.current.elevenLabsError).toBeNull()
    expect(typeof result.current.refetchElevenLabs).toBe("function")
  })

  it("surfaces ElevenLabs metadata failures for retry UX", async () => {
    vi.mocked(getVoices).mockRejectedValue(new Error("Request timeout"))
    vi.mocked(getModels).mockResolvedValue([
      { model_id: "model-1", name: "Model 1" }
    ])

    const { wrapper } = buildHarness()
    const { result } = renderHook(
      () =>
        useTtsProviderData({
          provider: "elevenlabs",
          elevenLabsApiKey: "test-key"
        }),
      { wrapper }
    )

    await waitFor(() => {
      expect(result.current.elevenLabsLoading).toBe(false)
      expect(result.current.elevenLabsError).toBeTruthy()
    })

    expect(getVoices).toHaveBeenCalledWith("test-key", { timeoutMs: 10_000 })
    expect(getModels).toHaveBeenCalledWith("test-key", { timeoutMs: 10_000 })
    expect(result.current.elevenLabsData).toBeUndefined()
  })

  it("scopes model and voice queries by exact backend and model", async () => {
    vi.mocked(fetchTtsProviders).mockResolvedValue({
      providers: { "gateway:Company": { models: ["Vendor/Exact-Case"] } },
      voices: {},
      supports_explicit_backend: true
    })
    const { client, wrapper } = buildHarness()

    const { result } = renderHook(
      () =>
        useTtsProviderData({
          provider: "tldw",
          backend: "gateway:Company",
          model: "Vendor/Exact-Case",
          inferredProviderKey: "openai"
        }),
      { wrapper }
    )

    await waitFor(() => {
      expect(fetchTldwTtsModels).toHaveBeenCalledWith("gateway:Company")
      expect(fetchTldwVoiceCatalog).toHaveBeenCalledWith("gateway:Company", {
        model: "Vendor/Exact-Case"
      })
      expect(result.current.tldwTtsModels).toEqual([])
      expect(result.current.tldwVoiceCatalog).toEqual([])
    })

    expect(
      client
        .getQueryCache()
        .findAll()
        .map((query) => query.queryKey)
    ).toEqual(
      expect.arrayContaining([
        expect.arrayContaining(["tldw-tts-models", "gateway:Company"]),
        expect.arrayContaining([
          "tldw-voice-catalog",
          "gateway:Company",
          "Vendor/Exact-Case"
        ])
      ])
    )
  })

  it("ignores late model and voice results from a previous selection", async () => {
    vi.mocked(fetchTtsProviders).mockResolvedValue({
      providers: { "gateway:Old": { models: ["Old/Model"] }, "gateway:New": { models: ["New/Model"] } },
      voices: {},
      supports_explicit_backend: true
    })
    let resolveOldModels!: (value: { id: string; label: string }[]) => void
    let resolveOldVoices!: (value: { id: string; name: string }[]) => void
    vi.mocked(fetchTldwTtsModels).mockImplementation((backend?: string) => {
      if (backend === "gateway:Old") {
        return new Promise((resolve) => {
          resolveOldModels = resolve
        })
      }
      return Promise.resolve([{ id: "New/Model", label: "New/Model" }])
    })
    vi.mocked(fetchTldwVoiceCatalog).mockImplementation((provider: string) => {
      if (provider === "gateway:Old") {
        return new Promise((resolve) => {
          resolveOldVoices = resolve
        })
      }
      return Promise.resolve([{ id: "NewVoice", name: "New Voice" }])
    })
    const { wrapper } = buildHarness()

    const { result, rerender } = renderHook(
      ({ backend, model }) =>
        useTtsProviderData({
          provider: "tldw",
          backend,
          model,
          inferredProviderKey: null
        }),
      {
        initialProps: { backend: "gateway:Old", model: "Old/Model" },
        wrapper
      }
    )

    await waitFor(() => {
      expect(fetchTldwTtsModels).toHaveBeenCalledWith("gateway:Old")
      expect(fetchTldwVoiceCatalog).toHaveBeenCalledWith("gateway:Old", {
        model: "Old/Model"
      })
    })

    rerender({ backend: "gateway:New", model: "New/Model" })

    await waitFor(() => {
      expect(result.current.tldwTtsModels?.[0]?.id).toBe("New/Model")
      expect(result.current.tldwVoiceCatalog?.[0]?.id).toBe("NewVoice")
    })

    resolveOldModels([{ id: "Old/Model", label: "Old/Model" }])
    resolveOldVoices([{ id: "OldVoice", name: "Old Voice" }])

    await waitFor(() => {
      expect(result.current.tldwTtsModels?.[0]?.id).toBe("New/Model")
      expect(result.current.tldwVoiceCatalog?.[0]?.id).toBe("NewVoice")
    })
  })

  it.each([
    ["false", false],
    ["missing", undefined],
    ["true but the backend is no longer admitted", true]
  ])(
    "uses legacy discovery when explicit backend support is %s",
    async (_label, supportsExplicitBackend) => {
      vi.mocked(fetchTtsProviders).mockResolvedValue({
        providers: {},
        voices: {},
        ...(supportsExplicitBackend === undefined
          ? {}
          : { supports_explicit_backend: supportsExplicitBackend })
      })
      const { wrapper } = buildHarness()

      renderHook(
        () =>
          useTtsProviderData({
            provider: "tldw",
            backend: "gateway:Stored",
            model: "Vendor/Exact",
            inferredProviderKey: "openai"
          }),
        { wrapper }
      )

      await waitFor(() => {
        expect(fetchTldwTtsModels).toHaveBeenCalledWith(undefined)
        expect(fetchTldwVoiceCatalog).toHaveBeenCalledWith("openai", undefined)
      })
      expect(fetchTldwTtsModels).not.toHaveBeenCalledWith("gateway:Stored")
      expect(
        vi
          .mocked(fetchTldwVoiceCatalog)
          .mock.calls.some(([catalogProvider]) => catalogProvider === "gateway:Stored")
      ).toBe(false)
    }
  )

  it("uses legacy discovery when provider capability discovery fails", async () => {
    vi.mocked(fetchTtsProviders).mockRejectedValue(new Error("old server"))
    const { wrapper } = buildHarness()

    renderHook(
      () =>
        useTtsProviderData({
          provider: "tldw",
          backend: "gateway:Stored",
          model: "Vendor/Exact",
          inferredProviderKey: "openai"
        }),
      { wrapper }
    )

    await waitFor(() => {
      expect(fetchTldwTtsModels).toHaveBeenCalledWith(undefined)
      expect(fetchTldwVoiceCatalog).toHaveBeenCalledWith("openai", undefined)
    })
    expect(fetchTldwTtsModels).not.toHaveBeenCalledWith("gateway:Stored")
    expect(
      vi
        .mocked(fetchTldwVoiceCatalog)
        .mock.calls.some(([catalogProvider]) => catalogProvider === "gateway:Stored")
    ).toBe(false)
  })

  it("does not scope discovery to a saved backend until support is confirmed", async () => {
    let resolveProviders!: (value: TldwTtsProvidersInfo) => void
    vi.mocked(fetchTtsProviders).mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveProviders = resolve
        })
    )
    const { wrapper } = buildHarness()

    renderHook(
      () =>
        useTtsProviderData({
          provider: "tldw",
          backend: "gateway:Stored",
          model: "Vendor/Exact",
          inferredProviderKey: "openai"
        }),
      { wrapper }
    )

    await waitFor(() => {
      expect(fetchTldwTtsModels).toHaveBeenCalledWith(undefined)
      expect(fetchTldwVoiceCatalog).toHaveBeenCalledWith("openai", undefined)
    })
    expect(fetchTldwTtsModels).not.toHaveBeenCalledWith("gateway:Stored")

    resolveProviders({
      providers: { "gateway:Stored": { models: ["Vendor/Exact"] } },
      voices: {},
      supports_explicit_backend: true
    })

    await waitFor(() => {
      expect(fetchTldwTtsModels).toHaveBeenCalledWith("gateway:Stored")
      expect(fetchTldwVoiceCatalog).toHaveBeenCalledWith("gateway:Stored", {
        model: "Vendor/Exact"
      })
    })
  })
  it("keeps mix fields on catalog voices and adds none to plain voices", async () => {
    vi.mocked(fetchTldwVoiceCatalog).mockResolvedValue([
      {
        id: "mix:starter-grace",
        name: "Grace",
        kind: "mix",
        starter: true,
        recipe: "af_nicole+af_aoede(0.2)",
        speed: 0.9
      },
      { id: "af_nicole", name: "Nicole" }
    ] as any)
    const { wrapper } = buildHarness()
    const { result } = renderHook(
      () => useTtsProviderData({ provider: "tldw", model: "kokoro", inferredProviderKey: "kokoro" }),
      { wrapper }
    )
    await waitFor(() => expect(result.current.tldwVoiceCatalog?.length).toBe(2))
    const [mix, plain] = result.current.tldwVoiceCatalog as any[]
    expect(mix).toMatchObject({
      kind: "mix",
      starter: true,
      recipe: "af_nicole+af_aoede(0.2)",
      speed: 0.9
    })
    for (const k of ["kind", "starter", "recipe", "speed"]) expect(k in plain).toBe(false)
  })
})
