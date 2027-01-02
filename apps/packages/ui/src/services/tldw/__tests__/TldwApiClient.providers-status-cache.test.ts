import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  bgRequest: vi.fn()
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) =>
    (mocks.bgRequest as (...args: unknown[]) => unknown)(...args),
  bgStream: vi.fn(),
  bgUpload: vi.fn()
}))

const importClient = async () => {
  // Fresh module graph per test so the module-level cache starts empty.
  vi.resetModules()
  const mod = await import("../TldwApiClient")
  return mod
}

describe("getProvidersStatus TTL cache", () => {
  beforeEach(() => {
    mocks.bgRequest.mockReset()
    mocks.bgRequest.mockResolvedValue({
      providers: [{ name: "openai", configured: true, requires_api_key: true }],
      any_configured: true
    })
  })

  it("serves concurrent callers from one in-flight request", async () => {
    let resolveFirst!: (value: unknown) => void
    mocks.bgRequest.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveFirst = resolve
        })
    )

    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()

    const first = client.getProvidersStatus()
    const second = client.getProvidersStatus()
    resolveFirst({
      providers: [{ name: "openai", configured: true, requires_api_key: true }],
      any_configured: true
    })

    const [a, b] = await Promise.all([first, second])
    expect(mocks.bgRequest).toHaveBeenCalledTimes(1)
    expect(a).toEqual(b)
    expect(a.any_configured).toBe(true)
  })

  it("reuses a cached response within the TTL window", async () => {
    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()

    await client.getProvidersStatus()
    await client.getProvidersStatus()
    await client.getProvidersStatus()

    expect(mocks.bgRequest).toHaveBeenCalledTimes(1)
  })

  it("does not serve a cached response to a fresh client after TTL expiry", async () => {
    vi.useFakeTimers()
    try {
      const { TldwApiClient } = await importClient()
      const client = new TldwApiClient()

      await client.getProvidersStatus()
      expect(mocks.bgRequest).toHaveBeenCalledTimes(1)

      vi.advanceTimersByTime(61_000)

      await client.getProvidersStatus()
      expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
    } finally {
      vi.useRealTimers()
    }
  })

  it("does not cache failed responses", async () => {
    mocks.bgRequest.mockRejectedValueOnce(new Error("boom"))
    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()

    await expect(client.getProvidersStatus()).rejects.toThrow("boom")
    await client.getProvidersStatus()

    expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
  })

  it("does not reuse another server's cached provider status after an authority change", async () => {
    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()
    await client.getProvidersStatus()
    const current = { providers: [], any_configured: false }
    mocks.bgRequest.mockResolvedValueOnce(current)

    window.dispatchEvent(new CustomEvent("tldw:config-updated", {
      detail: { authorityChanged: true }
    }))

    expect(await new TldwApiClient().getProvidersStatus()).toEqual(current)
    expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
  })

  it("does not join or publish a held response from the previous authority", async () => {
    let resolveOld!: (value: unknown) => void
    let resolveCurrent!: (value: unknown) => void
    mocks.bgRequest.mockImplementationOnce(() => new Promise(resolve => { resolveOld = resolve }))
    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()
    const old = client.getProvidersStatus().catch(error => error)
    window.dispatchEvent(new Event("tldw:auth-principal-changed"))
    mocks.bgRequest.mockImplementationOnce(() => new Promise(resolve => { resolveCurrent = resolve }))
    const current = client.getProvidersStatus()

    expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
    resolveOld({ providers: [{ name: "previous" }], any_configured: true })
    expect(await old).toMatchObject({ status: 412 })
    const joined = client.getProvidersStatus()
    expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
    const value = { providers: [{ name: "current" }], any_configured: true }
    resolveCurrent(value)
    expect(await Promise.all([current, joined])).toEqual([value, value])
    expect(await client.getProvidersStatus()).toEqual(value)
  })

  it("does not overwrite the current cache when an old authority settles last", async () => {
    let resolveOld!: (value: unknown) => void
    mocks.bgRequest.mockImplementationOnce(() => new Promise(resolve => { resolveOld = resolve }))
    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()
    const old = client.getProvidersStatus().catch(error => error)
    window.dispatchEvent(new Event("tldw:auth-credentials-changed"))
    const value = { providers: [{ name: "current" }], any_configured: true }
    mocks.bgRequest.mockResolvedValueOnce(value)
    const current = client.getProvidersStatus()
    expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
    expect(await current).toEqual(value)
    resolveOld({ providers: [{ name: "previous" }], any_configured: true })
    expect(await old).toMatchObject({ status: 412 })
    expect(await client.getProvidersStatus()).toEqual(value)
    expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
  })

  it("rejects an authority change between a cache read and delivery to its caller", async () => {
    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()
    await client.getProvidersStatus()
    const cached = client.getProvidersStatus()
    window.dispatchEvent(new Event("tldw:auth-principal-changed"))
    await expect(cached).rejects.toMatchObject({ status: 412 })
    expect(mocks.bgRequest).toHaveBeenCalledTimes(1)
  })
})


describe("provider status after a normal connection boundary", () => {
  const configured = {
    providers: [{ name: "openai", configured: true, requires_api_key: true }],
    any_configured: true
  }
  const missing = {
    providers: [{ name: "openai", configured: false, requires_api_key: true }],
    any_configured: false
  }
  const changeServer = () => window.dispatchEvent(
    new CustomEvent("tldw:config-updated", { detail: { authorityChanged: true } })
  )

  beforeEach(() => {
    mocks.bgRequest.mockReset()
  })

  it("shows the new server's missing provider instead of a prior server's cached status", async () => {
    mocks.bgRequest.mockResolvedValueOnce(configured).mockResolvedValueOnce(missing)
    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()

    expect((await client.getProvidersStatus()).any_configured).toBe(true)
    changeServer()

    expect(await client.getProvidersStatus()).toEqual({
      providers: [{ name: "openai", configured: false, requires_api_key: true }],
      any_configured: false
    })
  })

  it("rejects a retired server's pending result and retains the new server's response", async () => {
    let resolveOld!: (value: unknown) => void
    mocks.bgRequest.mockImplementationOnce(() => new Promise(resolve => {
      resolveOld = resolve
    })).mockResolvedValueOnce(missing)
    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()
    const old = client.getProvidersStatus().catch(error => error)

    changeServer()
    const current = client.getProvidersStatus()
    resolveOld(configured)

    expect(await current).toEqual(missing)
    expect(await old).toMatchObject({ status: 412 })
    expect(await client.getProvidersStatus()).toEqual(missing)
  })
})

describe("provider status after a provider key changes", () => {
  const noneConfigured = {
    providers: [{ name: "openai", configured: false, requires_api_key: true }],
    any_configured: false
  }
  const oneConfigured = {
    providers: [{ name: "openai", configured: true, requires_api_key: true }],
    any_configured: true
  }
  const keySaved = { provider: "openai", status: "valid", key_hint: "sk-…1234", updated_at: "t" }
  const STATUS_PATH = "/api/v1/config/providers"

  // Answers the status read with `noneConfigured` first and `oneConfigured` afterwards, so a test
  // can tell a fresh read from the cached one.
  const answerStatusReads = () => {
    let reads = 0
    mocks.bgRequest.mockImplementation(async (request: { path: string }) => {
      if (request.path === STATUS_PATH) return reads++ === 0 ? noneConfigured : oneConfigured
      return keySaved
    })
  }
  const statusReads = () =>
    mocks.bgRequest.mock.calls.filter(([request]) => request.path === STATUS_PATH).length

  beforeEach(() => {
    mocks.bgRequest.mockReset()
    answerStatusReads()
  })

  it("shows the key after it is saved", async () => {
    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()
    await client.updateConfig({ serverUrl: "https://tldw.test", authMode: "single-user", apiKey: "k" })

    expect((await client.getProvidersStatus()).any_configured).toBe(false)
    await client.upsertUserProviderKey("openai", "sk-new")

    expect((await client.getProvidersStatus()).any_configured).toBe(true)
    expect(statusReads()).toBe(2)
  })

  it("shows the key as gone after it is deleted", async () => {
    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()

    await client.updateConfig({ serverUrl: "https://tldw.test", authMode: "single-user", apiKey: "k" })
    await client.getProvidersStatus()
    await client.deleteUserProviderKey("openai")
    await client.getProvidersStatus()

    expect(statusReads()).toBe(2)
  })

  it("reads again when a configuration change is announced without an authority change", async () => {
    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()

    await client.getProvidersStatus()
    window.dispatchEvent(new CustomEvent("tldw:config-updated"))

    expect((await client.getProvidersStatus()).any_configured).toBe(true)
    expect(statusReads()).toBe(2)
  })

  it.each(["save", "delete", "event"])("separates pending reads across a %s", async (action) => {
    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()
    await client.updateConfig({ serverUrl: "https://tldw.test", authMode: "single-user", apiKey: "k" })
    const before = action === "delete" ? oneConfigured : noneConfigured
    const after = action === "delete" ? noneConfigured : oneConfigured
    let finish!: (value: typeof before) => void
    const pending = new Promise<typeof before>((resolve) => { finish = resolve })
    mocks.bgRequest.mockImplementationOnce(() => pending)
    mocks.bgRequest.mockImplementation(async (request: { path: string }) =>
      request.path === STATUS_PATH ? after : keySaved
    )

    const oldRead = client.getProvidersStatus()
    if (action === "save") await client.upsertUserProviderKey("openai", "sk-new")
    else if (action === "delete") await client.deleteUserProviderKey("openai")
    else window.dispatchEvent(new CustomEvent("tldw:config-updated"))

    const freshReads = [client.getProvidersStatus(), client.getProvidersStatus()]
    try {
      expect(statusReads()).toBe(2)
      expect(await Promise.all(freshReads)).toEqual([after, after])
    } finally {
      finish(before)
    }
    expect(await oldRead).toEqual(after)
    expect(await client.getProvidersStatus()).toEqual(after)
    expect(statusReads()).toBe(2)
  })

  it("reads again after OpenAI OAuth is disconnected", async () => {
    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()

    await client.updateConfig({ serverUrl: "https://tldw.test", authMode: "single-user", apiKey: "k" })
    expect((await client.getProvidersStatus()).any_configured).toBe(false)
    await client.disconnectOpenAIOAuth()

    expect((await client.getProvidersStatus()).any_configured).toBe(true)
    expect(statusReads()).toBe(2)
  })

  it("reads again after switching the OpenAI credential source", async () => {
    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()

    await client.updateConfig({ serverUrl: "https://tldw.test", authMode: "single-user", apiKey: "k" })
    expect((await client.getProvidersStatus()).any_configured).toBe(false)
    await client.switchOpenAICredentialSource("api_key")

    expect((await client.getProvidersStatus()).any_configured).toBe(true)
    expect(statusReads()).toBe(2)
  })

  it("keeps the cached value when saving the key fails", async () => {
    const { TldwApiClient } = await importClient()
    const client = new TldwApiClient()
    await client.updateConfig({ serverUrl: "https://tldw.test", authMode: "single-user", apiKey: "k" })

    expect((await client.getProvidersStatus()).any_configured).toBe(false)
    mocks.bgRequest.mockImplementation(async (request: { path: string }) => {
      if (request.path === STATUS_PATH) return oneConfigured
      throw new Error("refused")
    })
    await expect(client.upsertUserProviderKey("openai", "sk-new")).rejects.toThrow()
    await expect(client.disconnectOpenAIOAuth()).rejects.toThrow()
    await expect(client.switchOpenAICredentialSource("api_key")).rejects.toThrow()

    expect((await client.getProvidersStatus()).any_configured).toBe(false)
    expect(statusReads()).toBe(1)
  })
})
