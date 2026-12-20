import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  storage: new Map<string, unknown>()
}))

vi.mock("@/utils/safe-storage", () => ({
  createSafeStorage: () => ({
    get: async (key: string) => mocks.storage.get(key) ?? null,
    set: async (key: string, value: unknown) => {
      mocks.storage.set(key, value)
    },
    remove: async (key: string) => {
      mocks.storage.delete(key)
    }
  }),
  safeStorageSerde: {
    serializer: JSON.stringify,
    deserializer: (value: unknown) =>
      typeof value === "string" ? JSON.parse(value) : value
  }
}))

import * as browserNetworking from "../browser-networking"
import { clearRuntimeAuthOverride, setRuntimeSingleUserApiKeyOverride } from "../runtime-auth-override"
import { TldwApiClient, tldwClient } from "../TldwApiClient"
import { TldwConfigService, tldwConfigService, type TldwConfig } from "../config-service"

const storedConfig = (serverUrl: string): TldwConfig => ({
  serverUrl,
  authMode: "single-user",
  apiKey: "fixture-key"
})

beforeEach(() => {
  mocks.storage.clear()
})

describe("TldwConfigService", () => {
  it.each([
    [null, "http://127.0.0.1:8000"],
    ["https://quickstart.example.test", "https://quickstart.example.test"]
  ] as const)("keeps runtime-only discovery credential-free with quickstart %s", async (quickstart, serverUrl) => {
    const service = new TldwConfigService()
    const target = vi.spyOn(browserNetworking, "getQuickstartWebUiServerUrl").mockReturnValue(quickstart)
    setRuntimeSingleUserApiKeyOverride("runtime-only-test-credential")
    try {
      const expected = { serverUrl, authMode: "single-user" }
      await expect(service.ensureConfigForRequest(false, null)).resolves.toStrictEqual(expected)
      await expect(service.ensureConfigForRequest(true, null)).resolves.toStrictEqual({
        ...expected,
        apiKey: "runtime-only-test-credential"
      })
      expect(service.current).toBeNull()
    } finally {
      clearRuntimeAuthOverride()
      target.mockRestore()
    }
  })

  it("gives each ad-hoc client its own config state and the exported client the shared one", () => {
    expect(new TldwApiClient().configService).not.toBe(new TldwApiClient().configService)
    expect(tldwClient.configService).toBe(tldwConfigService)
  })

  it("keeps per-instance caches apart while reading the same storage", async () => {
    mocks.storage.set("tldwConfig", storedConfig("https://a.example.test"))
    const first = new TldwConfigService()
    const second = new TldwConfigService()

    expect(first.current).toBeNull()
    expect((await first.getConfig())?.serverUrl).toBe("https://a.example.test")

    mocks.storage.set("tldwConfig", storedConfig("https://b.example.test"))
    expect((await second.getConfig())?.serverUrl).toBe("https://b.example.test")
    expect(first.current?.serverUrl).toBe("https://a.example.test")
  })

  it("lets the shared service and the exported client read one config", async () => {
    const read = vi
      .spyOn(tldwConfigService, "getConfig")
      .mockResolvedValue(storedConfig("https://shared.example.test"))

    expect((await tldwClient.getConfig())?.serverUrl).toBe("https://shared.example.test")
    expect(read).toHaveBeenCalledTimes(1)
  })

  describe("host routing", () => {
    it("re-enters the owning client's public methods, so overrides there stay authoritative", async () => {
      const client = new TldwApiClient()
      const initialize = vi.spyOn(client, "initialize").mockResolvedValue(undefined)
      const getConfig = vi
        .spyOn(client, "getConfig")
        .mockResolvedValue(storedConfig("https://host.example.test"))

      const resolved = await client.ensureConfigForRequest(true)

      expect(resolved.serverUrl).toBe("https://host.example.test")
      expect(getConfig).toHaveBeenCalledTimes(1)
      expect(initialize).not.toHaveBeenCalled()
    })

    it("initializes through the host when it has no config yet", async () => {
      const client = new TldwApiClient()
      const initialize = vi.spyOn(client, "initialize").mockResolvedValue(undefined)

      await client.configService.getConfig()

      expect(initialize).toHaveBeenCalledTimes(1)
    })

    it("uses its own methods when no host is attached", async () => {
      const service = new TldwConfigService()
      const initialize = vi.spyOn(service, "initialize").mockResolvedValue(undefined)

      await service.getConfig()

      expect(initialize).toHaveBeenCalledTimes(1)
    })
  })

  describe("effective server URL changes", () => {
    it("notifies subscribers only when an applied config changes the URL", async () => {
      const service = new TldwConfigService()
      const changed = vi.fn()
      service.onBaseUrlChange(changed)

      mocks.storage.set("tldwConfig", storedConfig("https://a.example.test"))
      await service.initialize()
      expect(changed).not.toHaveBeenCalled()

      await service.initialize()
      expect(changed).not.toHaveBeenCalled()

      mocks.storage.set("tldwConfig", storedConfig("https://b.example.test"))
      await service.initialize()
      expect(changed).toHaveBeenCalledTimes(1)
    })

    it("stops notifying a subscriber that unsubscribed", async () => {
      const service = new TldwConfigService()
      const changed = vi.fn()
      service.onBaseUrlChange(changed)()

      mocks.storage.set("tldwConfig", storedConfig("https://a.example.test"))
      await service.initialize()
      mocks.storage.set("tldwConfig", storedConfig("https://b.example.test"))
      await service.initialize()

      expect(changed).not.toHaveBeenCalled()
    })

    it("exposes the hydrated config without triggering initialization", async () => {
      const service = new TldwConfigService()
      mocks.storage.set("tldwConfig", storedConfig("https://a.example.test"))
      await service.initialize()
      const initialize = vi.spyOn(service, "initialize")

      expect(service.current?.serverUrl).toBe("https://a.example.test")
      expect(service.current?.serverUrl).toBe("https://a.example.test")

      expect(initialize).not.toHaveBeenCalled()
    })

    it("subscribes every client, so a server switch retires its cached path resolution", () => {
      const subscribe = vi.spyOn(TldwConfigService.prototype, "onBaseUrlChange")

      new TldwApiClient()

      expect(subscribe).toHaveBeenCalledTimes(1)
    })
  })
})
