import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const boundary = vi.hoisted(() => ({
  local: new Map<string, unknown>(),
  session: new Map<string, unknown>(),
  watch: vi.fn(),
  fetch: vi.fn()
}))
vi.mock("wxt/browser", () => ({
  browser: { runtime: { id: null, sendMessage: vi.fn() } }
}))
vi.mock("@/utils/safe-storage", () => ({
  safeStorageSerde: {
    serializer: JSON.stringify,
    deserializer: (value: unknown) => value
  },
  createSafeStorage: ({ area }: { area?: string } = {}) => {
    const values = area === "session" ? boundary.session : boundary.local
    return {
      get: async (key: string) => values.get(key) ?? null,
      set: async (key: string, value: unknown) => {
        values.set(key, value)
      },
      remove: async (key: string) => {
        values.delete(key)
      },
      watch: (...args: unknown[]) => boundary.watch(...args),
      unwatch: () => {}
    }
  }
}))

import { deriveSingleUserApiKeyCredentialScope } from "../chat-surface-scope"
import {
  createServicePromptScopeLease,
  type ServicePromptScope
} from "../service-prompts"
import { TldwConfigService } from "../tldw/config-service"
import { resolveDirectBrowserConfig } from "../tldw/direct-browser-config"
import { getWorkflowDefinition } from "../tldw/workflows"

const serverUrl = "http://127.0.0.1:18800"
const keylessConfig = { authMode: "single-user" as const, serverUrl }
const deviceKeyConfig = {
  serverUrl,
  authMode: "single-user" as const,
  authSource: "manual" as const,
  credentialSource: "manual" as const,
  apiKeyPersistence: "device" as const,
  apiKeyServerOrigin: serverUrl,
  apiKey: "stored-key"
}
const envKeyScope = deriveSingleUserApiKeyCredentialScope("single-user", "env-key")!
const storage = {
  get: async <T>(key: string) => (boundary.local.get(key) ?? null) as T | null,
  set: async (key: string, value: unknown) => {
    boundary.local.set(key, value)
  },
  remove: async (key: string) => {
    boundary.local.delete(key)
  }
}
const directApiKey = async () =>
  (await resolveDirectBrowserConfig(storage))?.apiKey

beforeEach(() => {
  boundary.local.clear()
  boundary.session.clear()
  boundary.fetch.mockReset()
  boundary.watch.mockReset()
  vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", undefined)
  vi.stubEnv("VITE_TLDW_API_KEY", undefined)
  vi.stubEnv("VITE_TLDW_DEFAULT_API_KEY", undefined)
  vi.stubEnv("NEXT_PUBLIC_X_API_KEY", " env-key ")
  vi.stubGlobal("fetch", boundary.fetch)
})
afterEach(() => {
  vi.unstubAllGlobals()
  vi.unstubAllEnvs()
})

describe("direct requests and the build-time API key", () => {
  it("uses the build-time key when the stored config has none", async () => {
    boundary.local.set("tldwConfig", keylessConfig)
    expect(await directApiKey()).toBe("env-key")
  })

  it("keeps a stored device key", async () => {
    boundary.local.set("tldwConfig", deviceKeyConfig)
    expect(await directApiKey()).toBe("stored-key")
  })

  it("stays unconfigured when nothing is stored", async () => {
    await expect(resolveDirectBrowserConfig(storage)).resolves.toBeNull()
  })

  it("does not add the key in quickstart mode", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "quickstart")
    boundary.local.set("tldwConfig", keylessConfig)
    const config = await resolveDirectBrowserConfig(storage)
    expect(config).not.toBeNull()
    expect(config?.apiKey).toBeUndefined()
  })

  it("agrees with the config service", async () => {
    boundary.local.set("tldwConfig", keylessConfig)
    const service = new TldwConfigService()
    await service.initialize()
    expect(service.current?.apiKey).toBe("env-key")
    expect(await directApiKey()).toBe(service.current?.apiKey)
  })

  it("a scoped request is sent with the key, not refused", async () => {
    boundary.local.set("tldwConfig", keylessConfig)
    const definition = {
      name: "Saved workflow",
      version: 2,
      steps: [{ id: "clean", type: "text_clean", config: { text: "x" } }]
    }
    boundary.fetch.mockResolvedValue(
      new Response(
        JSON.stringify({ id: 7, name: definition.name, version: 2, is_active: true, definition }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      )
    )
    await expect(
      getWorkflowDefinition(7, {
        requestScope: {
          config: {
            serverUrl,
            authMode: "single-user",
            authSource: "manual",
            expectedSingleUserApiKeyScope: envKeyScope
          },
          userId: null
        },
        signal: new AbortController().signal
      })
    ).resolves.toMatchObject({ id: 7 })
    expect(boundary.fetch).toHaveBeenCalledTimes(1)
    expect(
      new Headers(boundary.fetch.mock.calls[0][1].headers).get("X-API-Key")
    ).toBe("env-key")
  })

  it("a keyless tldwConfig write does not revoke an env-key owner", () => {
    const scope: ServicePromptScope = {
      config: {
        serverUrl,
        authMode: "single-user",
        authSource: undefined,
        orgId: undefined,
        expectedSingleUserApiKeyScope: envKeyScope
      },
      scopeKey: "env-key-owner",
      userId: null,
      clientPrincipalVerified: true
    }
    const lease = createServicePromptScopeLease()
    try {
      lease.bind(scope)
      const watched = boundary.watch.mock.calls.at(-1)![0] as {
        tldwConfig: (change: { newValue?: unknown }) => void
      }

      watched.tldwConfig({ newValue: keylessConfig })
      expect(lease.scopeInvalidatedSignal.aborted).toBe(false)

      watched.tldwConfig({ newValue: { ...deviceKeyConfig, apiKey: "other-key" } })
      expect(lease.scopeInvalidatedSignal.aborted).toBe(true)
    } finally {
      lease.release()
    }
  })
})

describe("editor ownership on a settings write", () => {
  const sessionConfig = {
    ...keylessConfig,
    credentialSource: "manual",
    apiKeyPersistence: "session",
    apiKeyServerOrigin: serverUrl
  }

  const bindOwner = (apiKey: string) => {
    const lease = createServicePromptScopeLease()
    lease.bind({
      config: {
        ...keylessConfig,
        orgId: undefined,
        authSource: undefined,
        expectedSingleUserApiKeyScope: deriveSingleUserApiKeyCredentialScope(
          "single-user", apiKey
        )!
      },
      scopeKey: "editor",
      userId: null,
      clientPrincipalVerified: true
    })
    const watched = boundary.watch.mock.calls.at(-1)![0] as {
      tldwConfig: (change: { newValue?: unknown }) => void | Promise<void>
    }
    return { lease, save: (newValue: unknown) => watched.tldwConfig({ newValue }) }
  }

  it.each([
    ["a replaced key", { ...sessionConfig, apiKey: "replacement" }],
    ["a removed key", null],
    ["a different origin", { ...sessionConfig, apiKey: "session-key", apiKeyServerOrigin: "https://other.example" }]
  ])("retains a session owner across a save and revokes it for %s", async (_, next) => {
    const session = "tldwManualSessionApiKey"
    boundary.local.set("tldwConfig", sessionConfig)
    boundary.session.set(session, { ...sessionConfig, apiKey: "session-key" })
    expect(await directApiKey()).toBe("session-key")
    const { lease, save } = bindOwner("session-key")
    try {
      await save({ ...sessionConfig, requestTimeout: 2000 })
      expect(lease.scopeInvalidatedSignal.aborted).toBe(false)
      expect(boundary.local.get("tldwConfig")).not.toHaveProperty("apiKey")
      boundary.session.set(session, next)
      await save(sessionConfig)
      expect(lease.signal.aborted).toBe(true)
      expect(lease.scopeInvalidatedSignal.aborted).toBe(true)
    } finally {
      lease.release()
    }
  })

  it("ignores a session read that finishes after release", async () => {
    const { lease, save } = bindOwner("previous-session")
    const pending = save(sessionConfig)
    lease.release()
    await pending
    expect(lease.scopeInvalidatedSignal.aborted).toBe(false)
  })

  it("revokes a changed target immediately while a session read is pending", async () => {
    const { lease, save } = bindOwner("env-key")
    try {
      const pending = save(sessionConfig)
      void save({ ...sessionConfig, serverUrl: "https://other.example" })
      expect(lease.signal.aborted).toBe(true)
      await pending
      expect(lease.scopeInvalidatedSignal.aborted).toBe(true)
    } finally {
      lease.release()
    }
  })

  it("ignores a legacy bare key and revokes the fallback owner for a valid device key", async () => {
    const legacy = { ...keylessConfig, apiKey: "legacy" }
    boundary.local.set("tldwConfig", legacy)
    expect(await directApiKey()).toBe("env-key")
    const { lease, save } = bindOwner("env-key")
    try {
      await save(legacy)
      expect(lease.signal.aborted).toBe(false)
      await save(deviceKeyConfig)
      expect(lease.signal.aborted).toBe(true)
    } finally {
      lease.release()
    }
  })

  it("keeps a cookie session free of build-time credentials", async () => {
    boundary.local.set("tldwConfig", { serverUrl, authMode: "multi-user", authSource: "cookie-session" })
    const direct = await resolveDirectBrowserConfig(storage)
    expect(direct?.authSource).toBe("cookie-session")
    expect(direct?.apiKey).toBeUndefined()
  })
})
