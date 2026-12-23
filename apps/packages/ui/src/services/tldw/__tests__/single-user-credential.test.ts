import { describe, expect, it, vi } from "vitest"

vi.mock("@/utils/media-navigation-scope", async (importOriginal) => {
  const actual = await importOriginal<
    typeof import("@/utils/media-navigation-scope")
  >()
  return {
    ...actual,
    deriveScopedUserId: vi.fn(actual.deriveScopedUserId)
  }
})

import { deriveScopedUserId } from "@/utils/media-navigation-scope"
import type { TldwConfig } from "@/services/tldw/TldwApiClient"
import {
  MANUAL_SESSION_KEY,
  REFRESH_ROTATION_KEY,
  REFRESH_SESSION_INVALIDATION_PREFIX,
  invalidateRefreshSessionIfCurrent,
  clearManualCredentials,
  hasNewerCurrentAccessToken,
  hasNewerCurrentRefreshRotation,
  normalizeServerOrigin,
  resolveEffectiveTldwConfig,
  resolveManualCredential,
  refreshSessionInvalidationKey,
  storeRefreshRotationIfCurrent,
  toPersistedTldwConfig,
  waitForNewerCurrentAccessToken,
  type CredentialStorage
} from "@/services/tldw/single-user-credential"

class MemoryStorage implements CredentialStorage {
  values = new Map<string, unknown>()

  async get<T>(key: string): Promise<T | undefined> {
    return this.values.get(key) as T | undefined
  }

  async set<T>(key: string, value: T): Promise<void> {
    this.values.set(key, value)
  }

  async remove(key: string): Promise<void> {
    this.values.delete(key)
  }
}

const deviceConfig = {
  authMode: "single-user",
  serverUrl: "https://api.example.test/v1",
  apiKey: "secret",
  credentialSource: "manual",
  apiKeyPersistence: "device",
  apiKeyServerOrigin: "https://api.example.test"
} satisfies TldwConfig

const multiUserConfig = {
  authMode: "multi-user",
  authSource: "manual",
  serverUrl: "https://api.example.test/v1",
  orgId: 7,
  accessToken: "access-0",
  refreshToken: "refresh-0"
} satisfies TldwConfig
const jwtForUser = (userId: string | number): string =>
  `header.${btoa(JSON.stringify({ sub: String(userId) }))}.signature`

describe("terminal refresh session invalidation", () => {
  it("invalidates the same refresh pair across equivalent base URL spellings", async () => {
    const stored = { ...multiUserConfig, serverUrl: " HTTPS://API.EXAMPLE.TEST:443/v1/// " }
    const persistent = new MemoryStorage()
    await persistent.set("tldwConfig", stored)

    await expect(invalidateRefreshSessionIfCurrent(persistent, multiUserConfig)).resolves.toBe(true)
    await expect(resolveEffectiveTldwConfig({ persistent, session: new MemoryStorage() }))
      .resolves.not.toHaveProperty("accessToken")
  })

  it.each([
    { serverUrl: "https://api.example.test/V1" },
    { serverUrl: "https://api.example.test:7443/v1" },
    { serverUrl: "http://api.example.test/v1" },
    { authMode: "single-user" },
    { authSource: "cookie-session" },
    { orgId: 8 },
    { accessToken: "synthetic-new-access" },
    { refreshToken: "synthetic-new-refresh" }
  ] satisfies Partial<TldwConfig>[])("keeps the marker separate for a distinct scope %o", override => {
    expect(refreshSessionInvalidationKey({ ...multiUserConfig, ...override }))
      .not.toBe(refreshSessionInvalidationKey(multiUserConfig))
  })

  it("respects a marker saved before server URL canonicalization", async () => {
    const stored = { ...multiUserConfig, serverUrl: " https://API.EXAMPLE.TEST:443/v1/ " }
    const persistent = new MemoryStorage()
    await persistent.set("tldwConfig", stored)
    // Digest persisted by the previous client for this exact URL spelling.
    await persistent.set(
      REFRESH_SESSION_INVALIDATION_PREFIX + "0192d0f4d4327b27ab4e8703c28dc5da923f0bf31be34234c1110a84704e5afa",
      true
    )

    await expect(resolveEffectiveTldwConfig({ persistent, session: new MemoryStorage() }))
      .resolves.not.toHaveProperty("accessToken")
  })

  it("does not mistake the raw pre-rotation JWT for a newer same-user login", async () => {
    const persistent = new MemoryStorage()
    const original = { ...multiUserConfig, accessToken: jwtForUser(42) }
    const rotated = { ...original, accessToken: `${jwtForUser(42)}-rotated`, refreshToken: "refresh-1" }
    await persistent.set("tldwConfig", original)
    await storeRefreshRotationIfCurrent(persistent, original, original.refreshToken, rotated)

    await expect(hasNewerCurrentAccessToken(persistent, rotated, rotated.accessToken)).resolves.toBe(false)
    await expect(waitForNewerCurrentAccessToken(persistent, rotated, rotated.accessToken, { timeoutMs: 0 })).resolves.toBe(false)
  })

  it("removes only the rejected effective credentials while retaining connection settings", async () => {
    const persistent = new MemoryStorage()
    const session = new MemoryStorage()
    await persistent.set("tldwConfig", multiUserConfig)
    await expect(invalidateRefreshSessionIfCurrent(persistent, multiUserConfig)).resolves.toBe(true)
    const effective = await resolveEffectiveTldwConfig({ persistent, session })
    expect(effective).toMatchObject({ serverUrl: multiUserConfig.serverUrl, authMode: "multi-user", orgId: 7 })
    expect(effective).not.toHaveProperty("accessToken")
    expect(effective).not.toHaveProperty("refreshToken")
    // No asynchronous rewrite of the shared config can overwrite a new login.
    expect(await persistent.get("tldwConfig")).toEqual(multiUserConfig)
  })

  it("invalidates a rotated pair and leaves a later successful rotation usable", async () => {
    const persistent = new MemoryStorage()
    const session = new MemoryStorage()
    await persistent.set("tldwConfig", multiUserConfig)
    const rotated = { ...multiUserConfig, accessToken: "access-1", refreshToken: "refresh-1" }
    await storeRefreshRotationIfCurrent(persistent, multiUserConfig, "refresh-0", rotated)
    expect(await invalidateRefreshSessionIfCurrent(persistent, rotated)).toBe(true)
    expect(await resolveEffectiveTldwConfig({ persistent, session })).not.toHaveProperty("accessToken")
    await storeRefreshRotationIfCurrent(persistent, rotated, "refresh-1", {
      accessToken: "access-2", refreshToken: "refresh-2"
    })
    expect(await resolveEffectiveTldwConfig({ persistent, session })).toMatchObject({
      accessToken: "access-2", refreshToken: "refresh-2"
    })
  })

  it.each(["other-account", "same-account-new-login", "rotation", "other-account-also-expired"])("a delayed invalidation cannot overwrite %s session state", async (change) => {
    const persistent = new MemoryStorage()
    const session = new MemoryStorage()
    await persistent.set("tldwConfig", multiUserConfig)
    let entered!: () => void
    let release!: () => void
    const started = new Promise<void>(resolve => { entered = resolve })
    const gate = new Promise<void>(resolve => { release = resolve })
    const originalSet = persistent.set.bind(persistent)
    let delayed = false
    persistent.set = async (key, value) => {
      if (!delayed) { delayed = true; entered(); await gate }
      await originalSet(key, value)
    }
    const pending = invalidateRefreshSessionIfCurrent(persistent, multiUserConfig)
    await started
    const next = { ...multiUserConfig, accessToken: "access-new", refreshToken: "refresh-new" }
    if (change === "rotation") {
      await storeRefreshRotationIfCurrent(persistent, multiUserConfig, "refresh-0", next)
    } else {
      await originalSet("tldwConfig", { ...multiUserConfig, accessToken: "bob-access", refreshToken: "bob-refresh" })
      if (change === "same-account-new-login") await originalSet("tldwConfig", next)
      if (change === "other-account-also-expired") {
        await invalidateRefreshSessionIfCurrent(persistent, {
          ...multiUserConfig, accessToken: "bob-access", refreshToken: "bob-refresh"
        })
      }
    }
    release()
    expect(await pending).toBe(false)
    if (change === "other-account-also-expired") {
      expect(await resolveEffectiveTldwConfig({ persistent, session })).not.toHaveProperty("accessToken")
      return
    }
    expect(await resolveEffectiveTldwConfig({ persistent, session })).toMatchObject(
      change === "other-account"
        ? { accessToken: "bob-access", refreshToken: "bob-refresh" }
        : { accessToken: "access-new", refreshToken: "refresh-new" }
    )
  })
})

describe("manual single-user credential policy", () => {
  it("hydrates an exact-origin session key without persisting it", async () => {
    const persistent = new MemoryStorage()
    const session = new MemoryStorage()
    const config: TldwConfig = {
      authMode: "single-user",
      serverUrl: "https://api.example.test/path",
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: "https://api.example.test"
    }
    await persistent.set("tldwConfig", config)
    await session.set(MANUAL_SESSION_KEY, {
      apiKey: "session-secret",
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: "https://api.example.test"
    })
    await persistent.set(REFRESH_ROTATION_KEY, {
      accessToken: "stale-access",
      refreshToken: "stale-refresh"
    })
    await persistent.set(REFRESH_ROTATION_KEY, {
      accessToken: "stale-access",
      refreshToken: "stale-refresh"
    })

    await expect(
      resolveEffectiveTldwConfig({ persistent, session })
    ).resolves.toEqual({ ...config, apiKey: "session-secret" })
    await expect(persistent.get("tldwConfig")).resolves.toEqual(config)

    await session.set(MANUAL_SESSION_KEY, {
      apiKey: "other-secret",
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: "https://other.test"
    })
    await expect(
      resolveEffectiveTldwConfig({ persistent, session })
    ).resolves.toEqual(config)
  })

  it("prefers only an exact-origin cookie session and removes explicit auth", async () => {
    const persistent = new MemoryStorage()
    const session = new MemoryStorage()
    await persistent.set("tldwConfig", deviceConfig)
    const cookieSession: TldwConfig = {
      authMode: "single-user",
      authSource: "cookie-session",
      serverUrl: "https://api.example.test",
      apiKey: "stale-api-key",
      apiBearer: "stale-api-bearer",
      accessToken: "stale-access-token",
      refreshToken: "stale-refresh-token",
      credentialSource: "manual",
      apiKeyPersistence: "device",
      apiKeyServerOrigin: "https://api.example.test"
    }

    await expect(
      resolveEffectiveTldwConfig(
        { persistent, session },
        { cookieSession, expectedCookieOrigin: "https://api.example.test" }
      )
    ).resolves.toEqual({
      authMode: "single-user",
      authSource: "cookie-session",
      serverUrl: "https://api.example.test"
    })

    await expect(
      resolveEffectiveTldwConfig(
        { persistent, session },
        {
          cookieSession: {
            ...cookieSession,
            serverUrl: "https://other.test"
          },
          expectedCookieOrigin: "https://api.example.test"
        }
      )
    ).resolves.toEqual(deviceConfig)
  })

  it("restores only saved same-origin cookie timeout preferences", async () => {
    const persistent = new MemoryStorage()
    const session = new MemoryStorage()
    const cookieSession: TldwConfig = {
      authMode: "single-user", authSource: "cookie-session", serverUrl: "https://api.example.test"
    }
    const timeouts = {
      requestTimeoutMs: 60_000, streamIdleTimeoutMs: 30_000,
      chatRequestTimeoutMs: 240_000, chatStartupTimeoutMs: 240_000,
      chatStreamIdleTimeoutMs: 30_000, ragRequestTimeoutMs: "240000",
      mediaRequestTimeoutMs: 90_000, uploadRequestTimeoutMs: 90_000
    }
    await persistent.set("tldwConfig", {
      ...cookieSession, ...timeouts, apiKey: "stale-key", accessToken: "stale-token",
      refreshToken: "stale-refresh", apiBearer: "stale-bearer", orgId: 999,
      credentialSource: "manual", apiKeyPersistence: "device", unsafeOption: true
    })
    await expect(resolveEffectiveTldwConfig(
      { persistent, session }, { cookieSession, expectedCookieOrigin: cookieSession.serverUrl }
    )).resolves.toEqual({ ...cookieSession, ...timeouts, ragRequestTimeoutMs: 240_000 })
  })

  it.each([
    { value: "90000", expected: 90_000 },
    { value: 2_147_483_648, expected: 2_147_483_000 },
    { value: "2147483648", expected: 2_147_483_000 }
  ])("normalizes saved cookie timer $value to $expected ms", async ({ value, expected }) => {
    const persistent = new MemoryStorage()
    const session = new MemoryStorage()
    const cookieSession: TldwConfig = {
      authMode: "single-user", authSource: "cookie-session", serverUrl: "https://api.example.test"
    }
    await persistent.set("tldwConfig", {
      ...cookieSession, requestTimeoutMs: value, uploadRequestTimeoutMs: value
    })
    await expect(resolveEffectiveTldwConfig(
      { persistent, session }, { cookieSession, expectedCookieOrigin: cookieSession.serverUrl }
    )).resolves.toEqual({ ...cookieSession, requestTimeoutMs: expected, uploadRequestTimeoutMs: expected })
  })

  it.each(["foreign-cookie", "manual"])("does not inherit timeout preferences from %s authority", async (authority) => {
    const persistent = new MemoryStorage()
    const session = new MemoryStorage()
    const cookieSession: TldwConfig = {
      authMode: "single-user", authSource: "cookie-session", serverUrl: "https://api.example.test"
    }
    await persistent.set("tldwConfig", {
      ...cookieSession, requestTimeoutMs: 60_000,
      ...(authority === "manual" ? { authSource: "manual" } : { serverUrl: "https://other.test" })
    })
    await expect(resolveEffectiveTldwConfig(
      { persistent, session }, { cookieSession, expectedCookieOrigin: cookieSession.serverUrl }
    )).resolves.toEqual(cookieSession)
  })

  it.each([0, -1, Infinity, NaN, "invalid", null, true])("does not restore invalid cookie timeout %s", async (requestTimeoutMs) => {
    const persistent = new MemoryStorage()
    const session = new MemoryStorage()
    const cookieSession: TldwConfig = {
      authMode: "single-user", authSource: "cookie-session", serverUrl: "https://api.example.test"
    }
    await persistent.set("tldwConfig", { ...cookieSession, requestTimeoutMs })
    await expect(resolveEffectiveTldwConfig(
      { persistent, session }, { cookieSession, expectedCookieOrigin: cookieSession.serverUrl }
    )).resolves.toEqual(cookieSession)
  })

  it("fails closed when credential storage is unreadable", async () => {
    const unreadable: CredentialStorage = {
      get: async () => {
        throw new Error("unreadable")
      },
      set: async () => undefined,
      remove: async () => undefined
    }
    const session = new MemoryStorage()

    await expect(
      resolveEffectiveTldwConfig({ persistent: unreadable, session })
    ).resolves.toBeNull()

    const persistent = new MemoryStorage()
    const config: TldwConfig = {
      authMode: "single-user",
      serverUrl: "https://api.example.test",
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: "https://api.example.test"
    }
    await persistent.set("tldwConfig", config)
    await expect(
      resolveEffectiveTldwConfig({ persistent, session: unreadable })
    ).resolves.toEqual(config)
  })

  it("accepts a complete device credential only for its exact origin", async () => {
    const session = new MemoryStorage()

    await expect(resolveManualCredential(deviceConfig, { session })).resolves.toBe(
      "secret"
    )
    await expect(
      resolveManualCredential(
        { ...deviceConfig, serverUrl: "https://other.test" },
        { session }
      )
    ).resolves.toBeNull()
  })

  it("accepts a complete session credential only for its exact origin", async () => {
    const session = new MemoryStorage()
    await session.set(MANUAL_SESSION_KEY, {
      apiKey: "session-secret",
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: "https://api.example.test"
    })
    const config: TldwConfig = {
      authMode: "single-user",
      serverUrl: "https://api.example.test/path",
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: "https://api.example.test"
    }

    await expect(resolveManualCredential(config, { session })).resolves.toBe(
      "session-secret"
    )
    await expect(
      resolveManualCredential(
        { ...config, serverUrl: "https://other.test" },
        { session }
      )
    ).resolves.toBeNull()
  })

  it("rejects incomplete or reclassified session records", async () => {
    const session = new MemoryStorage()
    const config: TldwConfig = {
      authMode: "single-user",
      serverUrl: "https://api.example.test",
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: "https://api.example.test"
    }

    await session.set(MANUAL_SESSION_KEY, {
      apiKey: "runtime-secret",
      credentialSource: "cookie-session",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: "https://api.example.test"
    })
    await expect(resolveManualCredential(config, { session })).resolves.toBeNull()
  })

  it("strips runtime, session, and incomplete keys from persisted tldwConfig", () => {
    expect(
      toPersistedTldwConfig({
        ...deviceConfig,
        apiKey: "runtime",
        credentialSource: "cookie-session"
      })
    ).not.toHaveProperty("apiKey")
    expect(
      toPersistedTldwConfig({
        ...deviceConfig,
        apiKey: "session",
        apiKeyPersistence: "session"
      })
    ).not.toHaveProperty("apiKey")
    expect(
      toPersistedTldwConfig({
        authMode: "single-user",
        serverUrl: "https://api.example.test",
        apiKey: "ambiguous"
      })
    ).not.toHaveProperty("apiKey")
    expect(toPersistedTldwConfig(deviceConfig)).toHaveProperty("apiKey", "secret")
  })

  it("clears device and session secrets while preserving connection metadata", async () => {
    const persistent = new MemoryStorage()
    const session = new MemoryStorage()
    await persistent.set("tldwConfig", deviceConfig)
    await session.set(MANUAL_SESSION_KEY, {
      apiKey: "session-secret",
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: "https://api.example.test"
    })

    await clearManualCredentials(persistent, session)

    expect(await persistent.get<TldwConfig>("tldwConfig")).toEqual({
      authMode: "single-user",
      serverUrl: "https://api.example.test/v1"
    })
    expect(await session.get(MANUAL_SESSION_KEY)).toBeUndefined()
    expect(await persistent.get(REFRESH_ROTATION_KEY)).toBeUndefined()
  })

  it("surfaces a persistent read failure after attempting session clearing", async () => {
    const persistent: CredentialStorage = {
      get: async () => {
        throw new Error("persistent read unavailable")
      },
      set: async () => undefined,
      remove: async () => undefined
    }
    const session = new MemoryStorage()
    await session.set(MANUAL_SESSION_KEY, { apiKey: "session-secret" })

    await expect(clearManualCredentials(persistent, session)).rejects.toThrow(
      "persistent read unavailable"
    )
    expect(await session.get(MANUAL_SESSION_KEY)).toBeUndefined()
  })

  it("surfaces a persistent sanitize failure after clearing session storage", async () => {
    const persistent = new MemoryStorage()
    await persistent.set("tldwConfig", deviceConfig)
    persistent.set = async () => {
      throw new Error("persistent sanitize unavailable")
    }
    const session = new MemoryStorage()
    await session.set(MANUAL_SESSION_KEY, { apiKey: "session-secret" })

    await expect(clearManualCredentials(persistent, session)).rejects.toThrow(
      "persistent sanitize unavailable"
    )
    expect(await session.get(MANUAL_SESSION_KEY)).toBeUndefined()
  })

  it("surfaces session removal failure after sanitizing persistent storage", async () => {
    const persistent = new MemoryStorage()
    await persistent.set("tldwConfig", deviceConfig)
    const session = new MemoryStorage()
    await session.set(MANUAL_SESSION_KEY, { apiKey: "session-secret" })
    session.remove = async () => {
      throw new Error("session remove unavailable")
    }

    await expect(clearManualCredentials(persistent, session)).rejects.toThrow(
      "session remove unavailable"
    )
    expect(await persistent.get<TldwConfig>("tldwConfig")).toEqual({
      authMode: "single-user",
      serverUrl: "https://api.example.test/v1"
    })
  })

  it("normalizes only HTTP server origins", () => {
    expect(normalizeServerOrigin("https://API.example.test/path")).toBe(
      "https://api.example.test"
    )
    expect(normalizeServerOrigin("ftp://api.example.test")).toBeNull()
    expect(normalizeServerOrigin("not a URL")).toBeNull()
  })
})

describe("scoped refresh-token rotation", () => {
  it("applies a guarded rotation when advanced transport leaves serverUrl unset", async () => {
    const persistent = new MemoryStorage()
    const session = new MemoryStorage()
    const advancedConfig = {
      authMode: "multi-user" as const,
      accessToken: "access-0",
      refreshToken: "refresh-0"
    }
    await persistent.set("tldwConfig", advancedConfig)

    await expect(storeRefreshRotationIfCurrent(
      persistent,
      advancedConfig as never,
      "refresh-0",
      { accessToken: "access-1", refreshToken: "refresh-1" }
    )).resolves.toBe(true)

    await expect(
      resolveEffectiveTldwConfig({ persistent, session })
    ).resolves.toEqual({
      ...advancedConfig,
      accessToken: "access-1",
      refreshToken: "refresh-1"
    })
  })

  it("overlays a rotation only while its target and source token still match", async () => {
    const persistent = new MemoryStorage()
    const session = new MemoryStorage()
    await persistent.set("tldwConfig", multiUserConfig)
    await persistent.set(REFRESH_ROTATION_KEY, {
      version: 1,
      serverUrl: multiUserConfig.serverUrl,
      authMode: multiUserConfig.authMode,
      authSource: multiUserConfig.authSource,
      orgId: multiUserConfig.orgId,
      sourceAccessToken: "access-0",
      sourceRefreshToken: "refresh-0",
      accessToken: "access-1",
      refreshToken: "refresh-1"
    })

    await expect(
      resolveEffectiveTldwConfig({ persistent, session })
    ).resolves.toEqual({
      ...multiUserConfig,
      accessToken: "access-1",
      refreshToken: "refresh-1"
    })
    await expect(persistent.get("tldwConfig")).resolves.toEqual(multiUserConfig)

    const replacementAccount = {
      ...multiUserConfig,
      accessToken: "other-access",
      refreshToken: "other-refresh"
    }
    await persistent.set("tldwConfig", replacementAccount)
    await expect(
      resolveEffectiveTldwConfig({ persistent, session })
    ).resolves.toEqual(replacementAccount)

    const replacementTarget = {
      ...multiUserConfig,
      serverUrl: "https://other.example.test",
      accessToken: "target-access",
      refreshToken: "refresh-0"
    }
    await persistent.set("tldwConfig", replacementTarget)
    await expect(
      resolveEffectiveTldwConfig({ persistent, session })
    ).resolves.toEqual(replacementTarget)
  })

  it("preserves the original source token across consecutive rotations", async () => {
    const persistent = new MemoryStorage()
    const session = new MemoryStorage()
    const target = {
      serverUrl: multiUserConfig.serverUrl,
      authMode: multiUserConfig.authMode,
      authSource: multiUserConfig.authSource,
      orgId: multiUserConfig.orgId
    }
    await persistent.set("tldwConfig", multiUserConfig)

    await expect(storeRefreshRotationIfCurrent(
      persistent,
      target,
      "refresh-0",
      { accessToken: "access-1", refreshToken: "refresh-1" }
    )).resolves.toBe(true)
    await expect(hasNewerCurrentRefreshRotation(
      persistent,
      target,
      "access-0"
    )).resolves.toBe(true)
    await expect(storeRefreshRotationIfCurrent(
      persistent,
      target,
      "refresh-1",
      { accessToken: "access-2", refreshToken: "refresh-2" }
    )).resolves.toBe(true)
    await expect(hasNewerCurrentRefreshRotation(
      persistent,
      target,
      "access-1"
    )).resolves.toBe(true)
    await expect(hasNewerCurrentRefreshRotation(
      persistent,
      target,
      "access-2"
    )).resolves.toBe(false)

    await expect(persistent.get(REFRESH_ROTATION_KEY)).resolves.toMatchObject({
      sourceAccessToken: "access-0",
      sourceRefreshToken: "refresh-0",
      accessToken: "access-2",
      refreshToken: "refresh-2"
    })
    await expect(
      resolveEffectiveTldwConfig({ persistent, session })
    ).resolves.toEqual({
      ...multiUserConfig,
      accessToken: "access-2",
      refreshToken: "refresh-2"
    })

    await persistent.set("tldwConfig", {
      ...multiUserConfig,
      accessToken: "other-access",
      refreshToken: "other-refresh"
    })
    await expect(hasNewerCurrentRefreshRotation(
      persistent,
      target,
      "access-2"
    )).resolves.toBe(false)
  })

  it("allows another refresh when the current access token expires without refresh rotation", async () => {
    const persistent = new MemoryStorage()
    const target = {
      serverUrl: multiUserConfig.serverUrl,
      authMode: multiUserConfig.authMode,
      authSource: multiUserConfig.authSource,
      orgId: multiUserConfig.orgId
    }
    await persistent.set("tldwConfig", multiUserConfig)
    await expect(storeRefreshRotationIfCurrent(
      persistent,
      target,
      "refresh-0",
      { accessToken: "access-1", refreshToken: "refresh-0" }
    )).resolves.toBe(true)

    await expect(hasNewerCurrentRefreshRotation(
      persistent,
      target,
      "access-1"
    )).resolves.toBe(false)
  })

  it("observes a newer rotation written by another request context", async () => {
    const persistent = new MemoryStorage()
    const target = {
      serverUrl: multiUserConfig.serverUrl,
      authMode: multiUserConfig.authMode,
      authSource: multiUserConfig.authSource,
      orgId: multiUserConfig.orgId
    }
    await persistent.set("tldwConfig", multiUserConfig)
    const waiting = waitForNewerCurrentAccessToken(
      persistent,
      target,
      "access-0",
      { timeoutMs: 100, pollIntervalMs: 1 }
    )
    setTimeout(() => {
      void storeRefreshRotationIfCurrent(
        persistent,
        target,
        "refresh-0",
        { accessToken: "access-1", refreshToken: "refresh-1" }
      )
    }, 5)

    await expect(waiting).resolves.toBe(true)
  })

  it("observes newer raw credentials written by an ordinary refresh", async () => {
    const persistent = new MemoryStorage()
    const capturedAccess = jwtForUser(42)
    const target = {
      serverUrl: multiUserConfig.serverUrl,
      authMode: multiUserConfig.authMode,
      authSource: multiUserConfig.authSource,
      orgId: multiUserConfig.orgId
    }
    await persistent.set("tldwConfig", {
      ...multiUserConfig,
      accessToken: `${jwtForUser(42)}-rotated`,
      refreshToken: "ordinary-refresh"
    })

    await expect(hasNewerCurrentAccessToken(
      persistent,
      target,
      capturedAccess
    )).resolves.toBe(true)
  })

  it("does not treat unverifiable raw token drift as a refresh winner", async () => {
    const persistent = new MemoryStorage()
    await persistent.set("tldwConfig", {
      ...multiUserConfig,
      accessToken: "other-account-access",
      refreshToken: "other-account-refresh"
    })

    await expect(hasNewerCurrentAccessToken(
      persistent,
      multiUserConfig,
      "access-0"
    )).resolves.toBe(false)
  })

  it("cannot overwrite a target change racing the rotation-record write", async () => {
    const replacement = {
      ...multiUserConfig,
      serverUrl: "https://replacement.example.test",
      accessToken: "replacement-access",
      refreshToken: "replacement-refresh"
    }
    class RacingStorage extends MemoryStorage {
      override async set<T>(key: string, value: T): Promise<void> {
        if (key === REFRESH_ROTATION_KEY) {
          this.values.set("tldwConfig", replacement)
        }
        await super.set(key, value)
      }
    }
    const persistent = new RacingStorage()
    const session = new MemoryStorage()
    await persistent.set("tldwConfig", multiUserConfig)

    await expect(storeRefreshRotationIfCurrent(
      persistent,
      {
        serverUrl: multiUserConfig.serverUrl,
        authMode: multiUserConfig.authMode,
        authSource: multiUserConfig.authSource,
        orgId: multiUserConfig.orgId
      },
      "refresh-0",
      { accessToken: "access-1", refreshToken: "refresh-1" }
    )).resolves.toBe(true)

    await expect(persistent.get("tldwConfig")).resolves.toEqual(replacement)
    await expect(
      resolveEffectiveTldwConfig({ persistent, session })
    ).resolves.toEqual(replacement)
  })

  it("makes a rotation inert when raw access changes during the record write", async () => {
    const replacementAccount = {
      ...multiUserConfig,
      accessToken: "account-b-access"
    }
    class RacingStorage extends MemoryStorage {
      override async set<T>(key: string, value: T): Promise<void> {
        if (key === REFRESH_ROTATION_KEY) {
          this.values.set("tldwConfig", replacementAccount)
        }
        await super.set(key, value)
      }
    }
    const persistent = new RacingStorage()
    const session = new MemoryStorage()
    await persistent.set("tldwConfig", multiUserConfig)

    await expect(storeRefreshRotationIfCurrent(
      persistent,
      { ...multiUserConfig, accessToken: "access-0" },
      "refresh-0",
      { accessToken: "access-1", refreshToken: "refresh-1" }
    )).resolves.toBe(true)

    await expect(
      resolveEffectiveTldwConfig({ persistent, session })
    ).resolves.toEqual(replacementAccount)
    await expect(persistent.get(REFRESH_ROTATION_KEY)).resolves.toMatchObject({
      sourceAccessToken: "access-0"
    })
  })

  it("rejects same-target account drift even when the refresh token is unchanged", async () => {
    const persistent = new MemoryStorage()
    await persistent.set("tldwConfig", {
      ...multiUserConfig,
      accessToken: "account-b-access"
    })

    await expect(storeRefreshRotationIfCurrent(
      persistent,
      {
        serverUrl: multiUserConfig.serverUrl,
        authMode: multiUserConfig.authMode,
        authSource: multiUserConfig.authSource,
        orgId: multiUserConfig.orgId,
        accessToken: "account-a-access"
      },
      "refresh-0",
      { accessToken: "access-1", refreshToken: "refresh-1" }
    )).resolves.toBe(false)
    await expect(persistent.get(REFRESH_ROTATION_KEY)).resolves.toBeUndefined()
  })
})

describe("refresh rotation mutation lifetime guard", () => {
  it.each(["tldwConfig", REFRESH_ROTATION_KEY])("does not write a retired account's rotation after a held %s read and raw account ABA", async key => {
    let entered!: () => void, release!: () => void
    const started = new Promise<void>(resolve => { entered = resolve })
    const gate = new Promise<void>(resolve => { release = resolve })
    class HeldReadStorage extends MemoryStorage {
      held = false
      rotationWrites = 0

      override async get<T>(readKey: string): Promise<T | undefined> {
        const value = await super.get<T>(readKey)
        if (!this.held && readKey === key) {
          this.held = true
          entered()
          await gate
        }
        return value
      }

      override async set<T>(writeKey: string, value: T): Promise<void> {
        if (writeKey === REFRESH_ROTATION_KEY) this.rotationWrites += 1
        await super.set(writeKey, value)
      }
    }
    const persistent = new HeldReadStorage()
    const accountController = new AbortController()
    await persistent.set("tldwConfig", multiUserConfig)
    const pending = storeRefreshRotationIfCurrent(
      persistent,
      multiUserConfig,
      multiUserConfig.refreshToken,
      { accessToken: "guarded-access-1", refreshToken: "guarded-refresh-1" },
      () => accountController.signal.throwIfAborted()
    ).catch(error => error)
    try {
      await started
      persistent.values.set("tldwConfig", {
        ...multiUserConfig, serverUrl: "https://replacement.example.test", accessToken: "other-access", refreshToken: "other-refresh"
      })
      accountController.abort()
      persistent.values.set("tldwConfig", multiUserConfig)
      expect(persistent.rotationWrites).toBe(0)
      release()
      expect(await pending).toBe(accountController.signal.reason)
      expect(persistent.rotationWrites).toBe(0)
      expect(persistent.values.get(REFRESH_ROTATION_KEY)).toBeUndefined()
      expect(persistent.values.get("tldwConfig")).toEqual(multiUserConfig)
    } finally {
      release()
      await pending
    }
  })

  it("stores a current account's rotation through the optional live mutation guard", async () => {
    const persistent = new MemoryStorage()
    const session = new MemoryStorage()
    const accountController = new AbortController()
    await persistent.set("tldwConfig", multiUserConfig)
    const tokens = { accessToken: "guarded-access-1", refreshToken: "guarded-refresh-1" }
    await expect(storeRefreshRotationIfCurrent(
      persistent,
      multiUserConfig,
      multiUserConfig.refreshToken,
      tokens,
      () => accountController.signal.throwIfAborted()
    )).resolves.toBe(true)
    expect(await persistent.get(REFRESH_ROTATION_KEY)).toMatchObject({
      sourceAccessToken: multiUserConfig.accessToken,
      sourceRefreshToken: multiUserConfig.refreshToken,
      ...tokens
    })
    expect(await resolveEffectiveTldwConfig({ persistent, session })).toEqual({ ...multiUserConfig, ...tokens })
    expect(await persistent.get("tldwConfig")).toEqual(multiUserConfig)
  })
})

describe("terminal refresh invalidation mutation lifetime guard", () => {
  it.each(["tldwConfig", REFRESH_ROTATION_KEY])("does not publish a retired account's terminal marker after a held %s read and raw account ABA", async key => {
    const markerKey = refreshSessionInvalidationKey(multiUserConfig)
    expect(markerKey).toEqual(expect.any(String))
    let entered!: () => void, release!: () => void
    const started = new Promise<void>(resolve => { entered = resolve })
    const gate = new Promise<void>(resolve => { release = resolve })
    class HeldInvalidationStorage extends MemoryStorage {
      held = false
      markerWrites = 0

      override async get<T>(readKey: string): Promise<T | undefined> {
        const value = await super.get<T>(readKey)
        if (!this.held && readKey === key) {
          this.held = true
          entered()
          await gate
        }
        return value
      }

      override async set<T>(writeKey: string, value: T): Promise<void> {
        if (writeKey === markerKey) this.markerWrites += 1
        await super.set(writeKey, value)
      }
    }
    const persistent = new HeldInvalidationStorage()
    const accountController = new AbortController()
    await persistent.set("tldwConfig", multiUserConfig)
    const pending = invalidateRefreshSessionIfCurrent(
      persistent,
      multiUserConfig,
      () => accountController.signal.throwIfAborted()
    ).catch(error => error)
    try {
      await started
      persistent.values.set("tldwConfig", {
        ...multiUserConfig, serverUrl: "https://replacement.example.test", accessToken: "other-access", refreshToken: "other-refresh"
      })
      accountController.abort()
      persistent.values.set("tldwConfig", multiUserConfig)
      expect(persistent.markerWrites).toBe(0)
      release()
      expect(await pending).toBe(accountController.signal.reason)
      expect(persistent.markerWrites).toBe(0)
      expect(persistent.values.get(markerKey!)).toBeUndefined()
      expect(await resolveEffectiveTldwConfig({ persistent, session: new MemoryStorage() })).toEqual(multiUserConfig)
    } finally {
      release()
      await pending
    }
  })

  it("publishes a current account's terminal marker through the optional live mutation guard", async () => {
    const persistent = new MemoryStorage()
    const session = new MemoryStorage()
    const accountController = new AbortController()
    await persistent.set("tldwConfig", multiUserConfig)
    await expect(invalidateRefreshSessionIfCurrent(
      persistent,
      multiUserConfig,
      () => accountController.signal.throwIfAborted()
    )).resolves.toBe(true)
    expect(await persistent.get(refreshSessionInvalidationKey(multiUserConfig)!)).toBe(true)
    const effective = await resolveEffectiveTldwConfig({ persistent, session })
    expect(effective).toMatchObject({ serverUrl: multiUserConfig.serverUrl, authMode: "multi-user", orgId: 7 })
    expect(effective).not.toHaveProperty("accessToken")
    expect(effective).not.toHaveProperty("refreshToken")
    expect(await persistent.get("tldwConfig")).toEqual(multiUserConfig)
  })
})

/**
 * Mirrors the optional batched-read capability of the production storage
 * (chrome.storage.local.get([k1, k2]) via @plasmohq/storage getMany) so the
 * credential layer can collapse its sequential reads into one round-trip.
 */
class BatchedMemoryStorage extends MemoryStorage {
  getManyCalls: string[][] = []
  getCalls: string[] = []

  override async get<T>(key: string): Promise<T | undefined> {
    this.getCalls.push(key)
    return super.get<T>(key)
  }

  async getMany<T>(keys: string[]): Promise<Record<string, T | undefined | null>> {
    this.getManyCalls.push([...keys])
    const values: Record<string, T | undefined | null> = {}
    for (const key of keys) values[key] = this.values.get(key) as T | undefined
    return values
  }
}

/** Mirrors the plasmo Storage watch/unwatch surface backed by storage.onChanged. */
class WatchableMemoryStorage extends BatchedMemoryStorage {
  private watchers = new Map<string, Set<() => void>>()

  override async set<T>(key: string, value: T): Promise<void> {
    await super.set(key, value)
    for (const callback of this.watchers.get(key) ?? []) callback()
  }

  watch(callbackMap: Record<string, () => void>): boolean {
    for (const [key, callback] of Object.entries(callbackMap)) {
      let callbacks = this.watchers.get(key)
      if (!callbacks) {
        callbacks = new Set()
        this.watchers.set(key, callbacks)
      }
      callbacks.add(callback)
    }
    return true
  }

  unwatch(callbackMap: Record<string, () => void>): void {
    for (const [key, callback] of Object.entries(callbackMap)) {
      this.watchers.get(key)?.delete(callback)
    }
  }

  watcherCount(key: string): number {
    return this.watchers.get(key)?.size ?? 0
  }
}

describe("effective-config read batching", () => {
  const target = {
    serverUrl: multiUserConfig.serverUrl,
    authMode: multiUserConfig.authMode,
    authSource: multiUserConfig.authSource,
    orgId: multiUserConfig.orgId
  }

  it("resolves the effective config from one batched persistent read", async () => {
    const persistent = new BatchedMemoryStorage()
    const session = new MemoryStorage()
    await persistent.set("tldwConfig", multiUserConfig)
    await persistent.set(REFRESH_ROTATION_KEY, {
      version: 1,
      serverUrl: multiUserConfig.serverUrl,
      authMode: multiUserConfig.authMode,
      authSource: multiUserConfig.authSource,
      orgId: multiUserConfig.orgId,
      sourceAccessToken: "access-0",
      sourceRefreshToken: "refresh-0",
      accessToken: "access-1",
      refreshToken: "refresh-1"
    })

    await expect(
      resolveEffectiveTldwConfig({ persistent, session })
    ).resolves.toMatchObject({ accessToken: "access-1", refreshToken: "refresh-1" })
    expect(persistent.getManyCalls).toEqual([["tldwConfig", REFRESH_ROTATION_KEY]])
    // Only the rotation-dependent invalidation marker may follow the batch.
    expect(persistent.getCalls).toEqual([
      refreshSessionInvalidationKey({
        ...multiUserConfig,
        accessToken: "access-1",
        refreshToken: "refresh-1"
      })
    ])
  })

  it("follows the batch with at most one session-area read for session credentials", async () => {
    const persistent = new BatchedMemoryStorage()
    class RecordingSessionStorage extends MemoryStorage {
      getCalls: string[] = []

      override async get<T>(key: string): Promise<T | undefined> {
        this.getCalls.push(key)
        return super.get<T>(key)
      }
    }
    const session = new RecordingSessionStorage()
    const config: TldwConfig = {
      authMode: "single-user",
      serverUrl: "https://api.example.test/path",
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: "https://api.example.test"
    }
    await persistent.set("tldwConfig", config)
    await session.set(MANUAL_SESSION_KEY, {
      apiKey: "session-secret",
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: "https://api.example.test"
    })

    await expect(
      resolveEffectiveTldwConfig({ persistent, session })
    ).resolves.toEqual({ ...config, apiKey: "session-secret" })
    expect(persistent.getManyCalls).toEqual([["tldwConfig", REFRESH_ROTATION_KEY]])
    // Single-user manual session credentials have no invalidation marker, so
    // nothing in the persistent area follows the batched read.
    expect(persistent.getCalls).toEqual([])
    expect(session.getCalls).toEqual([MANUAL_SESSION_KEY])
  })
})

describe("event-driven rotation wait", () => {
  const target = {
    serverUrl: multiUserConfig.serverUrl,
    authMode: multiUserConfig.authMode,
    authSource: multiUserConfig.authSource,
    orgId: multiUserConfig.orgId
  }
  const settle = (ms = 10) => new Promise<void>(resolve => setTimeout(resolve, ms))

  it("resolves from the storage-change subscription without polling", async () => {
    const persistent = new WatchableMemoryStorage()
    await persistent.set("tldwConfig", multiUserConfig)
    // A poll loop with this interval cannot resolve inside the test timeout,
    // so only the onChanged subscription can satisfy this expectation.
    const waiting = waitForNewerCurrentAccessToken(
      persistent,
      target,
      "access-0",
      { timeoutMs: 8_000, pollIntervalMs: 60_000 }
    )
    await settle()
    await storeRefreshRotationIfCurrent(
      persistent,
      target,
      "refresh-0",
      { accessToken: "access-1", refreshToken: "refresh-1" }
    )

    await expect(waiting).resolves.toBe(true)
    expect(persistent.watcherCount("tldwConfig")).toBe(0)
    expect(persistent.watcherCount(REFRESH_ROTATION_KEY)).toBe(0)
    expect(persistent.getManyCalls.length).toBeGreaterThanOrEqual(1)
    expect(persistent.getManyCalls[0]).toEqual(["tldwConfig", REFRESH_ROTATION_KEY])
  })

  it("keeps waiting through change events that do not yield a newer token", async () => {
    const persistent = new WatchableMemoryStorage()
    await persistent.set("tldwConfig", multiUserConfig)

    const waiting = waitForNewerCurrentAccessToken(
      persistent,
      target,
      "access-0",
      { timeoutMs: 120 }
    )
    await settle()
    await persistent.set(REFRESH_ROTATION_KEY, {
      version: 1,
      serverUrl: "https://other.example.test",
      authMode: multiUserConfig.authMode,
      authSource: multiUserConfig.authSource,
      orgId: multiUserConfig.orgId,
      sourceAccessToken: "access-0",
      sourceRefreshToken: "refresh-0",
      accessToken: "other-access",
      refreshToken: "other-refresh"
    })

    await expect(waiting).resolves.toBe(false)
    expect(persistent.watcherCount("tldwConfig")).toBe(0)
    expect(persistent.watcherCount(REFRESH_ROTATION_KEY)).toBe(0)
  })

  it("decodes the captured JWT once per wait across repeated re-checks", async () => {
    vi.mocked(deriveScopedUserId).mockClear()
    const persistent = new WatchableMemoryStorage()
    const capturedAccess = jwtForUser(42)
    await persistent.set("tldwConfig", {
      ...multiUserConfig,
      accessToken: jwtForUser(99),
      refreshToken: "refresh-99"
    })

    const waiting = waitForNewerCurrentAccessToken(
      persistent,
      target,
      capturedAccess,
      { timeoutMs: 150 }
    )
    await settle()
    for (let i = 0; i < 3; i += 1) {
      await persistent.set(REFRESH_ROTATION_KEY, {
        version: 1,
        serverUrl: `https://other-${i}.example.test`,
        authMode: multiUserConfig.authMode,
        authSource: multiUserConfig.authSource,
        orgId: multiUserConfig.orgId,
        sourceAccessToken: "access-0",
        sourceRefreshToken: "refresh-0",
        accessToken: `other-access-${i}`,
        refreshToken: `other-refresh-${i}`
      })
    }

    await expect(waiting).resolves.toBe(false)
    const capturedDecodes = vi.mocked(deriveScopedUserId).mock.calls
      .filter(([input]) => input?.accessToken === capturedAccess).length
    expect(capturedDecodes).toBe(1)
  })
})
