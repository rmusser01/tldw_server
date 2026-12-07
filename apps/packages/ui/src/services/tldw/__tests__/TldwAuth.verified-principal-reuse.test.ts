import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  bgRequest: vi.fn(),
  getConfig: vi.fn(),
  updateConfig: vi.fn()
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => mocks.bgRequest(...args)
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getConfig: (...args: unknown[]) => mocks.getConfig(...args),
    updateConfig: (...args: unknown[]) => mocks.updateConfig(...args)
  }
}))

import { TldwAuthService } from "@/services/tldw/TldwAuth"
import {
  clearRuntimeAuthOverride,
  setRuntimeSingleUserApiKeyOverride
} from "@/services/tldw/runtime-auth-override"
import {
  bindVerifiedPrincipalGeneration,
  VERIFIED_PRINCIPAL_REUSE_MS
} from "@/services/tldw/verified-principal-reuse"

// Owner decision 25 (XP-16, #3101): a caller may opt in to the principal
// that auth/me verified moments earlier for the same token, in the same
// stored-auth generation. Everything else goes to the server.

const multiUser = (accessToken: string) => ({
  serverUrl: "https://notes.example.test",
  authMode: "multi-user" as const,
  authSource: "manual" as const,
  accessToken
})

const user = (id: number) => ({ id, username: `user-${id}`, is_active: true })

const authMeCalls = () =>
  mocks.bgRequest.mock.calls.filter(
    ([request]) => (request as { path?: string }).path === "/api/v1/auth/me"
  ).length

describe("TldwAuthService verified principal reuse", () => {
  let generation = 0

  beforeEach(() => {
    generation = 0
    bindVerifiedPrincipalGeneration(() => generation)
    mocks.bgRequest.mockReset()
    mocks.getConfig.mockReset()
    mocks.updateConfig.mockReset()
    mocks.getConfig.mockResolvedValue(multiUser("token-a"))
    mocks.updateConfig.mockResolvedValue(undefined)
    mocks.bgRequest.mockImplementation(async (request: { path: string }) =>
      request.path === "/api/v1/auth/me" ? user(7) : undefined
    )
  })

  afterEach(() => {
    bindVerifiedPrincipalGeneration(null)
    clearRuntimeAuthOverride()
    vi.useRealTimers()
  })

  it("reuses the principal verified moments earlier for the same token", async () => {
    const auth = new TldwAuthService()

    const verified = await auth.getCurrentUser()
    const reused = await auth.getCurrentUser({ reuseRecentVerification: true })

    expect(reused).toEqual(verified)
    expect(reused).not.toBe(verified)
    expect(authMeCalls()).toBe(1)
  })

  it("keeps the remembered roles and permissions out of callers' reach", async () => {
    type Principal = { roles: string[]; permissions: { notes: string[] } }
    mocks.bgRequest.mockImplementation(async (request: { path: string }) =>
      request.path === "/api/v1/auth/me"
        ? { ...user(7), roles: ["user"], permissions: { notes: ["read"] } }
        : undefined
    )
    const auth = new TldwAuthService()

    const verified = (await auth.getCurrentUser()) as unknown as Principal
    verified.roles.push("admin")
    const reused = (await auth.getCurrentUser({
      reuseRecentVerification: true
    })) as unknown as Principal
    reused.permissions.notes.push("write")
    const again = await auth.getCurrentUser({ reuseRecentVerification: true })

    expect(again).toMatchObject({ roles: ["user"], permissions: { notes: ["read"] } })
    expect(authMeCalls()).toBe(1)
  })

  it("still answers, without keeping it, a principal that cannot be copied", async () => {
    const principal = { ...user(7), describe: () => "not data" }
    mocks.bgRequest.mockImplementation(async (request: { path: string }) =>
      request.path === "/api/v1/auth/me" ? principal : undefined
    )
    const auth = new TldwAuthService()

    await expect(auth.getCurrentUser()).resolves.toBe(principal)
    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(2)
  })

  it("never reuses for a caller that does not opt in", async () => {
    const auth = new TldwAuthService()

    await auth.getCurrentUser()
    await auth.getCurrentUser()

    expect(authMeCalls()).toBe(2)
  })

  it("does not reuse a principal across a token change", async () => {
    const auth = new TldwAuthService()
    await auth.getCurrentUser()

    mocks.getConfig.mockResolvedValue(multiUser("token-b"))
    mocks.bgRequest.mockResolvedValue(user(8))

    await expect(
      auth.getCurrentUser({ reuseRecentVerification: true })
    ).resolves.toMatchObject({ id: 8 })
    expect(authMeCalls()).toBe(2)
  })

  it.each([
    ["an organization", { orgId: 1 }, { orgId: 2 }],
    ["a server", {}, { serverUrl: "https://other-notes.example.test" }]
  ])("does not reuse a principal across %s change", async (_boundary, before, after) => {
    mocks.getConfig.mockResolvedValue({ ...multiUser("token-a"), ...before })
    const auth = new TldwAuthService()
    await auth.getCurrentUser()
    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(1)

    mocks.getConfig.mockResolvedValue({ ...multiUser("token-a"), ...before, ...after })

    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(2)
  })

  it("does not reuse a principal across a runtime API key change", async () => {
    mocks.getConfig.mockResolvedValue({
      serverUrl: "https://notes.example.test",
      authMode: "single-user" as const,
      apiKey: "configured-key"
    })
    setRuntimeSingleUserApiKeyOverride("runtime-key-a")
    const auth = new TldwAuthService()
    await auth.getCurrentUser()
    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(1)

    setRuntimeSingleUserApiKeyOverride("runtime-key-b")
    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(2)

    clearRuntimeAuthOverride()
    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(3)
  })

  it("does not reuse a principal after the stored-auth generation changes", async () => {
    const auth = new TldwAuthService()
    await auth.getCurrentUser()

    generation += 1

    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(2)
  })

  it("does not keep a verification whose generation changed while it was in flight", async () => {
    const auth = new TldwAuthService()
    mocks.bgRequest.mockImplementationOnce(async () => {
      generation += 1
      return user(7)
    })
    await auth.getCurrentUser()

    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(2)
  })

  it("does not let a slow verification from an older generation replace a fresh one", async () => {
    const auth = new TldwAuthService()
    let resolveSlow: (value: unknown) => void = () => {}
    mocks.bgRequest.mockImplementationOnce(
      () => new Promise((resolve) => { resolveSlow = resolve })
    )
    const slow = auth.getCurrentUser()
    await vi.waitFor(() => expect(authMeCalls()).toBe(1))

    generation += 1
    await auth.getCurrentUser()
    resolveSlow(user(7))
    await slow

    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(2)
  })

  it("does not reuse a principal after a logout", async () => {
    const auth = new TldwAuthService()
    await auth.getCurrentUser()

    await auth.logout()

    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(2)
  })

  it("does not keep a verification that resolves after a logout", async () => {
    const auth = new TldwAuthService()
    let resolveMe: (value: unknown) => void = () => {}
    mocks.bgRequest.mockImplementationOnce(
      () => new Promise((resolve) => { resolveMe = resolve })
    )
    const inFlight = auth.getCurrentUser()
    await vi.waitFor(() => expect(authMeCalls()).toBe(1))

    await auth.logout()
    resolveMe(user(7))
    await inFlight

    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(2)
  })

  it.each([
    ["a 401", Object.assign(new Error("Unauthorized"), { status: 401 })],
    ["a 403", Object.assign(new Error("Forbidden"), { status: 403 })],
    ["a network error", new TypeError("Failed to fetch")]
  ])("forgets the verified principal when a later check fails with %s", async (_failure, error) => {
    const auth = new TldwAuthService()
    await auth.getCurrentUser()
    mocks.bgRequest.mockRejectedValueOnce(error)
    await expect(auth.getCurrentUser()).rejects.toBe(error)

    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(3)
  })

  it("forgets the verified principal when the auth principal changes", async () => {
    const auth = new TldwAuthService()
    await auth.getCurrentUser()

    window.dispatchEvent(new CustomEvent("tldw:auth-principal-changed", {
      detail: { kind: "login" }
    }))

    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(2)
  })

  it("does not keep a verification in flight when the auth principal changes", async () => {
    const auth = new TldwAuthService()
    let resolveMe: (value: unknown) => void = () => {}
    mocks.bgRequest.mockImplementationOnce(
      () => new Promise((resolve) => { resolveMe = resolve })
    )
    const inFlight = auth.getCurrentUser()
    await vi.waitFor(() => expect(authMeCalls()).toBe(1))

    window.dispatchEvent(new CustomEvent("tldw:auth-principal-changed", {
      detail: { kind: "login" }
    }))
    resolveMe(user(7))
    await inFlight

    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(2)
  })

  it("does not reuse a principal after the short window", async () => {
    vi.useFakeTimers({ toFake: ["Date"] })
    const auth = new TldwAuthService()
    await auth.getCurrentUser()

    vi.setSystemTime(Date.now() + VERIFIED_PRINCIPAL_REUSE_MS)

    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(2)
  })

  it("does not reuse anything when no stored-auth generation is bound", async () => {
    bindVerifiedPrincipalGeneration(null)
    const auth = new TldwAuthService()
    await auth.getCurrentUser()

    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(2)
  })

  it("does not reuse a cookie-session principal, which has no token to match", async () => {
    mocks.getConfig.mockResolvedValue({
      serverUrl: "https://notes.example.test",
      authMode: "single-user",
      authSource: "cookie-session"
    })
    const auth = new TldwAuthService()
    await auth.getCurrentUser()

    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(2)
  })

  it("reuses a single-user principal only for the same API key", async () => {
    const singleUser = (apiKey: string) => ({
      serverUrl: "https://notes.example.test",
      authMode: "single-user" as const,
      apiKey
    })
    mocks.getConfig.mockResolvedValue(singleUser("key-a"))
    const auth = new TldwAuthService()
    await auth.getCurrentUser()
    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(1)

    mocks.getConfig.mockResolvedValue(singleUser("key-b"))
    await auth.getCurrentUser({ reuseRecentVerification: true })
    expect(authMeCalls()).toBe(2)
  })
})
