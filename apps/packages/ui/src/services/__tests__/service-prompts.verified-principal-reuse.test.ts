import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  bgRequest: vi.fn(),
  config: vi.fn()
}))

vi.mock("@/utils/safe-storage", () => ({
  createSafeStorage: () => ({
    get: vi.fn(async () => undefined),
    remove: vi.fn(),
    watch: vi.fn(),
    unwatch: vi.fn()
  })
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => mocks.bgRequest(...args)
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: vi.fn(async () => undefined),
    getConfig: async () => mocks.config(),
    ensureConfigForRequest: async () => mocks.config(),
    updateConfig: vi.fn(async () => undefined)
  }
}))

vi.mock("@/services/tldw/deployment-mode", () => ({
  isHostedTldwDeployment: () => false
}))

import { resolveServicePromptScope } from "@/services/service-prompts"
import { tldwAuth } from "@/services/tldw/TldwAuth"
import { bindVerifiedPrincipalGeneration } from "@/services/tldw/verified-principal-reuse"

// Owner decision 27 (XP-16, #3101): the scope resolution behind owner-scoped
// reads (the /chat composer's among them) may reuse the principal the app
// bootstrap verified moments earlier, under decision 25's rules. The read it
// guards still carries X-TLDW-Expected-User-ID, which the server enforces.

const multiUser = (accessToken: string) => ({
  serverUrl: "https://chat.example.test",
  authMode: "multi-user" as const,
  authSource: "manual" as const,
  accessToken
})

const authMeCalls = () =>
  mocks.bgRequest.mock.calls.filter(
    ([request]) => (request as { path?: string }).path === "/api/v1/auth/me"
  ).length

describe("Service Prompt scope resolution after a bootstrap verification", () => {
  let generation = 0
  let currentUserId = 7

  beforeEach(() => {
    generation = 0
    currentUserId = 7
    bindVerifiedPrincipalGeneration(() => generation)
    mocks.bgRequest.mockReset()
    mocks.config.mockReset()
    mocks.config.mockReturnValue(multiUser("token-a"))
    mocks.bgRequest.mockImplementation(async (request: { path: string }) =>
      request.path === "/api/v1/auth/me"
        ? { id: currentUserId, username: `user-${currentUserId}`, is_active: true }
        : undefined
    )
  })

  afterEach(() => {
    bindVerifiedPrincipalGeneration(null)
  })

  it("resolves the composer's scope without a second auth/me", async () => {
    await tldwAuth.getCurrentUser()

    const scope = await resolveServicePromptScope()

    expect(scope.userId).toBe(7)
    expect(authMeCalls()).toBe(1)
  })

  it("verifies again when the token changed after the bootstrap", async () => {
    await tldwAuth.getCurrentUser()
    mocks.config.mockReturnValue(multiUser("token-b"))
    currentUserId = 8

    const scope = await resolveServicePromptScope()

    expect(scope.userId).toBe(8)
    expect(authMeCalls()).toBe(2)
  })

  it("verifies again when the stored-auth generation changed after the bootstrap", async () => {
    await tldwAuth.getCurrentUser()
    generation += 1

    await resolveServicePromptScope()

    expect(authMeCalls()).toBe(2)
  })

  it("verifies again after a logout, even for the same token", async () => {
    await tldwAuth.getCurrentUser()
    await tldwAuth.logout()
    currentUserId = 8

    const scope = await resolveServicePromptScope()

    expect(scope.userId).toBe(8)
    expect(authMeCalls()).toBe(2)
  })

  it("verifies afresh when the caller asks for the browser principal", async () => {
    await tldwAuth.getCurrentUser()
    currentUserId = 8
    mocks.bgRequest.mockImplementation(async (request: { path: string }) =>
      request.path === "/api/v1/users/me/profile"
        ? { user: { id: currentUserId, username: "user-8", is_active: true } }
        : request.path === "/api/v1/auth/me"
          ? { id: currentUserId, username: `user-${currentUserId}`, is_active: true }
          : undefined
    )

    const scope = await resolveServicePromptScope({ verifyBrowserPrincipal: true })

    expect(scope.userId).toBe(8)
  })
})
