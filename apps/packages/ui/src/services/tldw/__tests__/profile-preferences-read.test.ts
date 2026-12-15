import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  bgRequest: vi.fn()
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => mocks.bgRequest(...args)
}))

import {
  forgetPendingProfilePreferenceReads,
  readScopedProfilePreferences
} from "@/services/tldw/profile-preferences-read"

type Profile = { preferences: Record<string, unknown> }

const deferredProfile = () => {
  let resolve: (value: Profile) => void = () => {}
  const promise = new Promise<Profile>((done) => {
    resolve = done
  })
  return { promise, resolve }
}

const scope = (overrides: {
  serverUrl?: string
  userId?: string | number | null
  orgId?: number
  expectedSingleUserApiKeyScope?: string
} = {}) => ({
  config: {
    serverUrl: overrides.serverUrl ?? "https://profile.example.test",
    authMode: "multi-user" as const,
    authSource: "manual" as const,
    ...(overrides.orgId === undefined ? {} : { orgId: overrides.orgId }),
    ...(overrides.expectedSingleUserApiKeyScope === undefined
      ? {}
      : { expectedSingleUserApiKeyScope: overrides.expectedSingleUserApiKeyScope })
  },
  userId: overrides.userId === undefined ? 7 : overrides.userId
})

describe("owner-scoped profile preference reads (XP-16)", () => {
  beforeEach(() => {
    mocks.bgRequest.mockReset()
    forgetPendingProfilePreferenceReads()
  })

  afterEach(() => {
    forgetPendingProfilePreferenceReads()
  })

  it("shares one pending read between callers with the same verified scope", async () => {
    const read = deferredProfile()
    mocks.bgRequest.mockReturnValue(read.promise)

    const first = readScopedProfilePreferences(scope())
    const second = readScopedProfilePreferences({ ...scope() })
    read.resolve({ preferences: { "preferences.ui.composer_variant": "v5" } })

    await expect(first).resolves.toEqual({
      preferences: { "preferences.ui.composer_variant": "v5" }
    })
    await expect(second).resolves.toEqual({
      preferences: { "preferences.ui.composer_variant": "v5" }
    })
    expect(mocks.bgRequest).toHaveBeenCalledTimes(1)
  })

  it("gives each caller sharing a read its own copy of the preferences", async () => {
    const read = deferredProfile()
    mocks.bgRequest.mockReturnValue(read.promise)

    const first = readScopedProfilePreferences(scope())
    const second = readScopedProfilePreferences(scope())
    read.resolve({
      preferences: { "preferences.ui.default_character": { value: "char-1" } }
    })
    const firstProfile = (await first) as Profile
    ;(firstProfile.preferences["preferences.ui.default_character"] as {
      value: string
    }).value = "changed"
    firstProfile.preferences.injected = true

    await expect(second).resolves.toEqual({
      preferences: { "preferences.ui.default_character": { value: "char-1" } }
    })
    expect(mocks.bgRequest).toHaveBeenCalledTimes(1)
  })

  it("sends the scope's owner assertion with the read", async () => {
    mocks.bgRequest.mockResolvedValue({ preferences: {} })

    await readScopedProfilePreferences(scope({ userId: 42 }))

    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/users/me/profile?sections=preferences",
        method: "GET",
        headers: { "X-TLDW-Expected-User-ID": "42" },
        servicePromptConfig: expect.objectContaining({
          serverUrl: "https://profile.example.test",
          authMode: "multi-user",
          expectedUserId: 42
        })
      })
    )
  })

  it.each([
    ["owners", scope({ userId: 8 })],
    ["servers", scope({ serverUrl: "https://other.example.test" })],
    ["organizations", scope({ orgId: 3 })],
    [
      "single-user keys",
      {
        config: {
          ...scope({ userId: null }).config,
          authMode: "single-user" as const,
          expectedSingleUserApiKeyScope: "key-scope-b"
        },
        userId: null
      }
    ]
  ])("never merges pending reads across %s", async (_label, otherScope) => {
    const firstRead = deferredProfile()
    mocks.bgRequest
      .mockReturnValueOnce(firstRead.promise)
      .mockResolvedValueOnce({ preferences: { owner: "other" } })
    const baseScope = otherScope.config.authMode === "single-user"
      ? {
          config: {
            ...scope({ userId: null }).config,
            authMode: "single-user" as const,
            expectedSingleUserApiKeyScope: "key-scope-a"
          },
          userId: null
        }
      : scope()

    const first = readScopedProfilePreferences(baseScope)
    const other = readScopedProfilePreferences(otherScope)

    await expect(other).resolves.toEqual({ preferences: { owner: "other" } })
    expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
    firstRead.resolve({ preferences: { owner: "first" } })
    await expect(first).resolves.toEqual({ preferences: { owner: "first" } })
  })

  it("keeps nothing once a read settles", async () => {
    mocks.bgRequest.mockResolvedValue({ preferences: {} })

    await readScopedProfilePreferences(scope())
    await readScopedProfilePreferences(scope())

    expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
  })

  it("does not share a pending read after the account changes", async () => {
    const oldAccount = deferredProfile()
    mocks.bgRequest
      .mockReturnValueOnce(oldAccount.promise)
      .mockResolvedValueOnce({ preferences: { account: "new" } })

    void readScopedProfilePreferences(scope())
    window.dispatchEvent(
      new CustomEvent("tldw:config-updated", {
        detail: { authorityChanged: true }
      })
    )

    await expect(readScopedProfilePreferences(scope())).resolves.toEqual({
      preferences: { account: "new" }
    })
    expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
    oldAccount.resolve({ preferences: { account: "old" } })
  })

  it("does not share a pending read after a preference write forgets it", async () => {
    const beforeWrite = deferredProfile()
    mocks.bgRequest
      .mockReturnValueOnce(beforeWrite.promise)
      .mockResolvedValueOnce({ preferences: { written: true } })

    void readScopedProfilePreferences(scope())
    forgetPendingProfilePreferenceReads()

    await expect(readScopedProfilePreferences(scope())).resolves.toEqual({
      preferences: { written: true }
    })
    expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
    beforeWrite.resolve({ preferences: { written: false } })
  })

  it("starts a fresh read when asked and shares it with readers that start after it", async () => {
    const older = deferredProfile()
    const fresh = deferredProfile()
    mocks.bgRequest
      .mockReturnValueOnce(older.promise)
      .mockReturnValueOnce(fresh.promise)

    const before = readScopedProfilePreferences(scope())
    const activation = readScopedProfilePreferences(scope(), { fresh: true })
    const after = readScopedProfilePreferences(scope())
    older.resolve({ preferences: { saved: "before" } })
    fresh.resolve({ preferences: { saved: "after" } })

    await expect(before).resolves.toEqual({ preferences: { saved: "before" } })
    await expect(activation).resolves.toEqual({ preferences: { saved: "after" } })
    await expect(after).resolves.toEqual({ preferences: { saved: "after" } })
    expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
  })
})
