import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  initialize: vi.fn(),
  bgRequest: vi.fn(),
  emitSplashAfterLoginSuccess: vi.fn(),
  getConfig: vi.fn(),
  updateConfig: vi.fn(),
  commitTokenRefresh: vi.fn(),
  invalidateRefreshSession: vi.fn(),
  getCurrentUserProfile: vi.fn(),
  captureTtsPreferenceScope: vi.fn(),
  removeCurrentTtsBackendPreferences: vi.fn()
}))

vi.mock("@/services/settings/tts-backend-preferences", async (original) => ({
  ...await original<typeof import("@/services/settings/tts-backend-preferences")>(),
  captureTtsPreferenceScope: mocks.captureTtsPreferenceScope,
  removeCurrentTtsBackendPreferences: mocks.removeCurrentTtsBackendPreferences
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => mocks.bgRequest(...args)
}))

vi.mock("@/services/splash-events", () => ({
  emitSplashAfterLoginSuccess: (...args: unknown[]) =>
    mocks.emitSplashAfterLoginSuccess(...args)
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    clearManualSingleUserCredentials: vi.fn(),
    clearCookieSingleUserSession: vi.fn(),
    initialize: (...args: unknown[]) => mocks.initialize(...args),
    getConfig: (...args: unknown[]) => mocks.getConfig(...args),
    updateConfig: (...args: unknown[]) => mocks.updateConfig(...args),
    commitTokenRefresh: (...args: unknown[]) =>
      mocks.commitTokenRefresh(...args),
    invalidateRefreshSession: (...args: unknown[]) =>
      mocks.invalidateRefreshSession(...args),
    getCurrentUserProfile: (...args: unknown[]) =>
      mocks.getCurrentUserProfile(...args)
  }
}))

describe("TldwAuthService session identity", () => {
  beforeEach(() => {
    vi.resetModules()
    localStorage.clear()
    delete process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
    for (const fn of Object.values(mocks)) fn.mockReset()
    mocks.updateConfig.mockResolvedValue(undefined)
    mocks.commitTokenRefresh.mockResolvedValue(true)
    mocks.invalidateRefreshSession.mockResolvedValue(true)
    mocks.initialize.mockResolvedValue(undefined)
    mocks.captureTtsPreferenceScope.mockResolvedValue(null)
    mocks.removeCurrentTtsBackendPreferences.mockResolvedValue(undefined)
    mocks.getConfig.mockResolvedValue({
      serverUrl: "http://localhost:8000",
      authMode: "multi-user",
      refreshToken: "refresh-token"
    })
    mocks.bgRequest.mockResolvedValue({
      access_token: "a",
      refresh_token: "r",
      token_type: "bearer"
    })
  })

  const makeAuth = async () => {
    const { TldwAuthService } = await import("@/services/tldw/TldwAuth")
    return new TldwAuthService()
  }

  it("sends the install id on password login", async () => {
    const auth = await makeAuth()
    await auth.login({ username: "u", password: "p" })
    expect(mocks.bgRequest.mock.calls[0][0].headers["X-TLDW-Device-Id"]).toBe(
      localStorage.getItem("tldw:install-id")
    )
    expect(localStorage.getItem("tldw:install-id")).toBeTruthy()
  })

  it("sends the install id on magic-link verify", async () => {
    const auth = await makeAuth()
    await auth.verifyMagicLink("t")
    expect(mocks.bgRequest.mock.calls[0][0].headers["X-TLDW-Device-Id"]).toBe(
      localStorage.getItem("tldw:install-id")
    )
    expect(localStorage.getItem("tldw:install-id")).toBeTruthy()
  })

  it("sends the code with the link only when one is given", async () => {
    const auth = await makeAuth()
    await auth.verifyMagicLink("t", undefined, "123456")
    await auth.verifyMagicLink("t")
    await auth.verifyMagicLink("t", undefined, "")
    expect(mocks.bgRequest.mock.calls.map((call) => call[0].body)).toEqual([
      { token: "t", mfa_token: "123456" },
      { token: "t" },
      { token: "t" }
    ])
  })

  it.each([true, false])("limits unmounted annotation cleanup to a verified outgoing scope (%s)", async (verified) => {
    const { buildMediaNavigationScopeKey } = await import("@/utils/media-navigation-scope")
    const { pendingAnnotationsStorageKey } = await import("@/services/tldw/pending-document-annotations")
    const key = (userId: number, media: number, serverUrl = "http://localhost:8000") =>
      pendingAnnotationsStorageKey(buildMediaNavigationScopeKey({ serverUrl, userId }), media)
    const mine = [key(1, 42), key(1, 55)]
    const others = [key(11, 42), key(1, 42, "https://other.example"), key(1, 42) + ":other"]
    for (const name of [...mine, ...others]) localStorage.setItem(name, "draft")
    const auth = await makeAuth()
    const identity = vi.spyOn(auth, "getCurrentUser")
    if (verified) identity.mockResolvedValue({ id: 1, username: "reader", is_active: true })
    else identity.mockRejectedValue(new Error("Unavailable"))
    await auth.logout()
    for (const name of others) expect(localStorage.getItem(name)).toBe("draft")
    for (const name of mine) expect(localStorage.getItem(name)).toBe(verified ? null : "draft")
  })

  it.each(["manual", "cookie-session"])("clears only the verified single-user namespace for %s", async authSource => {
    const { buildMediaNavigationScopeKey } = await import("@/utils/media-navigation-scope")
    const { pendingAnnotationsStorageKey } = await import("@/services/tldw/pending-document-annotations")
    const config = { serverUrl: "http://localhost:8000", authMode: "single-user", authSource }
    mocks.getConfig.mockResolvedValue(config)
    const mine = pendingAnnotationsStorageKey(buildMediaNavigationScopeKey(config), 42)
    const other = pendingAnnotationsStorageKey(buildMediaNavigationScopeKey({ ...config, userId: 1 }), 42)
    localStorage.setItem(mine, "mine")
    localStorage.setItem(other, "other")
    mocks.bgRequest.mockResolvedValueOnce({ id: 1, username: "reader", is_active: true })
    await (await makeAuth()).logout()
    expect(localStorage.getItem(mine)).toBeNull()
    expect(localStorage.getItem(other)).toBe("other")
  })

  it("clears the replaced-session notice after a successful login", async () => {
    localStorage.setItem("tldw:session-replaced", "1")
    const auth = await makeAuth()
    await auth.login({ username: "u", password: "p" })
    const { hasSessionReplacedNotice } = await import(
      "@/services/tldw/session-identity"
    )
    expect(hasSessionReplacedNotice()).toBe(false)
  })

  it("a successful magic-link sign-in clears the account-locked notice", async () => {
    const { accountLockedNotice, noteAccountLocked } = await import(
      "@/services/tldw/session-identity"
    )
    noteAccountLocked("mail-failed")
    const auth = await makeAuth()
    await auth.verifyMagicLink("synthetic-token")
    expect(accountLockedNotice()).toBeNull()
  })

  it("records session_replaced when refresh is refused with it", async () => {
    mocks.bgRequest.mockRejectedValue({
      status: 401,
      details: { detail: { code: "session_replaced" } }
    })
    const auth = await makeAuth()
    await expect(auth.refreshToken()).rejects.toBeTruthy()
    const { hasSessionReplacedNotice } = await import(
      "@/services/tldw/session-identity"
    )
    expect(hasSessionReplacedNotice()).toBe(true)
  })

  it("does not record session_replaced when the invalidation did not apply", async () => {
    mocks.invalidateRefreshSession.mockResolvedValue(false)
    mocks.bgRequest.mockRejectedValue({
      status: 401,
      details: { detail: { code: "session_replaced" } }
    })
    const auth = await makeAuth()
    await expect(auth.refreshToken()).rejects.toBeTruthy()
    const { hasSessionReplacedNotice } = await import(
      "@/services/tldw/session-identity"
    )
    expect(hasSessionReplacedNotice()).toBe(false)
  })

  it("clears the replaced-session notice on logout", async () => {
    localStorage.setItem("tldw:session-replaced", "1")
    const auth = await makeAuth()
    await auth.logout()
    const { hasSessionReplacedNotice } = await import(
      "@/services/tldw/session-identity"
    )
    expect(hasSessionReplacedNotice()).toBe(false)
  })

  it("removes the outgoing owner's speech settings before discarding credentials on explicit logout", async () => {
    const outgoing = [0, "opaque-owner", "auth-revision"] as const
    mocks.captureTtsPreferenceScope.mockResolvedValueOnce(outgoing)
    await expect((await makeAuth()).logout()).resolves.toBeUndefined()
    expect(mocks.removeCurrentTtsBackendPreferences).toHaveBeenCalledWith(outgoing)
    expect(mocks.removeCurrentTtsBackendPreferences.mock.invocationCallOrder[0])
      .toBeLessThan(mocks.updateConfig.mock.invocationCallOrder[0])
  })

  it("reports incomplete speech cleanup when it cannot verify the outgoing owner", async () => {
    const outgoing = [0, null, null] as const
    mocks.captureTtsPreferenceScope.mockResolvedValueOnce(outgoing)

    const outcome = await (await makeAuth()).logout()

    expect(mocks.removeCurrentTtsBackendPreferences).toHaveBeenCalledWith(outgoing)
    expect(mocks.updateConfig).toHaveBeenCalledWith({ accessToken: undefined, refreshToken: undefined })
    expect(outcome).toEqual({ speechPreferencesCleared: false, remoteLogoutConfirmed: true })
  })

  it.each([true, false])("reports incomplete speech cleanup separately from remote sign-out confirmation (%s)", async (remoteLogoutConfirmed) => {
    mocks.captureTtsPreferenceScope.mockResolvedValueOnce([0, "opaque-owner", "auth-revision"])
    mocks.removeCurrentTtsBackendPreferences.mockRejectedValueOnce(new Error("Storage full"))
    if (!remoteLogoutConfirmed) mocks.bgRequest.mockRejectedValueOnce(new Error("Unavailable"))

    const outcome = await (await makeAuth()).logout()

    expect(mocks.updateConfig).toHaveBeenCalledWith({ accessToken: undefined, refreshToken: undefined })
    expect(outcome).toEqual({ speechPreferencesCleared: false, remoteLogoutConfirmed })
  })

  it("clears a notice set while the remote logout was in flight", async () => {
    const { hasSessionReplacedNotice } = await import(
      "@/services/tldw/session-identity"
    )
    mocks.bgRequest.mockImplementation(async () => {
      localStorage.setItem("tldw:session-replaced", "1")
      throw { status: 401 }
    })
    const auth = await makeAuth()
    await auth.logout()
    expect(hasSessionReplacedNotice()).toBe(false)
  })
})
