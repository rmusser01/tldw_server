import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { TldwAuthService } from "../tldw/TldwAuth"

const mocks = vi.hoisted(() => ({
  bgRequest: vi.fn(),
  clearCookieSingleUserSession: vi.fn(),
  clearManualSingleUserCredentials: vi.fn(),
  getConfig: vi.fn(),
  isHostedMode: vi.fn(),
  resolveOwner: vi.fn().mockResolvedValue(null),
  updateConfig: vi.fn()
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getConfig: mocks.getConfig,
    clearCookieSingleUserSession: mocks.clearCookieSingleUserSession,
    clearManualSingleUserCredentials: mocks.clearManualSingleUserCredentials,
    updateConfig: mocks.updateConfig
  }
}))

vi.mock("@plasmohq/storage", () => import("../../../../../tldw-frontend/extension/shims/plasmo-storage"))
vi.mock("@/services/recipe-persistence-uncertainty", () => ({
  resolveRecipePersistenceOwnerView: mocks.resolveOwner
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: mocks.bgRequest
}))

describe("TldwAuthService single-user logout", () => {
  beforeEach(() => {
    mocks.getConfig.mockReset()
    mocks.clearCookieSingleUserSession.mockReset()
    mocks.clearManualSingleUserCredentials.mockReset()
    mocks.bgRequest.mockReset()
    mocks.isHostedMode.mockReset()
    mocks.isHostedMode.mockReturnValue(false)
    mocks.clearCookieSingleUserSession.mockResolvedValue(undefined)
    mocks.clearManualSingleUserCredentials.mockResolvedValue(undefined)
    mocks.bgRequest.mockResolvedValue({ authenticated: false })
  })

  it("logs out the cookie session before clearing its local marker", async () => {
    mocks.getConfig.mockResolvedValue({
      serverUrl: window.location.origin,
      authMode: "single-user",
      authSource: "cookie-session"
    })
    let localStateCleared = false
    mocks.clearCookieSingleUserSession.mockImplementation(async () => {
      localStateCleared = true
    })
    const boundaries: Array<{ kind: string; localStateCleared: boolean }> = []
    const onBoundary = (event: Event) => {
      boundaries.push({
        kind: String((event as CustomEvent).detail?.kind || ""),
        localStateCleared
      })
    }
    window.addEventListener("tldw:auth-principal-changed", onBoundary)
    const auth = new TldwAuthService()

    await auth.logout()
    window.removeEventListener("tldw:auth-principal-changed", onBoundary)

    expect(mocks.bgRequest).toHaveBeenCalledWith({
      path: "/api/v1/auth/single-user/session",
      method: "DELETE"
    })
    expect(mocks.clearCookieSingleUserSession).toHaveBeenCalledOnce()
    expect(mocks.bgRequest.mock.invocationCallOrder[0]).toBeLessThan(
      mocks.clearCookieSingleUserSession.mock.invocationCallOrder[0]
    )
    expect(mocks.clearManualSingleUserCredentials).not.toHaveBeenCalled()
    expect(boundaries).toEqual([{ kind: "logout", localStateCleared: true }])
  })

  it("preserves cookie state and reports a server logout failure", async () => {
    mocks.getConfig.mockResolvedValue({
      serverUrl: window.location.origin,
      authMode: "single-user",
      authSource: "cookie-session"
    })
    mocks.bgRequest.mockRejectedValue(new Error("logout unavailable"))
    const boundaries: string[] = []
    const onBoundary = () => boundaries.push("logout")
    window.addEventListener("tldw:auth-principal-changed", onBoundary)
    const auth = new TldwAuthService()

    await expect(auth.logout()).rejects.toThrow("logout unavailable")
    window.removeEventListener("tldw:auth-principal-changed", onBoundary)

    expect(mocks.clearCookieSingleUserSession).not.toHaveBeenCalled()
    expect(mocks.clearManualSingleUserCredentials).not.toHaveBeenCalled()
    expect(boundaries).toEqual([])
  })

  it("keeps manual single-user logout local", async () => {
    mocks.getConfig.mockResolvedValue({
      serverUrl: "https://api.example.test",
      authMode: "single-user",
      authSource: "manual",
      apiKey: "secret"
    })
    let localStateCleared = false
    mocks.clearManualSingleUserCredentials.mockImplementation(async () => {
      localStateCleared = true
    })
    const boundaries: Array<{ kind: string; localStateCleared: boolean }> = []
    const onBoundary = (event: Event) => {
      boundaries.push({
        kind: String((event as CustomEvent).detail?.kind || ""),
        localStateCleared
      })
    }
    window.addEventListener("tldw:auth-principal-changed", onBoundary)
    const auth = new TldwAuthService()

    await auth.logout()
    window.removeEventListener("tldw:auth-principal-changed", onBoundary)

    expect(mocks.clearManualSingleUserCredentials).toHaveBeenCalledOnce()
    expect(mocks.bgRequest).not.toHaveBeenCalled()
    expect(mocks.clearCookieSingleUserSession).not.toHaveBeenCalled()
    expect(boundaries).toEqual([{ kind: "logout", localStateCleared: true }])
  })

  it.each([
    ["manual", "clearManualSingleUserCredentials"],
    ["cookie-session", "clearCookieSingleUserSession"]
  ] as const)(
    "does not emit logout when %s local credential clearing fails",
    async (authSource, clearMethod) => {
      mocks.getConfig.mockResolvedValue({
        serverUrl: "https://api.example.test",
        authMode: "single-user",
        authSource
      })
      mocks[clearMethod].mockRejectedValue(new Error("clear failed"))
      const boundaries: string[] = []
      const onBoundary = () => boundaries.push("logout")
      window.addEventListener("tldw:auth-principal-changed", onBoundary)

      await expect(new TldwAuthService().logout()).rejects.toThrow(
        "clear failed"
      )
      window.removeEventListener("tldw:auth-principal-changed", onBoundary)

      expect(boundaries).toEqual([])
    }
  )

  it("treats an active cookie session as authenticated without a readable key", async () => {
    mocks.getConfig.mockResolvedValue({
      serverUrl: window.location.origin,
      authMode: "single-user",
      authSource: "cookie-session"
    })
    const auth = new TldwAuthService()

    await expect(auth.isAuthenticated()).resolves.toBe(true)
  })
})

vi.mock("@/services/splash-events", () => ({
  emitSplashAfterLoginSuccess: vi.fn()
}))

vi.mock("@/services/tldw/deployment-mode", () => ({
  isHostedTldwDeployment: mocks.isHostedMode
}))

describe("TldwAuthService logout", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    sessionStorage.clear()
    mocks.getConfig.mockResolvedValue({
      serverUrl: "https://tldw.example",
      authMode: "multi-user",
      accessToken: "access-token",
      refreshToken: "refresh-token"
    })
    mocks.bgRequest.mockResolvedValue(undefined)
    mocks.updateConfig.mockResolvedValue(undefined)
    mocks.isHostedMode.mockReturnValue(false)
  })

  afterEach(() => {
    localStorage.clear()
    sessionStorage.clear()
    vi.restoreAllMocks()
  })

  it.each([true, false])("reports unconfirmed remote revocation after local sign-out (verified owner: %s)", async (verified) => {
    mocks.resolveOwner.mockResolvedValueOnce(verified
      ? {
          ownerId: "recipe-owner:sha256:" + "a".repeat(64),
          authorizationRevision: "recipe-authorization:sha256:" + "b".repeat(64)
        }
      : null)
    mocks.bgRequest.mockRejectedValue(
      new TypeError("Failed to fetch (POST /api/v1/auth/logout)"),
    );
    const consoleError = vi
      .spyOn(console, "error")
      .mockImplementation(() => {});
    vi.spyOn(console, "warn").mockImplementation(() => {});
    let tokensCleared = false;
    mocks.updateConfig.mockImplementation(async () => {
      tokensCleared = true;
    });
    const boundaries: boolean[] = [];
    const onBoundary = () => boundaries.push(tokensCleared);
    window.addEventListener("tldw:auth-principal-changed", onBoundary);
    try {
      const result = await new TldwAuthService().logout()
      if (verified) {
        expect(result).toBe("unconfirmed")
      } else {
        expect(result).toEqual({ remoteLogoutConfirmed: false, speechPreferencesCleared: false })
      }
    } finally {
      window.removeEventListener("tldw:auth-principal-changed", onBoundary);
    }

    expect(mocks.bgRequest).toHaveBeenCalledWith({
      path: "/api/v1/auth/logout",
      method: "POST",
    });
    expect(mocks.updateConfig).toHaveBeenCalledWith({
      accessToken: undefined,
      refreshToken: undefined,
    });
    expect(mocks.resolveOwner).toHaveBeenCalledOnce()
    expect(boundaries).toEqual([true]);
    expect(consoleError).not.toHaveBeenCalled();
  });

  it("reports hosted sign-out unconfirmed when cookie logout is unavailable", async () => {
    mocks.isHostedMode.mockReturnValue(true);
    mocks.bgRequest.mockRejectedValue(
      new TypeError("Declared hosted logout failure"),
    );
    vi.spyOn(console, "warn").mockImplementation(() => {});
    await expect(new TldwAuthService().logout()).resolves.toBe("unconfirmed");
    expect(mocks.bgRequest).toHaveBeenCalledWith({
      path: "/api/auth/logout",
      method: "POST",
    });
    expect(mocks.updateConfig).toHaveBeenCalledWith({
      accessToken: undefined,
      refreshToken: undefined,
    });
  });

  it("clears Task 14 records after tokens and before the logout boundary without reading values", async () => {
    const draftKey =
      "tldw:presentation-studio:html:draft:v1:https%3A%2F%2Ftldw.example:42"
    const resumeKey =
      "tldw:presentation-studio:html:resume:v1:https%3A%2F%2Ftldw.example:42"
    sessionStorage.setItem(draftKey, "PRIVATE DIRECT MATERIAL")
    sessionStorage.setItem(resumeKey, '{"idempotencyKey":"PRIVATE-KEY"}')
    sessionStorage.setItem("unrelated:session:key", "keep")
    const getSpy = vi.spyOn(
      Object.getPrototypeOf(window.sessionStorage) as Storage,
      "getItem"
    )
    let tokensCleared = false
    mocks.updateConfig.mockImplementation(async () => {
      tokensCleared = true
    })
    const boundarySnapshots: Array<{
      tokensCleared: boolean
      keys: Array<string | null>
    }> = []
    const onLogout = () => {
      boundarySnapshots.push({
        tokensCleared,
        keys: Array.from({ length: sessionStorage.length }, (_, index) =>
          sessionStorage.key(index)
        )
      })
    }
    window.addEventListener("tldw:auth-principal-changed", onLogout)

    const auth = new TldwAuthService()
    await auth.logout()

    window.removeEventListener("tldw:auth-principal-changed", onLogout)
    expect(mocks.updateConfig).toHaveBeenCalledWith({
      accessToken: undefined,
      refreshToken: undefined
    })
    expect(boundarySnapshots).toEqual([
      {
        tokensCleared: true,
        keys: ["unrelated:session:key"]
      }
    ])
    expect(getSpy).not.toHaveBeenCalled()
    getSpy.mockRestore()
    expect(sessionStorage.getItem("unrelated:session:key")).toBe("keep")
  })

  it("dispatches one logout boundary after hosted credentials are cleared", async () => {
    mocks.isHostedMode.mockReturnValue(true)
    let localStateCleared = false
    mocks.updateConfig.mockImplementation(async () => {
      localStateCleared = true
    })
    const boundaries: Array<{ kind: string; localStateCleared: boolean }> = []
    const onBoundary = (event: Event) => {
      boundaries.push({
        kind: String((event as CustomEvent).detail?.kind || ""),
        localStateCleared
      })
    }
    window.addEventListener("tldw:auth-principal-changed", onBoundary)

    await new TldwAuthService().logout()
    window.removeEventListener("tldw:auth-principal-changed", onBoundary)

    expect(mocks.bgRequest).toHaveBeenCalledWith({
      path: "/api/auth/logout",
      method: "POST"
    })
    expect(boundaries).toEqual([{ kind: "logout", localStateCleared: true }])
  })

  it("does not emit logout when multi-user local token clearing fails", async () => {
    mocks.updateConfig.mockRejectedValue(new Error("token clear failed"))
    const boundaries: string[] = []
    const onBoundary = () => boundaries.push("logout")
    window.addEventListener("tldw:auth-principal-changed", onBoundary)

    await expect(new TldwAuthService().logout()).rejects.toThrow(
      "token clear failed"
    )
    window.removeEventListener("tldw:auth-principal-changed", onBoundary)

    expect(boundaries).toEqual([])
  })
})
