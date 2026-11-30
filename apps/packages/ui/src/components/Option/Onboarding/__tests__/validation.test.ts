import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  testApiKey: vi.fn(),
  saveManualSingleUserCredential: vi.fn(),
  login: vi.fn(),
  verifyMagicLink: vi.fn()
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    saveManualSingleUserCredential: mocks.saveManualSingleUserCredential
  }
}))

vi.mock("@/services/tldw/TldwAuth", () => ({
  tldwAuth: {
    testApiKey: mocks.testApiKey,
    login: mocks.login,
    verifyMagicLink: mocks.verifyMagicLink
  }
}))

import {
  categorizeConnectionError,
  commitManualServerTransition,
  validateApiKey, validateMultiUserAuth
} from "../validation"

describe("onboarding validation error classification", () => {
  beforeEach(() => {
    mocks.testApiKey.mockReset()
    mocks.saveManualSingleUserCredential.mockReset()
    mocks.login.mockReset()
    mocks.verifyMagicLink.mockReset()
    mocks.saveManualSingleUserCredential.mockResolvedValue("device")
  })

  it("requires completion of the password challenge before advancing onboarding", async () => {
    const challenge = { mfa_required: true, verify: vi.fn() }
    mocks.login.mockResolvedValue(challenge)
    const complete = vi.fn().mockResolvedValueOnce(false).mockResolvedValueOnce(true)
    const translate = ((key: string) => key) as Parameters<typeof validateMultiUserAuth>[2]
    expect(await validateMultiUserAuth("enrolled", "fixture-password", translate, complete)).toMatchObject({ success: false })
    expect(await validateMultiUserAuth("enrolled", "fixture-password", translate, complete)).toMatchObject({ success: true })
    expect(complete).toHaveBeenCalledWith(challenge)
  })

  it("classifies browser fetch network errors as cors/network blocked", () => {
    const kind = categorizeConnectionError(
      0,
      "NetworkError when attempting to fetch resource. (GET /api/v1/users/me/profile)"
    )

    expect(kind).toBe("cors_blocked")
  })

  it("returns a blocking network diagnostic for API key validation network failures", async () => {
    mocks.testApiKey.mockRejectedValueOnce(
      new Error("NetworkError when attempting to fetch resource. (GET /api/v1/users/me/profile)")
    )

    const result = await validateApiKey(
      "http://192.168.5.186:8000",
      "real-key",
      ((key: string, fallback: string) => fallback || key) as any
    )

    expect(result.success).toBe(false)
    expect(result.errorKind).toBe("cors_blocked")
  })

  it("classifies failed fetches against loopback setup URLs as refused", async () => {
    mocks.testApiKey.mockRejectedValueOnce(new Error("Failed to fetch"))

    const result = await validateApiKey(
      "http://127.0.0.1:65535",
      "real-key",
      ((key: string, fallback: string) => fallback || key) as any
    )

    expect(result.success).toBe(false)
    expect(result.errorKind).toBe("refused")
  })

  it("keeps invalid key classification for explicit auth failures", async () => {
    mocks.testApiKey.mockResolvedValueOnce(false)

    const result = await validateApiKey(
      "http://192.168.5.186:8000",
      "bad-key",
      ((key: string, fallback: string) => fallback || key) as any
    )

    expect(result.success).toBe(false)
    expect(result.errorKind).toBe("auth_invalid")
    expect(mocks.saveManualSingleUserCredential).not.toHaveBeenCalled()
  })

  it("keeps the previous configuration when a candidate-origin probe fails", async () => {
    const oldConfig = {
      serverUrl: "https://old.example.test",
      apiKey: "old-key"
    }
    let currentConfig = oldConfig
    mocks.testApiKey.mockResolvedValueOnce(false)
    mocks.saveManualSingleUserCredential.mockImplementationOnce(async (input) => {
      currentConfig = input
      return "device"
    })

    await expect(
      commitManualServerTransition({
        serverUrl: "https://new.example.test",
        apiKey: "new-key",
        persistence: "device"
      })
    ).rejects.toThrow(/validation failed/i)

    expect(currentConfig).toBe(oldConfig)
    expect(mocks.saveManualSingleUserCredential).not.toHaveBeenCalled()
  })

  it("rejects an invalid candidate URL without invoking the probe", async () => {
    await expect(
      commitManualServerTransition({
        serverUrl: "not-a-url",
        apiKey: "new-key",
        persistence: "device"
      })
    ).rejects.toThrow(/invalid server url/i)

    expect(mocks.testApiKey).not.toHaveBeenCalled()
    expect(mocks.saveManualSingleUserCredential).not.toHaveBeenCalled()
  })

  it("rejects a stale visible Save after held key validation before persisting credentials", async () => {
    let release!: (valid: boolean) => void
    mocks.testApiKey.mockReturnValueOnce(new Promise<boolean>(resolve => { release = resolve }))
    let current = true
    const save = commitManualServerTransition({ serverUrl: "https://new.example.test", apiKey: "new-key", persistence: "device",
      assertCurrent: () => { if (!current) throw new Error("Save source changed") } })
    const result = expect(save).rejects.toThrow("Save source changed")
    current = false
    release(true)
    await result
    expect(mocks.saveManualSingleUserCredential).not.toHaveBeenCalled()
  })

  it("commits only after a successful candidate-origin probe", async () => {
    mocks.testApiKey.mockResolvedValueOnce(true)

    await expect(
      commitManualServerTransition({
        serverUrl: "https://new.example.test/path",
        apiKey: "new-key",
        persistence: "device"
      })
    ).resolves.toBe("device")

    expect(mocks.testApiKey).toHaveBeenCalledWith(
      "https://new.example.test/path",
      "new-key"
    )
    expect(mocks.saveManualSingleUserCredential).toHaveBeenCalledWith({
      serverUrl: "https://new.example.test/path",
      apiKey: "new-key",
      persistence: "device"
    })
    expect(mocks.testApiKey.mock.invocationCallOrder[0]).toBeLessThan(
      mocks.saveManualSingleUserCredential.mock.invocationCallOrder[0]
    )
  })

  it("commits the selected session scope and reports the achieved scope", async () => {
    mocks.testApiKey.mockResolvedValueOnce(true)
    mocks.saveManualSingleUserCredential.mockResolvedValueOnce("session")

    const result = await validateApiKey(
      "https://new.example.test",
      "new-key",
      ((key: string, fallback: string) => fallback || key) as any,
      "session"
    )

    expect(result).toMatchObject({ success: true, persistence: "session" })
    expect(mocks.saveManualSingleUserCredential).toHaveBeenCalledWith({
      serverUrl: "https://new.example.test",
      apiKey: "new-key",
      persistence: "session"
    })
  })
})
