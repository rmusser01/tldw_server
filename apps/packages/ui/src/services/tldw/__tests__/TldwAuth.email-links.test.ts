import { beforeEach, expect, it, vi } from "vitest"
const mocks = vi.hoisted(() => ({
  getConfig: vi.fn(),
  bgRequest: vi.fn(),
}))
vi.mock("../TldwApiClient", () => ({
  tldwClient: {
    initialize: vi.fn().mockResolvedValue(undefined),
    getCurrentUserProfile: vi.fn(),
    getConfig: mocks.getConfig,
    updateConfig: vi.fn(),
  },
}))
vi.mock("@/services/background-proxy", () => ({ bgRequest: mocks.bgRequest }))
vi.mock("@/services/splash-events", () => ({
  emitSplashAfterLoginSuccess: vi.fn(),
}))
vi.mock("@/services/tldw/deployment-mode", () => ({
  isHostedTldwDeployment: () => false,
}))
import { TldwAuthService } from "../TldwAuth"

beforeEach(() => {
  vi.clearAllMocks()
  mocks.getConfig.mockResolvedValue({
    serverUrl: "https://auth.example.test/base",
    authMode: "multi-user",
  })
})

it("requestMagicLink returns the server's message and waits up to 60 s for the mail", async () => {
  mocks.bgRequest.mockResolvedValue({
    message: "If the account exists, a sign-in link has been sent",
    details: null,
  })
  await expect(
    new TldwAuthService().requestMagicLink("alice@example.com")
  ).resolves.toBe("If the account exists, a sign-in link has been sent")
  expect(mocks.bgRequest).toHaveBeenCalledWith(
    expect.objectContaining({
      path: "/api/v1/auth/magic-link/request",
      method: "POST",
      body: { email: "alice@example.com" },
      noAuth: true,
      timeoutMs: 60_000,
    })
  )
})

it("requestMagicLink returns an empty string when the server sends no message", async () => {
  mocks.bgRequest.mockResolvedValue({})
  await expect(
    new TldwAuthService().requestMagicLink("alice@example.com")
  ).resolves.toBe("")
})

it("requestPasswordReset posts the address anonymously, waits up to 60 s and returns the answer", async () => {
  mocks.bgRequest.mockResolvedValue({ message: "If the email exists, a reset link has been sent" })
  await expect(
    new TldwAuthService().requestPasswordReset("alice@example.com")
  ).resolves.toBe("If the email exists, a reset link has been sent")
  expect(mocks.bgRequest).toHaveBeenCalledWith(
    expect.objectContaining({
      path: "/api/v1/auth/forgot-password",
      method: "POST",
      body: { email: "alice@example.com" },
      noAuth: true,
      timeoutMs: 60_000,
    })
  )
})

it("resetPassword posts the token and the new password anonymously", async () => {
  mocks.bgRequest.mockResolvedValue({ message: "Password has been reset successfully" })
  await expect(
    new TldwAuthService().resetPassword("tok", "N3w-Str0ng-Pass!2026")
  ).resolves.toBe("Password has been reset successfully")
  expect(mocks.bgRequest).toHaveBeenCalledWith(
    expect.objectContaining({
      path: "/api/v1/auth/reset-password",
      method: "POST",
      body: { token: "tok", new_password: "N3w-Str0ng-Pass!2026" },
      noAuth: true,
    })
  )
})

const MFA_CHALLENGE = { mfa_required: true, session_token: "challenge" }
const signInCalls: Array<[string, string, () => Promise<unknown>]> = [
  ["login", "/api/v1/auth/login", () => new TldwAuthService().login({ username: "alice", password: "fixture-password" })],
  ["the code check", "/api/v1/auth/mfa/login", async () => {
    mocks.bgRequest.mockResolvedValueOnce(MFA_CHALLENGE)
    const pending = await new TldwAuthService().login({ username: "alice", password: "fixture-password" })
    return (pending as { verify: (c: string, s: AbortSignal) => Promise<unknown> }).verify("123456", new AbortController().signal)
  }],
  ["a sign-in link", "/api/v1/auth/magic-link/verify", () => new TldwAuthService().verifyMagicLink("tok")],
  ["a password reset", "/api/v1/auth/reset-password", () => new TldwAuthService().resetPassword("tok", "N3w-Str0ng-Pass!2026")],
  ["registration", "/api/v1/auth/register", () => new TldwAuthService().register("carol", "N3w-Str0ng-Pass!2026", "carol@example.com")],
]

it.each(signInCalls)("gives %s a minute", async (_name, path, call) => {
  await call().catch(() => undefined)
  expect(mocks.bgRequest).toHaveBeenCalledWith(
    expect.objectContaining({ path: expect.stringMatching(new RegExp(path + "$")), timeoutMs: 60_000 })
  )
})

it("keeps a code check open past the generic 10 s and gives up at 60 s", async () => {
  vi.useFakeTimers()
  try {
    const { tldwRequest } = await import("@/services/tldw/request-core")
    const config = { serverUrl: "https://auth.example.test/base", authMode: "multi-user" }
    const fetchFn = ((_url: unknown, init?: RequestInit) =>
      new Promise((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")))
      })) as unknown as typeof fetch
    mocks.bgRequest
      .mockResolvedValueOnce(MFA_CHALLENGE)
      .mockImplementationOnce(async (payload: any) => {
        const result: any = await tldwRequest(payload, { getConfig: async () => config as any, fetchFn })
        if (result.ok === false) throw Object.assign(new Error(result.error), { status: result.status, code: result.code })
        return result.data
      })
    const pending: any = await new TldwAuthService().login({ username: "alice", password: "fixture-password" })
    let settled = false
    const outcome = pending.verify("123456", new AbortController().signal).catch((e: unknown) => e).finally(() => { settled = true })
    await vi.advanceTimersByTimeAsync(11_000)
    expect(settled).toBe(false)
    await vi.advanceTimersByTimeAsync(49_000)
    expect(await outcome).toMatchObject({ status: 0, code: "REQUEST_TIMEOUT" })
  } finally {
    vi.useRealTimers()
  }
})
