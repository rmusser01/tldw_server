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
