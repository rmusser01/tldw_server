import { describe, expect, it } from "vitest"

import {
  isRecoverableAuthConfigError,
  mapMultiUserLoginErrorMessage
} from "@/services/auth-errors"

describe("isRecoverableAuthConfigError", () => {
  it("returns true for explicit auth status codes", () => {
    expect(
      isRecoverableAuthConfigError({
        message: "Request failed",
        status: 401
      })
    ).toBe(true)

    expect(
      isRecoverableAuthConfigError({
        message: "Forbidden",
        status: "403"
      })
    ).toBe(true)
  })

  it("returns true for auth/config message patterns", () => {
    expect(
      isRecoverableAuthConfigError(
        new Error("Invalid API key (GET /api/v1/chats/)")
      )
    ).toBe(true)

    expect(
      isRecoverableAuthConfigError(
        new Error("tldw server not configured")
      )
    ).toBe(true)
  })

  it("returns false for non-auth failures", () => {
    expect(
      isRecoverableAuthConfigError(
        new Error("Internal server error (GET /api/v1/chats/)")
      )
    ).toBe(false)
  })
})

describe("mapMultiUserLoginErrorMessage", () => {
  const t = ((_k: string, fallback: string) => fallback) as never
  const locked = { status: 423, details: { detail: { code: "account_locked", message: "m" } } }

  it("maps a 423 account_locked to the locked sentence on both surfaces", () => {
    expect(mapMultiUserLoginErrorMessage(t, locked, "settings")).toBe(
      'This account is locked. Open the link in the "Your account was locked" email, or choose Magic link and send a new one.')
    expect(mapMultiUserLoginErrorMessage(t, locked, "onboarding")).toBe(
      'This account is locked. Open the link in the "Your account was locked" email, or send yourself a new magic link.')
  })

  // guard: passes before Task 1; kept because it pins the code, not the status, as what selects the locked sentence
  it("keeps a 423 without the code generic", () => {
    expect(mapMultiUserLoginErrorMessage(t, { status: 423, message: "Locked" }, "settings"))
      .toBe("Login failed. See Health & diagnostics for server details. (Locked)")
  })
})
