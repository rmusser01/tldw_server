import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import {
  accountLockedNotice,
  clearAccountLockedNotice,
  clearSessionReplacedNotice,
  clearUnlockLanding,
  getInstallIdHeaders,
  hasSessionReplacedNotice,
  isAccountLockedError,
  noteAccountLocked,
  noteSessionReplaced,
  noteUnlockLanding,
  readUnlockLanding
} from "@/services/tldw/session-identity"

describe("session identity", () => {
  beforeEach(() => {
    localStorage.clear()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })
  afterEach(() => vi.restoreAllMocks())

  it("creates one install id and reuses it", () => {
    const first = getInstallIdHeaders()["X-TLDW-Device-Id"]
    expect(first).toMatch(/^[A-Za-z0-9_-]{8,64}$/)
    expect(getInstallIdHeaders()["X-TLDW-Device-Id"]).toBe(first)
    expect(localStorage.getItem("tldw:install-id")).toBe(first)
  })

  it("omits the header when storage is unavailable", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("denied")
    })
    expect(getInstallIdHeaders()).toEqual({})
  })

  it("falls back to getRandomValues when randomUUID is missing", () => {
    vi.stubGlobal("crypto", { getRandomValues: (a: Uint8Array) => a.fill(171) })
    expect(getInstallIdHeaders()["X-TLDW-Device-Id"]).toBe("ab".repeat(16))
  })

  it("omits the header when no crypto is available", () => {
    vi.stubGlobal("crypto", undefined)
    expect(getInstallIdHeaders()).toEqual({})
  })

  it("records the notice only for a 401 session_replaced", () => {
    noteSessionReplaced({ status: 401, details: { detail: "Invalid or expired refresh token" } })
    noteSessionReplaced({ status: 500, details: { detail: { code: "session_replaced" } } })
    expect(hasSessionReplacedNotice()).toBe(false)
    noteSessionReplaced({ status: 401, details: { detail: { code: "session_replaced" } } })
    expect(hasSessionReplacedNotice()).toBe(true)
    clearSessionReplacedNotice()
    expect(hasSessionReplacedNotice()).toBe(false)
  })

  it("remembers a lock, lets mail-failed win, and clears", () => {
    noteAccountLocked()
    expect(accountLockedNotice()).toBe("locked")
    noteAccountLocked("mail-failed")
    noteAccountLocked()
    expect(accountLockedNotice()).toBe("mail-failed")
    clearAccountLockedNotice()
    expect(accountLockedNotice()).toBeNull()
  })

  it("survives storage that throws", () => {
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("blocked")
    })
    expect(() => noteAccountLocked()).not.toThrow()
  })

  it("hands the unlock landing over once and ignores anything else", () => {
    noteUnlockLanding("taken_back", 1_000)
    expect(sessionStorage.getItem("tldw:unlock-landing")).toBe('{"kind":"taken_back","at":1000}')
    expect(readUnlockLanding(1_000 + 60_000)).toBe("taken_back")
    expect(readUnlockLanding(1_000 + 5 * 60_000 + 1)).toBeNull()  // a tab restored later
    clearUnlockLanding()
    expect(readUnlockLanding(1_000)).toBeNull()
    sessionStorage.setItem("tldw:unlock-landing", '{"kind":"admin","at":1000}')
    expect(readUnlockLanding(1_000)).toBeNull()
    sessionStorage.setItem("tldw:unlock-landing", '{"kind":"unlocked"}')
    expect(readUnlockLanding(1_000)).toBeNull()
  })

  it.each([
    [{ status: 423, details: { detail: { code: "account_locked" } } }, true],
    [{ status: 423, detail: { code: "account_locked" } }, true],
    [{ status: 423, errorCode: "account_locked" }, true],
    [{ status: 401, details: { detail: { code: "account_locked" } } }, false],
    [{ status: 423, details: { detail: { code: "lock_unavailable" } } }, false],
    [new Error("Locked"), false]
  ])("isAccountLockedError(%j) is %s", (error, expected) =>
    expect(isAccountLockedError(error)).toBe(expected))
})
