import { describe, expect, it, vi } from "vitest"
import { tldwRequest } from "@/services/tldw/request-core"

const jsonResponse = (data: unknown, status = 200): Response =>
  new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json" }
  })

const signedIn = {
  serverUrl: "http://127.0.0.1:8000",
  authMode: "multi-user",
  accessToken: "a",
  refreshToken: "r"
}
const lockedBody = { detail: { code: "account_locked", message: "m" } }

describe("tldwRequest account_locked", () => {
  it("tells the runtime once and does not refresh or retry a 423 account_locked", async () => {
    const onAccountLocked = vi.fn(async () => {})
    const refreshAuth = vi.fn(async () => {})
    const fetchFn = vi.fn(async () => jsonResponse(lockedBody, 423))
    const res = await tldwRequest(
      { path: "/api/v1/notes/", method: "GET" },
      { getConfig: async () => signedIn, fetchFn, refreshAuth, onAccountLocked }
    )
    expect(res).toMatchObject({ ok: false, status: 423 })
    expect(onAccountLocked).toHaveBeenCalledTimes(1)
    expect(refreshAuth).not.toHaveBeenCalled()
    expect(fetchFn).toHaveBeenCalledTimes(1)
  })

  // guards: pass before Task 1 (nothing calls onAccountLocked yet); kept because they pin the trigger to the code
  // (not the status), and keep noAuth sign-in requests and single-user connections out of it
  it.each([
    ["another 423 code", 423, { detail: { code: "lock_unavailable" } }, signedIn, {}],
    ["a 401", 401, lockedBody, { ...signedIn, refreshToken: undefined }, {}],
    ["a noAuth sign-in request", 423, lockedBody, signedIn, { noAuth: true }],
    ["a single-user connection", 423, lockedBody, { serverUrl: signedIn.serverUrl, authMode: "single-user", apiKey: "k" }, {}]
  ])("does not tell the runtime for %s", async (_name, status, body, config, extra) => {
    const onAccountLocked = vi.fn(async () => {})
    await tldwRequest(
      { path: "/api/v1/notes/", method: "GET", ...extra },
      { getConfig: async () => config, fetchFn: vi.fn(async () => jsonResponse(body, status)), onAccountLocked }
    )
    expect(onAccountLocked).not.toHaveBeenCalled()
  })

  // guard: hosted mode signs out through its own session cookie flow, not through the runtime
  it("does not tell the runtime in hosted mode", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "hosted")
    try {
      const onAccountLocked = vi.fn(async () => {})
      const fetchFn = vi.fn(async () => jsonResponse(lockedBody, 423))
      const res = await tldwRequest(
        { path: "/api/v1/notes/", method: "GET" },
        { getConfig: async () => signedIn, fetchFn, onAccountLocked }
      )
      expect(res).toMatchObject({ ok: false, status: 423 })
      expect(fetchFn).toHaveBeenCalledTimes(1)
      expect(onAccountLocked).not.toHaveBeenCalled()
    } finally {
      vi.unstubAllEnvs()
    }
  })
})
