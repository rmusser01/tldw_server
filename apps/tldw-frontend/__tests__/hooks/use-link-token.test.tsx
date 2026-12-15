// @vitest-environment jsdom
import { act, renderHook, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const routerMock = vi.hoisted(() => ({
  isReady: false,
  query: {} as Record<string, unknown>,
  replace: vi.fn(),
  push: vi.fn()
}))
vi.mock("next/router", () => ({ useRouter: () => routerMock }))

import { useLinkToken } from "@web/routes/use-link-token"

const initialHref = window.location.href
const initialHistoryState = window.history.state

describe("useLinkToken", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    routerMock.replace.mockReset().mockResolvedValue(true)
  })

  afterEach(() => {
    window.history.replaceState(initialHistoryState, "", initialHref)
  })

  it("returns the token once the router is ready and removes it from the address bar once", async () => {
    routerMock.isReady = false
    routerMock.query = { token: "t1" }
    const { result, rerender } = renderHook(() => useLinkToken("/auth/magic-link"))
    expect(result.current).toEqual({ ready: false, token: null, revision: 0 })
    routerMock.isReady = true
    rerender()
    await waitFor(() => expect(result.current).toEqual({ ready: true, token: "t1", revision: 1 }))
    routerMock.query = {}  // what the replace leaves behind
    rerender()
    expect(result.current).toEqual({ ready: true, token: "t1", revision: 1 })
    expect(routerMock.replace).toHaveBeenCalledTimes(1)
    expect(routerMock.replace).toHaveBeenCalledWith("/auth/magic-link", undefined, { shallow: true })
  })

  it("removes a repeated token parameter from the address bar and returns no token", async () => {
    routerMock.isReady = true
    routerMock.query = { token: ["t1", "t2"] }
    const { result } = renderHook(() => useLinkToken("/auth/magic-link"))
    await waitFor(() => expect(result.current).toEqual({ ready: true, token: null, revision: 0 }))
    expect(routerMock.replace).toHaveBeenCalledWith("/auth/magic-link", undefined, { shallow: true })
  })

  it("returns no token and leaves the address bar alone when the link has none", async () => {
    routerMock.isReady = true
    routerMock.query = {}
    const { result } = renderHook(() => useLinkToken("/auth/reset-password"))
    await waitFor(() => expect(result.current).toEqual({ ready: true, token: null, revision: 0 }))
    expect(routerMock.replace).not.toHaveBeenCalled()
  })

  it("takes a new token when the same route receives another emailed link", async () => {
    routerMock.isReady = true
    routerMock.query = { token: "t1" }
    const { result, rerender } = renderHook(() => useLinkToken("/auth/magic-link"))
    await waitFor(() => expect(result.current.token).toBe("t1"))
    routerMock.query = {}
    rerender()
    expect(result.current).toEqual({ ready: true, token: "t1", revision: 1 })
    routerMock.query = { token: "t2" }
    rerender()
    await waitFor(() => expect(result.current).toEqual({ ready: true, token: "t2", revision: 2 }))
    expect(routerMock.replace).toHaveBeenCalledTimes(2)
  })

  it.each(["rejects", "is cancelled"])("cleans the address bar when shallow navigation %s", async (outcome) => {
    routerMock.isReady = true
    routerMock.query = { token: "t1", view: "security" }
    const path = "/auth/reset-password?token=t1&view=security"
    window.history.replaceState({ __N: true, url: path, as: `${path}#form`, key: "entry" }, "", `${path}#form`)
    if (outcome === "rejects") {
      routerMock.replace.mockRejectedValueOnce(new Error("navigation failed"))
    } else {
      routerMock.replace.mockResolvedValueOnce(false)
    }
    const { result } = renderHook(() => useLinkToken("/auth/reset-password"))
    await waitFor(() => expect(window.location.search).toBe("?view=security"))
    expect(window.location.hash).toBe("#form")
    expect(window.history.state).toMatchObject({
      url: "/auth/reset-password?view=security",
      as: "/auth/reset-password?view=security#form",
      key: "entry"
    })
    expect(result.current.token).toBe("t1")
  })

  it("leaves a newer address alone when a previous shallow cleanup rejects", async () => {
    routerMock.isReady = true
    routerMock.query = { token: "t1" }
    window.history.replaceState(null, "", "/auth/magic-link?token=t1")
    let rejectCleanup!: (reason: Error) => void
    routerMock.replace.mockReturnValueOnce(new Promise((_resolve, reject) => {
      rejectCleanup = reject
    }))
    const { result } = renderHook(() => useLinkToken("/auth/magic-link"))
    await waitFor(() => expect(result.current.token).toBe("t1"))
    window.history.replaceState(null, "", "/auth/magic-link?token=t2")
    await act(async () => rejectCleanup(new Error("previous navigation failed")))
    expect(window.location.search).toBe("?token=t2")
  })
})
