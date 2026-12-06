// @vitest-environment jsdom
import { renderHook, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

const routerMock = vi.hoisted(() => ({
  isReady: false,
  query: {} as Record<string, unknown>,
  replace: vi.fn(),
  push: vi.fn()
}))
vi.mock("next/router", () => ({ useRouter: () => routerMock }))

import { useLinkToken } from "@web/routes/use-link-token"

describe("useLinkToken", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("returns the token once the router is ready and removes it from the address bar once", async () => {
    routerMock.isReady = false
    routerMock.query = { token: "t1" }
    const { result, rerender } = renderHook(() => useLinkToken("/auth/magic-link"))
    expect(result.current).toEqual({ ready: false, token: null })
    routerMock.isReady = true
    rerender()
    await waitFor(() => expect(result.current).toEqual({ ready: true, token: "t1" }))
    routerMock.query = {}  // what the replace leaves behind
    rerender()
    expect(result.current).toEqual({ ready: true, token: "t1" })
    expect(routerMock.replace).toHaveBeenCalledTimes(1)
    expect(routerMock.replace).toHaveBeenCalledWith("/auth/magic-link", undefined, { shallow: true })
  })

  it("removes a repeated token parameter from the address bar and returns no token", async () => {
    routerMock.isReady = true
    routerMock.query = { token: ["t1", "t2"] }
    const { result } = renderHook(() => useLinkToken("/auth/magic-link"))
    await waitFor(() => expect(result.current).toEqual({ ready: true, token: null }))
    expect(routerMock.replace).toHaveBeenCalledWith("/auth/magic-link", undefined, { shallow: true })
  })

  it("returns no token and leaves the address bar alone when the link has none", async () => {
    routerMock.isReady = true
    routerMock.query = {}
    const { result } = renderHook(() => useLinkToken("/auth/reset-password"))
    await waitFor(() => expect(result.current).toEqual({ ready: true, token: null }))
    expect(routerMock.replace).not.toHaveBeenCalled()
  })
})
