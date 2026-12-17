// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const serviceMock = vi.hoisted(() => ({ getConfig: vi.fn(), updateConfig: vi.fn() }))
vi.mock("@/services/tldw/config-service", () => ({ tldwConfigService: serviceMock }))
// The connection target is config only: reading the API client here would pull the whole API surface into the sign-in routes.
vi.mock("@/services/tldw/TldwApiClient", () => ({
  get tldwClient() {
    throw new Error("link-connection must read its config through tldwConfigService")
  }
}))
const hintMock = vi.hoisted(() => ({ getStoredTldwServerURL: vi.fn() }))
vi.mock("@/services/tldw-server-url", () => hintMock)

import { linkConnection } from "@web/routes/link-connection"

const ORIGINAL_MODE = process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE

describe("linkConnection", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    delete process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
    serviceMock.getConfig.mockResolvedValue(null)
    serviceMock.updateConfig.mockResolvedValue(undefined)
    hintMock.getStoredTldwServerURL.mockResolvedValue("http://127.0.0.1:8000")
  })

  afterEach(() => {
    if (ORIGINAL_MODE === undefined) delete process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
    else process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = ORIGINAL_MODE
  })

  it("leaves a browser that has a connection as it is", async () => {
    serviceMock.getConfig.mockResolvedValue({ serverUrl: "http://other:8000", authMode: "single-user" })
    await expect(linkConnection()).resolves.toBeUndefined()
    expect(serviceMock.updateConfig).not.toHaveBeenCalled()
  })

  it("connects a browser with none to the build-time address in multi-user mode", async () => {
    const target = { serverUrl: "http://127.0.0.1:8000", authMode: "multi-user" }
    await expect(linkConnection()).resolves.toEqual({ target })
    expect(serviceMock.updateConfig).toHaveBeenCalledWith(target)
  })

  it("uses the app's own origin in quickstart mode, not the hint", async () => {
    process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = "quickstart"
    await expect(linkConnection()).resolves.toEqual({
      target: { serverUrl: window.location.origin, authMode: "multi-user" }
    })
  })

  it("writes nothing when a connection appeared while the address was resolved", async () => {
    // Two tabs open mailed links at once: the other tab connected first.
    serviceMock.getConfig
      .mockResolvedValueOnce(null)
      .mockResolvedValueOnce({ serverUrl: "http://other:8000", authMode: "multi-user" })
    await expect(linkConnection()).resolves.toBeUndefined()
    expect(serviceMock.getConfig).toHaveBeenCalledTimes(2)
    expect(serviceMock.updateConfig).not.toHaveBeenCalled()
  })

  it("connects nothing when no address resolves", async () => {
    hintMock.getStoredTldwServerURL.mockResolvedValue(null)
    await expect(linkConnection()).resolves.toBeUndefined()
    expect(serviceMock.updateConfig).not.toHaveBeenCalled()
  })
})
