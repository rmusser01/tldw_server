import { afterEach, describe, expect, it, vi } from "vitest"

import {
  buildBrowserHttpBase,
  buildBrowserWebSocketBase,
  detectBrowserNetworkingIssue,
  getQuickstartWebUiServerUrl,
  getCurrentBrowserSurface,
  isActiveCookieSessionConfig,
  isCookieSessionBrowserTransport,
  isLoopbackHost,
  resolveBrowserTransport,
  resolveWebUiQuickstartServerUrl
} from "@/services/tldw/browser-networking"

describe("browser-networking", () => {
  it("resolves same-origin http and ws bases for quickstart webui pages", () => {
    const resolved = resolveBrowserTransport({
      surface: "webui-page",
      deploymentMode: "quickstart",
      pageOrigin: "https://webui.example.test",
      apiOrigin: ""
    })

    expect(buildBrowserHttpBase(resolved)).toBe("")
    expect(buildBrowserWebSocketBase(resolved)).toBe(
      "wss://webui.example.test"
    )
  })

  it("requires an explicit absolute api origin in advanced mode", () => {
    expect(() =>
      resolveBrowserTransport({
        surface: "webui-page",
        deploymentMode: "advanced",
        pageOrigin: "http://192.168.5.184:8080",
        apiOrigin: ""
      })
    ).toThrow(/NEXT_PUBLIC_API_URL/i)

    expect(() =>
      resolveBrowserTransport({
        surface: "webui-page",
        deploymentMode: "advanced",
        pageOrigin: "http://192.168.5.184:8080",
        apiOrigin: "/api"
      })
    ).toThrow(/NEXT_PUBLIC_API_URL/i)
  })

  it("treats bracketed ipv6 loopback as loopback", () => {
    expect(isLoopbackHost("[::1]")).toBe(true)
  })

  it("flags advanced loopback mismatch for webui pages", () => {
    expect(
      detectBrowserNetworkingIssue({
        surface: "webui-page",
        deploymentMode: "advanced",
        pageOrigin: "http://192.168.5.184:8080",
        apiOrigin: "http://127.0.0.1:8000"
      })
    ).toEqual({
      kind: "loopback_api_not_browser_reachable",
      apiOrigin: "http://127.0.0.1:8000",
      pageOrigin: "http://192.168.5.184:8080"
    })
  })

  it("canonicalizes loopback quickstart hosts back to the current webui origin", () => {
    expect(
      resolveWebUiQuickstartServerUrl({
        surface: "webui-page",
        deploymentMode: "quickstart",
        pageOrigin: "http://192.168.5.184:3000",
        apiOrigin: ""
      })
    ).toBe("http://192.168.5.184:3000")
  })

  it("does not block loopback mismatch for extension or browser-app surfaces", () => {
    expect(
      detectBrowserNetworkingIssue({
        surface: "extension",
        deploymentMode: "advanced",
        pageOrigin: "chrome-extension://abcd",
        apiOrigin: "http://127.0.0.1:8000"
      })
    ).toBeUndefined()

    expect(
      detectBrowserNetworkingIssue({
        surface: "browser-app",
        deploymentMode: "advanced",
        pageOrigin: "app://tldw",
        apiOrigin: "http://127.0.0.1:8000"
      })
    ).toBeUndefined()
  })

  it("activates cookie sessions only for quickstart same-origin http pages", () => {
    const base = {
      authMode: "single-user",
      authSource: "cookie-session",
      transportKind: "same-origin",
      transportMode: "quickstart",
      pageOrigin: "https://webui.example.test"
    } as const

    expect(isCookieSessionBrowserTransport(base)).toBe(true)
    expect(
      isCookieSessionBrowserTransport({ ...base, transportMode: "advanced" })
    ).toBe(false)
    expect(
      isCookieSessionBrowserTransport({ ...base, transportMode: "hosted" })
    ).toBe(false)
    expect(
      isCookieSessionBrowserTransport({
        ...base,
        pageOrigin: "chrome-extension://extension-id"
      })
    ).toBe(false)
  })

  it("detects the running surface from the page protocol", () => {
    expect(getCurrentBrowserSurface()).toBe("webui-page")
  })

  describe("quickstart server url of the running page", () => {
    afterEach(() => {
      vi.unstubAllEnvs()
    })

    it("is the page origin in quickstart mode", () => {
      vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "quickstart")

      expect(getQuickstartWebUiServerUrl()).toBe(window.location.origin)
    })

    it("is absent outside quickstart mode, even with a misconfigured advanced deployment", () => {
      expect(getQuickstartWebUiServerUrl()).toBeNull()

      vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "advanced")
      vi.stubEnv("NEXT_PUBLIC_API_URL", "/api")

      expect(getQuickstartWebUiServerUrl()).toBeNull()
    })
  })

  it("treats a config as the active cookie session only on the quickstart origin", () => {
    const config = {
      serverUrl: "https://webui.example.test",
      authMode: "single-user",
      authSource: "cookie-session"
    } as const
    const quickstart = "https://webui.example.test"

    expect(isActiveCookieSessionConfig(config, quickstart)).toBe(true)
    expect(isActiveCookieSessionConfig({ ...config, serverUrl: "https://other.example.test" }, quickstart)).toBe(false)
    expect(isActiveCookieSessionConfig({ ...config, authSource: "manual" }, quickstart)).toBe(false)
    expect(isActiveCookieSessionConfig(null, quickstart)).toBe(false)
    expect(isActiveCookieSessionConfig(config, null)).toBe(false)
  })
})
