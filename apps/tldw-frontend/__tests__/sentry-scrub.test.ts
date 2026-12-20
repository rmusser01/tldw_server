import { afterEach, describe, expect, it, vi } from "vitest"

vi.mock("@sentry/nextjs", () => ({ init: vi.fn() }))

import { init } from "@sentry/nextjs"
import { scrubTokens } from "@web/lib/sentry-scrub"

afterEach(() => vi.unstubAllEnvs())

describe("scrubTokens", () => {
  it("replaces token values in every string of an event", () => {
    expect(scrubTokens({ request: { url: "https://app.example.com/auth/magic-link?token=abc.def-1", query_string: "token=q1" },
      breadcrumbs: [{ data: { to: "/auth/reset-password?token=xyz&x=1" }, level: 2 }] })).toEqual({
      request: { url: "https://app.example.com/auth/magic-link?token=[redacted]", query_string: "token=[redacted]" },
      breadcrumbs: [{ data: { to: "/auth/reset-password?token=[redacted]&x=1" }, level: 2 }] })
  })

  it("copes with circular data and leaves the input alone", () => {
    const data: Record<string, unknown> = { url: "/auth/magic-link?token=abc" }
    data.self = data
    const out = scrubTokens({ data }) as { data: Record<string, unknown> }
    expect(out.data.url).toBe("/auth/magic-link?token=[redacted]")
    expect(out.data.self).toBe(out.data)
    expect(data.url).toBe("/auth/magic-link?token=abc")
  })

  it("redacts a value stored under a token key", () => {
    expect(scrubTokens({ query: { token: "abc" }, access_token: "keep", extra: [{ token: 42 }] })).toEqual({
      query: { token: "[redacted]" }, access_token: "[redacted]", extra: [{ token: "[redacted]" }]
    })
  })

  it("redacts a token in a JSON string, in a list of pairs and in other letter cases", () => {
    expect(scrubTokens({
      body: '{"token":"abc","new_password":"x"}',
      query_string: [["token", "abc"], ["x", "1"]],
      url: "/auth/magic-link?Token=abc&TOKEN=def"
    })).toEqual({
      body: '{"token":"[redacted]","new_password":"[redacted]"}',
      query_string: [["token", "[redacted]"], ["x", "1"]],
      url: "/auth/magic-link?Token=[redacted]&TOKEN=[redacted]"
    })
    expect(scrubTokens('{"access_token":"keep","accessToken":"keep"}')).toBe(
      '{"access_token":"[redacted]","accessToken":"[redacted]"}'
    )
  })

  it("redacts credentials in URLs, headers and request bodies while preserving counters", () => {
    expect(scrubTokens({
      url: "/api/v1/sharing/public/fixture/verify?access_token=fixture",
      headers: { Authorization: "Bearer fixture", "X-API-Key": "fixture", Cookie: "fixture" },
      data: [["refreshToken", "fixture"], ["token_count", 20]],
      message: "Authorization: Bearer fixture"
    })).toEqual({
      url: "/api/v1/sharing/public/[redacted]/verify?access_token=[redacted]",
      headers: { Authorization: "[redacted]", "X-API-Key": "[redacted]", Cookie: "[redacted]" },
      data: [["refreshToken", "[redacted]"], ["token_count", 20]],
      message: "Authorization: [redacted]"
    })
  })

  it.each([
    ["client", () => import("../sentry.client.config")],
    ["server", () => import("../sentry.server.config")],
    ["edge", () => import("../sentry.edge.config")]
  ])("the %s config passes the scrub to Sentry", async (_name, load) => {
    vi.mocked(init).mockClear()
    vi.stubEnv("NEXT_PUBLIC_SENTRY_DSN", "https://k@example.com/1")
    await load()
    expect(init).toHaveBeenCalledWith(expect.objectContaining({
      beforeSend: scrubTokens, beforeSendTransaction: scrubTokens, beforeBreadcrumb: scrubTokens }))
  })
})
