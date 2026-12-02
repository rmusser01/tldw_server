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

  it("does not touch access_token or similar names", () => {
    expect(scrubTokens("access_token=keep")).toBe("access_token=keep")
  })

  it("the client config passes the scrub to Sentry", async () => {
    vi.stubEnv("NEXT_PUBLIC_SENTRY_DSN", "https://k@example.com/1")
    await import("../sentry.client.config")
    expect(init).toHaveBeenCalledWith(expect.objectContaining({
      beforeSend: scrubTokens, beforeSendTransaction: scrubTokens, beforeBreadcrumb: scrubTokens }))
  })
})
