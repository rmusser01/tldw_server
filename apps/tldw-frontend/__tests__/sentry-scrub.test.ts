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

  it("redacts credential fields in objects and pairs regardless of spelling", () => {
    expect(scrubTokens({
      query: { token: "synthetic-link", token_count: 4 },
      New_Password: "synthetic-password",
      extra: [{ accessToken: "synthetic-access", refresh_token: "synthetic-refresh" }],
      pairs: [["mfa_token", 123456], ["current_password", "synthetic-current"], ["purpose", "sign-in"]]
    })).toEqual({
      query: { token: "[redacted]", token_count: 4 },
      New_Password: "[redacted]",
      extra: [{ accessToken: "[redacted]", refresh_token: "[redacted]" }],
      pairs: [["mfa_token", "[redacted]"], ["current_password", "[redacted]"], ["purpose", "sign-in"]]
    })
  })

  it("redacts sensitive JSON fields, query pairs and mixed-case link parameters", () => {
    expect(scrubTokens({
      body: '{"token":"synthetic-link","new_password":"synthetic-password"}',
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

  it("redacts credential fields within nested serialized JSON", () => {
    const body = JSON.stringify({ details: JSON.stringify([
      { access_token: "synthetic-access", note: "Check the token: pending" }
    ]) })
    expect(scrubTokens(body)).toBe(JSON.stringify({ details: JSON.stringify([
      { access_token: "[redacted]", note: "Check the token: [redacted]" }
    ]) }))
  })

  it("redacts standard form data, including percent-encoded field names and nested JSON", () => {
    const form = new URLSearchParams({
      new_password: "synthetic password with spaces",
      data: JSON.stringify({ session_token: "synthetic-session", status: "expected result" }),
      note: "example note"
    })
    const scrubbed = new URLSearchParams(scrubTokens(`%74oken=synthetic-link&${form}`))
    expect(Object.fromEntries(scrubbed)).toEqual({
      token: "[redacted]",
      new_password: "[redacted]",
      data: '{"session_token":"[redacted]","status":"expected result"}',
      note: "example note"
    })
  })

  it("redacts a percent-encoded form pair as a whole", () => {
    const pair = encodeURIComponent("token=synthetic-link")
    expect(decodeURIComponent(scrubTokens(pair))).toBe("token=[redacted]")
  })

  it("keeps ordinary diagnostics and fields with similar names", () => {
    for (const note of ["Check the token", "access_token_type=Bearer", ' "Check the token" ', "token_count: 4"]) {
      expect(scrubTokens(note)).toBe(note)
    }
  })

  it("keeps credential assignments redacted in formatted diagnostic messages", () => {
    expect(scrubTokens("Form submitted with token=synthetic-link and method=POST"))
      .toBe("Form submitted with token=[redacted] and method=POST")
    expect(scrubTokens('Refresh details {"refresh_token":"synthetic-refresh","stage":"fixture"}'))
      .toBe('Refresh details {"refresh_token":"[redacted]","stage":"fixture"}')
  })

  it("omits diagnostics beyond the supported nesting depth", () => {
    let details: unknown = { token: "synthetic-link" }
    for (let depth = 0; depth < 64; depth++) details = { details }

    const scrubbed = scrubTokens(JSON.stringify(details))
    expect(scrubbed).not.toContain('"token"')
  })

  it("omits an oversized serialized diagnostic", () => {
    const body = JSON.stringify({ token: "synthetic-link", details: "x".repeat(100_000) })
    expect(scrubTokens(body).length).toBe("[redacted]".length)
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

  it("redacts text written as `name: value`, since headers use that form", () => {
    expect(scrubTokens("Check the token: pending")).toBe("Check the token: [redacted]")
    expect(scrubTokens(' "Check the token: pending" ')).toBe('"Check the token: [redacted]"')
  })

  it("leaves no secret in any credential spelling, quoting or container", () => {
    const names = ["token", "access_token", "refresh-token", "idToken", "mfa_token", "session_token", "password",
      "new_password", "oldPassword", "current_password", "api_key", "X-API-Key", "api_bearer", "Authorization",
      "Cookie", "Set-Cookie", "x-csrf-token"]
    for (const name of names) {
      for (const text of [
        `${name}=s3cret`, `${name}: s3cret`, `${name}=Bearer s3cret`, `sent ${name}="a s3cret"`, `sent ${name}='a s3cret'`,
        `sent {"${name}":"s3cret`, `/page?x=1&${name}=s3cret#end`, `x=1&${name}=s3cret`,
        `next=${encodeURIComponent(`/login?${name}=s3cret`)}`, encodeURIComponent(`${name}=s3cret`),
        JSON.stringify({ body: JSON.stringify({ [name]: "s3cret" }) })
      ]) {
        expect(scrubTokens(text), text).not.toContain("s3cret")
      }
      expect(JSON.stringify(scrubTokens([{ [name]: "s3cret" }, [name, "s3cret"]])), name).not.toContain("s3cret")
    }
    for (const path of ["/knowledge/shared/", "/api/v1/sharing/public/", "/api/v1/chats/shared/conversations/",
      "/api/v1/audio-studio/media-tickets/", "/api/v1/websub/callback/7/"]) {
      for (const text of [`${path}s3cret?x=1`, `next=${encodeURIComponent(`${path}s3cret`)}`, JSON.stringify({ url: `${path}s3cret` })]) {
        expect(scrubTokens(text), text).not.toContain("s3cret")
      }
    }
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
