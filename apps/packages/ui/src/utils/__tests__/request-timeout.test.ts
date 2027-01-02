import { describe, expect, it } from "vitest"
import { isTimeoutLikeError, resolveRequestTimeout } from "@/utils/request-timeout"

describe("request-timeout", () => {
  it("treats AbortError as timeout-like", () => {
    const err = new Error("Aborted")
    err.name = "AbortError"
    expect(isTimeoutLikeError(err)).toBe(true)
  })

  it("treats timeout wording as timeout-like", () => {
    expect(isTimeoutLikeError(new Error("Request timed out"))).toBe(true)
    expect(isTimeoutLikeError("Extension messaging timeout")).toBe(true)
  })

  it("does not classify unrelated errors as timeout-like", () => {
    expect(isTimeoutLikeError(new Error("Unauthorized"))).toBe(false)
  })
})

describe("saved character generation timeout", () => {
  const settings = { requestTimeoutMs: 10000, chatRequestTimeoutMs: "75000" }

  it.each([
    "/api/v1/chats/42/complete-v2",
    "/api/v1/chats/chat%2FA/complete-v2/",
    "https://example.org/api/v1/chats/abc/complete-v2?scope=global"
  ])("uses the configured chat deadline for %s and respects overrides", (path) => {
    expect(resolveRequestTimeout(settings, path)).toBe(75000)
    expect(resolveRequestTimeout(null, path)).toBe(120000)
    expect(resolveRequestTimeout({ requestTimeoutMs: 4000 }, path)).toBe(4000)
    expect(resolveRequestTimeout(settings, path, 1500)).toBe(1500)
  })

  it.each([
    "/api/v1/chats/42",
    "/api/v1/chats/42/roleplay/messages",
    "/api/v1/chats/42/complete-v2-other",
    "/api/v1/chats/42/complete-v2/status",
    "/api/v1/rpg/sessions/42",
    "/api/v1/rpg/sessions/42?next=/api/v1/chats/42/complete-v2"
  ])("keeps the ordinary request deadline for %s", (path) => {
    expect(resolveRequestTimeout(settings, path)).toBe(10000)
  })
})

describe("character chat generation", () => {
  const completion = "/api/v1/chats/harbor-guide/complete-v2"

  it.each([
    completion,
    "/api/v1/chats/13/complete-v2?scope_type=global",
    "http://localhost:8000/api/v1/chats/boat%2Fcrew/complete-v2/"
  ])("gives %s time to generate with a default browser profile", (path) => {
    expect(resolveRequestTimeout(null, path)).toBe(120000)
    expect(resolveRequestTimeout({ requestTimeoutMs: 10000 }, path)).toBe(120000)
  })

  it("honors a dedicated chat timeout and an explicit per-call override", () => {
    const config = { requestTimeoutMs: 10000, chatRequestTimeoutMs: "45000" }
    expect(resolveRequestTimeout(config, completion)).toBe(45000)
    expect(resolveRequestTimeout(config, completion, 2000)).toBe(2000)
    expect(resolveRequestTimeout({ requestTimeoutMs: 180000 }, completion)).toBe(180000)
  })

  it.each([
    "/api/v1/chats/13/messages",
    "/api/v1/chats/13/roleplay/messages",
    "/api/v1/chats/13/complete-v2/retry",
    "/api/v1/chats/13/complete-v20",
    "/api/v1/rpg/sessions/13",
    "/api/v1/search?q=/api/v1/chats/13/complete-v2"
  ])("keeps the ordinary deadline for %s", (path) => {
    expect(resolveRequestTimeout(null, path)).toBe(10000)
  })
})

describe("managed model startup timeout", () => {
  it.each([
    "/api/v1/llamacpp/profiles/cold/start",
    "/api/v1/llamacpp/profiles/cold/resume",
    "/api/v1/llamacpp/start-by-model",
    "/api/v1/llamacpp/start_server"
  ])("lets %s outlast cold loading while retaining explicit overrides", path => {
    expect(resolveRequestTimeout({ requestTimeoutMs: 10000 }, path)).toBe(120000)
    expect(resolveRequestTimeout({ requestTimeoutMs: "10000" }, path)).toBe(120000)
    expect(resolveRequestTimeout(null, path)).toBe(120000)
    expect(resolveRequestTimeout({ requestTimeoutMs: 10000 }, path, 2000)).toBe(2000)
  })

  it.each([
    "/api/v1/llamacpp/profiles/cold/stop",
    "/api/v1/llamacpp/profiles/cold/start-other",
    "/api/v1/llamacpp/profiles/cold/starting",
    "/api/v1/llamacpp/start_server-other"
  ])("keeps the configured short timeout for %s", path => {
    expect(resolveRequestTimeout({ requestTimeoutMs: 10000 }, path)).toBe(10000)
  })
})
