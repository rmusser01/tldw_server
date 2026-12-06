import { beforeEach, describe, expect, it, vi } from "vitest"

import {
  clearCapabilityProbeCacheForTests,
  getServerPathMethods,
  serverSupportsPath
} from "@/services/tldw/capability-probe"

const fetchMock = vi.fn()
vi.stubGlobal("fetch", fetchMock)

const SERVER_URL = "http://127.0.0.1:8000"

const okSpec = (paths: Record<string, unknown>) => ({
  ok: true,
  json: async () => ({ paths })
})

describe("serverSupportsPath", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    clearCapabilityProbeCacheForTests()
  })

  it("test_fetches_spec_once_for_many_paths", async () => {
    fetchMock.mockResolvedValue(
      okSpec({
        "/api/v1/admin/billing/overview": {},
        "/api/v1/admin/rate-limits": {}
      })
    )

    await expect(
      serverSupportsPath(SERVER_URL, "/api/v1/admin/billing/overview")
    ).resolves.toBe(true)
    await expect(
      serverSupportsPath(SERVER_URL, "/api/v1/admin/rate-limits")
    ).resolves.toBe(true)

    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock).toHaveBeenCalledWith(`${SERVER_URL}/openapi.json`)
  })

  it("shares operation discovery across all pages and reads the new server after a switch", async () => {
    const billing = "/api/v1/admin/billing/overview"
    const limits = "/api/v1/admin/rate-limits"
    const integrations = "/api/v1/integrations/personal"
    const results = "/api/v1/scheduled-tasks/results"
    fetchMock.mockResolvedValueOnce(okSpec({
      [billing]: {}, [limits]: {}, [integrations]: {},
      [results]: { GET: { summary: "Results" }, parameters: [] }
    })).mockResolvedValueOnce(okSpec({ [limits]: {} }))

    const [hasBilling, hasLimits, hasIntegrations, methods] = await Promise.all([
      serverSupportsPath(SERVER_URL, billing),
      serverSupportsPath(SERVER_URL, limits),
      serverSupportsPath(SERVER_URL, integrations),
      getServerPathMethods(`${SERVER_URL}/`)
    ])
    expect([hasBilling, hasLimits, hasIntegrations]).toEqual([true, true, true])
    expect(methods?.[results]).toEqual(["get"])
    expect(fetchMock).toHaveBeenCalledTimes(1)

    await expect(serverSupportsPath("https://second.example.test", billing)).resolves.toBe(false)
    expect(fetchMock).toHaveBeenLastCalledWith("https://second.example.test/openapi.json")
    expect(fetchMock).toHaveBeenCalledTimes(2)
  })

  it("test_failure_is_cached_short_term", async () => {
    fetchMock.mockRejectedValue(new Error("network down"))

    // A failed probe is UNKNOWN (null), not "absent": the caller decides how
    // to proceed; only a fetched spec may answer false.
    await expect(
      serverSupportsPath(SERVER_URL, "/api/v1/admin/billing/overview")
    ).resolves.toBeNull()
    // Second call inside the failure TTL answers null without refetching.
    await expect(
      serverSupportsPath(SERVER_URL, "/api/v1/admin/billing/overview")
    ).resolves.toBeNull()

    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it("test_concurrent_calls_share_inflight_request", async () => {
    let resolveFetch!: (value: unknown) => void
    fetchMock.mockImplementation(
      () => new Promise((resolve) => { resolveFetch = resolve })
    )

    const first = serverSupportsPath(SERVER_URL, "/api/v1/a")
    const second = serverSupportsPath(SERVER_URL, "/api/v1/b")

    // Both calls must consume the same in-flight spec: one fetch, one answer
    // set shared by both paths.
    resolveFetch(okSpec({ "/api/v1/a": {} }))

    await expect(first).resolves.toBe(true)
    await expect(second).resolves.toBe(false)

    expect(fetchMock).toHaveBeenCalledTimes(1)
  })
})
