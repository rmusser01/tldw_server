import { beforeEach, describe, expect, it, vi } from "vitest"
import { TldwApiClient } from "@/services/tldw/TldwApiClient"

const firstServer = "https://first.example.test"
const secondServer = "https://second.example.test"
const candidates = ["/api/default", "/api/first", "/api/second"]
const firstSchema = { paths: { "/api/first": {} } }
const secondSchema = { paths: { "/api/second": {} } }

describe("OpenAPI path discovery after a connection change", () => {
  let client: TldwApiClient
  beforeEach(async () => {
    localStorage.clear()
    sessionStorage.clear()
    client = new TldwApiClient()
    await client.updateConfig({ serverUrl: firstServer, authMode: "multi-user" })
  })

  it.each([
    { result: "schema", response: firstSchema, expected: "/api/first" },
    { result: "unavailable schema", response: null, expected: "/api/default" }
  ])("keeps both current caches when an old $result arrives last", async ({ response, expected }) => {
    let finishFirst!: (value: typeof firstSchema | null) => void
    const fetchSchema = vi.spyOn(client, "getOpenAPISpec")
      .mockImplementationOnce(() => new Promise(resolve => { finishFirst = resolve }))
      .mockResolvedValue(secondSchema)
    const oldResolution = client.resolveApiPath("list", candidates)

    await client.updateConfig({ serverUrl: secondServer })
    expect(await client.resolveApiPath("list", candidates)).toBe("/api/second")
    finishFirst(response)
    expect(await oldResolution).toBe(expected)

    expect(await client.resolveApiPath("list", candidates)).toBe("/api/second")
    expect(await client.getOpenApiPathSet()).toEqual(new Set(["/api/second"]))
    expect(fetchSchema).toHaveBeenCalledTimes(2)
  })

  it("shares the current pending read when an older failure finishes first", async () => {
    let finishOld!: (value: null) => void
    let finishCurrent!: (value: typeof secondSchema) => void
    const fetchSchema = vi.spyOn(client, "getOpenAPISpec")
      .mockImplementationOnce(() => new Promise(resolve => { finishOld = resolve }))
      .mockImplementationOnce(() => new Promise(resolve => { finishCurrent = resolve }))
      .mockResolvedValue(firstSchema)
    const old = client.getOpenApiPathSet()
    await client.updateConfig({ serverUrl: secondServer })
    const current = client.getOpenApiPathSet()
    finishOld(null)
    await old
    const joined = client.getOpenApiPathSet()
    finishCurrent(secondSchema)

    const paths = new Set(["/api/second"])
    expect(await Promise.all([current, joined])).toEqual([paths, paths])
    expect(fetchSchema).toHaveBeenCalledTimes(2)
  })

  it("retries resolution of the same route after an unavailable schema", async () => {
    const fetchSchema = vi.spyOn(client, "getOpenAPISpec")
      .mockResolvedValueOnce(null)
      .mockResolvedValue(firstSchema)
    expect(await client.resolveApiPath("list", candidates)).toBe("/api/default")
    expect(await client.resolveApiPath("list", candidates)).toBe("/api/first")
    expect(fetchSchema).toHaveBeenCalledTimes(2)
  })
})
