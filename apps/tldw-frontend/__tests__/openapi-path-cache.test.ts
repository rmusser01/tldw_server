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
    { result: "schema", response: firstSchema },
    { result: "unavailable schema", response: null }
  ])("rejects an old $result without affecting either current cache", async ({ response }) => {
    let finishFirst!: (value: typeof firstSchema | null) => void
    const fetchSchema = vi.spyOn(client, "getOpenAPISpec")
      .mockImplementationOnce(() => new Promise(resolve => { finishFirst = resolve }))
      .mockResolvedValue(secondSchema)
    const oldResolution = client.resolveApiPath("list", candidates)

    await client.updateConfig({ serverUrl: secondServer })
    expect(await client.resolveApiPath("list", candidates)).toBe("/api/second")
    finishFirst(response)
    await expect(oldResolution).rejects.toMatchObject({
      status: 412,
      details: { detail: { code: "request_config_scope_changed" } }
    })

    expect(await client.resolveApiPath("list", candidates)).toBe("/api/second")
    expect(await client.getOpenApiPathSet()).toEqual(new Set(["/api/second"]))
    expect(fetchSchema).toHaveBeenCalledTimes(2)
  })

  it("does not reuse a pending path lookup after the principal changes on the same server", async () => {
    let finishOld!: (value: typeof firstSchema) => void
    const fetchSchema = vi.spyOn(client, "getOpenAPISpec")
      .mockImplementationOnce(() => new Promise(resolve => { finishOld = resolve }))
      .mockResolvedValue(secondSchema)
    const oldResolution = client.resolveApiPath("list", candidates)
    window.dispatchEvent(new Event("tldw:auth-principal-changed"))

    expect(await client.resolveApiPath("list", candidates)).toBe("/api/second")
    finishOld(firstSchema)
    await expect(oldResolution).rejects.toMatchObject({
      status: 412,
      details: { detail: { code: "request_config_scope_changed" } }
    })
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
