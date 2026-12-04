import { describe, expect, spyOn, test } from "bun:test"

const ensureExtensionRuntime = () => {
  if ((globalThis as any).chrome?.runtime?.id) return
  ;(globalThis as any).chrome = { runtime: { id: "test-runtime" } }
}

const loadClient = async () => {
  ensureExtensionRuntime()
  const mod = await import("@tldw/ui/services/tldw/TldwApiClient")
  return mod.TldwApiClient
}

type Client = InstanceType<Awaited<ReturnType<typeof loadClient>>>

const mockOpenApiPaths = (client: Client, paths: string[]) =>
  spyOn(client, "getOpenAPISpec").mockResolvedValue(
    paths.length > 0 ? { paths: Object.fromEntries(paths.map(path => [path, {}])) } : null
  )

describe("TldwApiClient.resolveApiPath", () => {
  test("prefers exact OpenAPI matches", async () => {
    const TldwApiClient = await loadClient()
    const client = new TldwApiClient()
    mockOpenApiPaths(client, ["/api/v1/prompts/"])
    const resolved = await client.resolveApiPath("prompts.list", [
      "/api/v1/prompts",
      "/api/v1/prompts/"
    ])
    expect(resolved).toBe("/api/v1/prompts/")
  })

  test("matches OpenAPI path shapes", async () => {
    const TldwApiClient = await loadClient()
    const client = new TldwApiClient()
    mockOpenApiPaths(client, ["/api/v1/characters/{character_id}"])
    const resolved = await client.resolveApiPath("characters.get", [
      "/api/v1/characters/",
      "/api/v1/characters/{id}"
    ])
    expect(resolved).toBe("/api/v1/characters/{id}")
  })

  test("falls back to the first candidate without OpenAPI paths", async () => {
    const TldwApiClient = await loadClient()
    const client = new TldwApiClient()
    mockOpenApiPaths(client, [])
    const resolved = await client.resolveApiPath("fallback", [
      "/api/v1/unknown",
      "/api/v1/unknown/"
    ])
    expect(resolved).toBe("/api/v1/unknown")
  })
})
