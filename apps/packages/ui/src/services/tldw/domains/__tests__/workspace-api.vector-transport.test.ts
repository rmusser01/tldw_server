import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { workspaceApiMethods } from "../workspace-api"

const transport = vi.hoisted(() => ({ config: vi.fn(), fetch: vi.fn() }))
vi.mock("@/services/tldw/direct-browser-config", () => ({
  resolveDirectBrowserConfig: transport.config
}))

const config = { serverUrl: "https://research.example/teams/alpha/", authMode: "multi-user" as const }
const options = { requestScope: { config, userId: 7 }, signal: new AbortController().signal }
const accessToken = `fixture.${btoa(JSON.stringify({ sub: "7" }))}.signature`
const command = { action: "initial", offer_revision: "a".repeat(64) } as const
const submit = () => workspaceApiMethods.submitWorkspaceVectorCommand("ws", "src", command, "7", options)

describe("owned workspace vector deployment transport", () => {
  beforeEach(() => {
    transport.config.mockReset().mockResolvedValue({ ...config, accessToken })
    transport.fetch.mockReset().mockImplementation(async () => Response.json({}))
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "advanced")
    vi.stubGlobal("fetch", transport.fetch)
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.unstubAllEnvs()
  })

  it("keeps the opening subpath on status, submission and recovery at the fetch boundary", async () => {
    await workspaceApiMethods.getWorkspaceContext("ws", options)
    await submit()
    await workspaceApiMethods.getWorkspaceContext("ws", options)
    await workspaceApiMethods.getWorkspaceSourcesStatus("ws", options)
    await workspaceApiMethods.getWorkspaceCapabilities("ws", options)
    await workspaceApiMethods.cancelWorkspaceVectorJob(31, options)

    const base = "https://research.example/teams/alpha/api/v1/workspaces/ws"
    expect(transport.fetch.mock.calls.map(([url, init]) => [String(url), init.method])).toEqual([
      [base + "/context", "GET"],
      [base + "/sources/src/vector-index", "POST"],
      [base + "/context", "GET"],
      [base + "/sources/status", "GET"],
      [base + "/capabilities", "GET"],
      ["https://research.example/teams/alpha/api/v1/media/ingest/jobs/31", "DELETE"]
    ])
    for (const [, init] of transport.fetch.mock.calls) {
      const headers = new Headers(init.headers)
      expect(headers.get("Authorization")).toBe(`Bearer ${accessToken}`)
      expect(headers.get("X-TLDW-Expected-User-ID")).toBe("7")
    }
  })

  it.each(["quickstart", "hosted"])("keeps %s routing same-origin", async mode => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", mode)
    await workspaceApiMethods.getWorkspaceContext("ws", options)
    const prefix = mode === "hosted" ? "/api/proxy" : "/api/v1"
    expect(transport.fetch.mock.calls[0][0]).toBe(prefix + "/workspaces/ws/context")
  })

  it("does not send a refresh token to the bare origin after a scoped 401", async () => {
    transport.config.mockResolvedValue({ ...config, accessToken, refreshToken: "fixture-refresh" })
    transport.fetch
      .mockResolvedValueOnce(Response.json({}, { status: 401 }))
      .mockResolvedValueOnce(Response.json({}, { status: 503 }))
    await expect(workspaceApiMethods.getWorkspaceContext("ws", options)).rejects.toThrow()
    expect(transport.fetch.mock.calls[1][0]).toBe("https://research.example/teams/alpha/api/v1/auth/refresh")
  })

  it("rejects another deployment with the same origin and principal before sending", async () => {
    transport.config.mockResolvedValue({ ...config, serverUrl: "https://research.example/teams/beta/", accessToken })
    await expect(submit()).rejects.toMatchObject({ status: 412 })
    await expect(workspaceApiMethods.getWorkspaceContext("ws", options)).rejects.toMatchObject({ status: 412 })
    expect(transport.fetch).not.toHaveBeenCalled()
  })
})
