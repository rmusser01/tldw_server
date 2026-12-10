import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  bgRequest: vi.fn(),
  bgUpload: vi.fn()
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => mocks.bgRequest(...args),
  bgUpload: (...args: unknown[]) => mocks.bgUpload(...args),
  bgStream: vi.fn()
}))

vi.mock("@/utils/safe-storage", () => ({
  createSafeStorage: () => ({
    get: vi.fn(async () => null),
    set: vi.fn(async () => undefined),
    remove: vi.fn(async () => undefined)
  }),
  safeStorageSerde: {
    serialize: (value: unknown) => value,
    deserialize: (value: unknown) => value
  }
}))

import { TldwApiClient } from "@/services/tldw/TldwApiClient"

describe("TldwApiClient chat trash operations", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("soft deletes chat by default", async () => {
    mocks.bgRequest.mockResolvedValue(undefined)

    const client = new TldwApiClient()
    await client.deleteChat("abc")

    const call = mocks.bgRequest.mock.calls.at(-1)?.[0] as {
      path?: string
      method?: string
    }
    expect(call.path).toBe("/api/v1/chats/abc?scope_type=global")
    expect(call.method).toBe("DELETE")
  })

  it("fetches the latest chat version and retries delete once after conflict", async () => {
    mocks.bgRequest.mockImplementation(
      async (request: { path?: string; method?: string }) => {
        if (
          request.path === "/api/v1/chats/abc?scope_type=global&expected_version=4" &&
          request.method === "DELETE"
        ) {
          throw Object.assign(new Error("Version conflict"), { status: 409 })
        }
        if (request.path === "/api/v1/chats/abc?scope_type=global" && request.method === "GET") {
          return {
            id: "abc",
            title: "Recovered",
            created_at: "2026-02-18T00:00:00Z",
            updated_at: "2026-02-18T00:01:00Z",
            version: 7
          }
        }
        if (
          request.path === "/api/v1/chats/abc?scope_type=global&expected_version=7" &&
          request.method === "DELETE"
        ) {
          return undefined
        }
        throw new Error(`Unexpected request: ${request.method} ${request.path}`)
      }
    )

    const client = new TldwApiClient()
    await client.deleteChat("abc", { expectedVersion: 4 })

    const calls = mocks.bgRequest.mock.calls.map(([request]) => request as {
      path?: string
      method?: string
    })
    expect(calls).toEqual([
      expect.objectContaining({
        path: "/api/v1/chats/abc?scope_type=global&expected_version=4",
        method: "DELETE"
      }),
      expect.objectContaining({
        path: "/api/v1/chats/abc?scope_type=global",
        method: "GET"
      }),
      expect.objectContaining({
        path: "/api/v1/chats/abc?scope_type=global&expected_version=7",
        method: "DELETE"
      })
    ])
  })

  it("passes expected_version and hard_delete for permanent delete", async () => {
    mocks.bgRequest.mockResolvedValue(undefined)

    const client = new TldwApiClient()
    await client.deleteChat("abc", {
      expectedVersion: 4,
      hardDelete: true
    })

    const call = mocks.bgRequest.mock.calls.at(-1)?.[0] as {
      path?: string
      method?: string
    }
    expect(call.path).toBe("/api/v1/chats/abc?scope_type=global&expected_version=4&hard_delete=true")
    expect(call.method).toBe("DELETE")
  })

  it("passes the incarnation from a Trash list row to permanent delete", async () => {
    const incarnation = "e2e329b43701442b9c0ff5bc393e4631"
    mocks.bgRequest.mockResolvedValueOnce({
      chats: [{
        id: "abc",
        title: "Trashed chat",
        version: 4,
        source_incarnation_id: incarnation,
      }],
      total: 1,
    }).mockResolvedValueOnce(undefined)

    const client = new TldwApiClient()
    const { chats: [chat] } = await client.listChatsWithMeta({ deleted_only: true })
    await client.deleteChat(chat.id, {
      expectedVersion: chat.version ?? undefined,
      expectedIncarnationId: chat.source_incarnation_id,
      hardDelete: true,
    })

    const call = mocks.bgRequest.mock.lastCall?.[0]
    expect(call?.method).toBe("DELETE")
    const params = new URL(call?.path || "", "https://example.test").searchParams
    expect(params.get("expected_incarnation_id")).toBe(incarnation)
  })

  it("surfaces a permanent delete conflict without refreshing or retrying", async () => {
    const conflict = Object.assign(new Error("Chat changed"), { status: 409 })
    mocks.bgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      if (request.method === "GET") {
        return {
          id: "abc",
          title: "Replacement",
          created_at: "2026-02-18T00:00:00Z",
          updated_at: "2026-02-18T00:01:00Z",
          version: 7
        }
      }
      if (request.path?.includes("expected_version=4")) throw conflict
      return undefined
    })

    const client = new TldwApiClient()
    await expect(client.deleteChat("abc", { expectedVersion: 4, hardDelete: true })).rejects.toBe(conflict)
    expect(mocks.bgRequest).toHaveBeenCalledTimes(1)
  })

  it("restores a chat from trash", async () => {
    mocks.bgRequest.mockResolvedValue({
      id: "abc",
      title: "Restored",
      created_at: "2026-02-18T00:00:00Z",
      updated_at: "2026-02-18T00:01:00Z",
      version: 5
    })

    const client = new TldwApiClient()
    const result = await client.restoreChat("abc", { expectedVersion: 4 })

    const call = mocks.bgRequest.mock.calls.at(-1)?.[0] as {
      path?: string
      method?: string
    }
    expect(call.path).toBe("/api/v1/chats/abc/restore?scope_type=global&expected_version=4")
    expect(call.method).toBe("POST")
    expect(result.id).toBe("abc")
    expect(result.version).toBe(5)
  })

  it("fetches the current version before restore when expectedVersion is omitted", async () => {
    mocks.bgRequest.mockImplementation(
      async (request: { path?: string; method?: string }) => {
        if (request.path === "/api/v1/chats/abc?scope_type=global" && request.method === "GET") {
          return {
            id: "abc",
            title: "Trashed",
            created_at: "2026-02-18T00:00:00Z",
            updated_at: "2026-02-18T00:01:00Z",
            version: 4
          }
        }
        if (
          request.path === "/api/v1/chats/abc/restore?scope_type=global&expected_version=4" &&
          request.method === "POST"
        ) {
          return {
            id: "abc",
            title: "Restored",
            created_at: "2026-02-18T00:00:00Z",
            updated_at: "2026-02-18T00:02:00Z",
            version: 5
          }
        }
        throw new Error(`Unexpected request: ${request.method} ${request.path}`)
      }
    )

    const client = new TldwApiClient()
    const result = await client.restoreChat("abc")

    const calls = mocks.bgRequest.mock.calls.map(([request]) => request as {
      path?: string
      method?: string
    })
    expect(calls).toEqual([
      expect.objectContaining({
        path: "/api/v1/chats/abc?scope_type=global",
        method: "GET"
      }),
      expect.objectContaining({
        path: "/api/v1/chats/abc/restore?scope_type=global&expected_version=4",
        method: "POST"
      })
    ])
    expect(result.version).toBe(5)
  })
})


it("keeps restore version-conflict recovery bound to its captured account and signal", async () => {
  mocks.bgRequest.mockReset()
  const requestScope={userId:"A",config:{serverUrl:"https://account-a.test",authMode:"multi-user" as const,accessToken:"test-token"}}
  const signal=new AbortController().signal
  mocks.bgRequest.mockImplementation(async (request:{path:string;method:string})=> {
    if(request.method==="POST" && request.path.includes("expected_version=4")) throw Object.assign(new Error("Version conflict"),{status:409})
    return {id:"abc",version:7,title:"Restored"}
  })
  const client=new TldwApiClient()
  await client.restoreChat("abc",{expectedVersion:4,scope:{type:"global"},requestScope,signal})
  expect(mocks.bgRequest).toHaveBeenCalledTimes(3)
  for(const [request] of mocks.bgRequest.mock.calls) {
    expect(request).toEqual(expect.objectContaining({servicePromptConfig:expect.objectContaining({serverUrl:"https://account-a.test"}),abortSignal:signal}))
  }
})
