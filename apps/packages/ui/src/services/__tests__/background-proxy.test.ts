import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { deriveSingleUserApiKeyCredentialScope } from "@/services/chat-surface-scope"

const mocks = vi.hoisted(() => ({
  runtimeId: "test-extension" as string | null,
  sendMessage: vi.fn(),
  connect: vi.fn(),
  tldwRequest: vi.fn(),
  getRuntimeSingleUserApiKeyOverride: vi.fn(),
  storageGet: vi.fn(async (_key?: string) => null),
  sessionStorageGet: vi.fn(async (_key?: string) => null),
  storageSet: vi.fn(async (..._args: any[]) => undefined),
  storageRemove: vi.fn(async (..._args: any[]) => undefined)
}))

vi.mock("wxt/browser", () => ({
  browser: {
    runtime: {
      get id() {
        return mocks.runtimeId
      },
      sendMessage: (...args: unknown[]) =>
        (mocks.sendMessage as (...args: unknown[]) => unknown)(...args),
      connect: (...args: unknown[]) =>
        (mocks.connect as (...args: unknown[]) => unknown)(...args)
    }
  }
}))

vi.mock("@/services/tldw/request-core", async () => {
  const actual = await vi.importActual<typeof import("@/services/tldw/request-core")>(
    "@/services/tldw/request-core"
  )
  return {
    ...actual,
    tldwRequest: (...args: unknown[]) =>
      (mocks.tldwRequest as (...args: unknown[]) => unknown)(...args)
  }
})

vi.mock("@/utils/safe-storage", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/utils/safe-storage")>(),
  createSafeStorage: (options?: { area?: string }) => ({
    get: async (...args: unknown[]) =>
      await (options?.area === "session"
        ? (mocks.sessionStorageGet as (...args: unknown[]) => unknown)(...args)
        : (mocks.storageGet as (...args: unknown[]) => unknown)(...args)),
    set: (...args: unknown[]) =>
      (mocks.storageSet as (...args: unknown[]) => unknown)(...args),
    remove: (...args: unknown[]) =>
      (mocks.storageRemove as (...args: unknown[]) => unknown)(...args)
  })
}))

vi.mock("@/services/tldw/runtime-auth-override", () => ({
  getRuntimeSingleUserApiKeyOverride: (...args: unknown[]) =>
    (mocks.getRuntimeSingleUserApiKeyOverride as (...args: unknown[]) => unknown)(...args),
  isCookieSessionConfigInvalidated: () => false
}))

const importProxy = async () => import("@/services/background-proxy")

// Credentials and their original principal are declared at the storage boundary;
// a captured target alone does not stand in for a current connection.
const declareManualScope = (serverUrl: string, userId: string | number) => {
  const config = {
    serverUrl,
    authMode: "multi-user" as const,
    authSource: "manual" as const,
    accessToken: `header.${btoa(JSON.stringify({ sub: String(userId) }))}.signature`,
    refreshToken: `fixture-refresh-${userId}`
  }
  mocks.storageGet.mockImplementation(async (key?: string) =>
    key === "tldwConfig" ? config : null
  )
  return {
    serverUrl: config.serverUrl,
    authMode: config.authMode,
    authSource: config.authSource,
    expectedUserId: userId
  }
}

const useActualRequestCore = async () => {
  const actual = await vi.importActual<typeof import("@/services/tldw/request-core")>(
    "@/services/tldw/request-core"
  )
  mocks.tldwRequest.mockImplementation(actual.tldwRequest)
}

describe("background proxy fallback safety", () => {
  beforeEach(() => {
    vi.resetModules()
    vi.useRealTimers()
    mocks.runtimeId = "test-extension"
    mocks.sendMessage.mockReset()
    mocks.connect.mockReset()
    mocks.tldwRequest.mockReset()
    mocks.getRuntimeSingleUserApiKeyOverride.mockReset()
    mocks.storageGet.mockReset()
    mocks.sessionStorageGet.mockReset()
    mocks.storageSet.mockReset()
    mocks.storageRemove.mockReset()
    mocks.getRuntimeSingleUserApiKeyOverride.mockReturnValue(null)
    mocks.storageGet.mockResolvedValue(null)
    mocks.sessionStorageGet.mockResolvedValue(null)
    mocks.storageSet.mockResolvedValue(undefined)
    mocks.storageRemove.mockResolvedValue(undefined)
  })

  it("keeps provider-status singleflight isolated across a single-user credential change", async () => {
    mocks.runtimeId = null
    let config = { serverUrl: "https://server.test", authMode: "single-user", credentialSource: "manual", apiKeyPersistence: "device", apiKeyServerOrigin: "https://server.test", apiKey: "synthetic-key-a" }
    mocks.storageGet.mockImplementation(async key => key === "tldwConfig" ? config : null)
    const actual = await vi.importActual<typeof import("@/services/tldw/request-core")>("@/services/tldw/request-core")
    mocks.tldwRequest.mockImplementation(actual.tldwRequest)
    let resolveOld!: (response: Response) => void
    const valueA = { providers: [{ name: "authority-a" }], any_configured: true }
    const valueB = { providers: [{ name: "authority-b" }], any_configured: true }
    const fetchMock = vi.fn<typeof fetch>()
      .mockImplementationOnce(() => new Promise(resolve => { resolveOld = resolve }))
      .mockResolvedValue(new Response(JSON.stringify(valueB), { headers: { "content-type": "application/json" } }))
    vi.stubGlobal("fetch", fetchMock)
    try {
      const { TldwApiClient } = await import("@/services/tldw/TldwApiClient")
      const client = new TldwApiClient()
      const old = client.getProvidersStatus().catch(error => error)
      await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1))
      config = { ...config, apiKey: "synthetic-key-b" }
      window.dispatchEvent(new Event("tldw:auth-credentials-changed"))
      const current = client.getProvidersStatus().catch(error => error)
      // Wait until the second request has read the new credential, even if transport coalesces it.
      await vi.waitFor(() => expect(mocks.storageGet.mock.calls.filter(([key]) => key === "tldwConfig").length).toBeGreaterThanOrEqual(2))
      resolveOld(new Response(JSON.stringify(valueA), { headers: { "content-type": "application/json" } }))
      expect(await old).toMatchObject({ status: 412 })
      expect(await current).toEqual(valueB)
      expect(fetchMock).toHaveBeenCalledTimes(2)
      expect(new Headers(fetchMock.mock.calls[1][1]?.headers).get("X-API-KEY")).toBe("synthetic-key-b")
      expect(await client.getProvidersStatus()).toEqual(valueB)
      expect(fetchMock).toHaveBeenCalledTimes(2)
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it.each(["direct", "extension"])(
    "reads the captured deployed contract through the actual %s bridge",
    async (transport) => {
      mocks.runtimeId = transport === "extension" ? "test-extension" : null
      const config = {
        serverUrl: "https://original.test",
        authMode: "single-user" as const,
        authSource: "manual" as const,
        credentialSource: "manual" as const,
        apiKeyPersistence: "device" as const,
        apiKeyServerOrigin: "https://original.test",
        apiKey: "original-fixture-key"
      }
      const servicePromptConfig = {
        ...config,
        expectedSingleUserApiKeyScope: deriveSingleUserApiKeyCredentialScope(
          config.authMode,
          config.apiKey
        )
      }
      mocks.storageGet.mockImplementation(async (key?: string) =>
        key === "tldwConfig" ? (config as never) : null
      )
      const spec = { openapi: "3.1.0", paths: {} }
      mocks.sendMessage.mockResolvedValue({ ok: true, status: 200, data: spec })
      mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: spec })
      const { bgRequest } = await importProxy()
      const signal = new AbortController().signal
      expect(
        await bgRequest<unknown>({
          path: "/openapi.json",
          method: "GET",
          servicePromptConfig,
          abortSignal: signal
        })
      ).toEqual(spec)
      if (transport === "extension") {
        expect(mocks.sendMessage).toHaveBeenCalledWith(
          expect.objectContaining({
            payload: expect.objectContaining({
              path: "/openapi.json",
              method: "GET",
              servicePromptConfig
            })
          })
        )
        expect(mocks.tldwRequest).not.toHaveBeenCalled()
      } else {
        const [payload, runtime] = mocks.tldwRequest.mock.calls[0]
        expect(payload).toMatchObject({
          path: "/openapi.json",
          method: "GET",
          abortSignal: signal
        })
        expect(await runtime.getConfig()).toMatchObject(config)
        expect(mocks.sendMessage).not.toHaveBeenCalled()
      }
    }
  )

  it("keeps a size-limited preview failure from marking the backend unreachable", async () => {
    mocks.tldwRequest.mockResolvedValue({ ok: false, status: 0, code: "RESPONSE_TOO_LARGE", error: "Response exceeds the size limit." })
    const offline = vi.fn()
    window.addEventListener("tldw:backend-unreachable", offline)
    try {
      const { bgRequest } = await importProxy()
      await expect(bgRequest({ path: "/api/v1/media/1/file", responseType: "arrayBuffer", maxResponseBytes: 64 * 1024 * 1024 })).rejects.toMatchObject({ code: "RESPONSE_TOO_LARGE" })
      expect(offline).not.toHaveBeenCalled()
    } finally {
      window.removeEventListener("tldw:backend-unreachable", offline)
    }
  })

  it("preserves native projection non-commit details through the real domain and proxy", async () => {
    declareManualScope("https://server.test", "alice")
    mocks.sendMessage.mockResolvedValue({
      ok: false,
      status: 409,
      error: "stale source",
      data: { detail: { status: "stale_selection", code: "stale_source" } }
    })
    const { chatRagMethods } = await import("@/services/tldw/domains/chat-rag")
    const confirmation = {
      version: 1 as const,
      owner_key: "native-key",
      conversation_id: "chat",
      projection_id: "p",
      source_digest: "source",
      fences: { conversation: "1", history: "1", settings: "1" },
      source_members: [],
      ordered_path_ids: [],
      cursor: { kind: "empty" as const },
      selection_revision: 1
    }
    await expect(
      chatRagMethods.confirmHistoryProjection.call(
        {} as any,
        "chat",
        confirmation,
        {
          requestScope: {
            config: { serverUrl: "https://server.test", authMode: "multi-user", authSource: "manual" },
            userId: "alice"
          }
        }
      )
    ).rejects.toMatchObject({
      status: 409,
      details: { detail: { status: "stale_selection", code: "stale_source" } }
    })
    expect(mocks.sendMessage).toHaveBeenCalledOnce()
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  describe("failed Chat completion transport", () => {
    afterEach(() => {
      vi.restoreAllMocks()
    })

    const request = {
      model: "auto",
      messages: [{ role: "user" as const, content: "hello" }]
    }
    const config = {
      serverUrl: "http://127.0.0.1:19999",
      authMode: "single-user",
      credentialSource: "manual",
      apiKeyPersistence: "device",
      apiKeyServerOrigin: "http://127.0.0.1:19999",
      apiKey: "synthetic-test-key"
    }

    // Keep the client, proxy and response parser real; replace only storage,
    // extension messaging and the HTTP boundary. No server is contacted.
    const setupTransport = async (
      transport: "direct" | "extension",
      data: unknown,
      status: number,
      responseHeaders: Record<string, string> = {}
    ) => {
      mocks.runtimeId = transport === "direct" ? null : "test-extension"
      mocks.storageGet.mockImplementation(async (key) =>
        key === "tldwConfig" ? config : null
      )
      const actual = await vi.importActual<typeof import("@/services/tldw/request-core")>(
        "@/services/tldw/request-core"
      )
      const fetchMock = vi.fn<typeof fetch>(async () => new Response(JSON.stringify(data), {
        status,
        headers: { "content-type": "application/json", "retry-after": "12", ...responseHeaders }
      }))
      vi.stubGlobal("fetch", fetchMock)
      mocks.tldwRequest.mockImplementation(actual.tldwRequest)
      mocks.sendMessage.mockImplementation(async ({ payload }) =>
        actual.tldwRequest(payload, { getConfig: async () => config })
      )
      const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined)
      const { TldwApiClient } = await import("@/services/tldw/TldwApiClient")
      const { bgRequest } = await importProxy()
      return { client: new TldwApiClient(), bgRequest, fetchMock, warn }
    }

    it.each(["direct", "extension"] as const)(
      "redacts genuine %s non-2xx errors before rejection, warnings and stored diagnostics",
      async (transport) => {
        const { client, fetchMock, warn } = await setupTransport(transport, {
          detail: "Provider unavailable at /Users/private/stack.txt. Try another model.",
          traceback: "Traceback: private implementation",
          nested: { messages: ["Cannot read /etc/provider.conf"], attempt: 2 }
        }, 500)
        try {
          const error = await client.createChatCompletion(request).catch((failure) => failure)
          expect(error).toMatchObject({
            status: 500,
            message: expect.stringContaining("Try another model"),
            retryAfterMs: 12_000,
            details: {
              detail: "Provider unavailable at [redacted-path] Try another model.",
              traceback: "[REDACTED]",
              nested: { messages: ["Cannot read [redacted-path]"], attempt: 2 }
            }
          })
          expect(error.message).not.toContain("/Users/private")
          expect(warn.mock.calls.flat().join(" ")).not.toContain("/Users/private")
          const diagnostic = mocks.storageSet.mock.calls.find(
            ([key]) => key === "__tldwLastRequestError"
          )?.[1]
          expect(diagnostic).toMatchObject({
            status: 500,
            source: transport === "direct" ? "direct" : "background",
            error: expect.stringContaining("Try another model")
          })
          expect(JSON.stringify(diagnostic)).not.toContain("/Users/private")
          expect(fetchMock).toHaveBeenCalledTimes(1)
          expect(fetchMock.mock.calls[0]?.[0]).toBe(
            "http://127.0.0.1:19999/api/v1/chat/completions"
          )
          if (transport === "extension") expect(mocks.tldwRequest).not.toHaveBeenCalled()
        } finally {
          vi.unstubAllGlobals()
        }
      }
    )

    it.each(["direct", "extension"] as const)(
      "preserves a qualified %s native branch refusal through actual message transport",
      async transport => {
        const selection = { conversation_id: "owned-chat", messages: [{ id: "old-tip" }] }
        const detail = { status: "stale_selection", code: "history_branch_changed", conversation_id: "owned-chat",
          parent_message_id: "old-tip", leaf_ids: ["elsewhere"], history_version: 2 }
        const { client, fetchMock } = await setupTransport(transport, { detail }, 409)
        try {
          const { isDefinitiveNativeBranchRejection } = await import("@/services/chat-history-selection")
          const error = await client.addChatMessage("owned-chat", { role: "user", content: "Original input", tldw_history_branch: false }).catch(error => error)
          expect(isDefinitiveNativeBranchRejection(error, selection)).toBe(true)
          expect(JSON.parse(fetchMock.mock.lastCall![1]!.body as string)).toMatchObject({ tldw_history_branch: false, content: "Original input" })
          expect(fetchMock).toHaveBeenCalledOnce()
        } finally { vi.unstubAllGlobals() }
      }
    )

    it.each(["direct", "extension"] as const)(
      "sanitizes %s returnResponse details while preserving actionable validation and retry metadata",
      async (transport) => {
        const { bgRequest, fetchMock } = await setupTransport(transport, {
          detail: [{ loc: ["body", "model"], msg: "Choose a supported model", type: "value_error" }],
          context: { message: "Config at /home/private/provider.json", attempts: 3 },
          traceback: "Traceback: /Users/private/stack.txt"
        }, 422)
        try {
          const result = await bgRequest({
            path: "/api/v1/chat/completions",
            method: "POST",
            body: request,
            returnResponse: true
          })
          expect(result).toMatchObject({
            ok: false,
            status: 422,
            error: "Choose a supported model",
            headers: { "retry-after": "12" },
            retryAfterMs: 12_000,
            data: {
              detail: [{ loc: ["body", "model"], msg: "Choose a supported model", type: "value_error" }],
              context: { message: "Config at [redacted-path]", attempts: 3 },
              traceback: "[REDACTED]"
            }
          })
          expect(fetchMock).toHaveBeenCalledTimes(1)
        } finally {
          vi.unstubAllGlobals()
        }
      }
    )

    it.each(["direct", "extension"] as const)(
      "preserves successful %s assistant content including paths, code and error-like text",
      async (transport) => {
        const data = {
          choices: [{ message: { role: "assistant", content: "Error example:\n`cat /Users/private/stack.txt`\nKeep every byte." } }],
          error: "Example error at /etc/config",
          details: { traceback: "Example traceback", code: "example" }
        }
        const { client, warn } = await setupTransport(transport, data, 200)
        try {
          const response = await client.createChatCompletion(request)
          expect(await response.json()).toEqual(data)
          expect(warn).not.toHaveBeenCalled()
          expect(mocks.storageSet.mock.calls.some(([key]) => key === "__tldwLastRequestError")).toBe(false)
        } finally {
          vi.unstubAllGlobals()
        }
      }
    )

    it.each(["direct", "extension"] as const)(
      "preserves %s cancellation identity without logging or retrying",
      async (transport) => {
        const { bgRequest, warn, fetchMock } = await setupTransport(transport, {}, 200)
        const failure = {
          ok: false,
          status: 0,
          code: "REQUEST_ABORTED",
          error: "Request stopped at /Users/private/request.txt"
        }
        mocks.tldwRequest.mockResolvedValue(failure)
        mocks.sendMessage.mockResolvedValue(failure)
        try {
          await expect(bgRequest({
            path: "/api/v1/chat/completions",
            method: "POST",
            body: request
          })).rejects.toMatchObject({ name: "AbortError", status: 0, code: "REQUEST_ABORTED" })
          expect(warn).not.toHaveBeenCalled()
          expect(mocks.storageSet.mock.calls.some(([key]) => key === "__tldwLastRequestError")).toBe(false)
          expect(fetchMock).not.toHaveBeenCalled()
        } finally {
          vi.unstubAllGlobals()
        }
      }
    )

    it.each(["direct", "extension"] as const)(
      "passes fresh completion evidence through %s without changing the response body",
      async (transport) => {
        const body = { saved: true }
        const { bgRequest } = await setupTransport(transport, body, 200, {
          "Idempotency-Replayed": "false"
        })
        const onResponseHeaders = vi.fn()
        try {
          expect(await bgRequest({
            path: "/api/v1/chats/12/complete-v2", method: "POST", body: request, onResponseHeaders
          })).toEqual(body)
          expect(onResponseHeaders).toHaveBeenCalledExactlyOnceWith(
            expect.objectContaining({ "idempotency-replayed": "false" })
          )
        } finally {
          vi.unstubAllGlobals()
        }
      }
    )

    it("preserves failure codes and retry metadata in extension returnResponse", async () => {
      const { bgRequest } = await setupTransport("extension", {}, 200)
      mocks.sendMessage.mockResolvedValue({
        ok: false, status: 429, code: "RATE_LIMITED",
        error: "Wait before retrying /private/provider.log",
        headers: { "retry-after": "12" }, retryAfterMs: 12_000
      })
      try {
        expect(await bgRequest({ path: "/api/v1/chat/completions", method: "POST", returnResponse: true }))
          .toMatchObject({
            ok: false, status: 429, code: "RATE_LIMITED",
            error: "Wait before retrying [redacted-path]",
            headers: { "retry-after": "12" }, retryAfterMs: 12_000
          })
      } finally {
        vi.unstubAllGlobals()
      }
    })

    it.each(["direct", "extension"] as const)(
      "retains %s text-only cancellation classification before shortening error text",
      async (transport) => {
        const { bgRequest, warn, fetchMock } = await setupTransport(
          transport, { detail: "Provider\nrequest aborted." }, 499
        )
        try {
          const init = { path: "/api/v1/chat/completions" as const, method: "POST" as const, body: request }
          await expect(bgRequest(init)).rejects.toMatchObject({
            name: "AbortError", code: "REQUEST_ABORTED", status: 499
          })
          const response = await bgRequest({ ...init, returnResponse: true })
          const { isExplicitRequestCancellation } = await import("@/services/request-events")
          expect(isExplicitRequestCancellation(response.error)).toBe(true)
          expect(response.status).toBe(499)
          expect(warn).not.toHaveBeenCalled()
          expect(mocks.storageSet.mock.calls.some(([key]) => key === "__tldwLastRequestError")).toBe(false)
          expect(fetchMock).toHaveBeenCalledTimes(2)
        } finally {
          vi.unstubAllGlobals()
        }
      }
    )

    it.each([
      { path: "/api/v1/chat/completions", method: "GET" },
      { path: "/api/v1/chat/completions/other", method: "POST" },
      { path: "/api/v1/chats/", method: "POST" }
    ])("retains existing error behavior for $method $path", async ({ path, method }) => {
      const { bgRequest } = await setupTransport("direct", { detail: "Config at /Users/private/provider.txt" }, 500)
      try {
        await expect(bgRequest({ path: path as `/${string}`, method: method as "GET" | "POST" }))
          .rejects.toThrow("Config at /Users/private/provider.txt")
      } finally {
        vi.unstubAllGlobals()
      }
    })
  })

  it("does not fall back to direct request when background returns non-2xx", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: false, status: 500, error: "boom" })
    mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: { fallback: true } })

    const { bgRequest } = await importProxy()

    await expect(
      bgRequest({ path: "/api/v1/health", method: "GET" })
    ).rejects.toMatchObject({ status: 500 })
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it.each([false, true])("keeps scoped OpenAPI discovery bound to its server (changed=%s)", async (changed) => {
    mocks.runtimeId = null
    const config = {
      serverUrl: changed ? "https://other.example.com" : "https://api.example.com",
      authMode: "single-user", apiKey: "scope-test-key", authSource: "manual",
      credentialSource: "manual", apiKeyPersistence: "device",
      apiKeyServerOrigin: changed ? "https://other.example.com" : "https://api.example.com"
    }
    mocks.storageGet.mockImplementation(async (key: string) => key === "tldwConfig" ? config : null)
    mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: { paths: {} } })
    const { bgRequest } = await importProxy()
    const pending = bgRequest({
      path: "/openapi.json", method: "GET",
      servicePromptConfig: {
        serverUrl: "https://api.example.com", authMode: "single-user", authSource: "manual",
        expectedSingleUserApiKeyScope: deriveSingleUserApiKeyCredentialScope("single-user", "scope-test-key")
      }
    })
    if (changed) {
      await expect(pending).rejects.toMatchObject({ status: 412 })
      expect(mocks.tldwRequest).not.toHaveBeenCalled()
    } else {
      await expect(pending).resolves.toEqual({ paths: {} })
      const [, runtime] = mocks.tldwRequest.mock.calls[0]
      await expect(runtime.getConfig()).resolves.toMatchObject(config)
    }
  })

  it("does not replay a scoped POST when the response port closes ambiguously", async () => {
    const servicePromptConfig = declareManualScope("https://api.example.com", 7)
    mocks.sendMessage.mockRejectedValue(
      new Error("The message port closed before a response was received.")
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 201,
      data: { id: "duplicate-chat" }
    })
    const { bgRequest } = await importProxy()

    await expect(bgRequest({
      path: "/api/v1/chats/",
      method: "POST",
      body: { title: "One chat" },
      servicePromptConfig
    })).rejects.toThrow(/message port closed/i)

    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it.each([
    {
      name: "target",
      current: {
        serverUrl: "https://other.example.com",
        authMode: "multi-user",
        authSource: "manual",
        accessToken: "current-access",
        refreshToken: "old-refresh"
      }
    },
    {
      name: "refresh lineage",
      current: {
        serverUrl: "https://api.example.com",
        authMode: "multi-user",
        authSource: "manual",
        accessToken: "other-access",
        refreshToken: "other-refresh"
      }
    }
  ])("does not directly dispatch a captured refresh after $name drift", async ({ current }) => {
    mocks.storageGet.mockImplementation(async (key: string) =>
      key === "tldwConfig" ? current : null
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { access_token: "unexpected" }
    })
    const { bgRequest } = await importProxy()

    await expect(bgRequest({
      path: "/api/v1/auth/refresh",
      method: "POST",
      body: { refresh_token: "old-refresh" },
      preferDirect: true,
      servicePromptConfig: {
        serverUrl: "https://api.example.com",
        authMode: "multi-user",
        authSource: "manual",
        expectedRefreshToken: "old-refresh"
      }
    })).rejects.toMatchObject({
      status: 412,
      details: { detail: { code: "request_config_scope_changed" } }
    })

    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it("does not directly dispatch after a same-target single-user API-key change", async () => {
    const current = {
      serverUrl: "https://api.example.com",
      authMode: "single-user",
      authSource: "manual",
      credentialSource: "manual",
      apiKeyPersistence: "device",
      apiKeyServerOrigin: "https://api.example.com",
      apiKey: "current-account-key"
    }
    mocks.storageGet.mockImplementation(async (key: string) =>
      key === "tldwConfig" ? current : null
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { id: "wrong-account-write" }
    })
    const { bgRequest } = await importProxy()

    await expect(bgRequest({
      path: "/api/v1/service-prompts/chat.rag.answer",
      method: "PUT",
      body: { parts: {}, expected_revision: null },
      preferDirect: true,
      servicePromptConfig: {
        serverUrl: "https://api.example.com",
        authMode: "single-user",
        authSource: "manual",
        expectedSingleUserApiKeyScope: "key:captured-account"
      }
    })).rejects.toMatchObject({
      status: 412,
      details: { detail: { code: "request_config_scope_changed" } }
    })

    expect(mocks.sendMessage).not.toHaveBeenCalled()
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it("directly dispatches with the same captured single-user API-key scope", async () => {
    const apiKey = "same-account-key"
    const current = {
      serverUrl: "https://api.example.com",
      authMode: "single-user",
      authSource: "manual",
      credentialSource: "manual",
      apiKeyPersistence: "device",
      apiKeyServerOrigin: "https://api.example.com",
      apiKey
    }
    mocks.storageGet.mockImplementation(async (key: string) =>
      key === "tldwConfig" ? current : null
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { revision: "same-account" }
    })
    const { bgRequest } = await importProxy()

    await expect(bgRequest({
      path: "/api/v1/service-prompts/chat.rag.answer",
      method: "GET",
      preferDirect: true,
      servicePromptConfig: {
        serverUrl: "https://api.example.com",
        authMode: "single-user",
        authSource: "manual",
        expectedSingleUserApiKeyScope:
          deriveSingleUserApiKeyCredentialScope("single-user", apiKey)!
      }
    })).resolves.toEqual({ revision: "same-account" })

    expect(mocks.sendMessage).not.toHaveBeenCalled()
    expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
    expect(mocks.tldwRequest.mock.calls[0]?.[1]).toMatchObject({
      useRuntimeAuthOverride: false
    })
  })

  it("does not warn for expected response statuses", async () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined)
    mocks.sendMessage.mockResolvedValue({
      ok: false,
      status: 404,
      error: "Chat settings not found"
    })

    try {
      const { bgRequest } = await importProxy()

      await expect(
        bgRequest({
          path: "/api/v1/chats/chat-1/settings",
          method: "GET",
          expectedStatuses: [404]
        })
      ).rejects.toMatchObject({ status: 404 })
      expect(warnSpy).not.toHaveBeenCalled()
    } finally {
      warnSpy.mockRestore()
    }
  })

  it.each([
    {
      transport: "extension direct detail",
      source: "background",
      expectsEvent: true,
      status: 503,
      code: "credential_store_unavailable",
      safeMessage: "Provider credential storage is temporarily unavailable.",
      responseError: "Failed to fetch RAW_ERROR_SENTINEL",
      responseData: {
        detail: {
          error_code: "credential_store_unavailable",
          message: "RAW_BODY_SENTINEL",
          api_key: "RAW_KEY_SENTINEL",
          debug_path: "/RAW_PATH_SENTINEL/provider.json"
        },
        raw_body: "RAW_RESPONSE_SENTINEL"
      }
    },
    {
      transport: "direct fallback nested detail",
      source: "direct",
      expectsEvent: true,
      status: 502,
      code: "provider_authentication_failed",
      safeMessage:
        "The selected provider credentials could not be authenticated.",
      responseError: "Failed to fetch RAW_ERROR_SENTINEL",
      responseData: {
        details: {
          detail: {
            error_code: "provider_authentication_failed",
            message: "RAW_BODY_SENTINEL",
            api_key: "RAW_KEY_SENTINEL",
            debug_path: "/RAW_PATH_SENTINEL/provider.json"
          }
        },
        raw_body: "RAW_RESPONSE_SENTINEL"
      }
    },
    {
      transport: "extension malformed detail",
      source: "background",
      expectsEvent: false,
      status: 503,
      code: undefined,
      safeMessage: "RAG search failed due to a server error.",
      responseError: "Provider failed RAW_ERROR_SENTINEL",
      responseData: {
        detail: {
          error_code: "RAW_CODE_SENTINEL",
          message: "RAW_BODY_SENTINEL",
          api_key: "RAW_KEY_SENTINEL",
          debug_path: "/RAW_PATH_SENTINEL/provider.json"
        },
        raw_body: "RAW_RESPONSE_SENTINEL"
      }
    }
  ])(
    "sanitizes RAG provider diagnostics at the $transport transport boundary",
    async ({
      source,
      expectsEvent,
      status,
      code,
      safeMessage,
      responseError,
      responseData
    }) => {
      const warnSpy = vi
        .spyOn(console, "warn")
        .mockImplementation(() => undefined)
      const eventSpy = vi.fn()
      const eventName = "tldw:backend-unreachable"
      window.addEventListener(eventName, eventSpy as EventListener)

      const failedResponse = {
        ok: false,
        status,
        error: responseError,
        data: responseData
      }
      if (source === "background") {
        mocks.sendMessage.mockResolvedValue(failedResponse)
      } else {
        mocks.sendMessage.mockRejectedValue(
          new Error(
            "Could not establish connection. Receiving end does not exist."
          )
        )
        mocks.tldwRequest.mockResolvedValue(failedResponse)
      }

      let finalError: unknown
      let transportError: unknown
      let warningDiagnostics = ""
      try {
        const [{ bgRequest }, { chatRagMethods }] = await Promise.all([
          importProxy(),
          import("@/services/tldw/domains/chat-rag")
        ])
        await chatRagMethods.ragSearch.call(
          {
            normalizeRagQuery: (query: string) => query,
            requestWithCurrentConfig: async (
              init: Parameters<typeof bgRequest>[0]
            ) => {
              try {
                return await bgRequest(init)
              } catch (error) {
                transportError = error
                throw error
              }
            }
          } as any,
          "test query",
          { signal: new AbortController().signal }
        )
      } catch (error) {
        finalError = error
      } finally {
        warningDiagnostics = JSON.stringify(warnSpy.mock.calls)
        window.removeEventListener(eventName, eventSpy as EventListener)
        warnSpy.mockRestore()
      }

      expect(finalError).toMatchObject({
        message: safeMessage,
        status
      })
      expect((finalError as { code?: string } | undefined)?.code).toBe(code)
      expect(transportError).toMatchObject({ status })
      expect((transportError as { code?: string } | undefined)?.code).toBe(code)
      expect((transportError as Error).message).toContain(safeMessage)
      if (code) {
        expect(
          (transportError as { details?: unknown }).details
        ).toEqual({
          detail: {
            error_code: code,
            message: safeMessage
          }
        })
      } else {
        expect(
          (transportError as { details?: unknown } | undefined)?.details
        ).toBeUndefined()
      }
      expect(eventSpy).toHaveBeenCalledTimes(expectsEvent ? 1 : 0)
      if (expectsEvent) {
        expect(
          (eventSpy.mock.calls[0]?.[0] as CustomEvent).detail
        ).toMatchObject({ status, code, message: safeMessage, source })
      }

      const storageDiagnostics = JSON.stringify(mocks.storageSet.mock.calls)
      const eventDiagnostics = JSON.stringify(eventSpy.mock.calls)
      const finalDiagnostics = JSON.stringify({
        message: (finalError as Error | undefined)?.message,
        status: (finalError as { status?: number } | undefined)?.status,
        code: (finalError as { code?: string } | undefined)?.code
      })
      const transportDiagnostics = JSON.stringify({
        message: (transportError as Error | undefined)?.message,
        status: (transportError as { status?: number } | undefined)?.status,
        code: (transportError as { code?: string } | undefined)?.code,
        details: (transportError as { details?: unknown } | undefined)?.details
      })
      const allDiagnostics = [
        warningDiagnostics,
        storageDiagnostics,
        eventDiagnostics,
        transportDiagnostics,
        finalDiagnostics
      ].join("\n")

      if (code) {
        expect(warningDiagnostics).toContain(code)
      }
      expect(warningDiagnostics).toContain(String(status))
      expect(storageDiagnostics).toContain("__tldwRequestErrors")
      expect(storageDiagnostics).toContain("__tldwLastRequestError")
      if (code) {
        expect(storageDiagnostics).toContain(code)
      }
      expect(storageDiagnostics).toContain(String(status))
      expect(allDiagnostics).toContain(safeMessage)
      expect(allDiagnostics).not.toMatch(
        /RAW_(?:BODY|CODE|ERROR|KEY|PATH|RESPONSE)_SENTINEL/
      )
    }
  )

  it("keeps concurrent RAG provider failures isolated at the transport boundary", async () => {
    const warnSpy = vi
      .spyOn(console, "warn")
      .mockImplementation(() => undefined)
    const failures = {
      alpha: {
        ok: false,
        status: 401,
        error: "RAW_ERROR_ALPHA_SENTINEL",
        data: {
          detail: {
            error_code: "missing_provider_credentials",
            message: "RAW_BODY_ALPHA_SENTINEL",
            api_key: "RAW_KEY_ALPHA_SENTINEL"
          }
        }
      },
      beta: {
        ok: false,
        status: 503,
        error: "RAW_ERROR_BETA_SENTINEL",
        data: {
          details: {
            detail: {
              error_code: "provider_unavailable",
              message: "RAW_BODY_BETA_SENTINEL",
              debug_path: "/RAW_PATH_BETA_SENTINEL/provider.json"
            }
          }
        }
      }
    } as const
    mocks.sendMessage.mockImplementation(async (request: any) => {
      await Promise.resolve()
      return failures[request.payload.body.query as keyof typeof failures]
    })

    let warningDiagnostics = ""
    let errors: Array<Error & { code?: string; status?: number }> = []
    try {
      const [{ bgRequest }, { chatRagMethods }] = await Promise.all([
        importProxy(),
        import("@/services/tldw/domains/chat-rag")
      ])
      const client = {
        normalizeRagQuery: (query: string) => query,
        requestWithCurrentConfig: bgRequest
      } as any
      errors = await Promise.all(
        ["alpha", "beta"].map((query) =>
          chatRagMethods.ragSearch
            .call(client, query, { signal: new AbortController().signal })
            .catch((error) => error)
        )
      )
    } finally {
      warningDiagnostics = JSON.stringify(warnSpy.mock.calls)
      warnSpy.mockRestore()
    }

    expect(mocks.sendMessage).toHaveBeenCalledTimes(2)
    expect(errors[0]).toMatchObject({
      status: 401,
      code: "missing_provider_credentials",
      message: "The selected provider credentials are not configured."
    })
    expect(errors[1]).toMatchObject({
      status: 503,
      code: "provider_unavailable",
      message: "The selected provider is currently unavailable."
    })

    const diagnostics = [
      warningDiagnostics,
      JSON.stringify(mocks.storageSet.mock.calls),
      JSON.stringify(
        errors.map(({ message, code, status }) => ({ message, code, status }))
      )
    ].join("\n")
    expect(diagnostics).toContain("missing_provider_credentials")
    expect(diagnostics).toContain("provider_unavailable")
    expect(diagnostics).not.toMatch(
      /RAW_(?:BODY|ERROR|KEY|PATH)_(?:ALPHA|BETA)_SENTINEL/
    )
  })

  it("preserves Service Prompt reset metadata while redacting proxy errors", async () => {
    mocks.sendMessage.mockResolvedValue({
      ok: false,
      status: 500,
      error: "Saved override is corrupt.",
      data: {
        detail: {
          code: "service_prompt_corrupt_override",
          revision: "revision-corrupt",
          current_revision: "revision-current",
          can_reset: true,
          internal_path: "/private/prompts.db"
        }
      }
    })

    const { bgRequest } = await importProxy()

    const rejection = await bgRequest({
      path: "/api/v1/service-prompts/chat.rag.answer",
      method: "GET",
      expectedStatuses: [500]
    }).catch((error) => error)

    expect(rejection.details).toEqual({
      detail: {
        code: "service_prompt_corrupt_override",
        revision: "revision-corrupt",
        current_revision: "revision-current",
        can_reset: true,
        internal_path: "[REDACTED]"
      }
    })
  })

  it("preserves a scoped RAG rejection while redacting provider diagnostics", async () => {
    mocks.sendMessage.mockResolvedValue({
      ok: false,
      status: 412,
      error: "RAW_SCOPE_ERROR_SENTINEL",
      data: {
        detail: {
          code: "request_config_scope_changed",
          message: "RAW_SCOPE_BODY_SENTINEL",
          api_key: "RAW_SCOPE_KEY_SENTINEL",
        },
      },
    })

    const { bgRequest } = await importProxy()
    const rejection = await bgRequest({
      path: "/api/v1/rag/search",
      method: "POST",
      body: { query: "scoped request" },
      sanitizeRagProviderError: true,
      servicePromptConfig: {
        serverUrl: "https://api.example.com",
        authMode: "multi-user",
        expectedUserId: 7,
      },
    }).catch((error) => error)

    expect(rejection).toMatchObject({
      status: 412,
      details: {
        detail: {
          code: "request_config_scope_changed",
          message:
            "The server or authenticated account changed before the request was sent.",
        },
      },
    })
    expect(JSON.stringify(rejection)).not.toMatch(
      /RAW_SCOPE_(?:ERROR|BODY|KEY)_SENTINEL/,
    )
  })

  it("keeps auth enabled for same-origin absolute URLs in background requests", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true, status: 200, data: { ok: true } })
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "https://api.example.com",
          authMode: "single-user",
          apiKey: "test-key-not-placeholder",
          credentialSource: "manual",
          apiKeyPersistence: "device",
          apiKeyServerOrigin: "https://api.example.com"
        }
      }
      return null
    })

    const { bgRequest } = await importProxy()

    await expect(
      bgRequest({
        path: "https://api.example.com/api/v1/health",
        method: "GET"
      })
    ).resolves.toEqual({ ok: true })

    expect(mocks.sendMessage).toHaveBeenCalledWith(
      expect.objectContaining({
        payload: expect.objectContaining({
          noAuth: false
        })
      })
    )
  })

  it("skips auth for cross-origin absolute URLs in background requests", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true, status: 200, data: { ok: true } })
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "https://api.example.com",
          authMode: "single-user",
          apiKey: "test-key-not-placeholder",
          credentialSource: "manual",
          apiKeyPersistence: "device",
          apiKeyServerOrigin: "https://api.example.com"
        }
      }
      return null
    })

    const { bgRequest } = await importProxy()

    await expect(
      bgRequest({
        path: "https://other.example.com/api/v1/health",
        method: "GET"
      })
    ).resolves.toEqual({ ok: true })

    expect(mocks.sendMessage).toHaveBeenCalledWith(
      expect.objectContaining({
        payload: expect.objectContaining({
          noAuth: true
        })
      })
    )
  })

  it("normalizes legacy media listing paths before forwarding request", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true, status: 200, data: { ok: true } })

    const { bgRequest } = await importProxy()

    await expect(
      bgRequest({
        path: "/api/v1/media/?page=1&results_per_page=20&include_keywords=true",
        method: "GET"
      })
    ).resolves.toEqual({ ok: true })

    expect(mocks.sendMessage).toHaveBeenCalledWith(
      expect.objectContaining({
        payload: expect.objectContaining({
          path: "/api/v1/media?page=1&results_per_page=20&include_keywords=true"
        })
      })
    )
  })

  it("emits backend-unreachable event when API request fails with network status 0", async () => {
    mocks.sendMessage.mockRejectedValue(
      new Error("Could not establish connection. Receiving end does not exist.")
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: false,
      status: 0,
      error: "NetworkError when attempting to fetch resource."
    })

    const eventSpy = vi.fn()
    const eventName = "tldw:backend-unreachable"
    window.addEventListener(eventName, eventSpy as EventListener)

    try {
      const { bgRequest } = await importProxy()
      await expect(
        bgRequest({
          path: "/api/v1/llm/models/metadata",
          method: "GET"
        })
      ).rejects.toMatchObject({ status: 0 })
    } finally {
      window.removeEventListener(eventName, eventSpy as EventListener)
    }

    expect(eventSpy).toHaveBeenCalledTimes(1)
    const detail = (eventSpy.mock.calls[0]?.[0] as CustomEvent | undefined)
      ?.detail as
      | {
          path?: string
          method?: string
          status?: number
          source?: string
        }
      | undefined
    expect(detail?.path).toBe("/api/v1/llm/models/metadata")
    expect(detail?.method).toBe("GET")
    expect(detail?.status).toBe(0)
    expect(detail?.source).toBe("direct")
  })

  it("keeps workspace migration chunk network failures scoped out of the global backend-unreachable modal", async () => {
    mocks.sendMessage.mockRejectedValue(
      new Error("Could not establish connection. Receiving end does not exist.")
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: false,
      status: 0,
      error: "Failed to fetch"
    })

    const eventSpy = vi.fn()
    const eventName = "tldw:backend-unreachable"
    window.addEventListener(eventName, eventSpy as EventListener)

    try {
      const { bgRequest } = await importProxy()
      await expect(
        bgRequest({
          path: "/api/v1/workspaces/migrations/mig-1/chunks/chunk-1",
          method: "PUT",
          body: { sha256: "a".repeat(64), byte_count: 1 }
        })
      ).rejects.toMatchObject({ status: 0 })
    } finally {
      window.removeEventListener(eventName, eventSpy as EventListener)
    }

    expect(eventSpy).not.toHaveBeenCalled()
  })

  it("keeps workspace source refresh network failures scoped out of the global backend-unreachable modal", async () => {
    mocks.sendMessage.mockRejectedValue(
      new Error("Could not establish connection. Receiving end does not exist.")
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: false,
      status: 0,
      error: "Failed to fetch"
    })

    const eventSpy = vi.fn()
    const eventName = "tldw:backend-unreachable"
    window.addEventListener(eventName, eventSpy as EventListener)

    try {
      const { bgRequest } = await importProxy()
      await expect(
        bgRequest({
          path: "/api/v1/workspaces/ws-1/sources",
          method: "GET"
        })
      ).rejects.toMatchObject({ status: 0 })
    } finally {
      window.removeEventListener(eventName, eventSpy as EventListener)
    }

    expect(eventSpy).not.toHaveBeenCalled()
  })

  it("keeps workspace upsert reconciliation failures scoped out of the global backend-unreachable modal", async () => {
    mocks.sendMessage.mockRejectedValue(
      new Error("Could not establish connection. Receiving end does not exist.")
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: false,
      status: 0,
      error: "Failed to fetch"
    })

    const eventSpy = vi.fn()
    const eventName = "tldw:backend-unreachable"
    window.addEventListener(eventName, eventSpy as EventListener)

    try {
      const { bgRequest } = await importProxy()
      await expect(
        bgRequest({
          path: "/api/v1/workspaces/ws-1",
          method: "PUT",
          body: { name: "Recovered workspace" }
        })
      ).rejects.toMatchObject({ status: 0 })
    } finally {
      window.removeEventListener(eventName, eventSpy as EventListener)
    }

    expect(eventSpy).not.toHaveBeenCalled()
  })

  it("keeps Research Workspace chat command bootstrap failures scoped out of the global backend-unreachable modal", async () => {
    mocks.sendMessage.mockRejectedValue(
      new Error("Could not establish connection. Receiving end does not exist.")
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: false,
      status: 0,
      error: "Failed to fetch"
    })

    const eventSpy = vi.fn()
    const eventName = "tldw:backend-unreachable"
    window.addEventListener(eventName, eventSpy as EventListener)

    try {
      const { bgRequest } = await importProxy()
      await expect(
        bgRequest({
          path: "/api/v1/chat/commands",
          method: "GET"
        })
      ).rejects.toMatchObject({ status: 0 })
    } finally {
      window.removeEventListener(eventName, eventSpy as EventListener)
    }

    expect(eventSpy).not.toHaveBeenCalled()
  })

  it("keeps optional audio voice bootstrap failures scoped out of the global backend-unreachable modal", async () => {
    mocks.sendMessage.mockRejectedValue(
      new Error("Could not establish connection. Receiving end does not exist.")
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: false,
      status: 0,
      error: "Failed to fetch"
    })

    const eventSpy = vi.fn()
    const eventName = "tldw:backend-unreachable"
    window.addEventListener(eventName, eventSpy as EventListener)

    try {
      const { bgRequest } = await importProxy()
      await expect(
        bgRequest({
          path: "/api/v1/audio/voices/catalog?provider=kitten_tts",
          method: "GET"
        })
      ).rejects.toMatchObject({ status: 0 })
      await expect(
        bgRequest({
          path: "/api/v1/audio/voices",
          method: "GET"
        })
      ).rejects.toMatchObject({ status: 0 })
    } finally {
      window.removeEventListener(eventName, eventSpy as EventListener)
    }

    expect(eventSpy).not.toHaveBeenCalled()
  })

  it("keeps optional ingestion-source capability bootstrap failures scoped out of the global backend-unreachable modal", async () => {
    mocks.sendMessage.mockRejectedValue(
      new Error("Could not establish connection. Receiving end does not exist.")
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: false,
      status: 0,
      error: "Failed to fetch"
    })

    const eventSpy = vi.fn()
    const eventName = "tldw:backend-unreachable"
    window.addEventListener(eventName, eventSpy as EventListener)

    try {
      const { bgRequest } = await importProxy()
      await expect(
        bgRequest({
          path: "/api/v1/ingestion-sources/capabilities",
          method: "GET"
        })
      ).rejects.toMatchObject({ status: 0 })
    } finally {
      window.removeEventListener(eventName, eventSpy as EventListener)
    }

    expect(eventSpy).not.toHaveBeenCalled()
  })

  it("keeps caller-handled best-effort failures scoped out of the global backend-unreachable modal", async () => {
    mocks.sendMessage.mockRejectedValue(
      new Error("Could not establish connection. Receiving end does not exist.")
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: false,
      status: 0,
      error: "Failed to fetch"
    })

    const eventSpy = vi.fn()
    const eventName = "tldw:backend-unreachable"
    window.addEventListener(eventName, eventSpy as EventListener)

    try {
      const { bgRequest } = await importProxy()
      await expect(
        bgRequest({
          path: "/api/v1/media/3/keywords",
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: { keywords: ["workspace:test"], mode: "add" },
          suppressBackendUnavailableEvent: true
        })
      ).rejects.toMatchObject({ status: 0 })
    } finally {
      window.removeEventListener(eventName, eventSpy as EventListener)
    }

    expect(eventSpy).not.toHaveBeenCalled()
  })

  it("classifies aborted direct fallback requests as AbortError", async () => {
    mocks.sendMessage.mockRejectedValue(
      new Error("Could not establish connection. Receiving end does not exist.")
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: false,
      status: 0,
      error: "The operation was aborted."
    })

    const { bgRequest } = await importProxy()

    await expect(
      bgRequest({
        path: "/api/v1/chats/?limit=200&offset=0&ordering=-updated_at",
        method: "GET"
      })
    ).rejects.toMatchObject({
      name: "AbortError",
      status: 0,
      code: "REQUEST_ABORTED"
    })
  })

  it("preserves code-only cancellation identity without diagnostics or outage events", async () => {
    mocks.sendMessage.mockRejectedValue(
      new Error("Could not establish connection. Receiving end does not exist.")
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: false,
      status: 0,
      code: "REQUEST_ABORTED",
      error: "request stopped"
    })
    const eventSpy = vi.fn()
    window.addEventListener("tldw:backend-unreachable", eventSpy as EventListener)

    try {
      const { bgRequest } = await importProxy()

      await expect(
        bgRequest({
          path: "/api/v1/chats/?limit=200&offset=0&ordering=-updated_at",
          method: "GET"
        })
      ).rejects.toMatchObject({
        name: "AbortError",
        status: 0,
        code: "REQUEST_ABORTED"
      })
    } finally {
      window.removeEventListener("tldw:backend-unreachable", eventSpy as EventListener)
    }

    expect(eventSpy).not.toHaveBeenCalled()
    expect(
      mocks.storageSet.mock.calls.some(([key]) => key === "__tldwLastRequestError")
    ).toBe(false)
  })

  it("falls back to direct request on GET extension timeout", async () => {
    vi.useFakeTimers()
    mocks.sendMessage.mockImplementation(() => new Promise(() => undefined))
    mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: { via: "direct" } })

    const { bgRequest } = await importProxy()
    const pending = bgRequest<{ via: string }>({
      path: "/api/v1/health",
      method: "GET"
    })

    await vi.advanceTimersByTimeAsync(3001)

    await expect(pending).resolves.toEqual({ via: "direct" })
    expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
  })

  it("bypasses extension messaging for direct-preferred requests", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true, status: 200, data: { via: "runtime" } })
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { via: "direct" }
    })

    const { bgRequest } = await importProxy()

    await expect(
      bgRequest({
        path: "/api/v1/media/ingest/jobs/101",
        method: "GET",
        preferDirect: true
      })
    ).resolves.toEqual({ via: "direct" })

    expect(mocks.sendMessage).not.toHaveBeenCalled()
    expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
  })

  it("bypasses extension messaging for audio-studio artifact media arrayBuffer requests", async () => {
    const buffer = new Uint8Array([1, 2, 3]).buffer
    mocks.sendMessage.mockResolvedValue({ ok: true, status: 200, data: { via: "runtime" } })
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: buffer
    })

    const { bgRequest } = await importProxy()

    await expect(
      bgRequest({
        path: "/api/v1/audio-studio/projects/p1/artifacts/a1/media",
        method: "GET",
        responseType: "arrayBuffer"
      })
    ).resolves.toBe(buffer)

    expect(mocks.sendMessage).not.toHaveBeenCalled()
    expect(mocks.tldwRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/audio-studio/projects/p1/artifacts/a1/media",
        method: "GET",
        responseType: "arrayBuffer"
      }),
      expect.any(Object)
    )
  })

  it("sends all Ready audio operations through the verified direct owner scope", async () => {
    mocks.runtimeId = null
    const serverUrl = "https://api.example.test"
    const ownerId = 7
    declareManualScope(serverUrl, ownerId)
    mocks.tldwRequest.mockImplementation(async ({ path, method }) => ({
      ok: true, status: 200, data: { path, method }
    }))
    const { changeSectionReady, reviewReadyExport, queueReadyExport, getReadyExportJob } =
      await import("@/services/audio-studio")
    const options = { requestScope: {
      config: { serverUrl, authMode: "multi-user" as const, authSource: "manual" as const },
      userId: ownerId
    } }
    const prefix = "/api/v1/audio-studio/projects/p1"
    const editor = `${prefix}/sections/section1/editor/ready` as const
    const readyExport = `${prefix}/ready-export` as const
    await expect(changeSectionReady("p1", "section1", {
      artifact_id: "a1", request_key: "ready-change-key", expected_audio_state_version: 1
    }, options)).resolves.toEqual({ path: editor, method: "PUT" })
    await expect(reviewReadyExport("p1", [], options))
      .resolves.toEqual({ path: `${readyExport}/review`, method: "POST" })
    await expect(queueReadyExport("p1", {
      review_id: "review", idempotency_key: "queue-ready-key", omitted_section_ids: []
    }, options)).resolves.toEqual({ path: readyExport, method: "POST" })
    await expect(getReadyExportJob("p1", "archived-job", options))
      .resolves.toEqual({ path: `${readyExport}/jobs/archived-job`, method: "GET" })

    const { bgRequest } = await importProxy()
    const servicePromptConfig = { ...options.requestScope.config, expectedUserId: ownerId }
    await expect(bgRequest({ path: editor, method: "DELETE", servicePromptConfig })).rejects.toThrow(/can only be used/)
    await expect(bgRequest({ path: `${readyExport}/review`, method: "GET", servicePromptConfig })).rejects.toThrow(/can only be used/)
    await expect(bgRequest({ path: `${readyExport}/jobs/archived-job`, method: "POST", servicePromptConfig })).rejects.toThrow(/can only be used/)
    expect(mocks.tldwRequest).toHaveBeenCalledTimes(4)
  })

  it("does not bypass extension messaging for unrelated audio-studio arrayBuffer requests", async () => {
    const buffer = new Uint8Array([4, 5, 6]).buffer
    mocks.sendMessage.mockResolvedValue({
      ok: true,
      status: 200,
      data: buffer
    })
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { via: "direct" }
    })

    const { bgRequest } = await importProxy()

    await expect(
      bgRequest({
        path: "/api/v1/audio-studio/projects/p1/artifacts",
        method: "GET",
        responseType: "arrayBuffer"
      })
    ).resolves.toBe(buffer)

    expect(mocks.sendMessage).toHaveBeenCalledTimes(1)
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it("falls back to direct arrayBuffer requests while preserving response metadata", async () => {
    const buffer = new Uint8Array([7, 8, 9]).buffer
    mocks.sendMessage.mockResolvedValue({
      ok: true,
      status: 200,
      data: {},
      headers: {
        "content-disposition": 'attachment; filename="runtime.zip"'
      }
    })
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: buffer,
      headers: {
        "content-disposition": 'attachment; filename="direct.zip"'
      }
    })

    const { bgRequest } = await importProxy()

    await expect(
      bgRequest<{
        ok: boolean
        status: number
        data: ArrayBuffer
        headers: Record<string, string>
      }>({
        path: "/api/v1/skills/client-skill/export",
        method: "GET",
        responseType: "arrayBuffer",
        returnResponse: true
      })
    ).resolves.toEqual({
      ok: true,
      status: 200,
      data: buffer,
      headers: {
        "content-disposition": 'attachment; filename="direct.zip"'
      }
    })

    expect(mocks.sendMessage).toHaveBeenCalledTimes(1)
    expect(mocks.tldwRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/skills/client-skill/export",
        method: "GET",
        responseType: "arrayBuffer"
      }),
      expect.any(Object)
    )
  })

  it("does not fall back to direct request on POST extension timeout", async () => {
    vi.useFakeTimers()
    mocks.sendMessage.mockImplementation(() => new Promise(() => undefined))
    mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: { via: "direct" } })

    const { bgRequest } = await importProxy()
    const pending = bgRequest({
      path: "/api/v1/notes/search/",
      method: "POST",
      body: { q: "hello" },
      timeoutMs: 100
    })
    const assertion = expect(pending).rejects.toThrow("Extension messaging timeout")

    await vi.advanceTimersByTimeAsync(5001)

    await assertion
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it("falls back to direct request for idempotent Web Clipper saves on extension timeout", async () => {
    vi.useFakeTimers()
    mocks.sendMessage.mockImplementation(() => new Promise(() => undefined))
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { via: "direct" }
    })

    const { bgRequest } = await importProxy()
    const pending = bgRequest<{ via: string }>({
      path: "/api/v1/web-clipper/save",
      method: "POST",
      body: { clip_id: "clip-1" },
      timeoutMs: 100
    })

    await vi.advanceTimersByTimeAsync(5001)

    await expect(pending).resolves.toEqual({ via: "direct" })
    expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
  })

  it("waits beyond the short safe-method timeout for unsafe background writes", async () => {
    vi.useFakeTimers()
    mocks.sendMessage.mockImplementation(
      () =>
        new Promise((resolve) => {
          setTimeout(
            () => resolve({ ok: true, status: 200, data: { via: "runtime" } }),
            3500
          )
        })
    )
    mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: { via: "direct" } })

    const { bgRequest } = await importProxy()
    const pending = bgRequest<{ via: string }>({
      path: "/api/v1/web-clipper/save",
      method: "POST",
      body: { clip_id: "clip-1" }
    })

    await vi.advanceTimersByTimeAsync(3001)
    await vi.advanceTimersByTimeAsync(500)

    await expect(pending).resolves.toEqual({ via: "runtime" })
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it("cancels a scoped worker request when the caller aborts after dispatch", async () => {
    const servicePromptConfig = declareManualScope("https://api.example.com", 7)
    let enterWorker!: () => void
    const dispatched = new Promise<void>((resolve) => { enterWorker = resolve })
    let resolveWorkerRequest!: (value: unknown) => void
    mocks.sendMessage.mockImplementation((message: { type?: string }) => {
      if (message.type === "tldw:cancel-request") {
        return Promise.resolve({ ok: true, cancelled: true })
      }
      return new Promise((resolve) => {
        resolveWorkerRequest = resolve
        enterWorker()
      })
    })
    const controller = new AbortController()
    const { bgRequest } = await importProxy()
    const pending = bgRequest({
      path: "/api/v1/service-prompts/chat.rag.answer",
      method: "PUT",
      body: { parts: {}, expected_revision: null },
      abortSignal: controller.signal,
      servicePromptConfig
    })
    const rejection = expect(pending).rejects.toMatchObject({
      name: "AbortError",
      code: "REQUEST_ABORTED"
    })

    await dispatched
    const requestMessage = mocks.sendMessage.mock.calls.find(
      ([message]) => message?.type === "tldw:request"
    )?.[0]
    controller.abort()
    await rejection

    expect(requestMessage?.payload?.requestId).toEqual(expect.any(String))
    expect(requestMessage?.payload).not.toHaveProperty("abortSignal")
    expect(mocks.sendMessage).toHaveBeenCalledWith({
      type: "tldw:cancel-request",
      payload: { requestId: requestMessage.payload.requestId }
    })
    resolveWorkerRequest({ ok: true, status: 200, data: { revision: "late" } })
    await Promise.resolve()
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it.each(["list", "detail"] as const)("cancels a scoped Workspace %s read in the extension worker", async (kind) => {
    const { expectedUserId, ...config } = declareManualScope("https://api.example.com", 7)
    const controller = new AbortController()
    const options = { requestScope: { config, userId: expectedUserId }, signal: controller.signal }
    let finish!: (value: unknown) => void
    mocks.sendMessage.mockImplementation((message: { type?: string }) =>
      message.type === "tldw:cancel-request"
        ? Promise.resolve({ ok: true, cancelled: true })
        : new Promise(resolve => { finish = resolve })
    )
    const { workspaceApiMethods } = await import("@/services/tldw/domains/workspace-api")
    const pending = kind === "list"
      ? workspaceApiMethods.listWorkspaces(options)
      : workspaceApiMethods.getWorkspaceContext("ws-1", options)
    const rejection = expect(pending).rejects.toMatchObject({ name: "AbortError" })

    await vi.waitFor(() => expect(mocks.sendMessage).toHaveBeenCalled())
    const request = mocks.sendMessage.mock.calls[0][0]
    expect(request).toMatchObject({
      type: "tldw:request",
      payload: {
        path: kind === "list" ? "/api/v1/workspaces/" : "/api/v1/workspaces/ws-1/context",
        method: "GET",
        servicePromptConfig: { ...config, expectedUserId: 7 },
        requestId: expect.any(String)
      }
    })

    controller.abort()
    await rejection
    expect(mocks.sendMessage).toHaveBeenCalledWith({
      type: "tldw:cancel-request",
      payload: { requestId: request.payload.requestId }
    })
    finish({ ok: true, status: 200, data: { items: [], total: 0 } })
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it("cancels a scoped worker request when its runtime response times out", async () => {
    vi.useFakeTimers()
    const servicePromptConfig = declareManualScope("https://api.example.com", 7)
    let enterWorker!: () => void
    const dispatched = new Promise<void>((resolve) => { enterWorker = resolve })
    mocks.sendMessage.mockImplementation((message: { type?: string }) => {
      if (message.type === "tldw:cancel-request") {
        return Promise.resolve({ ok: true, cancelled: true })
      }
      enterWorker()
      return new Promise(() => undefined)
    })
    const controller = new AbortController()
    const { bgRequest } = await importProxy()
    const pending = bgRequest({
      path: "/api/v1/service-prompts/chat.rag.answer",
      method: "PUT",
      body: { parts: {}, expected_revision: null },
      timeoutMs: 100,
      abortSignal: controller.signal,
      servicePromptConfig
    })
    const rejection = expect(pending).rejects.toThrow(
      "Extension messaging timeout"
    )
    await dispatched
    const requestMessage = mocks.sendMessage.mock.calls.find(
      ([message]) => message?.type === "tldw:request"
    )?.[0]

    await vi.advanceTimersByTimeAsync(5001)
    await rejection

    expect(mocks.sendMessage).toHaveBeenCalledWith({
      type: "tldw:cancel-request",
      payload: { requestId: requestMessage.payload.requestId }
    })
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it("does not fall back to direct upload when background returns non-2xx", async () => {
    mocks.sendMessage.mockResolvedValue({
      ok: false,
      status: 400,
      error: "bad request",
      data: { detail: "invalid" }
    })

    const { bgUpload } = await importProxy()

    await expect(
      bgUpload({
        path: "/api/v1/media/add",
        method: "POST",
        fields: { title: "example" }
      })
    ).rejects.toMatchObject({ status: 400 })
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it("does not replay a scoped upload when the response port closes ambiguously", async () => {
    mocks.sendMessage.mockRejectedValue(
      new Error("The message port closed before a response was received.")
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { id: "duplicate-ingest" }
    })
    const { bgUpload } = await importProxy()

    await expect(bgUpload({
      path: "/api/v1/media/add",
      method: "POST",
      fields: { urls: ["https://example.com"] },
      servicePromptConfig: {
        serverUrl: "https://api.example.com",
        authMode: "multi-user",
        expectedUserId: 7
      }
    })).rejects.toThrow(/message port closed/i)

    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it("bypasses extension messaging for direct-preferred uploads", async () => {
    mocks.sendMessage.mockResolvedValue({
      ok: true,
      status: 200,
      data: { via: "runtime" }
    })
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { via: "direct" }
    })

    const { bgUpload } = await importProxy()

    await expect(
      bgUpload({
        path: "/api/v1/media/ingest/jobs",
        method: "POST",
        fields: { media_type: "document" },
        preferDirect: true
      })
    ).resolves.toEqual({ via: "direct" })

    expect(mocks.sendMessage).not.toHaveBeenCalled()
    expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
  })

  it("hydrates an origin-bound session key for direct uploads without persisting it", async () => {
    const persistentConfig = {
      serverUrl: "https://api.example.test",
      authMode: "single-user",
      authSource: "manual",
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: "https://api.example.test"
    }
    mocks.storageGet.mockImplementation(async (key: string) =>
      key === "tldwConfig" ? persistentConfig : null
    )
    mocks.sessionStorageGet.mockImplementation(async (key: string) =>
      key === "tldwManualSessionApiKey"
        ? {
            apiKey: "session-upload-key",
            credentialSource: "manual",
            apiKeyPersistence: "session",
            apiKeyServerOrigin: "https://api.example.test"
          }
        : null
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { ok: true }
    })

    const { bgUpload } = await importProxy()
    await bgUpload({
      path: "/api/v1/media/ingest/jobs",
      method: "POST",
      fields: { media_type: "document" },
      preferDirect: true
    })

    const runtime = mocks.tldwRequest.mock.calls[0]?.[1] as {
      getConfig: () => Promise<Record<string, unknown>>
    }
    await expect(runtime.getConfig()).resolves.toMatchObject({
      apiKey: "session-upload-key"
    })
    expect(persistentConfig).not.toHaveProperty("apiKey")
    expect(mocks.storageSet).not.toHaveBeenCalledWith(
      "tldwConfig",
      expect.objectContaining({ apiKey: "session-upload-key" })
    )
  })

  it("hydrates an origin-bound session key for direct HTTP streams without persisting it", async () => {
    const persistentConfig = {
      serverUrl: "https://api.example.test",
      authMode: "single-user",
      authSource: "manual",
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: "https://api.example.test"
    }
    mocks.sendMessage.mockResolvedValue({ ok: false })
    mocks.storageGet.mockImplementation(async (key: string) =>
      key === "tldwConfig" ? persistentConfig : null
    )
    mocks.sessionStorageGet.mockImplementation(async (key: string) =>
      key === "tldwManualSessionApiKey"
        ? {
            apiKey: "session-stream-key",
            credentialSource: "manual",
            apiKeyPersistence: "session",
            apiKeyServerOrigin: "https://api.example.test"
          }
        : null
    )
    const fetchSpy = vi.fn<typeof fetch>(async () =>
      new Response('data: {"ok":true}\n\ndata: [DONE]\n\n', {
        status: 200,
        headers: { "content-type": "text/event-stream" }
      })
    )
    vi.stubGlobal("fetch", fetchSpy as any)

    try {
      const { bgStream } = await importProxy()
      const chunks: string[] = []
      for await (const chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        body: { stream: true }
      })) {
        chunks.push(chunk)
      }

      expect(chunks).toContain('{"ok":true}')
      const headers = new Headers(fetchSpy.mock.calls[0]?.[1]?.headers)
      expect(headers.get("X-API-KEY")).toBe("session-stream-key")
      expect(persistentConfig).not.toHaveProperty("apiKey")
      expect(mocks.storageSet).not.toHaveBeenCalledWith(
        "tldwConfig",
        expect.objectContaining({ apiKey: "session-stream-key" })
      )
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it.each(["POST", "PATCH"])(
    "uses cookie auth with current CSRF for direct %s streams",
    async (method) => {
      const previousMode = process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
      process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = "quickstart"
      document.cookie = "csrf_token=stream-csrf; Path=/"
      mocks.sendMessage.mockResolvedValue({ ok: false })
      mocks.storageGet.mockImplementation(async (key: string) => {
        if (key === "tldwConfig") {
          return {
            serverUrl: "https://remote.example.test",
            authMode: "single-user",
            authSource: "manual",
            apiKey: "preserved-remote-key",
            credentialSource: "manual",
            apiKeyPersistence: "device",
            apiKeyServerOrigin: "https://remote.example.test"
          }
        }
        if (key === "tldwCookieSessionConfig") {
          return {
            serverUrl: window.location.origin,
            authMode: "single-user",
            authSource: "cookie-session"
          }
        }
        return null
      })
      const fetchSpy = vi.fn<typeof fetch>(async () =>
        new Response("data: [DONE]\n\n", {
          status: 200,
          headers: { "content-type": "text/event-stream" }
        })
      )
      vi.stubGlobal("fetch", fetchSpy as any)

      try {
        const { bgStream } = await importProxy()
        for await (const _chunk of bgStream({
          path: "/api/v1/chat/completions",
          method: method as "POST",
          headers: {
            "X-API-KEY": "stale-key",
            Authorization: "Bearer stale-token",
            "X-CSRF-Token": "stale-csrf"
          },
          body: { stream: true }
        })) {
          // no-op
        }

        const headers = new Headers(fetchSpy.mock.calls[0]?.[1]?.headers)
        expect(headers.get("X-CSRF-Token")).toBe("stream-csrf")
        expect(headers.has("X-API-KEY")).toBe(false)
        expect(headers.has("Authorization")).toBe(false)
      } finally {
        vi.unstubAllGlobals()
        document.cookie = "csrf_token=; Max-Age=0; Path=/"
        if (previousMode === undefined) {
          delete process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
        } else {
          process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = previousMode
        }
      }
    }
  )

  it("appends multiple named files for direct-preferred uploads", async () => {
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { ok: true }
    })

    const { bgUpload } = await importProxy()
    const source = Uint8Array.from([1, 2, 3])
    const target = Uint8Array.from([4, 5, 6])

    await bgUpload({
      path: "/api/v1/audio/voice-conversion",
      method: "POST",
      fields: { response_format: "wav", stream: false },
      files: [
        {
          fieldName: "source_audio",
          name: "source.wav",
          type: "audio/wav",
          data: source
        },
        {
          fieldName: "target_voice",
          name: "target.wav",
          type: "audio/wav",
          data: target
        }
      ],
      preferDirect: true,
      responseType: "arrayBuffer"
    })

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
    const requestPayload = mocks.tldwRequest.mock.calls[0][0] as { body?: FormData; responseType?: string }
    expect(requestPayload.responseType).toBe("arrayBuffer")
    const body = requestPayload.body as FormData
    expect(body.get("response_format")).toBe("wav")
    expect(body.get("stream")).toBe("false")
    expect(body.get("source_audio")).toBeInstanceOf(Blob)
    expect(body.get("target_voice")).toBeInstanceOf(Blob)
  })

  it("appends the original browser File to direct multipart without extension serialization", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true, status: 200, data: { ok: true } })
    mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: { ok: true } })
    const { bgUpload } = await importProxy()
    const directFile = new File(["example"], "scan.pdf", { type: "application/pdf" })
    const abortSignal = new AbortController().signal
    await bgUpload({
      path: "/api/v1/media/ingest/jobs",
      method: "POST",
      fileFieldName: "files",
      directFile,
      abortSignal,
      timeoutMs: 20 * 60_000,
    })
    expect(mocks.sendMessage).not.toHaveBeenCalled()
    const request = mocks.tldwRequest.mock.calls[0][0]
    expect(request).toMatchObject({ abortSignal, timeoutMs: 20 * 60_000 })
    expect((request.body as FormData).getAll("files")).toEqual([directFile])
    expect((request.body as FormData).get("files")).toBe(directFile)
    expect((request.body as FormData).has("file")).toBe(false)
  })

  it("uploads one large file when the canonical multipart field is explicit", async () => {
    mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: { ok: true } })
    const { bgUpload } = await importProxy()
    const bytes = new Uint8Array(5820016)
    await bgUpload({
      path: "/api/v1/media/process-pdfs", method: "POST", preferDirect: true,
      fileFieldName: "files", file: { name: "scan.pdf", type: "application/pdf", data: bytes }
    })
    const body = mocks.tldwRequest.mock.calls[0][0].body as FormData
    expect(body.getAll("files")).toHaveLength(1)
    expect((body.get("files") as Blob).size).toBe(bytes.byteLength)
    expect(body.has("file")).toBe(false)
  })

  it("preserves a below-limit native quickstart File exactly once with an explicit field", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "quickstart")
    mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: { accepted: true } })
    const { bgUpload } = await importProxy()
    const directFile = new File([new Uint8Array(127 * 1024 * 1024)], "scan.pdf", { type: "application/pdf" })
    try {
      await expect(bgUpload({ path: "/api/v1/media/ingest/jobs", directFile, fileFieldName: "files" })).resolves.toEqual({ accepted: true })
      expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
      const body = mocks.tldwRequest.mock.calls[0][0].body as FormData
      expect([...body.keys()]).toEqual(["files"])
      expect(body.get("files")).toBe(directFile)
      expect(mocks.sendMessage).not.toHaveBeenCalled()
    } finally { vi.unstubAllEnvs() }
  })

  it.each([
    { label: "explicit file bytes", mib: 129, fileFieldName: "files" },
    { label: "multipart framing", mib: 128, fileFieldName: "files" },
    { label: "default duplicate alias", mib: 65, fileFieldName: undefined }
  ])("rejects native quickstart $label overflow before any transport", async ({ mib, fileFieldName }) => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "quickstart")
    mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: {} })
    const fetchSpy = vi.spyOn(globalThis, "fetch")
    const { bgUpload } = await importProxy()
    const directFile = new File([new Uint8Array(mib * 1024 * 1024)], "scan.pdf", { type: "application/pdf" })
    try {
      await expect(bgUpload({ path: "/api/v1/media/ingest/jobs", directFile, fileFieldName })).rejects.toMatchObject({ status: 413 })
      expect(mocks.tldwRequest).not.toHaveBeenCalled()
      expect(mocks.sendMessage).not.toHaveBeenCalled()
      expect(fetchSpy).not.toHaveBeenCalled()
    } finally { vi.unstubAllEnvs() }
  })

  it("bounds only the selected native quickstart File when byte inputs are also supplied", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "quickstart")
    mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: {} })
    const { bgUpload } = await importProxy()
    const directFile = new File(["selected"], "scan.pdf", { type: "application/pdf" })
    const ignoredFile = { name: "ignored.zip", data: new Uint8Array(129 * 1024 * 1024) }
    try {
      await bgUpload({ path: "/api/v1/media/ingest/jobs", directFile, fileFieldName: "files", file: ignoredFile, files: [ignoredFile] })
      expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
      const body = mocks.tldwRequest.mock.calls[0][0].body as FormData
      expect([...body.keys()]).toEqual(["files"])
      expect(body.get("files")).toBe(directFile)
      expect(mocks.sendMessage).not.toHaveBeenCalled()
    } finally { vi.unstubAllEnvs() }
  })

  it("preserves the non-quickstart native upload path above the quickstart cap", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "advanced")
    mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: {} })
    const { bgUpload } = await importProxy()
    const directFile = new File([new Uint8Array(129 * 1024 * 1024)], "scan.pdf", { type: "application/pdf" })
    try {
      await bgUpload({ path: "/api/v1/media/ingest/jobs", directFile, fileFieldName: "files" })
      expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
      expect((mocks.tldwRequest.mock.calls[0][0].body as FormData).get("files")).toBe(directFile)
      expect(mocks.sendMessage).not.toHaveBeenCalled()
    } finally { vi.unstubAllEnvs() }
  })

  it.each(["single", "legacy-alias", "fields"])("rejects oversized quickstart multipart %s before dispatch", async kind => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "quickstart")
    mocks.runtimeId = null
    const { bgUpload } = await importProxy()
    const file = { name: "archive.zip", type: "application/zip", data: new Uint8Array((kind === "single" ? 129 : kind === "legacy-alias" ? 65 : 0) * 1024 * 1024) }
    try {
      await expect(bgUpload({ path: "/api/v1/chatbooks/import", method: "POST", file,
        ...(kind === "legacy-alias" ? {} : { fileFieldName: "file" }),
        fields: kind === "fields" ? { padding: "€".repeat(43 * 1024 * 1024) } : {} })).rejects.toMatchObject({ status: 413 })
      expect(mocks.tldwRequest).not.toHaveBeenCalled()
      expect(mocks.sendMessage).not.toHaveBeenCalled()
    } finally { vi.unstubAllEnvs() }
  })

  it("preserves a supported quickstart upload larger than10MiB exactly once", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "quickstart")
    mocks.runtimeId = null
    mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: {} })
    const { bgUpload } = await importProxy()
    const bytes = new Uint8Array(11 * 1024 * 1024)
    try {
      await bgUpload({ path: "/api/v1/chatbooks/import", method: "POST", fileFieldName: "file", file: { name: "archive.zip", data: bytes } })
      const form = mocks.tldwRequest.mock.calls[0][0].body as FormData
      expect([...form.keys()]).toEqual(["file"])
      expect((form.get("file") as Blob).size).toBe(bytes.length)
    } finally { vi.unstubAllEnvs() }
  })

  it("counts multipart newline normalization when bounding field bytes", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "quickstart")
    mocks.runtimeId = null
    const { bgUpload } = await importProxy()
    try {
      await expect(bgUpload({ path: "/api/v1/chatbooks/import", method: "POST", fields: { padding: "\n".repeat(65 * 1024 * 1024) } })).rejects.toMatchObject({ status: 413 })
      expect(mocks.tldwRequest).not.toHaveBeenCalled()
    } finally { vi.unstubAllEnvs() }
  })

  it("bounds a quickstart direct fallback after a proven missing extension receiver", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "quickstart")
    mocks.sendMessage.mockRejectedValue(new Error("Could not establish connection. Receiving end does not exist."))
    const { bgUpload } = await importProxy()
    try {
      await expect(bgUpload({ path: "/api/v1/chatbooks/import", method: "POST", fileFieldName: "file", file: { name: "archive.zip", data: new Uint8Array(129 * 1024 * 1024) } })).rejects.toMatchObject({ status: 413 })
      expect(mocks.tldwRequest).not.toHaveBeenCalled()
    } finally { vi.unstubAllEnvs() }
  })

  it("appends single direct-fallback uploads to files and the legacy file alias", async () => {
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { ok: true }
    })

    const { bgUpload } = await importProxy()

    await bgUpload({
      path: "/api/v1/media/add",
      method: "POST",
      file: {
        name: "clip.wav",
        type: "audio/wav",
        data: Uint8Array.from([7, 8, 9])
      },
      preferDirect: true
    })

    const requestPayload = mocks.tldwRequest.mock.calls[0][0] as { body?: FormData }
    const body = requestPayload.body as FormData
    expect(body.get("files")).toBeInstanceOf(Blob)
    expect(body.get("file")).toBeInstanceOf(Blob)
  })

  it("forwards multiple files through extension upload messaging", async () => {
    mocks.sendMessage.mockResolvedValue({
      ok: true,
      status: 200,
      data: { ok: true }
    })

    const { bgUpload } = await importProxy()
    await bgUpload({
      path: "/api/v1/audio/voice-conversion",
      method: "POST",
      files: [
        {
          fieldName: "source_audio",
          name: "source.wav",
          type: "audio/wav",
          data: Uint8Array.from([1])
        },
        {
          fieldName: "target_voice",
          name: "target.wav",
          type: "audio/wav",
          data: Uint8Array.from([2])
        }
      ],
      responseType: "arrayBuffer"
    })

    expect(mocks.sendMessage).toHaveBeenCalledWith(
      expect.objectContaining({
        type: "tldw:upload",
        payload: expect.objectContaining({
          responseType: "arrayBuffer",
          files: [
            expect.objectContaining({ fieldName: "source_audio", name: "source.wav" }),
            expect.objectContaining({ fieldName: "target_voice", name: "target.wav" })
          ]
        })
      })
    )
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  // Chrome passes extension messages as JSON, so the worker gets what a JSON
  // round trip leaves. It reads bytes as a number array or a base64 data: URL.
  const bytesAfterChromeMessaging = (sent: unknown): number[] => {
    const data = JSON.parse(JSON.stringify(sent))
    if (Array.isArray(data)) return data
    if (typeof data === "string" && /^data:[^,]*;base64,/.test(data)) {
      return Array.from(Buffer.from(data.slice(data.indexOf(",") + 1), "base64"))
    }
    return []
  }

  it.each([
    ["a Uint8Array", (bytes: Uint8Array) => bytes],
    ["an ArrayBuffer", (bytes: Uint8Array) => bytes.slice().buffer]
  ])("sends a file given as %s so its bytes survive Chrome messaging", async (_kind, wrap) => {
    mocks.sendMessage.mockResolvedValue({ ok: true, status: 201, data: { ok: true } })
    const bytes = Uint8Array.from([137, 80, 78, 71, 0, 255])

    const { bgUpload } = await importProxy()
    await bgUpload({
      path: "/api/v1/notes/n1/attachments" as "/api/v1/media/add",
      method: "POST",
      fileFieldName: "file",
      file: { name: "shot.png", type: "image/png", data: wrap(bytes) }
    })

    const payload = mocks.sendMessage.mock.calls[0]?.[0]?.payload
    expect(bytesAfterChromeMessaging(payload.file.data)).toEqual(Array.from(bytes))
  })

  it("sends each of several files so its bytes survive Chrome messaging", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true, status: 200, data: { ok: true } })

    const { bgUpload } = await importProxy()
    await bgUpload({
      path: "/api/v1/audio/voice-conversion",
      method: "POST",
      files: [
        { fieldName: "source_audio", name: "source.wav", type: "audio/wav", data: Uint8Array.from([1, 2]) },
        { fieldName: "target_voice", name: "target.wav", type: "audio/wav", data: Uint8Array.from([3]).buffer }
      ]
    })

    const files = mocks.sendMessage.mock.calls[0]?.[0]?.payload.files
    expect(files.map((item: { data: unknown }) => bytesAfterChromeMessaging(item.data))).toEqual([[1, 2], [3]])
  })

  it("forwards captured scope controls through extension upload messaging", async () => {
    mocks.sendMessage.mockResolvedValue({
      ok: true,
      status: 200,
      data: { ok: true }
    })
    const controller = new AbortController()
    const servicePromptConfig = {
      serverUrl: "https://api.example.com",
      authMode: "multi-user" as const
    }

    const { bgUpload } = await importProxy()
    await bgUpload({
      path: "/api/v1/media/add",
      method: "POST",
      fields: { urls: ["https://example.com"] },
      headers: { "X-TLDW-Expected-User-ID": "42" },
      abortSignal: controller.signal,
      servicePromptConfig
    })

    expect(mocks.sendMessage).toHaveBeenCalledWith({
      type: "tldw:upload",
      payload: expect.objectContaining({
        path: "/api/v1/media/add",
        method: "POST",
        headers: { "X-TLDW-Expected-User-ID": "42" },
        servicePromptConfig
      })
    })
    expect(mocks.sendMessage.mock.calls[0]?.[0]?.payload).not.toHaveProperty(
      "abortSignal"
    )
  })

  it.each([
    "/api/v1/chats/%2e%2e/messages",
    "/api/v1/chats/chat%2fid/messages",
    "/api/v1/chats/chat%5cid/messages"
  ])("does not dispatch a scoped upload to ambiguous pathname %s", async (path) => {
    const { bgUpload } = await importProxy()

    await expect(bgUpload({
      path: path as "/api/v1/media/add",
      method: "POST",
      servicePromptConfig: {
        serverUrl: "https://api.example.com",
        authMode: "multi-user"
      }
    })).rejects.toThrow(/Service Prompt config/i)

    expect(mocks.sendMessage).not.toHaveBeenCalled()
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it("cancels a scoped worker upload while waiting for its response", async () => {
    let resolveWorkerUpload!: (value: unknown) => void
    mocks.sendMessage.mockImplementation((message: { type?: string }) => {
      if (message.type === "tldw:cancel-request") {
        return Promise.resolve({ ok: true, cancelled: true })
      }
      return new Promise((resolve) => {
        resolveWorkerUpload = resolve
      })
    })
    const controller = new AbortController()

    const { bgUpload } = await importProxy()
    const pending = bgUpload({
      path: "/api/v1/media/add",
      method: "POST",
      fields: { urls: ["https://example.com"] },
      abortSignal: controller.signal,
      servicePromptConfig: {
        serverUrl: "https://api.example.com",
        authMode: "multi-user"
      }
    })
    const rejection = expect(pending).rejects.toMatchObject({
      name: "AbortError",
      code: "REQUEST_ABORTED"
    })
    await Promise.resolve()
    const uploadMessage = mocks.sendMessage.mock.calls.find(
      ([message]) => message?.type === "tldw:upload"
    )?.[0]
    controller.abort()

    await rejection
    expect(uploadMessage?.payload?.requestId).toEqual(expect.any(String))
    expect(uploadMessage?.payload).not.toHaveProperty("abortSignal")
    expect(mocks.sendMessage).toHaveBeenCalledWith({
      type: "tldw:cancel-request",
      payload: { requestId: uploadMessage.payload.requestId }
    })
    resolveWorkerUpload({ ok: true, status: 200, data: { persisted: true } })
    await Promise.resolve()
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it("cancels a scoped worker upload when its runtime response times out", async () => {
    vi.useFakeTimers()
    mocks.sendMessage.mockImplementation((message: { type?: string }) =>
      message.type === "tldw:cancel-request"
        ? Promise.resolve({ ok: true, cancelled: true })
        : new Promise(() => undefined)
    )
    const controller = new AbortController()
    const { bgUpload } = await importProxy()
    const pending = bgUpload({
      path: "/api/v1/media/add",
      method: "POST",
      fields: { urls: ["https://example.com"] },
      timeoutMs: 100,
      abortSignal: controller.signal,
      servicePromptConfig: {
        serverUrl: "https://api.example.com",
        authMode: "multi-user"
      }
    })
    const rejection = expect(pending).rejects.toThrow(
      "Extension messaging timeout"
    )
    await Promise.resolve()
    const uploadMessage = mocks.sendMessage.mock.calls.find(
      ([message]) => message?.type === "tldw:upload"
    )?.[0]

    await vi.advanceTimersByTimeAsync(5001)
    await rejection

    expect(mocks.sendMessage).toHaveBeenCalledWith({
      type: "tldw:cancel-request",
      payload: { requestId: uploadMessage.payload.requestId }
    })
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it("does not dispatch an extension upload for an already-aborted scope", async () => {
    const controller = new AbortController()
    controller.abort()

    const { bgUpload } = await importProxy()
    await expect(bgUpload({
      path: "/api/v1/media/add",
      method: "POST",
      fields: { urls: ["https://example.com"] },
      abortSignal: controller.signal
    })).rejects.toMatchObject({
      name: "AbortError",
      code: "REQUEST_ABORTED"
    })

    expect(mocks.sendMessage).not.toHaveBeenCalled()
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it("forwards captured scope controls to direct uploads", async () => {
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { ok: true }
    })
    mocks.storageGet.mockImplementation(async (key: string) =>
      key === "tldwConfig"
        ? {
            serverUrl: "https://api.example.com",
            authMode: "multi-user",
            accessToken: "current-token"
          }
        : null
    )
    const controller = new AbortController()
    const servicePromptConfig = {
      serverUrl: "https://api.example.com",
      authMode: "multi-user" as const
    }

    const { bgUpload } = await importProxy()
    await bgUpload({
      path: "/api/v1/media/add",
      method: "POST",
      fields: { urls: ["https://example.com"] },
      headers: { "X-TLDW-Expected-User-ID": "42" },
      abortSignal: controller.signal,
      servicePromptConfig,
      preferDirect: true
    })

    expect(mocks.tldwRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/media/add",
        method: "POST",
        headers: { "X-TLDW-Expected-User-ID": "42" },
        abortSignal: controller.signal
      }),
      expect.objectContaining({ getConfig: expect.any(Function) })
    )
    const runtime = mocks.tldwRequest.mock.calls[0]?.[1]
    await expect(runtime.getConfig()).resolves.toMatchObject({
      serverUrl: "https://api.example.com",
      accessToken: "current-token"
    })
  })

  it("does not fall back to direct upload on POST extension timeout", async () => {
    vi.useFakeTimers()
    mocks.sendMessage.mockImplementation(() => new Promise(() => undefined))

    const { bgUpload } = await importProxy()
    const pending = bgUpload({
      path: "/api/v1/media/add",
      method: "POST",
      fields: { title: "example" },
      timeoutMs: 100
    })
    const assertion = expect(pending).rejects.toThrow("Extension messaging timeout")

    await vi.advanceTimersByTimeAsync(5001)

    await assertion
    expect(mocks.tldwRequest).not.toHaveBeenCalled()
  })

  it("does not directly upload after a same-target single-user API-key change", async () => {
    mocks.storageGet.mockImplementation(async (key: string) =>
      key === "tldwConfig"
        ? {
            serverUrl: "https://api.example.com",
            authMode: "single-user",
            authSource: "manual",
            credentialSource: "manual",
            apiKeyPersistence: "device",
            apiKeyServerOrigin: "https://api.example.com",
            apiKey: "changed-account-key"
          }
        : null
    )
    mocks.tldwRequest.mockImplementation(async (_request, runtime) => {
      await runtime.getConfig()
      return { ok: true, status: 200, data: { id: "wrong-account-write" } }
    })
    const { bgUpload } = await importProxy()

    await expect(bgUpload({
      path: "/api/v1/media/add",
      method: "POST",
      fields: { urls: ["https://example.com"] },
      preferDirect: true,
      servicePromptConfig: {
        serverUrl: "https://api.example.com",
        authMode: "single-user",
        authSource: "manual",
        expectedSingleUserApiKeyScope: deriveSingleUserApiKeyCredentialScope(
          "single-user",
          "captured-account-key"
        )!
      }
    })).rejects.toMatchObject({
      status: 412,
      details: { detail: { code: "request_config_scope_changed" } }
    })

    expect(mocks.sendMessage).not.toHaveBeenCalled()
    expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
  })

  it("sanitizes opted-in RAG direct-stream non-2xx failures before throwing", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: false })
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "http://127.0.0.1:8000",
          authMode: "single-user",
          apiKey: "not-a-real-key",
          credentialSource: "manual",
          apiKeyPersistence: "device",
          apiKeyServerOrigin: "http://127.0.0.1:8000"
        }
      }
      return null
    })
    const rawSentinel =
      "sk-RAW_DIRECT_STREAM_KEY at /RAW_DIRECT_STREAM_PATH/provider.json"
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            detail: {
              error_code: "credential_store_unavailable",
              message: rawSentinel,
              api_key: "RAW_DIRECT_STREAM_KEY",
              upstream_url: "https://RAW_DIRECT_STREAM_URL.example/v1"
            },
            raw_body: "RAW_DIRECT_STREAM_BODY"
          }),
          {
            status: 503,
            headers: { "content-type": "application/json" }
          }
        )
      )
    )

    let caught: unknown
    try {
      const { chatRagMethods } = await import(
        "@/services/tldw/domains/chat-rag"
      )
      for await (const _chunk of chatRagMethods.ragSearchStream.call(
        { normalizeRagQuery: (query: string) => query } as any,
        "direct provider failure"
      )) {
        // no-op
      }
    } catch (error) {
      caught = error
    } finally {
      vi.unstubAllGlobals()
    }

    expect(caught).toMatchObject({
      status: 503,
      code: "credential_store_unavailable",
      message: "Provider credential storage is temporarily unavailable.",
      details: {
        detail: {
          error_code: "credential_store_unavailable",
          message: "Provider credential storage is temporarily unavailable."
        }
      }
    })
    expect(JSON.stringify(caught)).not.toMatch(
      /RAW_DIRECT_STREAM_(?:BODY|KEY|PATH|URL)/
    )
    expect((caught as Error).message).not.toContain(rawSentinel)
  })

  it("sanitizes opted-in RAG extension stream error messages before throwing", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true })
    const onMessageListeners = new Set<(msg: any) => void>()
    const onDisconnectListeners = new Set<() => void>()
    const port = {
      onMessage: {
        addListener: (listener: (msg: any) => void) =>
          onMessageListeners.add(listener),
        removeListener: (listener: (msg: any) => void) =>
          onMessageListeners.delete(listener)
      },
      onDisconnect: {
        addListener: (listener: () => void) =>
          onDisconnectListeners.add(listener),
        removeListener: (listener: () => void) =>
          onDisconnectListeners.delete(listener)
      },
      postMessage: vi.fn(() => {
        onMessageListeners.forEach((listener) =>
          listener({
            event: "error",
            status: 502,
            message: "RAW_EXTENSION_STREAM_MESSAGE",
            details: {
              details: {
                detail: {
                  error_code: "provider_authentication_failed",
                  message: "RAW_EXTENSION_STREAM_BODY",
                  api_key: "RAW_EXTENSION_STREAM_KEY",
                  debug_path: "/RAW_EXTENSION_STREAM_PATH/provider.json"
                }
              },
              upstream_url: "https://RAW_EXTENSION_STREAM_URL.example/v1"
            }
          })
        )
      }),
      disconnect: vi.fn(() => {
        onDisconnectListeners.forEach((listener) => listener())
      })
    }
    mocks.connect.mockReturnValue(port as any)
    const fetchSpy = vi.fn()
    vi.stubGlobal("fetch", fetchSpy)

    let caught: unknown
    try {
      const { chatRagMethods } = await import(
        "@/services/tldw/domains/chat-rag"
      )
      for await (const _chunk of chatRagMethods.ragSearchStream.call(
        { normalizeRagQuery: (query: string) => query } as any,
        "extension provider failure"
      )) {
        // no-op
      }
    } catch (error) {
      caught = error
    } finally {
      vi.unstubAllGlobals()
    }

    expect(caught).toMatchObject({
      status: 502,
      code: "provider_authentication_failed",
      message:
        "The selected provider credentials could not be authenticated.",
      details: {
        detail: {
          error_code: "provider_authentication_failed",
          message:
            "The selected provider credentials could not be authenticated."
        }
      }
    })
    expect(JSON.stringify(caught)).not.toMatch(
      /RAW_EXTENSION_STREAM_(?:BODY|KEY|MESSAGE|PATH|URL)/
    )
    expect(port.postMessage).toHaveBeenCalledWith(
      expect.objectContaining({ sanitizeRagProviderStreamError: true })
    )
    expect(fetchSpy).not.toHaveBeenCalled()
  })

  it("sanitizes opted-in RAG early stream transport errors without replay", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true })
    const port = {
      onMessage: {
        addListener: vi.fn(),
        removeListener: vi.fn()
      },
      onDisconnect: {
        addListener: vi.fn(),
        removeListener: vi.fn()
      },
      postMessage: vi.fn(() => {
        throw new Error(
          "Failed to fetch https://RAW_EARLY_STREAM_URL.example/v1 with sk-RAW_EARLY_STREAM_KEY"
        )
      }),
      disconnect: vi.fn()
    }
    mocks.connect.mockReturnValue(port as any)
    const fetchSpy = vi.fn()
    vi.stubGlobal("fetch", fetchSpy)

    let caught: unknown
    try {
      const { chatRagMethods } = await import(
        "@/services/tldw/domains/chat-rag"
      )
      for await (const _chunk of chatRagMethods.ragSearchStream.call(
        { normalizeRagQuery: (query: string) => query } as any,
        "early transport failure"
      )) {
        // no-op
      }
    } catch (error) {
      caught = error
    } finally {
      vi.unstubAllGlobals()
    }

    expect(caught).toMatchObject({
      code: "STREAM_INTERRUPTED",
      message: "Cannot reach server. Check your connection and try again."
    })
    expect((caught as { status?: number }).status).toBeUndefined()
    expect(JSON.stringify(caught)).not.toMatch(
      /RAW_EARLY_STREAM_(?:KEY|URL)/
    )
    expect(port.postMessage).toHaveBeenCalledTimes(1)
    expect(fetchSpy).not.toHaveBeenCalled()
  })

  it("sanitizes opted-in RAG partial-stream interruption payloads", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true })
    const onMessageListeners = new Set<(msg: any) => void>()
    const onDisconnectListeners = new Set<() => void>()
    const port = {
      onMessage: {
        addListener: (listener: (msg: any) => void) =>
          onMessageListeners.add(listener),
        removeListener: (listener: (msg: any) => void) =>
          onMessageListeners.delete(listener)
      },
      onDisconnect: {
        addListener: (listener: () => void) =>
          onDisconnectListeners.add(listener),
        removeListener: (listener: () => void) =>
          onDisconnectListeners.delete(listener)
      },
      postMessage: vi.fn(() => {
        onMessageListeners.forEach((listener) =>
          listener({
            event: "data",
            data: '{"type":"delta","text":"partial"}'
          })
        )
        onMessageListeners.forEach((listener) =>
          listener({
            event: "error",
            message: "RAW_PARTIAL_STREAM_MESSAGE",
            details: {
              detail: {
                error_code: "provider_unavailable",
                message: "RAW_PARTIAL_STREAM_BODY",
                api_key: "RAW_PARTIAL_STREAM_KEY",
                debug_path: "/RAW_PARTIAL_STREAM_PATH/provider.json"
              }
            }
          })
        )
      }),
      disconnect: vi.fn(() => {
        onDisconnectListeners.forEach((listener) => listener())
      })
    }
    mocks.connect.mockReturnValue(port as any)
    const fetchSpy = vi.fn()
    vi.stubGlobal("fetch", fetchSpy)

    const chunks: unknown[] = []
    try {
      const { chatRagMethods } = await import(
        "@/services/tldw/domains/chat-rag"
      )
      for await (const chunk of chatRagMethods.ragSearchStream.call(
        { normalizeRagQuery: (query: string) => query } as any,
        "partial provider failure"
      )) {
        chunks.push(chunk)
      }
    } finally {
      vi.unstubAllGlobals()
    }

    expect(chunks[0]).toEqual({ type: "delta", text: "partial" })
    expect(chunks[1]).toMatchObject({
      event: "stream_transport_interrupted",
      detail: "The selected provider is currently unavailable.",
      code: "provider_unavailable",
      details: {
        detail: {
          error_code: "provider_unavailable",
          message: "The selected provider is currently unavailable."
        }
      },
      partial_response_saved: true
    })
    expect(JSON.stringify(chunks)).not.toMatch(
      /RAW_PARTIAL_STREAM_(?:BODY|KEY|MESSAGE|PATH)/
    )
    expect(fetchSpy).not.toHaveBeenCalled()
  })

  it.each(["direct reader", "extension connect", "extension dispatch"])(
    "uses a client-owned RAG abort error during the %s race",
    async (transport) => {
      const controller = new AbortController()
      const rawMessage =
        "Abort raced https://RAW_ABORT_STREAM_URL.example/v1 with sk-RAW_ABORT_STREAM_KEY"
      mocks.storageGet.mockImplementation(async (key: string) => {
        if (key === "tldwConfig") {
          return {
            serverUrl: "http://127.0.0.1:8000",
            authMode: "single-user",
            apiKey: "not-a-real-key",
            credentialSource: "manual",
            apiKeyPersistence: "device",
            apiKeyServerOrigin: "http://127.0.0.1:8000"
          }
        }
        return null
      })

      const fetchSpy = vi.fn()
      if (transport === "direct reader") {
        mocks.sendMessage.mockResolvedValue({ ok: false })
        fetchSpy.mockResolvedValue({
          ok: true,
          status: 200,
          body: {
            getReader: () => ({
              read: vi.fn(() => {
                controller.abort()
                return Promise.reject(new Error(rawMessage))
              }),
              cancel: vi.fn()
            })
          }
        } as unknown as Response)
      } else {
        mocks.sendMessage.mockResolvedValue({ ok: true })
        if (transport === "extension connect") {
          mocks.connect.mockImplementation(() => {
            controller.abort()
            throw new Error(rawMessage)
          })
        } else {
          const onMessageListeners = new Set<(msg: any) => void>()
          const onDisconnectListeners = new Set<() => void>()
          mocks.connect.mockReturnValue({
            onMessage: {
              addListener: (listener: (msg: any) => void) =>
                onMessageListeners.add(listener),
              removeListener: (listener: (msg: any) => void) =>
                onMessageListeners.delete(listener)
            },
            onDisconnect: {
              addListener: (listener: () => void) =>
                onDisconnectListeners.add(listener),
              removeListener: (listener: () => void) =>
                onDisconnectListeners.delete(listener)
            },
            postMessage: vi.fn(() => {
              onMessageListeners.forEach((listener) =>
                listener({ event: "error", message: rawMessage })
              )
              controller.abort()
            }),
            disconnect: vi.fn(() => {
              onDisconnectListeners.forEach((listener) => listener())
            })
          } as any)
        }
      }
      vi.stubGlobal("fetch", fetchSpy)

      let caught: unknown
      try {
        const { chatRagMethods } = await import(
          "@/services/tldw/domains/chat-rag"
        )
        for await (const _chunk of chatRagMethods.ragSearchStream.call(
          { normalizeRagQuery: (query: string) => query } as any,
          "abort race",
          { signal: controller.signal }
        )) {
          // no-op
        }
      } catch (error) {
        caught = error
      } finally {
        vi.unstubAllGlobals()
      }

      expect(caught).toMatchObject({
        name: "AbortError",
        status: 0,
        code: "REQUEST_ABORTED",
        message: "RAG stream request was aborted."
      })
      expect(JSON.stringify(caught)).not.toMatch(
        /RAW_ABORT_STREAM_(?:KEY|URL)/
      )
      expect((caught as Error).message).not.toContain(rawMessage)
      expect(fetchSpy).toHaveBeenCalledTimes(
        transport === "direct reader" ? 1 : 0
      )
    }
  )

  it.each(["direct", "extension"].flatMap(transport => ["context", "branch"].map(kind => ({ transport, kind }))) as Array<{transport: "direct" | "extension"; kind: string}>)(
    "retains a structured native $kind refusal through the real $transport completion stream without replay",
    async ({ transport, kind }) => {
      const detail = kind === "context" ? {
        status: "unsupported_history_capability",
        code: "unsupported_history_context_world_books"
      } : { status: "stale_selection", code: "history_branch_changed", conversation_id: "owned-chat",
        parent_message_id: "old-tip", leaf_ids: ["elsewhere"], history_version: 2 }
      mocks.runtimeId = transport === "direct" ? null : "test-extension"
      mocks.storageGet.mockImplementation(async (key) =>
        key === "tldwConfig"
          ? {
              serverUrl: "http://127.0.0.1:19999",
              authMode: "single-user",
              apiKey: "synthetic-test-key",
              credentialSource: "manual",
              apiKeyPersistence: "device",
              apiKeyServerOrigin: "http://127.0.0.1:19999"
            }
          : null
      )
      mocks.sendMessage.mockResolvedValue({ ok: true })
      const listeners = new Set<(message: unknown) => void>()
      const port = {
        onMessage: {
          addListener: (listener: (message: unknown) => void) =>
            listeners.add(listener),
          removeListener: (listener: (message: unknown) => void) =>
            listeners.delete(listener)
        },
        onDisconnect: { addListener: vi.fn(), removeListener: vi.fn() },
        postMessage: vi.fn((_payload: Record<string, unknown>) => {
          for (const listener of listeners)
            listener({
              event: "error",
              message: "HTTP 409",
              status: 409,
              details: { detail }
            })
        }),
        disconnect: vi.fn()
      }
      mocks.connect.mockReturnValue(port)
      const fetchSpy = vi.fn(
        async (_input: RequestInfo | URL, _init?: RequestInit) =>
          new Response(JSON.stringify({ detail }), {
            status: 409,
            headers: { "content-type": "application/json" }
          })
      )
      vi.stubGlobal("fetch", fetchSpy)
      try {
        const { TldwApiClient } = await import("@/services/tldw/TldwApiClient")
        const client = new TldwApiClient()
        const consume = async () => {
          for await (const chunk of client.streamChatCompletion({
            model: "fixture-model",
            messages: [{ role: "user", content: "original input" }]
          })) {
            void chunk
          }
        }
        await expect(consume()).rejects.toMatchObject({
          status: 409,
          details: { detail }
        })
        expect(fetchSpy).toHaveBeenCalledTimes(transport === "direct" ? 1 : 0)
        if (transport === "extension") {
          expect(port.postMessage).toHaveBeenCalledOnce()
          expect(port.postMessage.mock.calls[0]?.[0]).toMatchObject({
            body: { stream: true }
          })
        } else {
          const body = fetchSpy.mock.calls[0]?.[1]?.body
          if (typeof body !== "string") throw new Error("Expected a JSON request body")
          expect(
            JSON.parse(body)
          ).toMatchObject({ stream: true })
        }
      } finally {
        vi.unstubAllGlobals()
      }
    }
  )

  it("does not replay a non-idempotent POST when port errors before first data chunk", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true })
    const onMessageListeners = new Set<(msg: any) => void>()
    const onDisconnectListeners = new Set<() => void>()
    const port = {
      onMessage: {
        addListener: (listener: (msg: any) => void) => onMessageListeners.add(listener),
        removeListener: (listener: (msg: any) => void) => onMessageListeners.delete(listener)
      },
      onDisconnect: {
        addListener: (listener: () => void) => onDisconnectListeners.add(listener),
        removeListener: (listener: () => void) => onDisconnectListeners.delete(listener)
      },
      postMessage: vi.fn(() => {
        onMessageListeners.forEach((listener) =>
          listener({
            event: "error",
            message: "Could not establish connection. Receiving end does not exist."
          })
        )
      }),
      disconnect: vi.fn(() => {
        onDisconnectListeners.forEach((listener) => listener())
      })
    }
    mocks.connect.mockReturnValue(port as any)
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "http://127.0.0.1:8000",
          authMode: "single-user",
          apiKey: "not-a-real-key",
          credentialSource: "manual",
          apiKeyPersistence: "device",
          apiKeyServerOrigin: "http://127.0.0.1:8000"
        }
      }
      return null
    })
    const fetchSpy = vi.fn(async () =>
      new Response(
        'data: {"event":"run_started","run_id":"run_1","seq":1,"data":{}}\n\ndata: [DONE]\n\n',
        {
          status: 200,
          headers: { "content-type": "text/event-stream" }
        }
      )
    )
    vi.stubGlobal("fetch", fetchSpy as any)

    const { bgStream } = await importProxy()
    const consume = async () => {
      for await (const _chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] }
      })) {
        // no-op
      }
    }

    try {
      // The POST must NOT be re-sent (no duplicate generation); a transport
      // interruption is surfaced instead.
      await expect(consume()).rejects.toMatchObject({ code: "STREAM_INTERRUPTED" })
      expect(fetchSpy).not.toHaveBeenCalled()
      expect(mocks.connect).toHaveBeenCalledTimes(1)
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it("replays an idempotent GET stream via direct fetch when port errors before first data chunk", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true })
    const onMessageListeners = new Set<(msg: any) => void>()
    const onDisconnectListeners = new Set<() => void>()
    const port = {
      onMessage: {
        addListener: (listener: (msg: any) => void) => onMessageListeners.add(listener),
        removeListener: (listener: (msg: any) => void) => onMessageListeners.delete(listener)
      },
      onDisconnect: {
        addListener: (listener: () => void) => onDisconnectListeners.add(listener),
        removeListener: (listener: () => void) => onDisconnectListeners.delete(listener)
      },
      postMessage: vi.fn(() => {
        onMessageListeners.forEach((listener) =>
          listener({
            event: "error",
            message: "Could not establish connection. Receiving end does not exist."
          })
        )
      }),
      disconnect: vi.fn(() => {
        onDisconnectListeners.forEach((listener) => listener())
      })
    }
    mocks.connect.mockReturnValue(port as any)
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "http://127.0.0.1:8000",
          authMode: "single-user",
          apiKey: "not-a-real-key",
          credentialSource: "manual",
          apiKeyPersistence: "device",
          apiKeyServerOrigin: "http://127.0.0.1:8000"
        }
      }
      return null
    })
    const fetchSpy = vi.fn(async () =>
      new Response(
        'data: {"event":"run_started","run_id":"run_1","seq":1,"data":{}}\n\ndata: [DONE]\n\n',
        {
          status: 200,
          headers: { "content-type": "text/event-stream" }
        }
      )
    )
    vi.stubGlobal("fetch", fetchSpy as any)

    const { bgStream } = await importProxy()
    const chunks: string[] = []

    try {
      for await (const chunk of bgStream({
        path: "/api/v1/chat/completions" as unknown as `/${string}`,
        method: "GET",
        headers: { "Content-Type": "application/json" }
      })) {
        chunks.push(chunk)
      }
    } finally {
      vi.unstubAllGlobals()
    }

    // GET is idempotent, so a direct-fetch replay is safe.
    expect(fetchSpy).toHaveBeenCalledTimes(1)
    expect(mocks.connect).toHaveBeenCalledTimes(1)
    expect(chunks.some((chunk) => chunk.includes('"event":"run_started"'))).toBe(true)
  })

  it("does not replay POST streams after an ambiguous postMessage failure", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true })
    const onMessageListeners = new Set<(msg: any) => void>()
    const port = {
      onMessage: {
        addListener: (listener: (msg: any) => void) => onMessageListeners.add(listener),
        removeListener: (listener: (msg: any) => void) => onMessageListeners.delete(listener)
      },
      onDisconnect: {
        addListener: vi.fn(),
        removeListener: vi.fn()
      },
      postMessage: vi.fn(() => {
        throw new Error("Message port closed during postMessage")
      }),
      disconnect: vi.fn()
    }
    mocks.connect.mockReturnValue(port as any)
    mocks.storageGet.mockResolvedValue({
      serverUrl: "http://127.0.0.1:8000",
      authMode: "single-user",
      apiKey: "test-key-not-placeholder"
    })
    const fetchSpy = vi.fn(async () =>
      new Response("data: [DONE]\n\n", {
        status: 200,
        headers: { "content-type": "text/event-stream" }
      })
    )
    vi.stubGlobal("fetch", fetchSpy as any)

    const { bgStream } = await importProxy()
    const consume = async () => {
      for await (const _chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        body: { stream: true, messages: [] }
      })) {
        // no-op
      }
    }

    try {
      await expect(consume()).rejects.toThrow("Message port closed")
      expect(port.postMessage).toHaveBeenCalledTimes(1)
      expect(fetchSpy).not.toHaveBeenCalled()
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it("does not replay a non-idempotent POST after a response-acquisition timeout", async () => {
    vi.useFakeTimers()
    mocks.sendMessage.mockResolvedValue({ ok: true })
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "http://127.0.0.1:8000",
          authMode: "single-user",
          apiKey: "not-a-real-key",
          credentialSource: "manual",
          apiKeyPersistence: "device",
          apiKeyServerOrigin: "http://127.0.0.1:8000",
          // Small idle timeout so the connection window is easy to advance past.
          streamIdleTimeoutMs: 1000
        }
      }
      return null
    })
    const onMessageListeners = new Set<(msg: any) => void>()
    const onDisconnectListeners = new Set<() => void>()
    const port = {
      onMessage: {
        addListener: (listener: (msg: any) => void) => onMessageListeners.add(listener),
        removeListener: (listener: (msg: any) => void) => onMessageListeners.delete(listener)
      },
      onDisconnect: {
        addListener: (listener: () => void) => onDisconnectListeners.add(listener),
        removeListener: (listener: () => void) => onDisconnectListeners.delete(listener)
      },
      // Never emit an open event: simulate a stalled response acquisition.
      postMessage: vi.fn(),
      disconnect: vi.fn(() => {
        onDisconnectListeners.forEach((listener) => listener())
      })
    }
    mocks.connect.mockReturnValue(port as any)
    const fetchSpy = vi.fn(async () =>
      new Response("data: [DONE]\n\n", {
        status: 200,
        headers: { "content-type": "text/event-stream" }
      })
    )
    vi.stubGlobal("fetch", fetchSpy as any)

    const { bgStream } = await importProxy()
    const consume = async () => {
      for await (const _chunk of bgStream({
        path: "/api/v1/chats/abc/complete-v2",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true }
      })) {
        // no-op
      }
    }

    try {
      const pending = consume()
      const assertion = expect(pending).rejects.toMatchObject({
        code: "STREAM_INTERRUPTED"
      })
      // Advance past the derived connection timeout to fire the disconnect.
      await vi.advanceTimersByTimeAsync(1001)
      // Let the drain loop's 10ms poll observe done + throw.
      await vi.advanceTimersByTimeAsync(20)
      await assertion
      expect(fetchSpy).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
      vi.unstubAllGlobals()
    }
  })

  it("bounds direct stream response acquisition before any headers arrive", async () => {
    vi.useFakeTimers()
    mocks.runtimeId = null
    mocks.storageGet.mockImplementation(async (key: string) => key === "tldwConfig" ? {
      serverUrl: "http://127.0.0.1:19999", authMode: "single-user", apiKey: "synthetic-test-key",
      credentialSource: "manual", apiKeyPersistence: "device", apiKeyServerOrigin: "http://127.0.0.1:19999"
    } : null)
    const requestState: { signal: AbortSignal | null } = { signal: null }
    const fetchSpy = vi.fn((_input: unknown, init?: RequestInit) => new Promise<Response>((_resolve, reject) => {
      requestState.signal = init!.signal!
      requestState.signal.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")), { once: true })
    }))
    vi.stubGlobal("fetch", fetchSpy)
    const caller = new AbortController()
    try {
      const { bgStream } = await importProxy()
      const consume = async () => {
        for await (const chunk of bgStream({
          path: "/api/v1/rag/search/stream", method: "POST", body: { query: "Cedar" },
          streamIdleTimeoutMs: 50, abortSignal: caller.signal, sanitizeRagProviderStreamError: true
        })) { void chunk }
      }
      const handled = consume().catch((error: Error) => error)
      await vi.advanceTimersByTimeAsync(51)
      const timedOut = requestState.signal?.aborted
      // Baseline cleanup must also terminate the deliberately unanswered fetch.
      if (!timedOut) caller.abort()
      const error = await handled
      expect(timedOut).toBe(true)
      expect(error).toMatchObject({ message: expect.stringMatching(/timed out/i) })
      expect(fetchSpy).toHaveBeenCalledTimes(1)
      expect(vi.getTimerCount()).toBe(0)
    } finally {
      vi.useRealTimers()
      vi.unstubAllGlobals()
    }
  })

  it.each(["idle", "caller"] as const)("owns errored-body cancellation after %s abort", async (cause) => {
    mocks.runtimeId = null
    mocks.storageGet.mockImplementation(async (key: string) => key === "tldwConfig" ? {
      serverUrl: "http://127.0.0.1:19999", authMode: "single-user", apiKey: "synthetic-test-key",
      credentialSource: "manual", apiKeyPersistence: "device", apiKeyServerOrigin: "http://127.0.0.1:19999"
    } : null)
    const unhandled: unknown[] = []
    const observe = (reason: unknown) => { unhandled.push(reason) }
    process.on("unhandledRejection", observe)
    const caller = new AbortController()
    let bodyStarted!: () => void
    const started = new Promise<void>((resolve) => { bodyStarted = resolve })
    const fetchSpy = vi.fn(async (_input: unknown, init?: RequestInit) => new Response(new ReadableStream({
      start(controller) {
        init!.signal!.addEventListener("abort", () => controller.error(new DOMException("BodyStreamBuffer was aborted", "AbortError")), { once: true })
        bodyStarted()
      }
    }), { status: 200, headers: { "Content-Type": "text/event-stream" } }))
    vi.stubGlobal("fetch", fetchSpy)
    try {
      const { bgStream } = await importProxy()
      const consume = async () => { for await (const chunk of bgStream({ path: "/api/v1/rag/search/stream", method: "POST", body: { query: "Cedar" }, streamIdleTimeoutMs: cause === "idle" ? 10 : 1000, abortSignal: caller.signal, sanitizeRagProviderStreamError: true })) { void chunk } }
      const handled = consume().catch((error: Error) => error)
      await started
      if (cause === "caller") caller.abort()
      const error = await handled
      if (cause === "idle") expect(error).toMatchObject({ message: expect.stringMatching(/timed out/i) })
      else expect(error).toMatchObject({ name: "AbortError" })
      await new Promise((resolve) => setTimeout(resolve, 20))
      expect(unhandled).toEqual([])
      expect(fetchSpy).toHaveBeenCalledTimes(1)
    } finally {
      process.off("unhandledRejection", observe)
      vi.unstubAllGlobals()
    }
  })

  it.each(["caller abort", "body failure"])(
    "handles native reader cleanup rejection while preserving %s",
    async (failure) => {
      mocks.runtimeId = null
      mocks.storageGet.mockImplementation(async (key: string) => {
        if (key === "tldwConfig") {
          return {
            serverUrl: "http://127.0.0.1:8000",
            authMode: "single-user",
            apiKey: "test-key-not-placeholder",
            credentialSource: "manual",
            apiKeyPersistence: "device",
            apiKeyServerOrigin: "http://127.0.0.1:8000"
          }
        }
        return null
      })

      let notifyOpen!: () => void
      const opened = new Promise<void>((resolve) => {
        notifyOpen = resolve
      })
      let failBody!: (error: Error) => void
      const transportError = new Error("Connection interrupted while reading")
      const fetchSpy = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
        const body = new ReadableStream<Uint8Array>({
          start(streamController) {
            failBody = (error) => streamController.error(error)
            init?.signal?.addEventListener(
              "abort",
              () => streamController.error(
                new DOMException("BodyStreamBuffer was aborted", "AbortError")
              ),
              { once: true }
            )
          }
        })
        return new Response(body, { headers: { "Content-Type": "text/event-stream" } })
      })
      vi.stubGlobal("fetch", fetchSpy)

      const { bgStream } = await importProxy()
      const controller = new AbortController()
      const consume = async () => {
        for await (const _chunk of bgStream({
          path: "/api/v1/chat/completions",
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: { stream: true, messages: [] },
          abortSignal: controller.signal,
          onOpen: notifyOpen
        })) {
          // no-op
        }
      }

      const pending = consume()

      try {
        await opened
        if (failure === "caller abort") {
          controller.abort()
          await expect(pending).rejects.toMatchObject({
            name: "AbortError",
            status: 0,
            code: "REQUEST_ABORTED"
          })
        } else {
          failBody(transportError)
          await expect(pending).rejects.toBe(transportError)
        }
        // Let Vitest observe any unhandled rejection from native reader.cancel().
        await new Promise((resolve) => setTimeout(resolve, 0))
        expect(fetchSpy).toHaveBeenCalledTimes(1)
      } finally {
        vi.unstubAllGlobals()
      }
    }
  )

  it("treats post-first-chunk transport disconnect as graceful end", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true })
    const onMessageListeners = new Set<(msg: any) => void>()
    const onDisconnectListeners = new Set<() => void>()
    const port = {
      onMessage: {
        addListener: (listener: (msg: any) => void) => onMessageListeners.add(listener),
        removeListener: (listener: (msg: any) => void) => onMessageListeners.delete(listener)
      },
      onDisconnect: {
        addListener: (listener: () => void) => onDisconnectListeners.add(listener),
        removeListener: (listener: () => void) => onDisconnectListeners.delete(listener)
      },
      postMessage: vi.fn(() => {
        onMessageListeners.forEach((listener) =>
          listener({
            event: "data",
            data: '{"choices":[{"delta":{"content":"H"}}]}'
          })
        )
        onMessageListeners.forEach((listener) =>
          listener({
            event: "error",
            message: "Could not establish connection. Receiving end does not exist."
          })
        )
      }),
      disconnect: vi.fn(() => {
        onDisconnectListeners.forEach((listener) => listener())
      })
    }
    mocks.connect.mockReturnValue(port as any)
    const fetchSpy = vi.fn(async () =>
      new Response("data: [DONE]\n\n", {
        status: 200,
        headers: { "content-type": "text/event-stream" }
      })
    )
    vi.stubGlobal("fetch", fetchSpy as any)

    const { bgStream } = await importProxy()
    const chunks: string[] = []

    try {
      for await (const chunk of bgStream({
        path: "/api/v1/chats/abc/complete-v2",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true }
      })) {
        chunks.push(chunk)
      }
    } finally {
      vi.unstubAllGlobals()
    }

    expect(chunks).toContain('{"choices":[{"delta":{"content":"H"}}]}')
    expect(
      chunks.some((chunk) =>
        chunk.includes('"event":"stream_transport_interrupted"')
      )
    ).toBe(true)
    expect(fetchSpy).not.toHaveBeenCalled()
  })

  it("falls back to direct stream when runtime.connect throws", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true })
    mocks.connect.mockImplementation(() => {
      throw new Error("Could not establish connection. Receiving end does not exist.")
    })
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "http://127.0.0.1:8000",
          authMode: "single-user",
          apiKey: "test-key-not-placeholder",
          credentialSource: "manual",
          apiKeyPersistence: "device",
          apiKeyServerOrigin: "http://127.0.0.1:8000"
        }
      }
      return null
    })
    const fetchSpy = vi.fn(async () =>
      new Response(
        'data: {"event":"run_started","run_id":"run_2","seq":1,"data":{}}\n\ndata: [DONE]\n\n',
        {
          status: 200,
          headers: { "content-type": "text/event-stream" }
        }
      )
    )
    vi.stubGlobal("fetch", fetchSpy as any)

    const { bgStream } = await importProxy()
    const chunks: string[] = []
    try {
      for await (const chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] }
      })) {
        chunks.push(chunk)
      }
    } finally {
      vi.unstubAllGlobals()
    }

    expect(fetchSpy).toHaveBeenCalledTimes(1)
    expect(mocks.connect).toHaveBeenCalledTimes(1)
    expect(chunks.some((chunk) => chunk.includes('"event":"run_started"'))).toBe(true)
  })

  it("does not fall back to direct stream on HTTP status errors from port transport", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true })
    const onMessageListeners = new Set<(msg: any) => void>()
    const onDisconnectListeners = new Set<() => void>()
    const port = {
      onMessage: {
        addListener: (listener: (msg: any) => void) => onMessageListeners.add(listener),
        removeListener: (listener: (msg: any) => void) => onMessageListeners.delete(listener)
      },
      onDisconnect: {
        addListener: (listener: () => void) => onDisconnectListeners.add(listener),
        removeListener: (listener: () => void) => onDisconnectListeners.delete(listener)
      },
      postMessage: vi.fn(() => {
        onMessageListeners.forEach((listener) =>
          listener({
            event: "error",
            status: 429,
            message: "Too Many Requests",
            retryAfter: "40"
          })
        )
      }),
      disconnect: vi.fn(() => {
        onDisconnectListeners.forEach((listener) => listener())
      })
    }
    mocks.connect.mockReturnValue(port as any)
    const fetchSpy = vi.fn(async () =>
      new Response(
        'data: {"event":"run_started","run_id":"run_fallback","seq":1,"data":{}}\n\ndata: [DONE]\n\n',
        {
          status: 200,
          headers: { "content-type": "text/event-stream" }
        }
      )
    )
    vi.stubGlobal("fetch", fetchSpy as any)

    const { bgStream } = await importProxy()
    const consume = async () => {
      for await (const _chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] }
      })) {
        // no-op
      }
    }

    try {
      await expect(consume()).rejects.toMatchObject({
        message: "Too Many Requests",
        status: 429,
        retryAfter: 40
      })
      expect(fetchSpy).not.toHaveBeenCalled()
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it("preserves Retry-After on direct stream fallback errors", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true })
    mocks.connect.mockImplementation(() => {
      throw new Error("runtime port unavailable")
    })
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "http://127.0.0.1:8000",
          authMode: "single-user",
          apiKey: "not-a-real-key",
          credentialSource: "manual",
          apiKeyPersistence: "device",
          apiKeyServerOrigin: "http://127.0.0.1:8000"
        }
      }
      return null
    })
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(null, {
          status: 503,
          statusText: "Service Unavailable",
          headers: { "Retry-After": "40" }
        })
      ) as any
    )

    const { bgStream } = await importProxy()
    const consume = async () => {
      for await (const _chunk of bgStream({
        path: "/api/v1/notifications/stream" as unknown as `/${string}`,
        method: "GET"
      })) {
        // no-op
      }
    }

    try {
      await expect(consume()).rejects.toMatchObject({
        status: 503,
        retryAfter: 40
      })
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it("blocks unallowlisted absolute URLs in direct stream fallback", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: false })
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "https://api.example.com",
          authMode: "single-user",
          apiKey: "test-key-not-placeholder",
          credentialSource: "manual",
          apiKeyPersistence: "device",
          apiKeyServerOrigin: "https://api.example.com"
        }
      }
      return null
    })
    const fetchSpy = vi.fn(async () =>
      new Response("data: [DONE]\n\n", {
        status: 200,
        headers: { "content-type": "text/event-stream" }
      })
    )
    vi.stubGlobal("fetch", fetchSpy as any)

    const { bgStream } = await importProxy()
    const consume = async () => {
      for await (const _chunk of bgStream({
        path:
          "https://evil.example.net/api/v1/chat/completions" as unknown as `/${string}`,
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] }
      })) {
        // no-op
      }
    }

    try {
      await expect(consume()).rejects.toThrow("allowlisted")
      expect(fetchSpy).not.toHaveBeenCalled()
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it("preserves auth headers for same-origin absolute URLs in direct stream fallback", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: false })
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "https://api.example.com",
          authMode: "single-user",
          authSource: "manual",
          apiKey: "test-key-not-placeholder",
          credentialSource: "manual",
          apiKeyPersistence: "device",
          apiKeyServerOrigin: "https://api.example.com"
        }
      }
      return null
    })
    const fetchSpy = vi.fn(async () =>
      new Response(
        'data: {"event":"run_started","run_id":"run_auth","seq":1,"data":{}}\n\ndata: [DONE]\n\n',
        {
          status: 200,
          headers: { "content-type": "text/event-stream" }
        }
      )
    )
    vi.stubGlobal("fetch", fetchSpy as any)

    const { bgStream } = await importProxy()
    const chunks: string[] = []

    try {
      for await (const chunk of bgStream({
        path:
          "https://api.example.com/api/v1/chat/completions" as unknown as `/${string}`,
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] }
      })) {
        chunks.push(chunk)
      }
    } finally {
      vi.unstubAllGlobals()
    }

    const fetchCalls = fetchSpy.mock.calls as unknown as Array<[RequestInfo | URL, RequestInit?]>
    const requestInit = fetchCalls[0]?.[1]
    const requestHeaders = new Headers(requestInit?.headers)
    expect(fetchSpy).toHaveBeenCalledTimes(1)
    expect(requestHeaders.get("X-API-KEY")).toBe("test-key-not-placeholder")
    expect(chunks.some((chunk) => chunk.includes('"event":"run_started"'))).toBe(true)
  })

  it("uses the runtime single-user key for WebUI direct stream fallback", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: false })
    mocks.getRuntimeSingleUserApiKeyOverride.mockReturnValue("runtime-stream-key")
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "https://api.example.com",
          authMode: "single-user"
        }
      }
      return null
    })
    const fetchSpy = vi.fn(async () =>
      new Response(
        'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n',
        {
          status: 200,
          headers: { "content-type": "text/event-stream" }
        }
      )
    )
    vi.stubGlobal("fetch", fetchSpy as any)

    const { bgStream } = await importProxy()
    const chunks: string[] = []

    try {
      for await (const chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] }
      })) {
        chunks.push(chunk)
      }
    } finally {
      vi.unstubAllGlobals()
    }

    const fetchCalls = fetchSpy.mock.calls as unknown as Array<[RequestInfo | URL, RequestInit?]>
    const requestHeaders = new Headers(fetchCalls[0]?.[1]?.headers)
    expect(fetchSpy).toHaveBeenCalledTimes(1)
    expect(requestHeaders.get("X-API-KEY")).toBe("runtime-stream-key")
    expect(chunks.some((chunk) => chunk.includes('"content":"ok"'))).toBe(true)
  })

  it("ignores whitespace runtime single-user keys for direct stream auth", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: false })
    mocks.getRuntimeSingleUserApiKeyOverride.mockReturnValue("   ")
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "https://api.example.com",
          authMode: "single-user",
          apiKey: "persisted-stream-key",
          credentialSource: "manual",
          apiKeyPersistence: "device",
          apiKeyServerOrigin: "https://api.example.com"
        }
      }
      return null
    })
    const fetchSpy = vi.fn(async () =>
      new Response(
        'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n',
        {
          status: 200,
          headers: { "content-type": "text/event-stream" }
        }
      )
    )
    vi.stubGlobal("fetch", fetchSpy as any)

    const { bgStream } = await importProxy()

    try {
      for await (const _chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] }
      })) {
        // drain stream
      }
    } finally {
      vi.unstubAllGlobals()
    }

    const fetchCalls = fetchSpy.mock.calls as unknown as Array<[RequestInfo | URL, RequestInit?]>
    const requestHeaders = new Headers(fetchCalls[0]?.[1]?.headers)
    expect(fetchSpy).toHaveBeenCalledTimes(1)
    expect(requestHeaders.get("X-API-KEY")).toBe("persisted-stream-key")
  })

  it("uses hosted WebUI stream transport without browser auth headers", async () => {
    const originalDeploymentMode = process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
    process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = "hosted"
    mocks.sendMessage.mockResolvedValue(null)
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "https://ignored-hosted.example.com",
          authMode: "multi-user",
          accessToken: "stale-browser-token",
          orgId: 17
        }
      }
      return null
    })
    const fetchSpy = vi.fn(async () =>
      new Response(
        'data: {"event":"run_started","run_id":"run_hosted","seq":1,"data":{}}\n\ndata: [DONE]\n\n',
        {
          status: 200,
          headers: { "content-type": "text/event-stream" }
        }
      )
    )
    vi.stubGlobal("fetch", fetchSpy as any)

    const { bgStream } = await importProxy()
    const chunks: string[] = []

    try {
      for await (const chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] }
      })) {
        chunks.push(chunk)
      }
    } finally {
      if (originalDeploymentMode === undefined) {
        delete process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
      } else {
        process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = originalDeploymentMode
      }
      vi.unstubAllGlobals()
    }

    expect(fetchSpy).toHaveBeenCalledTimes(1)
    const [url, init] = fetchSpy.mock.calls[0] as unknown as [
      RequestInfo | URL,
      RequestInit?
    ]
    const requestHeaders = new Headers(init?.headers)
    expect(url).toBe("/api/proxy/chat/completions")
    expect(requestHeaders.get("Authorization")).toBeNull()
    expect(requestHeaders.get("X-TLDW-Org-Id")).toBe("17")
    expect(chunks.some((chunk) => chunk.includes('"event":"run_started"'))).toBe(true)
  })

  it("uses resolved advanced transport origin for stream and refresh when serverUrl is unset", async () => {
    const originalApiUrl = process.env.NEXT_PUBLIC_API_URL
    const originalDeploymentMode = process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
    const originalWindow = globalThis.window
    delete process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
    process.env.NEXT_PUBLIC_API_URL = "https://api.example.test"
    Object.defineProperty(globalThis, "window", {
      value: Object.assign(new EventTarget(), {
        location: {
          origin: "https://webui.example.test",
          protocol: "https:"
        }
      }),
      configurable: true
    })
    mocks.sendMessage.mockResolvedValue(null)
    let refreshRotation: unknown = null
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          authMode: "multi-user",
          authSource: "manual",
          accessToken: "expired-access",
          refreshToken: "refresh-token"
        }
      }
      if (key === "tldwRefreshRotation") return refreshRotation
      return null
    })
    mocks.storageSet.mockImplementation(async (key: string, value: unknown) => {
      if (key === "tldwRefreshRotation") refreshRotation = value
    })
    const fetchSpy = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      const authHeader = new Headers(init?.headers).get("Authorization") ?? ""
      if (url === "https://api.example.test/api/v1/auth/refresh") {
        return new Response(
          JSON.stringify({
            access_token: "fresh-access",
            refresh_token: "fresh-refresh",
            token_type: "bearer"
          }),
          {
            status: 200,
            headers: { "content-type": "application/json" }
          }
        )
      }
      if (
        url === "https://api.example.test/api/v1/chat/completions" &&
        authHeader === "Bearer expired-access"
      ) {
        return new Response("Could not validate credentials", {
          status: 401,
          headers: { "content-type": "text/plain" }
        })
      }
      return new Response(
        'data: {"event":"run_started","run_id":"run_advanced","seq":1,"data":{}}\n\ndata: [DONE]\n\n',
        {
          status: 200,
          headers: { "content-type": "text/event-stream" }
        }
    )
  })

    vi.stubGlobal("fetch", fetchSpy as any)

    await useActualRequestCore()
    const { bgStream } = await importProxy()
    const chunks: string[] = []

    try {
      for await (const chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] }
      })) {
        chunks.push(chunk)
      }
    } finally {
      if (originalApiUrl === undefined) delete process.env.NEXT_PUBLIC_API_URL
      else process.env.NEXT_PUBLIC_API_URL = originalApiUrl
      if (originalDeploymentMode === undefined) {
        delete process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
      } else {
        process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = originalDeploymentMode
      }
      Object.defineProperty(globalThis, "window", {
        value: originalWindow,
        configurable: true
      })
      vi.unstubAllGlobals()
    }

    expect(fetchSpy.mock.calls[0]?.[0]).toBe(
      "https://api.example.test/api/v1/chat/completions"
    )
    expect(fetchSpy.mock.calls[1]?.[0]).toBe(
      "https://api.example.test/api/v1/auth/refresh"
    )
    expect(fetchSpy.mock.calls[2]?.[0]).toBe(
      "https://api.example.test/api/v1/chat/completions"
    )
    expect(chunks.some((chunk) => chunk.includes('"event":"run_started"'))).toBe(true)
  })
  it("does not refresh or re-add auth for cross-origin absolute stream URLs", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: false })
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "https://api.example.com",
          authMode: "multi-user",
          accessToken: "secret-access-token",
          refreshToken: "secret-refresh-token",
          absoluteUrlAllowlist: ["https://other.example.com"]
        }
      }
      return null
    })
    const fetchSpy = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.includes("/api/v1/auth/refresh")) {
        return new Response(JSON.stringify({ access_token: "new-token" }), {
          status: 200,
          headers: { "content-type": "application/json" }
        })
      }
      return new Response("Unauthorized", {
        status: 401,
        headers: { "content-type": "text/plain" }
      })
    })
    vi.stubGlobal("fetch", fetchSpy as any)

    const { bgStream } = await importProxy()
    const consume = async () => {
      for await (const _chunk of bgStream({
        path:
          "https://other.example.com/api/v1/chat/completions" as unknown as `/${string}`,
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] }
      })) {
        // no-op
      }
    }

    try {
      await expect(consume()).rejects.toThrow("Unauthorized")
      expect(fetchSpy).toHaveBeenCalledTimes(1)
      expect(String(fetchSpy.mock.calls[0]?.[0] || "")).toContain(
        "https://other.example.com/api/v1/chat/completions"
      )
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it("persists guarded token rotation during direct stream refresh retry", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: false })
    let refreshRotation: unknown = null
    const storedConfig = {
      serverUrl: "http://127.0.0.1:8000",
      authMode: "multi-user",
      authSource: "manual",
      accessToken: "expired-access",
      refreshToken: "old-refresh",
      orgId: 1,
      customFlag: true
    }
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") return storedConfig
      if (key === "tldwRefreshRotation") return refreshRotation
      return null
    })
    mocks.storageSet.mockImplementation(async (key: string, value: unknown) => {
      if (key === "tldwRefreshRotation") refreshRotation = value
    })
    const fetchSpy = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith("/api/v1/auth/refresh")) {
        return new Response(
          JSON.stringify({
            access_token: "new-access",
            refresh_token: "new-refresh",
            token_type: "bearer"
          }),
          {
            status: 200,
            headers: { "content-type": "application/json" }
          }
        )
      }
      const authHeader = new Headers(init?.headers).get("Authorization") ?? ""
      if (authHeader === "Bearer expired-access") {
        return new Response("Could not validate credentials", {
          status: 401,
          headers: { "content-type": "text/plain" }
        })
      }
      return new Response(
        'data: {"event":"run_started","run_id":"run_refresh","seq":1,"data":{}}\n\ndata: [DONE]\n\n',
        {
          status: 200,
          headers: { "content-type": "text/event-stream" }
        }
      )
    })
    vi.stubGlobal("fetch", fetchSpy as any)

    await useActualRequestCore()
    const { bgStream } = await importProxy()
    const chunks: string[] = []

    try {
      for await (const chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] }
      })) {
        chunks.push(chunk)
      }
    } finally {
      vi.unstubAllGlobals()
    }

    expect(mocks.storageSet).toHaveBeenCalledWith(
      "tldwRefreshRotation",
      expect.objectContaining({
        accessToken: "new-access",
        refreshToken: "new-refresh",
        orgId: 1,
        sourceRefreshToken: "old-refresh"
      })
    )
    expect(storedConfig).toMatchObject({
      accessToken: "expired-access",
      refreshToken: "old-refresh",
      customFlag: true
    })
    expect(chunks.some((chunk) => chunk.includes('"event":"run_started"'))).toBe(true)
  })

  it("does not overwrite or retry a direct stream under an account selected during refresh", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: false })
    let signalRefreshStarted!: () => void
    let releaseRefresh!: () => void
    const refreshStarted = new Promise<void>((resolve) => {
      signalRefreshStarted = resolve
    })
    const refreshGate = new Promise<void>((resolve) => {
      releaseRefresh = resolve
    })
    let storedConfig = {
      serverUrl: "http://127.0.0.1:8000",
      authMode: "multi-user",
      authSource: "manual",
      accessToken: "expired-access",
      refreshToken: "old-refresh"
    }
    let refreshRotation: unknown = null
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") return storedConfig
      if (key === "tldwRefreshRotation") return refreshRotation
      return null
    })
    mocks.storageSet.mockImplementation(async (key: string, value: unknown) => {
      if (key === "tldwRefreshRotation") refreshRotation = value
    })
    const fetchSpy = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith("/api/v1/auth/refresh")) {
        signalRefreshStarted()
        await refreshGate
        return new Response(JSON.stringify({
          access_token: "new-access",
          refresh_token: "new-refresh"
        }), {
          status: 200,
          headers: { "content-type": "application/json" }
        })
      }
      const authorization = new Headers(init?.headers).get("Authorization")
      return authorization === "Bearer expired-access"
        ? new Response("unauthorized", { status: 401 })
        : new Response(
            'data: {"event":"run_started"}\n\ndata: [DONE]\n\n',
            {
              status: 200,
              headers: { "content-type": "text/event-stream" }
            }
          )
    })
    vi.stubGlobal("fetch", fetchSpy as any)

    await useActualRequestCore()
    const { bgStream } = await importProxy()
    const consume = async () => {
      for await (const _chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        body: { stream: true, messages: [] }
      })) {
        // no-op
      }
    }
    const consumption = consume()
    const result = expect(consumption).rejects.toMatchObject({
      status: 412,
      details: { detail: { code: "request_config_scope_changed" } }
    })
    try {
      await Promise.race([
        refreshStarted,
        result.then(() => { throw new Error("fixture_refresh_not_entered") })
      ])
      const replacement = {
        serverUrl: "http://127.0.0.1:8000",
        authMode: "multi-user",
        authSource: "manual",
        accessToken: "other-account-access",
        refreshToken: "other-account-refresh"
      }
      storedConfig = replacement
      releaseRefresh()
      await result

      expect(storedConfig).toEqual(replacement)
      expect(fetchSpy).toHaveBeenCalledTimes(2)
    } finally {
      releaseRefresh()
      await consumption.catch(() => undefined)
      vi.unstubAllGlobals()
    }
  })

  it("falls back directly when runtime ping preflight times out", async () => {
    vi.useFakeTimers()
    mocks.sendMessage.mockImplementation(() => new Promise(() => undefined))
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "http://127.0.0.1:8000",
          authMode: "single-user",
          apiKey: "test-key-not-placeholder",
          credentialSource: "manual",
          apiKeyPersistence: "device",
          apiKeyServerOrigin: "http://127.0.0.1:8000"
        }
      }
      return null
    })
    const fetchSpy = vi.fn(async () =>
      new Response(
        'data: {"event":"run_started","run_id":"run_3","seq":1,"data":{}}\n\ndata: [DONE]\n\n',
        {
          status: 200,
          headers: { "content-type": "text/event-stream" }
        }
      )
    )
    vi.stubGlobal("fetch", fetchSpy as any)

    const { bgStream } = await importProxy()
    const chunks: string[] = []
    const streamTask = (async () => {
      for await (const chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] }
      })) {
        chunks.push(chunk)
      }
    })()
    try {
      await vi.advanceTimersByTimeAsync(401)
      await streamTask
    } finally {
      vi.unstubAllGlobals()
    }

    expect(mocks.connect).not.toHaveBeenCalled()
    expect(fetchSpy).toHaveBeenCalledTimes(1)
    expect(chunks.some((chunk) => chunk.includes('"event":"run_started"'))).toBe(true)
  })

  it("cooperatively yields while draining large stream queues", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true })
    const onMessageListeners = new Set<(msg: any) => void>()
    const port = {
      onMessage: {
        addListener: (listener: (msg: any) => void) =>
          onMessageListeners.add(listener),
        removeListener: (listener: (msg: any) => void) =>
          onMessageListeners.delete(listener)
      },
      onDisconnect: {
        addListener: vi.fn(),
        removeListener: vi.fn()
      },
      postMessage: vi.fn(() => {
        for (let i = 0; i < 180; i += 1) {
          onMessageListeners.forEach((listener) =>
            listener({
              event: "data",
              data: JSON.stringify({
                choices: [{ delta: { content: String(i % 10) } }]
              })
            })
          )
        }
        onMessageListeners.forEach((listener) => listener({ event: "done" }))
      }),
      disconnect: vi.fn()
    }
    mocks.connect.mockReturnValue(port as any)
    const rafSpy = vi.fn((cb: FrameRequestCallback) => {
      cb(0)
      return 1
    })
    vi.stubGlobal("requestAnimationFrame", rafSpy as any)

    const { bgStream } = await importProxy()
    const chunks: string[] = []
    try {
      for await (const chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] }
      })) {
        chunks.push(chunk)
      }
    } finally {
      vi.unstubAllGlobals()
    }

    expect(chunks).toHaveLength(180)
    expect(rafSpy).toHaveBeenCalled()
  })

  it("signals response acquisition before the first stream data item", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true })
    const onMessageListeners = new Set<(msg: any) => void>()
    const port = {
      onMessage: {
        addListener: (listener: (msg: any) => void) => onMessageListeners.add(listener),
        removeListener: (listener: (msg: any) => void) => onMessageListeners.delete(listener)
      },
      onDisconnect: {
        addListener: vi.fn(),
        removeListener: vi.fn()
      },
      postMessage: vi.fn(() => {
        onMessageListeners.forEach((listener) => listener({ event: "open" }))
        onMessageListeners.forEach((listener) => listener({ event: "done" }))
      }),
      disconnect: vi.fn()
    }
    mocks.connect.mockReturnValue(port as any)
    const onOpen = vi.fn()

    const { bgStream } = await importProxy()
    for await (const _chunk of bgStream({
      path: "/api/v1/notifications/stream" as unknown as `/${string}`,
      method: "GET",
      onOpen
    })) {
      // The open signal is deliberately independent of stream data.
    }

    expect(onOpen).toHaveBeenCalledTimes(1)
  })

  it("preserves chunk ordering when draining queued stream data", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: true })
    const onMessageListeners = new Set<(msg: any) => void>()
    const port = {
      onMessage: {
        addListener: (listener: (msg: any) => void) =>
          onMessageListeners.add(listener),
        removeListener: (listener: (msg: any) => void) =>
          onMessageListeners.delete(listener)
      },
      onDisconnect: {
        addListener: vi.fn(),
        removeListener: vi.fn()
      },
      postMessage: vi.fn(() => {
        const ordered = ["A", "B", "C", "D", "E"]
        for (const token of ordered) {
          onMessageListeners.forEach((listener) =>
            listener({
              event: "data",
              data: JSON.stringify({
                choices: [{ delta: { content: token } }]
              })
            })
          )
        }
        onMessageListeners.forEach((listener) => listener({ event: "done" }))
      }),
      disconnect: vi.fn()
    }
    mocks.connect.mockReturnValue(port as any)
    vi.stubGlobal("requestAnimationFrame", ((cb: FrameRequestCallback) => {
      cb(0)
      return 1
    }) as any)

    const { bgStream } = await importProxy()
    const chunks: string[] = []
    try {
      for await (const chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] }
      })) {
        chunks.push(chunk)
      }
    } finally {
      vi.unstubAllGlobals()
    }

    expect(chunks).toEqual([
      '{"choices":[{"delta":{"content":"A"}}]}',
      '{"choices":[{"delta":{"content":"B"}}]}',
      '{"choices":[{"delta":{"content":"C"}}]}',
      '{"choices":[{"delta":{"content":"D"}}]}',
      '{"choices":[{"delta":{"content":"E"}}]}'
    ])
  })

  const CUT_OFF_EVENT = '"event":"stream_transport_interrupted"'

  it.each([
    ["ends without [DONE]", { event: "done", incomplete: true }, true, true],
    ["ends with [DONE]", { event: "done" }, true, false],
    ["ends without [DONE] for a caller that does not expect it", { event: "done", incomplete: true }, false, false]
  ])("CM-03: a port stream that %s reports a cut-off reply only when [DONE] is expected", async (_label, doneMessage, expectDoneSentinel, reportsCutOff) => {
    mocks.sendMessage.mockResolvedValue({ ok: true })
    const onMessageListeners = new Set<(msg: any) => void>()
    const port = {
      onMessage: {
        addListener: (listener: (msg: any) => void) => onMessageListeners.add(listener),
        removeListener: (listener: (msg: any) => void) => onMessageListeners.delete(listener)
      },
      onDisconnect: { addListener: vi.fn(), removeListener: vi.fn() },
      postMessage: vi.fn(() => {
        onMessageListeners.forEach((listener) =>
          listener({ event: "data", data: '{"choices":[{"delta":{"content":"Half an answer"}}]}' })
        )
        onMessageListeners.forEach((listener) => listener(doneMessage))
      }),
      disconnect: vi.fn()
    }
    mocks.connect.mockReturnValue(port as any)
    vi.stubGlobal("requestAnimationFrame", ((cb: FrameRequestCallback) => {
      cb(0)
      return 1
    }) as any)

    const { bgStream } = await importProxy()
    const chunks: string[] = []
    try {
      for await (const chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] },
        expectDoneSentinel
      })) {
        chunks.push(chunk)
      }
    } finally {
      vi.unstubAllGlobals()
    }

    expect(chunks[0]).toBe('{"choices":[{"delta":{"content":"Half an answer"}}]}')
    expect(chunks.some((chunk) => chunk.includes(CUT_OFF_EVENT))).toBe(reportsCutOff)
  })

  it.each([
    ["without [DONE]", 'data: {"choices":[{"delta":{"content":"Half"}}]}\n\n', true],
    ["with [DONE]", 'data: {"choices":[{"delta":{"content":"Whole"}}]}\n\ndata: [DONE]\n\n', false],
    ["with a final [DONE] and no newline", 'data: {"choices":[{"delta":{"content":"Whole"}}]}\n\ndata: [DONE]', false]
  ])("CM-03: a direct stream body that ends %s is reported as cut off only without [DONE]", async (_label, body, reportsCutOff) => {
    mocks.sendMessage.mockResolvedValue({ ok: false })
    mocks.storageGet.mockImplementation(async (key: string) => {
      if (key === "tldwConfig") {
        return {
          serverUrl: "http://127.0.0.1:8000",
          authMode: "single-user",
          apiKey: "test-key-not-placeholder",
          credentialSource: "manual",
          apiKeyPersistence: "device",
          apiKeyServerOrigin: "http://127.0.0.1:8000"
        }
      }
      return null
    })
    vi.stubGlobal("fetch", vi.fn(async () =>
      new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } })
    ) as any)

    const { bgStream } = await importProxy()
    const chunks: string[] = []
    try {
      for await (const chunk of bgStream({
        path: "/api/v1/chat/completions",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: { stream: true, messages: [] },
        expectDoneSentinel: true
      })) {
        chunks.push(chunk)
      }
    } finally {
      vi.unstubAllGlobals()
    }

    expect(chunks[0]).toContain('"choices"')
    expect(chunks.some((chunk) => chunk.includes(CUT_OFF_EVENT))).toBe(reportsCutOff)
  })
})

describe("background proxy GET coalescing", () => {
  const ownerToken = "a.eyJzdWIiOiJvd25lciJ9.z"
  const memberToken = "a.eyJzdWIiOiJtZW1iZXIifQ.z"

  beforeEach(() => {
    vi.resetModules()
    mocks.runtimeId = null
    mocks.sendMessage.mockReset()
    mocks.tldwRequest.mockReset()
    mocks.storageGet.mockReset()
    mocks.storageSet.mockReset()
    mocks.storageGet.mockImplementation(async (key) =>
      key === "tldwConfig"
        ? {
            accessToken: ownerToken,
            authMode: "multi-user",
            serverUrl: "https://server.example.test"
          }
        : null
    )
    mocks.storageSet.mockResolvedValue(undefined)
  })

  it("uses one immutable direct config snapshot for both reuse scope and execution", async () => {
    mocks.runtimeId = null
    const firstConfig = {
      serverUrl: "https://snapshot-a.example.test",
      authMode: "multi-user",
      accessToken: ownerToken
    }
    const laterConfig = {
      serverUrl: "https://snapshot-b.example.test",
      authMode: "multi-user",
      accessToken: memberToken
    }
    let configReads = 0
    mocks.storageGet.mockImplementation(async (key) => {
      if (key !== "tldwConfig") return null
      configReads += 1
      return configReads === 1 ? firstConfig : laterConfig
    })
    mocks.tldwRequest.mockImplementation(
      async (
        _payload: unknown,
        runtime: { getConfig: () => Promise<Record<string, unknown>> }
      ) => ({
        ok: true,
        status: 200,
        data: await runtime.getConfig()
      })
    )
    const { bgRequest } = await importProxy()

    await expect(
      bgRequest({ path: "/api/v1/config/providers", method: "GET" })
    ).resolves.toMatchObject({
      serverUrl: firstConfig.serverUrl,
      accessToken: ownerToken
    })
  })

  it("does not coalesce requests owned by extension runtime messaging", async () => {
    mocks.runtimeId = "test-extension"
    mocks.sendMessage.mockResolvedValue({
      ok: true,
      status: 200,
      data: { via: "runtime" }
    })
    const { bgRequest } = await importProxy()

    await Promise.all([
      bgRequest({ path: "/api/v1/config/providers", method: "GET" }),
      bgRequest({ path: "/api/v1/config/providers", method: "GET" })
    ])

    expect(mocks.sendMessage).toHaveBeenCalledTimes(2)
  })

  it.each([
    {
      label: "missing config",
      config: null
    },
    {
      label: "anonymous multi-user config",
      config: {
        serverUrl: "https://server.example.test",
        authMode: "multi-user"
      }
    },
    {
      label: "cookie-session config",
      config: {
        serverUrl: "https://server.example.test",
        authMode: "multi-user",
        authSource: "cookie-session",
        accessToken: ownerToken
      }
    }
  ])("does not coalesce $label requests", async ({ config }) => {
    mocks.runtimeId = null
    mocks.storageGet.mockImplementation(async (key) =>
      key === "tldwConfig" ? config : null
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { ok: true }
    })
    const { bgRequest } = await importProxy()

    await Promise.all([
      bgRequest({ path: "/api/v1/config/providers", method: "GET" }),
      bgRequest({ path: "/api/v1/config/providers", method: "GET" })
    ])

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(2)
  })

  it("allows an explicitly noAuth direct request to coalesce without a principal", async () => {
    mocks.runtimeId = null
    const anonymousConfig = {
      serverUrl: "https://server.example.test",
      authMode: "multi-user"
    }
    mocks.storageGet.mockImplementation(async (key) =>
      key === "tldwConfig" ? anonymousConfig : null
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { ok: true }
    })
    const { bgRequest } = await importProxy()

    await Promise.all([
      bgRequest({ path: "/api/v1/health", method: "GET", noAuth: true }),
      bgRequest({ path: "/api/v1/health", method: "GET", noAuth: true })
    ])

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
  })

  it("coalesces identical requests that use the same direct snapshot", async () => {
    mocks.runtimeId = null
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { ok: true }
    })
    const { bgRequest } = await importProxy()

    await Promise.all([
      bgRequest({ path: "/api/v1/config/providers", method: "GET" }),
      bgRequest({ path: "/api/v1/config/providers", method: "GET" })
    ])

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
  })

  it("uses refreshed credentials without reusing the old principal's in-flight result", async () => {
    mocks.runtimeId = null
    let refreshRotation: unknown = null
    const storedConfig = {
      serverUrl: "https://server.example.test",
      authMode: "multi-user",
      accessToken: ownerToken,
      refreshToken: "owner-refresh"
    }
    mocks.storageGet.mockImplementation(async (key) => {
      if (key === "tldwConfig") return storedConfig
      if (key === "tldwRefreshRotation") return refreshRotation
      return null
    })
    mocks.storageSet.mockImplementation(async (key, value) => {
      if (key === "tldwRefreshRotation") refreshRotation = value
    })
    let releaseFirst: () => void = () => {}
    const firstPending = new Promise<void>((resolve) => {
      releaseFirst = resolve
    })
    let firstRefreshed: () => void = () => {}
    const refreshed = new Promise<void>((resolve) => {
      firstRefreshed = resolve
    })
    let profileCalls = 0
    mocks.tldwRequest.mockImplementation(async (
      payload: { path: string },
      runtime: {
        getConfig: () => Promise<Record<string, unknown>>
        refreshAuth: () => Promise<void>
      }
    ) => {
      if (payload.path === "/api/v1/auth/refresh") {
        return {
          ok: true,
          status: 200,
          data: {
            access_token: memberToken,
            refresh_token: "member-refresh"
          }
        }
      }
      profileCalls += 1
      const initialConfig = await runtime.getConfig()
      if (profileCalls === 1) {
        await runtime.refreshAuth()
        const refreshedConfig = await runtime.getConfig()
        firstRefreshed()
        await firstPending
        return {
          ok: true,
          status: 200,
          data: {
            initialToken: initialConfig.accessToken,
            refreshedToken: refreshedConfig.accessToken
          }
        }
      }
      return {
        ok: true,
        status: 200,
        data: { initialToken: initialConfig.accessToken }
      }
    })
    const { bgRequest } = await importProxy()

    const first = bgRequest({ path: "/api/v1/persona/profiles", method: "GET" })
    await refreshed
    const second = bgRequest({ path: "/api/v1/persona/profiles", method: "GET" })
    await vi.waitFor(() => expect(profileCalls).toBe(2))
    releaseFirst()

    await expect(first).resolves.toEqual({
      initialToken: ownerToken,
      refreshedToken: memberToken
    })
    await expect(second).resolves.toEqual({ initialToken: memberToken })
  })

  it("does not put raw token material into the direct reuse key", async () => {
    mocks.runtimeId = null
    const firstToken = `${ownerToken}.first-secret-material`
    const secondToken = `${ownerToken}.second-secret-material`
    const firstConfig = {
      serverUrl: "https://server.example.test",
      authMode: "multi-user",
      accessToken: firstToken
    }
    const secondConfig = { ...firstConfig, accessToken: secondToken }
    mocks.storageGet
      .mockResolvedValueOnce(firstConfig)
      .mockResolvedValueOnce(secondConfig)
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { ok: true }
    })
    const { bgRequest } = await importProxy()

    await Promise.all([
      bgRequest({ path: "/api/v1/config/providers", method: "GET" }),
      bgRequest({ path: "/api/v1/config/providers", method: "GET" })
    ])

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
  })

  it("does not build a reuse key from caller-provided secret header values", async () => {
    mocks.runtimeId = null
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { ok: true }
    })
    const { bgRequest } = await importProxy()
    const headers = { Authorization: "Bearer header-secret-material" }

    await Promise.all([
      bgRequest({ path: "/api/v1/config/providers", method: "GET", headers }),
      bgRequest({ path: "/api/v1/config/providers", method: "GET", headers })
    ])

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(2)
  })

  it("partitions concurrent identical GETs by resolved server", async () => {
    const firstConfig = {
      serverUrl: "https://server-a.example.test",
      authMode: "multi-user",
      accessToken: ownerToken
    }
    const secondConfig = {
      ...firstConfig,
      serverUrl: "https://server-b.example.test"
    }
    mocks.storageGet
      .mockResolvedValueOnce(firstConfig)
      .mockResolvedValueOnce(secondConfig)
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { ok: true }
    })
    const { bgRequest } = await importProxy()

    const first = bgRequest({
      path: "/api/v1/config/providers",
      method: "GET"
    })
    const second = bgRequest({
      path: "/api/v1/config/providers",
      method: "GET"
    })

    await Promise.all([first, second])
    expect(mocks.tldwRequest).toHaveBeenCalledTimes(2)
  })

  it("partitions concurrent identical GETs by resolved principal", async () => {
    const firstConfig = {
      serverUrl: "https://server.example.test",
      authMode: "multi-user",
      accessToken: ownerToken
    }
    const secondConfig = { ...firstConfig, accessToken: memberToken }
    mocks.storageGet
      .mockResolvedValueOnce(firstConfig)
      .mockResolvedValueOnce(secondConfig)
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { ok: true }
    })
    const { bgRequest } = await importProxy()

    const first = bgRequest({
      path: "/api/v1/config/providers",
      method: "GET"
    })
    const second = bgRequest({
      path: "/api/v1/config/providers",
      method: "GET"
    })

    await Promise.all([first, second])
    expect(mocks.tldwRequest).toHaveBeenCalledTimes(2)
  })

  describe("single-user API keys (W9-1)", () => {
    // A complete device credential, so config resolution keeps the key.
    const singleUser = (apiKey: string) => ({
      serverUrl: "https://server.example.test",
      authMode: "single-user",
      authSource: "manual",
      credentialSource: "manual",
      apiKeyPersistence: "device",
      apiKeyServerOrigin: "https://server.example.test",
      apiKey
    })
    const readProviders = async () => {
      const { bgRequest } = await importProxy()
      return Promise.all([
        bgRequest({ path: "/api/v1/config/providers", method: "GET" }),
        bgRequest({ path: "/api/v1/config/providers", method: "GET" })
      ])
    }

    beforeEach(() => {
      mocks.getRuntimeSingleUserApiKeyOverride.mockReset()
      mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: { ok: true } })
    })

    it("partitions concurrent identical GETs by configured API key", async () => {
      mocks.storageGet
        .mockResolvedValueOnce(singleUser("account-a-key"))
        .mockResolvedValueOnce(singleUser("account-b-key"))
      await readProviders()
      expect(mocks.tldwRequest).toHaveBeenCalledTimes(2)
    })

    it("partitions concurrent identical GETs by the runtime API key they send", async () => {
      mocks.storageGet.mockImplementation(async (key) =>
        key === "tldwConfig" ? singleUser("stored-key") : null
      )
      mocks.getRuntimeSingleUserApiKeyOverride
        .mockReturnValueOnce("runtime-key-a")
        .mockReturnValueOnce("runtime-key-b")
      await readProviders()
      expect(mocks.tldwRequest).toHaveBeenCalledTimes(2)
    })

    it("still coalesces concurrent identical GETs that send the same API key", async () => {
      mocks.storageGet.mockImplementation(async (key) =>
        key === "tldwConfig" ? singleUser("shared-key") : null
      )
      await readProviders()
      expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
    })

    it("does not reuse one API key's 429 cooldown for another", async () => {
      let currentConfig = singleUser("account-a-key")
      mocks.storageGet.mockImplementation(async (key) =>
        key === "tldwConfig" ? currentConfig : null
      )
      mocks.tldwRequest
        .mockResolvedValueOnce({ ok: false, status: 429, error: "rate_limited" })
        .mockResolvedValueOnce({ ok: true, status: 200, data: { account: "b" } })
      const { bgRequest } = await importProxy()

      await expect(
        bgRequest({ path: "/api/v1/persona/profiles", method: "GET" })
      ).rejects.toMatchObject({ status: 429 })
      currentConfig = singleUser("account-b-key")

      await expect(
        bgRequest({ path: "/api/v1/persona/profiles", method: "GET" })
      ).resolves.toEqual({ account: "b" })
      expect(mocks.tldwRequest).toHaveBeenCalledTimes(2)
    })

    it("keeps the API key itself out of the coalescing key", async () => {
      const apiKey = "raw-single-user-secret-value"
      mocks.storageGet.mockImplementation(async (key) =>
        key === "tldwConfig" ? singleUser(apiKey) : null
      )
      const mapSet = vi.spyOn(Map.prototype, "set")
      try {
        await readProviders()
        const keys = mapSet.mock.calls
          .map(([key]) => key)
          .filter((key): key is string => typeof key === "string")
        expect(keys.some((key) => key.includes("/api/v1/config/providers"))).toBe(true)
        expect(keys.filter((key) => key.includes(apiKey))).toEqual([])
      } finally {
        mapSet.mockRestore()
      }
    })
  })

  it("keeps same-scope GET coalescing after resolving configuration", async () => {
    const currentConfig = {
      serverUrl: "https://server.example.test",
      authMode: "multi-user",
      accessToken: ownerToken
    }
    mocks.storageGet.mockImplementation(async (key) =>
      key === "tldwConfig" ? currentConfig : null
    )
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { ok: true }
    })
    const { bgRequest } = await importProxy()

    await Promise.all([
      bgRequest({
        path: "/api/v1/chats/chat-1/settings",
        method: "GET",
        expectedStatuses: [409, 404, 404]
      }),
      bgRequest({
        path: "/api/v1/chats/chat-1/settings",
        method: "GET",
        expectedStatuses: [404, 409]
      })
    ])

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
  })

  it("does not reuse a principal's 429 cooldown for another principal", async () => {
    let currentConfig = {
      serverUrl: "https://server.example.test",
      authMode: "multi-user",
      accessToken: ownerToken
    }
    mocks.storageGet.mockImplementation(async (key) =>
      key === "tldwConfig" ? currentConfig : null
    )
    mocks.tldwRequest
      .mockResolvedValueOnce({ ok: false, status: 429, error: "rate_limited" })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        data: { principal: "member" }
      })
    const { bgRequest } = await importProxy()

    await expect(
      bgRequest({ path: "/api/v1/persona/profiles", method: "GET" })
    ).rejects.toMatchObject({ status: 429 })
    currentConfig = { ...currentConfig, accessToken: memberToken }

    await expect(
      bgRequest({ path: "/api/v1/persona/profiles", method: "GET" })
    ).resolves.toEqual({ principal: "member" })
    expect(mocks.tldwRequest).toHaveBeenCalledTimes(2)
  })

  it("coalesces concurrent identical GETs into a single underlying request", async () => {
    let resolveSend: (value: unknown) => void = () => {}
    const pending = new Promise((resolve) => {
      resolveSend = resolve
    })
    mocks.tldwRequest.mockReturnValue(pending)

    const { bgRequest } = await importProxy()

    // Two identical concurrent GETs + one different concurrent GET.
    const a1 = bgRequest({ path: "/api/v1/users/me/profile?sections=preferences", method: "GET" })
    const a2 = bgRequest({ path: "/api/v1/users/me/profile?sections=preferences", method: "GET" })
    const b1 = bgRequest({ path: "/api/v1/config/providers", method: "GET" })

    resolveSend({ ok: true, status: 200, data: { ok: true } })
    const [ra1, ra2] = await Promise.all([a1, a2])
    await b1

    // Identical pair shares one underlying call; the different path makes its own.
    expect(mocks.tldwRequest).toHaveBeenCalledTimes(2)
    expect(ra1).toBe(ra2)
  })

  it("coalesces serialized returnResponse GETs", async () => {
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: [{ id: "persona-1" }]
    })
    const { bgRequest } = await importProxy()

    const [first, second] = await Promise.all([
      bgRequest({
        path: "/api/v1/persona/profiles",
        method: "GET",
        returnResponse: true
      }),
      bgRequest({
        path: "/api/v1/persona/profiles",
        method: "GET",
        returnResponse: true
      })
    ])

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
    expect(first).toBe(second)
  })

  it("coalesces equivalent normalized expected-status contracts", async () => {
    let resolveSend: (value: unknown) => void = () => {}
    mocks.tldwRequest.mockReturnValue(
      new Promise((resolve) => {
        resolveSend = resolve
      })
    )
    const { bgRequest } = await importProxy()

    const first = bgRequest({
      path: "/api/v1/chats/chat-1/settings",
      method: "GET",
      expectedStatuses: [409, 404, 404]
    })
    const second = bgRequest({
      path: "/api/v1/chats/chat-1/settings",
      method: "GET",
      expectedStatuses: [404, 409]
    })
    resolveSend({ ok: true, status: 200, data: { settings: {} } })

    const [firstResult, secondResult] = await Promise.all([first, second])

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
    expect(firstResult).toBe(secondResult)
  })

  it("does not coalesce different expected-status contracts", async () => {
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { settings: {} }
    })
    const { bgRequest } = await importProxy()

    await Promise.all([
      bgRequest({
        path: "/api/v1/chats/chat-1/settings",
        method: "GET",
        expectedStatuses: [404]
      }),
      bgRequest({
        path: "/api/v1/chats/chat-1/settings",
        method: "GET",
        expectedStatuses: [404, 409]
      })
    ])

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(2)
  })

  it("coalesces expected-status errors without changing rejection behavior", async () => {
    let resolveSend: (value: unknown) => void = () => {}
    mocks.tldwRequest.mockReturnValue(
      new Promise((resolve) => {
        resolveSend = resolve
      })
    )
    const { bgRequest } = await importProxy()
    const init = {
      path: "/api/v1/chats/chat-1/settings" as const,
      method: "GET" as const,
      expectedStatuses: [404]
    }

    const first = bgRequest(init)
    const second = bgRequest(init)
    resolveSend({ ok: false, status: 404, error: "Chat settings not found" })

    const results = await Promise.allSettled([first, second])

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
    expect(results).toEqual([
      expect.objectContaining({
        status: "rejected",
        reason: expect.objectContaining({ status: 404 })
      }),
      expect.objectContaining({
        status: "rejected",
        reason: expect.objectContaining({ status: 404 })
      })
    ])
  })

  it("does not coalesce returnResponse GETs with data-only GETs", async () => {
    mocks.tldwRequest.mockResolvedValue({
      ok: true,
      status: 200,
      data: { ok: true }
    })
    const { bgRequest } = await importProxy()

    await Promise.all([
      bgRequest({
        path: "/api/v1/persona/profiles",
        method: "GET",
        returnResponse: true
      }),
      bgRequest({ path: "/api/v1/persona/profiles", method: "GET" })
    ])

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(2)
  })

  it("reuses a recent rate-limited GET failure instead of bursting", async () => {
    mocks.tldwRequest.mockResolvedValue({
      ok: false,
      status: 429,
      error: "rate_limited"
    })
    const { bgRequest } = await importProxy()

    await expect(
      bgRequest({ path: "/api/v1/persona/profiles", method: "GET" })
    ).rejects.toMatchObject({ status: 429 })
    await expect(
      bgRequest({ path: "/api/v1/persona/profiles", method: "GET" })
    ).rejects.toMatchObject({ status: 429 })

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(1)
  })

  it("does not coalesce POST requests", async () => {
    mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: { ok: true } })
    const { bgRequest } = await importProxy()

    await Promise.all([
      bgRequest({ path: "/api/v1/users/me/profile", method: "POST", body: { a: 1 } }),
      bgRequest({ path: "/api/v1/users/me/profile", method: "POST", body: { a: 1 } })
    ])

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(2)
  })

  it("does not coalesce GETs with different timeoutMs", async () => {
    mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: { ok: true } })
    const { bgRequest } = await importProxy()

    await Promise.all([
      bgRequest({ path: "/api/v1/config/providers", method: "GET", timeoutMs: 5000 }),
      bgRequest({ path: "/api/v1/config/providers", method: "GET", timeoutMs: 30000 })
    ])

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(2)
  })

  it("does not coalesce absolute-URL GETs that differ only by noAuth omitted vs false", async () => {
    mocks.tldwRequest.mockResolvedValue({ ok: true, status: 200, data: { ok: true } })
    const { bgRequest } = await importProxy()

    await Promise.all([
      bgRequest({ path: "https://api.example.com/api/v1/health", method: "GET" }),
      bgRequest({ path: "https://api.example.com/api/v1/health", method: "GET", noAuth: false })
    ])

    expect(mocks.tldwRequest).toHaveBeenCalledTimes(2)
  })
})

it.each([
  ["/api/v1/chats/child", "GET"],
  ["/api/v1/chats/child/settings?scope_type=workspace&workspace_id=original", "GET"],
  ["/api/v1/chats/child/settings?scope_type=workspace&workspace_id=original", "PUT"]
])("forwards scoped fork inspection/settings through actual proxy: %s %s", async (path, method) => {
  vi.resetModules()
  vi.useRealTimers()
  mocks.runtimeId = "test-extension"
  mocks.sendMessage.mockReset()
  mocks.connect.mockReset()
  mocks.tldwRequest.mockReset()
  mocks.getRuntimeSingleUserApiKeyOverride.mockReturnValue(null)
  mocks.storageSet.mockReset().mockResolvedValue(undefined)
  mocks.storageRemove.mockReset().mockResolvedValue(undefined)
  mocks.sessionStorageGet.mockResolvedValue(null)
  const servicePromptConfig = declareManualScope("https://api.example.com", 7)
  mocks.sendMessage.mockResolvedValue({ok: true, status: 200, data: {conversation_id: "child", settings: {}}})
  const {bgRequest} = await importProxy()
  await bgRequest({path: path as `/api/v1/${string}`, method: method as "GET" | "PUT", servicePromptConfig, headers: {"X-TLDW-Expected-User-ID": "7"}, ...(method === "PUT" ? {body: {settings: {authorNote: "explicit"}}} : {})})
  expect(mocks.sendMessage).toHaveBeenCalledWith(expect.objectContaining({payload: expect.objectContaining({path, method, servicePromptConfig})}))
})


describe("classification captured worker scope", () => {
  beforeEach(() => {
    vi.resetModules();
    vi.useRealTimers();
    mocks.runtimeId = "test-extension";
    mocks.sendMessage.mockReset();
    mocks.tldwRequest.mockReset();
    mocks.getRuntimeSingleUserApiKeyOverride.mockReturnValue(null);
    mocks.storageGet.mockResolvedValue(null);
    mocks.sessionStorageGet.mockResolvedValue(null);
  });
  const body = {
    request_id: "0a348e21-7cd9-4ab6-8f22-06665df99685",
    provider: "llama.cpp",
    model: "existing-model",
    criterion: "Flag unpublished access codes.",
    text: "Fictional sample.",
  };
  const config = {
    serverUrl: "https://original.test",
    authMode: "single-user" as const,
    apiKey: "classification-fixture-key",
  };

  it("classification Stop sends cancellation for the exact authority-checked worker request", async () => {
    let finish!: (value: unknown) => void;
    mocks.sendMessage.mockImplementation((message: { type?: string }) => {
      if (message.type === "tldw:connection-authority")
        return Promise.resolve({ ok: true, epoch: "checked-epoch" });
      if (message.type === "tldw:cancel-request")
        return Promise.resolve({ ok: true, cancelled: true });
      return new Promise((resolve) => {
        finish = resolve;
      });
    });
    const { classifyModeration } = await import("@/services/moderation");
    const controller = new AbortController();
    const pending = classifyModeration(body, {
      configSnapshot: config,
      abortSignal: controller.signal,
    });
    const rejection = expect(pending).rejects.toMatchObject({
      name: "AbortError",
    });
    await vi.waitFor(() =>
      expect(
        mocks.sendMessage.mock.calls.some(
          ([message]) => message.type === "tldw:request",
        ),
      ).toBe(true),
    );
    const request = mocks.sendMessage.mock.calls.find(
      ([message]) => message.type === "tldw:request",
    )![0];
    expect(request.payload).toMatchObject({
      expectedConnectionAuthority: expect.any(String),
      expectedConnectionEpoch: "checked-epoch",
      requestId: expect.any(String),
      path: "/api/v1/moderation/classify",
    });
    controller.abort();
    await rejection;
    expect(mocks.sendMessage).toHaveBeenCalledWith({
      type: "tldw:cancel-request",
      payload: { requestId: request.payload.requestId },
    });
    finish({ ok: true, status: 200, data: {} });
    await Promise.resolve();
    expect(mocks.tldwRequest).not.toHaveBeenCalled();
  });

  it("classification refuses a changed account before handing any body to the worker", async () => {
    mocks.sendMessage.mockResolvedValue({ ok: false });
    const { classifyModeration } = await import("@/services/moderation");
    await expect(
      classifyModeration(body, {
        configSnapshot: config,
        abortSignal: new AbortController().signal,
      }),
    ).rejects.toThrow(/changed|scope/i);
    expect(
      mocks.sendMessage.mock.calls.every(
        ([message]) => message.type === "tldw:connection-authority",
      ),
    ).toBe(true);
    expect(mocks.tldwRequest).not.toHaveBeenCalled();
  });
});
