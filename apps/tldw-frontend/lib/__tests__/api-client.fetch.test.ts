import { afterAll, afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const ORIGINAL_ENV = { ...process.env }
const ORIGINAL_WINDOW_LOCATION = window.location

function setWindowLocation(href: string) {
  let current = new URL(href)
  Object.defineProperty(window, "location", {
    configurable: true,
    value: {
      get hash() {
        return current.hash
      },
      get href() {
        return current.href
      },
      set href(nextHref: string) {
        current = new URL(nextHref, current.href)
      },
      get origin() {
        return current.origin
      },
      get pathname() {
        return current.pathname
      },
      get search() {
        return current.search
      }
    }
  })
}

function jsonResponse(
  body: unknown,
  init: ResponseInit = {}
): Response {
  const headers = new Headers(init.headers)
  if (!headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json")
  }
  return new Response(JSON.stringify(body), {
    ...init,
    headers
  })
}

// History persistence is debounced (WP-15 / TASK-13522): lib/api buffers
// entries in lib/history and flushes them in one batched write. Track the
// fresh module instance each test creates (vi.resetModules re-evaluates it)
// so helpers flush the exact buffer that lib/api records into.
type HistoryModule = typeof import("@web/lib/history")
const historyModules: HistoryModule[] = []

function storedRequestHistory() {
  // Land any pending debounced writes first, so assertions read what is
  // actually at rest rather than a pre-flush empty store.
  historyModules[historyModules.length - 1]?.flushRequestHistory()
  return JSON.parse(localStorage.getItem("tldw-request-history") || "[]")
}

function storedSessionId() {
  const raw = localStorage.getItem("tldw-session-id")
  return raw ? JSON.parse(raw).id : null
}

function getFetchCall(fetchMock: ReturnType<typeof vi.fn>, index = 0) {
  const [url, init] = fetchMock.mock.calls[index] as [string, RequestInit]
  return {
    url,
    init,
    headers: new Headers(init.headers)
  }
}

async function loadApiModule() {
  vi.resetModules()
  // Import history BEFORE api so both share the same fresh post-reset
  // instance of the module (api's static import resolves into the new
  // registry entry this dynamic import creates).
  historyModules.push(await import("@web/lib/history"))
  return import("@web/lib/api")
}

describe("fetch-backed WebUI api client", () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    vi.clearAllMocks()
    vi.unstubAllGlobals()
    localStorage.clear()
    document.cookie = "csrf_token=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/"
    process.env = { ...ORIGINAL_ENV }
    delete process.env.NEXT_PUBLIC_API_URL
    delete process.env.NEXT_PUBLIC_API_VERSION
    delete process.env.NEXT_PUBLIC_API_BEARER
    delete process.env.NEXT_PUBLIC_X_API_KEY
    process.env.NEXT_PUBLIC_API_URL = "http://127.0.0.1:8000"
    setWindowLocation("http://localhost:3000/chat")
    localStorage.setItem(
      "tldw-session-id",
      JSON.stringify({ id: "sess-existing", timestamp: Date.now() })
    )
  })

  afterEach(() => {
    // Cancel any pending debounced flush on the history module instances this
    // test created, so a straggler real-time timer can never write phantom
    // history into a later test's storage.
    for (const historyModule of historyModules.splice(0)) {
      historyModule.clearRequestHistory()
    }
    vi.useRealTimers()
    process.env = { ...ORIGINAL_ENV }
  })

  afterAll(() => {
    Object.defineProperty(window, "location", {
      configurable: true,
      value: ORIGINAL_WINDOW_LOCATION
    })
  })

  it("uses fetch with mutable baseURL, JSON bodies, auth, CSRF, session headers, credentials, and history", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse(
        { ok: true },
        {
          status: 200,
          headers: {
            "X-Session-ID": "sess-response"
          }
        }
      )
    )
    vi.stubGlobal("fetch", fetchMock)
    localStorage.setItem("access_token", "jwt-token")
    document.cookie = "csrf_token=csrf-123; path=/"

    const { apiClient, default: api } = await loadApiModule()
    api.defaults.baseURL = "https://api.example.test/api/v9"

    await expect(
      apiClient.post(
        "/items",
        { title: "Research note" },
        { headers: { "X-Custom": "custom-value" } }
      )
    ).resolves.toEqual({ ok: true })

    const { url, init, headers } = getFetchCall(fetchMock)
    expect(url).toBe("https://api.example.test/api/v9/items")
    expect(init).toEqual(
      expect.objectContaining({
        method: "POST",
        credentials: "include",
        body: JSON.stringify({ title: "Research note" })
      })
    )
    expect(headers.get("Content-Type")).toBe("application/json")
    expect(headers.get("Authorization")).toBe("Bearer jwt-token")
    expect(headers.get("X-CSRF-Token")).toBe("csrf-123")
    expect(headers.get("X-Session-ID")).toBe("sess-existing")
    expect(headers.get("X-Custom")).toBe("custom-value")
    expect(storedSessionId()).toBe("sess-response")
    expect(storedRequestHistory()[0]).toEqual(
      expect.objectContaining({
        method: "POST",
        url: "/items",
        baseURL: "https://api.example.test/api/v9",
        status: 200,
        ok: true,
        responseBody: { ok: true }
      })
    )
  })

  it("merges default headers before applying request-specific overrides", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ dismissed: true }))
    vi.stubGlobal("fetch", fetchMock)

    const { apiClient, default: api } = await loadApiModule()
    api.defaults.headers["X-Default"] = "default-value"
    api.defaults.headers["X-Override"] = "default-value"

    await expect(
      apiClient.post("/notifications/1/dismiss", undefined, {
        headers: {
          "X-Override": "request-value"
        }
      })
    ).resolves.toEqual({ dismissed: true })

    const { init, headers } = getFetchCall(fetchMock)
    expect(init.body).toBeUndefined()
    expect(headers.get("Content-Type")).toBe("application/json")
    expect(headers.get("X-Default")).toBe("default-value")
    expect(headers.get("X-Override")).toBe("request-value")
  })

  it("omits forced content type and cookie credentials for FormData with X-API-KEY auth", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ uploaded: true }))
    vi.stubGlobal("fetch", fetchMock)
    localStorage.setItem("apiKey", "single-user-key")
    document.cookie = "csrf_token=csrf-ignored; path=/"

    const { apiClient, default: api } = await loadApiModule()
    api.defaults.baseURL = "/api/v1"
    const formData = new FormData()
    formData.set("file", new Blob(["hello"]), "hello.txt")

    await expect(apiClient.post("/media/add", formData)).resolves.toEqual({
      uploaded: true
    })

    const { url, init, headers } = getFetchCall(fetchMock)
    expect(url).toBe("/api/v1/media/add")
    expect(init.body).toBe(formData)
    expect(init.credentials).toBe("omit")
    expect(headers.get("Content-Type")).toBeNull()
    expect(headers.get("X-API-KEY")).toBe("single-user-key")
    expect(headers.get("X-CSRF-Token")).toBeNull()
  })

  it("preserves caller-provided authorization and api key headers", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ ok: true }))
    vi.stubGlobal("fetch", fetchMock)
    localStorage.setItem("access_token", "jwt-token")
    localStorage.setItem("apiKey", "stored-api-key")

    const { apiClient } = await loadApiModule()

    await expect(
      apiClient.get("/delegated", {
        headers: {
          Authorization: "Bearer caller-token",
          "X-API-KEY": "caller-api-key"
        }
      })
    ).resolves.toEqual({ ok: true })

    const { headers } = getFetchCall(fetchMock)
    expect(headers.get("Authorization")).toBe("Bearer caller-token")
    expect(headers.get("X-API-KEY")).toBe("caller-api-key")
  })

  it("preserves protocol-relative URLs when appending query params", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ ok: true }))
    vi.stubGlobal("fetch", fetchMock)

    const { apiClient } = await loadApiModule()

    await expect(
      apiClient.get("//cdn.example.test/resource", {
        params: {
          q: "search",
          page: 2
        }
      })
    ).resolves.toEqual({ ok: true })

    const { url } = getFetchCall(fetchMock)
    expect(url).toBe("//cdn.example.test/resource?q=search&page=2")
  })

  it("parses explicit JSON response types even when content type is missing", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: {
          "Content-Type": "text/plain"
        }
      })
    )
    vi.stubGlobal("fetch", fetchMock)

    const { apiClient } = await loadApiModule()

    await expect(
      apiClient.get("/mislabelled-json", { responseType: "json" })
    ).resolves.toEqual({ ok: true })
  })

  it("maps API error payloads and retry-after headers to ApiError", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse(
        { detail: "Rate limited" },
        {
          status: 429,
          headers: {
            "Retry-After": "17"
          }
        }
      )
    )
    vi.stubGlobal("fetch", fetchMock)

    const { apiClient } = await loadApiModule()

    await expect(apiClient.get("/limited")).rejects.toMatchObject({
      name: "ApiError",
      status: 429,
      statusCode: 429,
      detail: "Rate limited",
      retryAfter: 17,
      message: "Rate limited"
    })
    expect(storedRequestHistory()[0]).toEqual(
      expect.objectContaining({
        method: "GET",
        url: "/limited",
        status: 429,
        ok: false,
        errorMessage: "Rate limited"
      })
    )
  })

  it("keeps CSRF failures normalized to the existing refresh-page message", async () => {
    const secret = "csrf-upstream-secret"
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse({ detail: `CSRF token missing: ${secret}` }, { status: 403 })
    )
    vi.stubGlobal("fetch", fetchMock)

    const { apiClient } = await loadApiModule()

    await expect(apiClient.post("/notes", { text: "x" })).rejects.toMatchObject({
      name: "ApiError",
      status: 403,
      statusCode: 403,
      detail: "CSRF validation failed. Refresh the page and try again.",
      message: "CSRF validation failed. Refresh the page and try again."
    })
    expect(storedRequestHistory()[0]?.responseBody).toEqual({
      detail: "CSRF validation failed. Refresh the page and try again."
    })
    expect(JSON.stringify(storedRequestHistory()[0])).not.toContain(secret)
  })

  it("extracts JSON error details before applying success response types", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse({ detail: "Download denied" }, { status: 403 })
    )
    vi.stubGlobal("fetch", fetchMock)

    const { apiClient } = await loadApiModule()

    await expect(
      apiClient.get("/exports/archive", { responseType: "arraybuffer" })
    ).rejects.toMatchObject({
      name: "ApiError",
      status: 403,
      detail: "Download denied",
      message: "Download denied"
    })
  })

  it("maps structured provider errors without object coercion", async () => {
    const rawBackendDetail = "raw backend detail must not win"
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse(
        {
          detail: {
            error_code: "credential_store_unavailable",
            message: rawBackendDetail
          }
        },
        { status: 503, statusText: "Service Unavailable" }
      )
    )
    vi.stubGlobal("fetch", fetchMock)

    const { apiClient } = await loadApiModule()

    await expect(apiClient.post("/rag/search", {})).rejects.toMatchObject({
      name: "ApiError",
      status: 503,
      errorCode: "credential_store_unavailable",
      detail: "Provider credential storage is temporarily unavailable.",
      message: "Provider credential storage is temporarily unavailable."
    })
    expect(storedRequestHistory()[0]?.responseBody).toEqual({
      detail: {
        error_code: "credential_store_unavailable",
        message: "Provider credential storage is temporarily unavailable."
      }
    })
    expect(JSON.stringify(storedRequestHistory()[0])).not.toContain(
      rawBackendDetail
    )
  })

  it.each([
    ["new_sign_in_protected", "A new sign-in alert can only be dismissed from a browser that was signed in before it, or after 24 hours."],
    ["interactive_session_required", "This action needs a browser sign-in. API keys, virtual keys and service tokens cannot end sessions."]
  ])("passes the %s refusal through with fixed text", async (code, text) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
      jsonResponse({ detail: { code, message: "raw server text" } }, { status: 403, statusText: "Forbidden" })
    ))
    const { apiClient } = await loadApiModule()
    await expect(apiClient.post("/notifications/1/dismiss")).rejects.toMatchObject({
      name: "ApiError", status: 403, errorCode: code, detail: text, message: text
    })
    expect(JSON.stringify(storedRequestHistory()[0])).not.toContain("raw server text")
  })

  it("keeps the refusal allowlist closed", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
      jsonResponse({ detail: { code: "something_else", message: "m" } }, { status: 403, statusText: "Forbidden" })
    ))
    const { apiClient } = await loadApiModule()
    const err = await apiClient.post("/notifications/1/dismiss").catch((e) => e)
    expect(err).toMatchObject({ status: 403, message: "Forbidden" })
    expect(err.errorCode).toBeUndefined()
  })

  it("does not expose a refusal code on a 500", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
      jsonResponse({ detail: { code: "new_sign_in_protected", message: "m" } }, { status: 500, statusText: "Server Error" })
    ))
    const { apiClient } = await loadApiModule()
    const err = await apiClient.post("/notifications/1/dismiss").catch((e) => e)
    expect(err.status).toBe(500)
    expect(err.errorCode).toBeUndefined()
  })

  it("does not expose unknown nested error objects", async () => {
    const secret = "upstream-secret-provider-body"
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse(
        {
          detail: {
            error_code: "unknown_provider_failure",
            message: secret
          }
        },
        { status: 502, statusText: "Bad Gateway" }
      )
    )
    vi.stubGlobal("fetch", fetchMock)

    const { apiClient } = await loadApiModule()

    let failure: unknown
    try {
      await apiClient.post("/rag/search", {})
    } catch (error) {
      failure = error
    }
    expect(failure).toMatchObject({
      name: "ApiError",
      status: 502,
      message: "Bad Gateway"
    })
    expect(String(failure)).not.toContain("[object Object]")
    expect(String(failure)).not.toContain(secret)
    expect(JSON.stringify(storedRequestHistory()[0])).not.toContain(secret)
  })

  it("preserves only documented VN pre-admission conflicts through the real Retry client", async () => {
    const secret = "raw recipe data must not reach the browser"
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({
      detail: { code: "vn_asset_execution_recipe_invalid", message: secret, details: { recipe: secret }, retryable: false }
    }, { status: 409, statusText: "Conflict" })))
    await loadApiModule()
    const { retryVNAssetSlot } = await import("@web/lib/api/vnAssets")
    await expect(retryVNAssetSlot(7, 12, { idempotency_key: "vn-generation-original-key", source_batch_id: 41 })).rejects.toMatchObject({
      status: 409, errorCode: "vn_asset_execution_recipe_invalid",
      message: "The original backend selection cannot be read. Start generation to use current settings."
    })
    expect(JSON.stringify(storedRequestHistory())).not.toContain(secret)
  })

  it.each([
    ["/rag/search", 409, "vn_asset_execution_recipe_invalid"],
    ["/vn/vn-assets/packs/7/slots/12/retry", 500, "vn_asset_execution_recipe_invalid"],
    ["/vn/vn-assets/packs/7/slots/12/retry", 409, "idempotency_key_in_progress"]
  ])("does not classify ambiguous or unrelated errors as VN rejections (%s, %s, %s)", async (path, status, code) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ detail: { code, message: "private detail", details: {}, retryable: false } }, { status, statusText: "Conflict" })))
    const { apiClient } = await loadApiModule()
    let failure: unknown
    try { await apiClient.post(path as string, {}) } catch (error) { failure = error }
    expect(failure).toMatchObject({ status, message: "Conflict" })
    expect((failure as { errorCode?: string }).errorCode).toBeUndefined()
    expect(JSON.stringify(storedRequestHistory())).not.toContain("private detail")
  })

  it("does not mistake a provider-shaped field for a VN pre-admission rejection", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({
      detail: { error_code: "vn_asset_execution_recipe_invalid", message: "private detail" }
    }, { status: 409, statusText: "Conflict" })))
    const { apiClient } = await loadApiModule()
    await expect(apiClient.post("/vn/vn-assets/packs/7/slots/12/retry", {})).rejects.toMatchObject({ status: 409, message: "Conflict" })
  })

  it("does not expose or persist untyped server-error strings", async () => {
    const secret = "legacy-upstream-provider-secret"
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse(
        { detail: secret },
        { status: 502, statusText: "Bad Gateway" }
      )
    )
    vi.stubGlobal("fetch", fetchMock)

    const { apiClient } = await loadApiModule()

    await expect(apiClient.post("/rag/search", {})).rejects.toMatchObject({
      name: "ApiError",
      status: 502,
      message: "Bad Gateway"
    })
    expect(JSON.stringify(storedRequestHistory()[0])).not.toContain(secret)
  })

  it("keeps app auth when a structured provider error uses status 401", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse(
        {
          detail: {
            error_code: "provider_authentication_failed",
            message: "raw upstream authentication detail"
          }
        },
        { status: 401, statusText: "Unauthorized" }
      )
    )
    vi.stubGlobal("fetch", fetchMock)
    localStorage.setItem("access_token", "jwt-token")
    localStorage.setItem("user", JSON.stringify({ username: "alice" }))

    const { apiClient } = await loadApiModule()

    await expect(apiClient.post("/rag/search", {})).rejects.toMatchObject({
      name: "ApiError",
      status: 401,
      errorCode: "provider_authentication_failed",
      message: "The selected provider credentials could not be authenticated."
    })
    expect(localStorage.getItem("access_token")).toBe("jwt-token")
    expect(localStorage.getItem("user")).not.toBeNull()
    expect(window.location.href).toBe("http://localhost:3000/chat")
  })

  it("preserves the public provider quota code using client-owned text", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse(
      { detail: { error_code: "provider_rate_limited", message: "private-upstream-diagnostic" } },
      { status: 429, statusText: "Too Many Requests" }
    )))
    const { apiClient } = await loadApiModule()
    await expect(apiClient.post("/chat/completions", {})).rejects.toMatchObject({
      status: 429,
      errorCode: "provider_rate_limited",
      message: "The selected provider reached a rate limit or quota."
    })
    expect(JSON.stringify(storedRequestHistory()[0])).not.toContain("private-upstream-diagnostic")
  })

  it.each([
    {
      label: "status-incompatible provider code",
      detail: {
        error_code: "provider_request_invalid",
        message: "The selected provider or model is invalid."
      }
    },
    {
      label: "provider-authentication code without its required message",
      detail: {
        error_code: "provider_authentication_failed"
      }
    }
  ])("clears app auth for a 401 with $label", async ({ detail }) => {
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse({ detail }, { status: 401, statusText: "Unauthorized" })
    )
    vi.stubGlobal("fetch", fetchMock)
    localStorage.setItem("access_token", "jwt-token")
    localStorage.setItem("user", JSON.stringify({ username: "alice" }))

    const { apiClient } = await loadApiModule()

    await expect(apiClient.get("/protected")).rejects.toMatchObject({
      name: "ApiError",
      status: 401
    })
    expect(localStorage.getItem("access_token")).toBeNull()
    expect(localStorage.getItem("user")).toBeNull()
    expect(window.location.href).toBe("http://localhost:3000/login")
  })

  it("clears auth state and redirects on unauthorized responses with malformed bodies", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response("{not-json", {
        status: 401,
        statusText: "Unauthorized",
        headers: {
          "Content-Type": "application/json"
        }
      })
    )
    vi.stubGlobal("fetch", fetchMock)
    localStorage.setItem("access_token", "jwt-token")
    localStorage.setItem("user", JSON.stringify({ username: "alice" }))
    setWindowLocation("http://localhost:3000/chat")

    const { apiClient } = await loadApiModule()

    await expect(apiClient.get("/protected")).rejects.toMatchObject({
      name: "ApiError",
      status: 401
    })
    expect(localStorage.getItem("access_token")).toBeNull()
    expect(localStorage.getItem("user")).toBeNull()
    expect(window.location.href).toBe("http://localhost:3000/login")
    expect(storedRequestHistory()[0]).toEqual(
      expect.objectContaining({
        method: "GET",
        url: "/protected",
        status: 401,
        ok: false
      })
    )
  })

  it("does not clear a newer session when an old-token request returns 401", async () => {
    let resolveResponse: ((response: Response) => void) | undefined
    const fetchMock = vi.fn(
      () => new Promise<Response>((resolve) => { resolveResponse = resolve })
    )
    vi.stubGlobal("fetch", fetchMock)
    localStorage.setItem("access_token", "old-token")
    localStorage.setItem("user", JSON.stringify({ username: "alice" }))
    setWindowLocation("http://localhost:3000/chat")
    const { apiClient } = await loadApiModule()

    const request = apiClient.get("/notifications/unread-count")
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1))
    localStorage.setItem("access_token", "new-token")
    localStorage.setItem("user", JSON.stringify({ username: "bob" }))
    resolveResponse?.(jsonResponse({ detail: "Expired" }, { status: 401 }))

    await expect(request).rejects.toMatchObject({ status: 401 })
    expect(localStorage.getItem("access_token")).toBe("new-token")
    expect(localStorage.getItem("user")).toContain("bob")
    expect(window.location.href).toBe("http://localhost:3000/chat")
  })

  it("does not clear a JWT login established after a non-bearer request started", async () => {
    let resolveResponse: ((response: Response) => void) | undefined
    vi.stubGlobal("fetch", vi.fn(
      () => new Promise<Response>((resolve) => { resolveResponse = resolve })
    ))
    setWindowLocation("http://localhost:3000/chat")
    const { apiClient } = await loadApiModule()

    const request = apiClient.get("/notifications/unread-count", {
      headers: { "X-API-KEY": "old-api-key" },
      withCredentials: false
    })
    await vi.waitFor(() => expect(fetch).toHaveBeenCalledTimes(1))
    localStorage.setItem("access_token", "new-login-token")
    localStorage.setItem("user", JSON.stringify({ username: "bob" }))
    resolveResponse?.(jsonResponse({ detail: "Unauthorized" }, { status: 401 }))

    await expect(request).rejects.toMatchObject({ status: 401 })
    expect(localStorage.getItem("access_token")).toBe("new-login-token")
    expect(localStorage.getItem("user")).toContain("bob")
  })

  it("does not clear an unchanged JWT when a non-bearer request returns 401", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        jsonResponse({ detail: "Unauthorized" }, { status: 401 })
      )
    )
    localStorage.setItem("access_token", "jwt-token")
    localStorage.setItem("user", JSON.stringify({ username: "alice" }))
    setWindowLocation("http://localhost:3000/chat")
    const { apiClient } = await loadApiModule()

    await expect(
      apiClient.get("/single-user-resource", {
        headers: {
          Authorization: "Basic c2luZ2xlLXVzZXI=",
          "X-API-KEY": "single-user-key"
        },
        withCredentials: false
      })
    ).rejects.toMatchObject({ status: 401 })

    expect(localStorage.getItem("access_token")).toBe("jwt-token")
    expect(localStorage.getItem("user")).toContain("alice")
    expect(window.location.href).toBe("http://localhost:3000/chat")
  })

  it.each([
    { method: "get", url: "/llm/models/metadata", deadline: 60_000 },
    { method: "get", url: "/llm/models/metadata?refresh=1", deadline: 60_000 },
    { method: "get", url: "http://127.0.0.1:8000/api/v1/llm/models/metadata", deadline: 60_000 },
    { method: "post", url: "/slides/jobs", deadline: 120_000 },
    { method: "get", url: "/generic-resource", deadline: 30_000 },
    { method: "get", url: "/llm/models/metadata", deadline: 5_000, override: 5_000 }
  ])("uses $deadline ms for actual $method $url requests", async ({ method, url, deadline, override }) => {
    vi.useFakeTimers()
    const fetchMock = vi.fn((_url: string, init?: RequestInit) =>
      new Promise((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"))
        })
      })
    )
    vi.stubGlobal("fetch", fetchMock)
    const { apiClient } = await loadApiModule()
    const config = { timeout: override }
    const request = method === "post"
      ? apiClient.post(url, {}, config)
      : apiClient.get(url, config)
    const assertion = expect(request).rejects.toMatchObject({
      name: "ApiError",
      message: "Request timed out"
    })
    await vi.advanceTimersByTimeAsync(deadline - 1)
    expect(getFetchCall(fetchMock).init.signal?.aborted).toBe(false)
    await vi.advanceTimersByTimeAsync(1)
    await assertion
    expect(getFetchCall(fetchMock).init.signal?.aborted).toBe(true)
  })

  it.each(["17", "Wed, 14 Oct 2026 12:00:17 GMT"])(
    "keeps Retry-After %s in web error seconds",
    async (retryAfter) => {
      vi.useFakeTimers()
      vi.setSystemTime(new Date("2026-10-14T12:00:00Z"))
      vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
        jsonResponse({ detail: "Rate limited" }, { status: 429, headers: { "Retry-After": retryAfter } })
      ))
      const { apiClient } = await loadApiModule()
      await expect(apiClient.get("/rate-limited")).rejects.toMatchObject({
        name: "ApiError",
        status: 429,
        retryAfter: 17
      })
    }
  )

  it("supports timeout cancellation and caller-provided abort signals", async () => {
    vi.useFakeTimers()
    const fetchMock = vi.fn((_url: string, init?: RequestInit) => {
      return new Promise((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"))
        })
      })
    })
    vi.stubGlobal("fetch", fetchMock)

    const { apiClient } = await loadApiModule()
    const request = apiClient.get("/slow", { timeout: 5 })
    const requestAssertion = expect(request).rejects.toMatchObject({
      name: "ApiError"
    })

    await vi.advanceTimersByTimeAsync(5)

    await requestAssertion
    expect((fetchMock.mock.calls[0][1] as RequestInit).signal?.aborted).toBe(
      true
    )
    expect(storedRequestHistory()[0]).toEqual(
      expect.objectContaining({
        url: "/slow",
        ok: false,
        errorMessage: "Request timed out"
      })
    )

    localStorage.removeItem("tldw-request-history")

    const controller = new AbortController()
    const abortedRequest = apiClient.get("/caller-abort", {
      signal: controller.signal
    })
    controller.abort()

    await expect(abortedRequest).rejects.toMatchObject({
      name: "AbortError",
      code: "REQUEST_ABORTED",
      message: "Request aborted"
    })
    expect(storedRequestHistory()).toEqual([])
  })

  it("returns binary and empty responses using the request config response type", async () => {
    const bytes = new Uint8Array([1, 2, 3])
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(bytes, { status: 200 }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }))
    vi.stubGlobal("fetch", fetchMock)

    const { apiClient } = await loadApiModule()

    const binary = await apiClient.get<ArrayBuffer>("/binary", {
      responseType: "arraybuffer"
    })
    expect(Array.from(new Uint8Array(binary))).toEqual([1, 2, 3])

    await expect(apiClient.delete("/empty")).resolves.toBeUndefined()
  })
})
