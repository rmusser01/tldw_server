/**
 * ACP REST and WebSocket Client
 */

import type {
  ACPAgentListResponse,
  ACPPromptOperationStatusResponse,
  ACPSessionDetailResponse,
  ACPSessionForkRequest,
  ACPSessionForkResponse,
  ACPSessionListResponse,
  ACPSessionNewRequest,
  ACPSessionNewResponse,
  ACPSessionPromptRequest,
  ACPSessionPromptResponse,
  ACPSessionUsageResponse,
  ACPWSClientMessage,
  ACPWSServerMessage,
} from "./types"
import { shouldRetryACPWebSocketClose } from "./constants"
import {
  isUnsafeMethod,
  readBrowserCookie,
  resolveBrowserRequestTransport
} from "@/services/tldw/request-core"
import { isCookieSessionBrowserTransport } from "@/services/tldw/browser-networking"
import {
  resolveCookieSessionWebSocketBase,
  resolveBrowserWebSocketBase,
} from "@/services/tldw/browser-websocket"

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

export interface ACPClientConfig {
  serverUrl: string
  authMode?: "single-user" | "multi-user"
  authSource?: "manual" | "cookie-session"
  getAuthHeaders: () => Promise<Record<string, string>>
  getAuthParams: () => Promise<{ token?: string; api_key?: string }>
}

export const fetchACPRequest = async (
  config: ACPClientConfig,
  path: string,
  options: RequestInit = {}
): Promise<Response> => {
  const transport = resolveBrowserRequestTransport({
    config: {
      serverUrl: config.serverUrl,
      authMode: config.authMode,
      authSource: config.authSource
    },
    path
  })
  const cookieSession = isCookieSessionBrowserTransport({
    authMode: config.authMode,
    authSource: config.authSource,
    transportMode: transport.mode,
    transportKind: transport.kind,
    pageOrigin:
      typeof window === "undefined" ? null : String(window.location?.origin || "")
  })
  const authHeaders =
    transport.mode === "hosted" || cookieSession
      ? {}
      : await config.getAuthHeaders()
  const baseHeaders = {
    "Content-Type": "application/json",
    ...authHeaders,
    ...options.headers
  }
  const requestHeaders: HeadersInit = cookieSession
    ? new Headers(baseHeaders)
    : baseHeaders
  if (cookieSession) {
    const cookieHeaders = requestHeaders as Headers
    cookieHeaders.delete("Authorization")
    cookieHeaders.delete("X-API-KEY")
    cookieHeaders.delete("X-CSRF-Token")
    if (isUnsafeMethod(options.method || "GET")) {
      const csrfToken = readBrowserCookie("csrf_token")
      if (csrfToken) cookieHeaders.set("X-CSRF-Token", csrfToken)
    }
  }

  return fetch(transport.url, {
    ...options,
    headers: requestHeaders,
    ...(cookieSession ? { credentials: "same-origin" as const } : {})
  })
}

// -----------------------------------------------------------------------------
// REST Client
// -----------------------------------------------------------------------------

export class ACPRestClient {
  constructor(private config: ACPClientConfig) {}

  private buildQuery(params?: Record<string, string | number | boolean | null | undefined>): string {
    if (!params) {
      return ""
    }

    const searchParams = new URLSearchParams()
    for (const [key, value] of Object.entries(params)) {
      if (value === undefined || value === null || value === "") {
        continue
      }
      searchParams.set(key, String(value))
    }

    const query = searchParams.toString()
    return query ? `?${query}` : ""
  }

  private async request<T>(
    path: string,
    options: RequestInit = {}
  ): Promise<T> {
    const response = await fetchACPRequest(this.config, path, options)

    if (!response.ok) {
      const errorBody = await response.json().catch(() => ({ detail: response.statusText }))
      const detail =
        errorBody && typeof errorBody === "object" && "detail" in errorBody
          ? errorBody.detail
          : response.statusText
      const detailRecord =
        detail && typeof detail === "object" && !Array.isArray(detail)
          ? (detail as Record<string, unknown>)
          : null
      const detailCode =
        detailRecord && typeof detailRecord.code === "string" && detailRecord.code.trim().length > 0
          ? detailRecord.code.trim()
          : undefined
      const detailMessage =
        detailRecord && typeof detailRecord.message === "string" && detailRecord.message.trim().length > 0
          ? detailRecord.message.trim()
          : undefined
      const topLevelCode =
        errorBody && typeof errorBody === "object"
          ? typeof (errorBody as Record<string, unknown>).error_code === "string"
            ? (errorBody as Record<string, unknown>).error_code as string
            : typeof (errorBody as Record<string, unknown>).code === "string"
              ? (errorBody as Record<string, unknown>).code as string
              : undefined
          : undefined
      const resolvedCode = detailCode ?? topLevelCode
      const requestError = new Error(
        typeof detail === "string" && detail.trim().length > 0
          ? detail
          : detailMessage ?? resolvedCode ?? `HTTP ${response.status}`
      ) as Error & {
        status?: number
        code?: string
        errorCode?: string
        detail?: unknown
        details?: unknown
      }
      requestError.status = response.status
      requestError.code = resolvedCode
      requestError.errorCode = resolvedCode
      requestError.detail = detail
      requestError.details = errorBody
      throw requestError
    }

    return response.json()
  }

  /**
   * Get list of available agents and their configuration status
   */
  async getAvailableAgents(): Promise<ACPAgentListResponse> {
    return this.request<ACPAgentListResponse>("/api/v1/acp/agents")
  }

  /**
   * Create a new ACP session
   */
  async createSession(request: ACPSessionNewRequest): Promise<ACPSessionNewResponse> {
    return this.request<ACPSessionNewResponse>("/api/v1/acp/sessions/new", {
      method: "POST",
      body: JSON.stringify(request),
    })
  }

  /**
   * Send a prompt to an existing session
   */
  async sendPrompt(request: ACPSessionPromptRequest): Promise<ACPSessionPromptResponse> {
    return this.request<ACPSessionPromptResponse>("/api/v1/acp/sessions/prompt", {
      method: "POST",
      body: JSON.stringify(request),
    })
  }

  /**
   * Cancel the current operation in a session
   */
  async cancelSession(sessionId: string): Promise<void> {
    await this.request<{ status: string }>("/api/v1/acp/sessions/cancel", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId }),
    })
  }

  /**
   * Close and cleanup a session
   */
  async closeSession(sessionId: string): Promise<void> {
    await this.request<{ status: string }>("/api/v1/acp/sessions/close", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId }),
    })
  }

  /**
   * List ACP sessions for the authenticated user
   */
  async listSessions(params?: {
    status?: string
    agent_type?: string
    workspace_id?: string
    limit?: number
    offset?: number
  }): Promise<ACPSessionListResponse> {
    const query = this.buildQuery(params)
    return this.request<ACPSessionListResponse>(`/api/v1/acp/sessions${query}`)
  }

  /**
   * Get ACP session detail including message history
   */
  async getSessionDetail(sessionId: string): Promise<ACPSessionDetailResponse> {
    return this.request<ACPSessionDetailResponse>(
      `/api/v1/acp/sessions/${encodeURIComponent(sessionId)}/detail`
    )
  }

  /**
   * Get ACP session usage totals
   */
  async getSessionUsage(sessionId: string): Promise<ACPSessionUsageResponse> {
    return this.request<ACPSessionUsageResponse>(
      `/api/v1/acp/sessions/${encodeURIComponent(sessionId)}/usage`
    )
  }

  /**
   * Fork an existing ACP session
   */
  async forkSession(
    sessionId: string,
    request: ACPSessionForkRequest
  ): Promise<ACPSessionForkResponse> {
    return this.request<ACPSessionForkResponse>(
      `/api/v1/acp/sessions/${encodeURIComponent(sessionId)}/fork`,
      {
        method: "POST",
        body: JSON.stringify(request),
      }
    )
  }

  /**
   * Poll for updates (fallback when WebSocket unavailable)
   */
  async getUpdates(sessionId: string, limit = 100): Promise<Array<Record<string, unknown>>> {
    const response = await this.request<{ updates: Array<Record<string, unknown>> }>(
      `/api/v1/acp/sessions/${encodeURIComponent(sessionId)}/updates?limit=${limit}`
    )
    return response.updates
  }

  /**
   * Fetch sanitized status receipt for a linked idempotent prompt operation without dispatching
   */
  async getPromptOperationStatus(
    sessionId: string,
    key: string,
    generation: number
  ): Promise<ACPPromptOperationStatusResponse> {
    return this.request<ACPPromptOperationStatusResponse>(
      `/api/v1/acp/sessions/${encodeURIComponent(sessionId)}/prompt-operations/${encodeURIComponent(key)}?generation=${encodeURIComponent(String(generation))}`
    )
  }

  /**
   * Submit a scoped permission decision via REST (D5 parity with WS permission_response)
   */
  async submitPermissionDecision(
    sessionId: string,
    requestId: string,
    payload: {
      approved: boolean
      scope?: "once" | "session_exact" | "tier"
      batch_approve_tier?: string
      attempt_id?: string | null
      generation?: number
    }
  ): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>(
      `/api/v1/acp/sessions/${encodeURIComponent(sessionId)}/permissions/${encodeURIComponent(requestId)}/decision`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    )
  }

  /**
   * Revoke all cached session-scoped permission grants for an ACP session
   */
  async revokeSessionGrants(sessionId: string): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>(
      `/api/v1/acp/sessions/${encodeURIComponent(sessionId)}/permissions/revoke`,
      { method: "POST" }
    )
  }

  /**
   * Answer a structured ask-user decision card via REST
   */
  async answerAskUser(
    sessionId: string,
    requestId: string,
    payload: {
      selected_option_ids?: string[]
      free_text?: string | null
      attempt_id?: string | null
      generation?: number
    }
  ): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>(
      `/api/v1/acp/sessions/${encodeURIComponent(sessionId)}/ask-user/${encodeURIComponent(requestId)}`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    )
  }

  /**
   * Queue a non-interrupting steering directive for the next safe tool boundary
   */
  async sendSteer(
    sessionId: string,
    payload: {
      content: string
      attempt_id?: string | null
      generation?: number
      command_id?: string
    }
  ): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>(
      `/api/v1/acp/sessions/${encodeURIComponent(sessionId)}/steer`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    )
  }

  /**
   * Issue an interrupting redirect directive preserving completed tool calls
   */
  async sendRedirect(
    sessionId: string,
    payload: {
      content: string
      attempt_id?: string | null
      generation?: number
      command_id?: string
    }
  ): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>(
      `/api/v1/acp/sessions/${encodeURIComponent(sessionId)}/redirect`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    )
  }

  /**
   * Toggle dispatch hold for new prompts on this session
   */
  async setDispatchHold(
    sessionId: string,
    payload: { held: boolean; reason?: string | null }
  ): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>(
      `/api/v1/acp/sessions/${encodeURIComponent(sessionId)}/dispatch-hold`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    )
  }

  /**
   * Fetch typed Plan/Todo list for a session
   */
  async getPlan(sessionId: string): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>(
      `/api/v1/acp/sessions/${encodeURIComponent(sessionId)}/plan`
    )
  }

  /**
   * Fetch capabilities & effective policy preview for a session
   */
  async getCapabilitiesPreview(sessionId: string): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>(
      `/api/v1/acp/sessions/${encodeURIComponent(sessionId)}/capabilities-preview`
    )
  }
}

// -----------------------------------------------------------------------------
// WebSocket Client
// -----------------------------------------------------------------------------

export interface ACPWebSocketCallbacks {
  onOpen?: () => void
  onClose?: (code: number, reason: string) => void
  onError?: (error: Event) => void
  onMessage?: (message: ACPWSServerMessage) => void
}

export class ACPWebSocketClient {
  private ws: WebSocket | null = null
  private reconnectAttempts = 0
  private reconnectTimeout: ReturnType<typeof setTimeout> | null = null
  private isClosedManually = false

  private lastSequence = 0

  constructor(
    private config: ACPClientConfig,
    private callbacks: ACPWebSocketCallbacks = {}
  ) {}

  /**
   * Connect to the WebSocket endpoint for a session (with optional sequence replay)
   */
  async connect(sessionId: string, options?: { lastSequence?: number }): Promise<void> {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      console.warn("WebSocket already connected")
      return
    }

    if (typeof options?.lastSequence === "number" && options.lastSequence > this.lastSequence) {
      this.lastSequence = options.lastSequence
    }
    const effectiveLastSequence = options?.lastSequence ?? this.lastSequence

    this.isClosedManually = false
    const cookieBase = resolveCookieSessionWebSocketBase(this.config)
    const cookieSession = Boolean(cookieBase)
    const authParams = cookieSession ? {} : await this.config.getAuthParams()
    const wsUrl = cookieBase || resolveBrowserWebSocketBase(this.config.serverUrl)
    const params = new URLSearchParams()
    if (authParams.token) params.set("token", authParams.token)
    if (authParams.api_key) params.set("api_key", authParams.api_key)
    if (effectiveLastSequence > 0) {
      params.set("last_sequence", String(effectiveLastSequence))
    }

    const query = params.toString()
    const url = `${wsUrl}/api/v1/acp/sessions/${encodeURIComponent(sessionId)}/stream${query ? `?${query}` : ""}`

    this.ws = new WebSocket(url)

    this.ws.onopen = () => {
      this.reconnectAttempts = 0
      this.callbacks.onOpen?.()
    }

    this.ws.onclose = (event) => {
      this.callbacks.onClose?.(event.code, event.reason)

      // Attempt reconnection if not manually closed
      if (!this.isClosedManually && shouldRetryACPWebSocketClose(event.code)) {
        this.scheduleReconnect(sessionId)
      }
    }

    this.ws.onerror = (event) => {
      this.callbacks.onError?.(event)
    }

    this.ws.onmessage = (event) => {
      try {
        const message = JSON.parse(event.data) as ACPWSServerMessage
        const seq = (message as { sequence?: unknown }).sequence
        if (typeof seq === "number" && seq > this.lastSequence) {
          this.lastSequence = seq
        }
        this.callbacks.onMessage?.(message)
      } catch (e) {
        console.error("Failed to parse WebSocket message:", e)
      }
    }
  }

  /**
   * Send a message to the server
   */
  send(message: ACPWSClientMessage): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      throw new Error("WebSocket not connected")
    }
    this.ws.send(JSON.stringify(message))
  }

  /**
   * Send a permission response
   */
  respondToPermission(
    requestId: string,
    approved: boolean,
    batchApproveTier?: string,
    options?: { scope?: "once" | "session_exact" | "tier"; attemptId?: string | null; generation?: number }
  ): void {
    this.send({
      type: "permission_response",
      request_id: requestId,
      approved,
      scope: options?.scope,
      batch_approve_tier: batchApproveTier as any,
      attempt_id: options?.attemptId,
      generation: options?.generation,
    })
  }

  /**
   * Answer a structured ask-user prompt via WebSocket
   */
  answerAskUser(
    requestId: string,
    payload: {
      selectedOptionIds?: string[]
      freeText?: string | null
      attemptId?: string | null
      generation?: number
    }
  ): void {
    this.send({
      type: "ask_user_response",
      request_id: requestId,
      selected_option_ids: payload.selectedOptionIds,
      free_text: payload.freeText,
      attempt_id: payload.attemptId,
      generation: payload.generation,
    })
  }

  /**
   * Queue a steer directive via WebSocket
   */
  sendSteer(
    sessionId: string,
    content: string,
    options?: { attemptId?: string | null; generation?: number; commandId?: string }
  ): void {
    this.send({
      type: "steer",
      session_id: sessionId,
      content,
      attempt_id: options?.attemptId,
      generation: options?.generation,
      command_id: options?.commandId,
    })
  }

  /**
   * Issue an interrupting redirect via WebSocket
   */
  sendRedirect(
    sessionId: string,
    content: string,
    options?: { attemptId?: string | null; generation?: number; commandId?: string }
  ): void {
    this.send({
      type: "redirect",
      session_id: sessionId,
      content,
      attempt_id: options?.attemptId,
      generation: options?.generation,
      command_id: options?.commandId,
    })
  }

  /**
   * Toggle dispatch hold via WebSocket
   */
  setDispatchHold(sessionId: string, held: boolean, reason?: string | null): void {
    this.send({
      type: "dispatch_hold",
      session_id: sessionId,
      held,
      reason,
    })
  }

  /**
   * Send a cancel request (optionally attempt/generation-fenced)
   */
  cancelOperation(
    sessionId: string,
    options?: { attemptId?: string | null; generation?: number }
  ): void {
    this.send({
      type: "cancel",
      session_id: sessionId,
      attempt_id: options?.attemptId,
      generation: options?.generation,
    })
  }

  /**
   * Send a prompt via WebSocket
   */
  sendPrompt(
    sessionId: string,
    prompt: Array<{ role: "system" | "user" | "assistant"; content: string }>,
    options?: { commandId?: string }
  ): void {
    this.send({
      type: "prompt",
      session_id: sessionId,
      command_id: options?.commandId,
      prompt,
    })
  }

  /**
   * Close the WebSocket connection
   */
  close(): void {
    this.isClosedManually = true
    if (this.reconnectTimeout) {
      clearTimeout(this.reconnectTimeout)
      this.reconnectTimeout = null
    }
    if (this.ws) {
      this.ws.close()
      this.ws = null
    }
  }

  /**
   * Check if connected
   */
  get isConnected(): boolean {
    return this.ws !== null && this.ws.readyState === WebSocket.OPEN
  }

  /**
   * Get the current WebSocket state
   */
  get state(): number | null {
    return this.ws?.readyState ?? null
  }

  private scheduleReconnect(sessionId: string): void {
    if (this.reconnectAttempts >= 10) {
      console.error("Max reconnection attempts reached")
      return
    }

    const delay = Math.min(
      1000 * Math.pow(1.5, this.reconnectAttempts),
      30000
    )

    this.reconnectTimeout = setTimeout(() => {
      this.reconnectAttempts++
      console.log(`Attempting reconnection ${this.reconnectAttempts}/10...`)
      this.connect(sessionId, { lastSequence: this.lastSequence }).catch(console.error)
    }, delay)
  }
}

// -----------------------------------------------------------------------------
// Combined Client Factory
// -----------------------------------------------------------------------------

export function createACPClient(config: ACPClientConfig) {
  return {
    rest: new ACPRestClient(config),
    createWebSocket: (callbacks: ACPWebSocketCallbacks = {}) =>
      new ACPWebSocketClient(config, callbacks),
  }
}
