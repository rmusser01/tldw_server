/**
 * useACPSession - React hook for ACP session management
 *
 * Provides WebSocket-based real-time communication with ACP sessions,
 * handling connection state, updates, and permission flows.
 */

import React from "react"
import { useCanonicalConnectionConfig } from "@/hooks/useCanonicalConnectionConfig"
import { ACPRestClient } from "@/services/acp/client"
import { buildACPAuthParams, buildACPClientConfig, resolveACPServerUrl } from "@/services/acp/connection"
import { resolveCookieSessionWebSocketBase } from "@/services/tldw/browser-websocket"
import type {
  ACPPromptOperationStatusResponse,
  ACPSessionState,
  ACPWSServerMessage,
  ACPWSUpdateMessage,
  ACPWSPermissionRequestMessage,
  ACPWSPromptCompleteMessage,
  ACPWSErrorMessage,
  ACPWSConnectedMessage,
  ACPPendingPermission,
  ACPUpdate,
  ACPPermissionTier,
} from "@/services/acp/types"
import { WS_CONFIG, SESSION_CONFIG, shouldRetryACPWebSocketClose } from "@/services/acp/constants"

const LINKED_PROMPT_POLL_INTERVAL_MS = 1000
const LINKED_PROMPT_MAX_POLLS = 60

const mintPromptIdempotencyKey = (): string => {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID()
  }
  return `prompt-${Date.now()}-${Math.random().toString(36).slice(2)}`
}

export type PendingPromptState = "idle" | "sent" | "pending" | "recovery_required"

// -----------------------------------------------------------------------------
// Types
// -----------------------------------------------------------------------------

export interface UseACPSessionOptions {
  /** Session ID to connect to (if undefined, no connection will be made) */
  sessionId?: string
  /** Auto-connect when sessionId is provided */
  autoConnect?: boolean
  /** True when the session originates from a macro branch and requires stable prompt keys */
  isLinkedSession?: boolean
  /** Current server generation for a macro-linked ACP session */
  linkedGeneration?: number | null
  /** Optional REST client override for polling linked prompt operation receipts */
  restClient?: Pick<ACPRestClient, "getPromptOperationStatus"> | null
  /** Callbacks */
  onStateChange?: (state: ACPSessionState) => void
  onUpdate?: (update: ACPWSUpdateMessage) => void
  onPermissionRequest?: (request: ACPWSPermissionRequestMessage) => void
  onPromptComplete?: (result: ACPWSPromptCompleteMessage) => void
  onError?: (error: ACPWSErrorMessage) => void
  onConnected?: (message: ACPWSConnectedMessage) => void
  onDisconnected?: () => void
  onHistoryExpired?: (sessionId: string) => void
  onPromptRecovered?: (receipt: ACPPromptOperationStatusResponse) => void
}

export interface ReconnectInfo {
  isReconnecting: boolean
  attempt: number
  maxAttempts: number
}

export interface UseACPSessionReturn {
  /** Current connection state */
  state: ACPSessionState
  /** Whether connected to the WebSocket */
  isConnected: boolean
  /** Agent capabilities (available after connection) */
  agentCapabilities: Record<string, unknown> | null
  /** List of updates received */
  updates: ACPUpdate[]
  /** Pending permission requests */
  pendingPermissions: ACPPendingPermission[]
  /** Last error message */
  error: string | null
  /** Auto-reconnection progress (null when not reconnecting) */
  reconnectInfo: ReconnectInfo | null
  /** Stable idempotency key for an unresolved linked prompt turn */
  pendingPromptKey: string | null
  /** Status of the unresolved linked prompt turn */
  pendingPromptState: PendingPromptState
  /** Connect to the session */
  connect: () => Promise<void>
  /** Disconnect from the session */
  disconnect: () => void
  /** Send a prompt to the session; returns false if blocked or not dispatched */
  sendPrompt: (messages: Array<{ role: "system" | "user" | "assistant"; content: string }>) => boolean
  /** Poll receipt status for an unresolved linked prompt turn without re-dispatching */
  retryPendingPrompt: () => Promise<ACPPromptOperationStatusResponse | null>
  /** Approve a permission request */
  approvePermission: (requestId: string, batchApproveTier?: ACPPermissionTier) => void
  /** Deny a permission request */
  denyPermission: (requestId: string) => void
  /** Cancel the current operation */
  cancel: () => void
  /** Clear updates list */
  clearUpdates: () => void
}

// -----------------------------------------------------------------------------
// Hook Implementation
// -----------------------------------------------------------------------------

export function useACPSession(options: UseACPSessionOptions = {}): UseACPSessionReturn {
  const {
    sessionId,
    autoConnect = true,
    isLinkedSession = false,
    linkedGeneration = null,
    restClient: providedRestClient,
    onStateChange,
    onUpdate,
    onPermissionRequest,
    onPromptComplete,
    onError,
    onConnected,
    onDisconnected,
    onHistoryExpired,
    onPromptRecovered,
  } = options

  const { config: connectionConfig } = useCanonicalConnectionConfig()
  const restClient = React.useMemo<Pick<ACPRestClient, "getPromptOperationStatus"> | null>(() => {
    if (providedRestClient !== undefined) return providedRestClient
    return connectionConfig ? new ACPRestClient(buildACPClientConfig(connectionConfig)) : null
  }, [connectionConfig, providedRestClient])

  // State
  const [state, setState] = React.useState<ACPSessionState>("disconnected")
  const [agentCapabilities, setAgentCapabilities] = React.useState<Record<string, unknown> | null>(null)
  const [updates, setUpdates] = React.useState<ACPUpdate[]>([])
  const [pendingPermissions, setPendingPermissions] = React.useState<ACPPendingPermission[]>([])
  const [error, setError] = React.useState<string | null>(null)
  const [reconnectInfo, setReconnectInfo] = React.useState<ReconnectInfo | null>(null)
  const [pendingPromptKey, setPendingPromptKey] = React.useState<string | null>(null)
  const [pendingPromptState, setPendingPromptState] = React.useState<PendingPromptState>("idle")

  // Refs
  const stateRef = React.useRef<ACPSessionState>("disconnected")
  const wsRef = React.useRef<WebSocket | null>(null)
  const reconnectTimeoutRef = React.useRef<ReturnType<typeof setTimeout> | null>(null)
  const reconnectAttemptsRef = React.useRef(0)
  const isClosingRef = React.useRef(false)
  const sessionIdRef = React.useRef(sessionId)
  const isLinkedSessionRef = React.useRef(isLinkedSession)
  const linkedGenerationRef = React.useRef(linkedGeneration)
  const pendingPromptKeyRef = React.useRef<string | null>(null)
  const pendingPromptStateRef = React.useRef<PendingPromptState>("idle")
  const promptPollTimeoutRef = React.useRef<ReturnType<typeof setTimeout> | null>(null)
  const promptPollAttemptsRef = React.useRef(0)
  const restClientRef = React.useRef(restClient)
  const promptEpochRef = React.useRef(0)

  // Callback refs (to avoid stale closures)
  const callbacksRef = React.useRef({
    onStateChange,
    onUpdate,
    onPermissionRequest,
    onPromptComplete,
    onError,
    onConnected,
    onDisconnected,
    onHistoryExpired,
    onPromptRecovered,
  })

  // Update refs when dependencies change
  React.useEffect(() => {
    callbacksRef.current = {
      onStateChange,
      onUpdate,
      onPermissionRequest,
      onPromptComplete,
      onError,
      onConnected,
      onDisconnected,
      onHistoryExpired,
      onPromptRecovered,
    }
  }, [
    onStateChange,
    onUpdate,
    onPermissionRequest,
    onPromptComplete,
    onError,
    onConnected,
    onDisconnected,
    onHistoryExpired,
    onPromptRecovered,
  ])

  React.useEffect(() => {
    sessionIdRef.current = sessionId
    isLinkedSessionRef.current = isLinkedSession
    linkedGenerationRef.current = linkedGeneration
    restClientRef.current = restClient
  }, [sessionId, isLinkedSession, linkedGeneration, restClient])

  const clearPromptPollTimer = React.useCallback(() => {
    if (promptPollTimeoutRef.current) {
      clearTimeout(promptPollTimeoutRef.current)
      promptPollTimeoutRef.current = null
    }
  }, [])

  const setPendingPrompt = React.useCallback(
    (key: string | null, nextState: PendingPromptState) => {
      pendingPromptKeyRef.current = key
      pendingPromptStateRef.current = nextState
      setPendingPromptKey(key)
      setPendingPromptState(nextState)
    },
    []
  )

  const clearPendingPrompt = React.useCallback(() => {
    clearPromptPollTimer()
    promptPollAttemptsRef.current = 0
    promptEpochRef.current += 1
    setPendingPrompt(null, "idle")
  }, [clearPromptPollTimer, setPendingPrompt])

  // Clear pending linked prompt tracking whenever session or generation changes.
  React.useEffect(() => {
    clearPendingPrompt()
  }, [sessionId, linkedGeneration, clearPendingPrompt])

  // State change handler
  const updateState = React.useCallback((newState: ACPSessionState) => {
    stateRef.current = newState
    setState(newState)
    callbacksRef.current.onStateChange?.(newState)
  }, [])

  // Build WebSocket URL with auth
  const buildWsUrl = React.useCallback(() => {
    if (!sessionId || !connectionConfig) return null

    const cookieBase = resolveCookieSessionWebSocketBase(connectionConfig)
    const cookieSession = Boolean(cookieBase)
    const wsUrl =
      cookieBase || resolveACPServerUrl(connectionConfig).replace(/^http/i, "ws")
    const params = new URLSearchParams()
    const authParams = cookieSession ? {} : buildACPAuthParams(connectionConfig)

    if (authParams.api_key) {
      params.set("api_key", authParams.api_key)
    }
    if (authParams.token) {
      params.set("token", authParams.token)
    }

    const query = params.toString()
    return `${wsUrl}/api/v1/acp/sessions/${sessionId}/stream${query ? `?${query}` : ""}`
  }, [sessionId, connectionConfig])

  // Poll linked prompt receipt without re-dispatching a duplicate turn.
  const pollPendingPromptRef = React.useRef<(() => Promise<ACPPromptOperationStatusResponse | null>) | null>(null)

  const retryPendingPrompt = React.useCallback(async (): Promise<ACPPromptOperationStatusResponse | null> => {
    const activeSessionId = sessionIdRef.current
    const activeKey = pendingPromptKeyRef.current
    const activeGeneration = linkedGenerationRef.current
    const client = restClientRef.current
    if (!activeSessionId || !activeKey || !isLinkedSessionRef.current || !activeGeneration || activeGeneration < 1 || !client) {
      return null
    }
    clearPromptPollTimer()
    const epoch = promptEpochRef.current
    try {
      const receipt = await client.getPromptOperationStatus(activeSessionId, activeKey, activeGeneration)
      if (epoch !== promptEpochRef.current || sessionIdRef.current !== activeSessionId || pendingPromptKeyRef.current !== activeKey) {
        return null
      }
      if (receipt.state === "completed") {
        clearPendingPrompt()
        setError(null)
        if (stateRef.current === "running" || stateRef.current === "waiting_permission" || stateRef.current === "reconciling") {
          updateState("connected")
        }
        callbacksRef.current.onPromptRecovered?.(receipt)
        return receipt
      }
      if (receipt.state === "recovery_required") {
        clearPromptPollTimer()
        setPendingPrompt(activeKey, "recovery_required")
        setError("Prompt outcome requires recovery before sending another turn (recovery_required).")
        updateState("error")
        return receipt
      }
      setPendingPrompt(activeKey, "pending")
      if (promptPollAttemptsRef.current < LINKED_PROMPT_MAX_POLLS) {
        promptPollAttemptsRef.current += 1
        promptPollTimeoutRef.current = setTimeout(() => {
          void pollPendingPromptRef.current?.()
        }, LINKED_PROMPT_POLL_INTERVAL_MS)
      }
      return receipt
    } catch (err) {
      if (epoch !== promptEpochRef.current || sessionIdRef.current !== activeSessionId) {
        return null
      }
      const typedErr = err as { status?: number; code?: string; errorCode?: string; message?: string }
      const errCode = typedErr.errorCode || typedErr.code
      if (errCode === "history_expired") {
        clearPendingPrompt()
        setError("Macro branch history has expired.")
        updateState("error")
        callbacksRef.current.onHistoryExpired?.(activeSessionId)
        return null
      }
      if (typedErr.status === 404) {
        setError("Unable to confirm prompt status (operation not found).")
        return null
      }
      setError(typedErr.message || "Unable to verify pending prompt status.")
      return null
    }
  }, [clearPendingPrompt, clearPromptPollTimer, setPendingPrompt, updateState])

  React.useEffect(() => {
    pollPendingPromptRef.current = retryPendingPrompt
  }, [retryPendingPrompt])

  // Handle incoming messages
  const handleMessage = React.useCallback((event: MessageEvent) => {
    try {
      const message = JSON.parse(event.data) as ACPWSServerMessage

      switch (message.type) {
        case "connected":
          setAgentCapabilities(message.agent_capabilities ?? null)
          updateState("connected")
          callbacksRef.current.onConnected?.(message)
          if (isLinkedSessionRef.current && pendingPromptKeyRef.current) {
            void pollPendingPromptRef.current?.()
          }
          break

        case "update": {
          const update: ACPUpdate = {
            timestamp: new Date(),
            type: message.update_type,
            data: message.data,
          }
          setUpdates((prev) => {
            const next = [...prev, update]
            // Limit updates in memory
            if (next.length > SESSION_CONFIG.MAX_UPDATES_PER_SESSION) {
              return next.slice(-SESSION_CONFIG.MAX_UPDATES_PER_SESSION)
            }
            return next
          })
          callbacksRef.current.onUpdate?.(message)

          // Session metadata can arrive after a turn retires. Only actual RPC
          // activity may open Stop; an inactive update never settles a busy turn.
          const native = message.data?.update as Record<string, unknown> | undefined
          const toolStatus = native?.status ?? message.data?.status
          const legacyActivity = ["agent_message_chunk", "agent_thought_chunk", "tool_call", "tool_call_update"].includes(message.update_type)
            && !(["tool_call", "tool_call_update"].includes(message.update_type)
              && ["completed", "failed", "cancelled", "canceled"].includes(String(toolStatus)))
          const promptActive = message.prompt_active === true
            || (message.prompt_active === undefined && legacyActivity)
          if (message.session_id === sessionIdRef.current && message.update_type !== "cancelled"
            && promptActive && stateRef.current === "connected") {
            updateState("running")
          }
          break
        }

        case "permission_request": {
          const pending: ACPPendingPermission = {
            request_id: message.request_id,
            tool_name: message.tool_name,
            tool_arguments: message.tool_arguments,
            tier: message.tier,
            approval_requirement: message.approval_requirement,
            governance_reason: message.governance_reason,
            deny_reason: message.deny_reason,
            provenance_summary: message.provenance_summary,
            runtime_narrowing_reason: message.runtime_narrowing_reason,
            policy_snapshot_fingerprint: message.policy_snapshot_fingerprint,
            timeout_seconds: message.timeout_seconds,
            requestedAt: new Date(),
          }
          setPendingPermissions((prev) => [...prev, pending])
          updateState("waiting_permission")
          callbacksRef.current.onPermissionRequest?.(message)
          break
        }

        case "prompt_complete": {
          // Clear pending permissions when prompt completes
          setPendingPermissions([])
          const generationMatches =
            message.generation === undefined || message.generation === linkedGenerationRef.current
          const rawReceiptState =
            message.receipt_state
            ?? (typeof message.raw_result?.receipt_state === "string"
              ? message.raw_result.receipt_state
              : undefined)
          if (isLinkedSessionRef.current && generationMatches && rawReceiptState === "recovery_required") {
            clearPromptPollTimer()
            setPendingPrompt(pendingPromptKeyRef.current, "recovery_required")
            setError("Prompt outcome requires recovery before sending another turn (recovery_required).")
            updateState("error")
            break
          }
          if (isLinkedSessionRef.current && generationMatches && rawReceiptState === "pending") {
            if (pendingPromptKeyRef.current) {
              setPendingPrompt(pendingPromptKeyRef.current, "pending")
              void pollPendingPromptRef.current?.()
            }
            break
          }
          if (
            isLinkedSessionRef.current
            && pendingPromptKeyRef.current
            && generationMatches
          ) {
            clearPendingPrompt()
          }
          updateState("connected")
          callbacksRef.current.onPromptComplete?.(message)
          break
        }

        case "prompt_settled":
          if (message.session_id === sessionIdRef.current) {
            setPendingPermissions([])
            if (stateRef.current === "running" || stateRef.current === "waiting_permission") {
              updateState("connected")
            }
          }
          break

        case "error":
          if (message.code === "history_expired") {
            clearPendingPrompt()
            setError("Macro branch history has expired.")
            updateState("error")
            callbacksRef.current.onHistoryExpired?.(message.session_id ?? sessionIdRef.current ?? "")
            callbacksRef.current.onError?.(message)
            break
          }
          if (message.code === "recovery_required" && isLinkedSessionRef.current) {
            clearPromptPollTimer()
            setPendingPrompt(pendingPromptKeyRef.current, "recovery_required")
          } else if (isLinkedSessionRef.current) {
            clearPendingPrompt()
          }
          setError(message.message)
          updateState("error")
          callbacksRef.current.onError?.(message)
          break

        case "done":
          // Server closing connection
          break
      }
    } catch (e) {
      console.error("Failed to parse ACP WebSocket message:", e)
    }
  }, [clearPendingPrompt, clearPromptPollTimer, setPendingPrompt, updateState])

  // Connect to WebSocket
  const connect = React.useCallback(async () => {
    const url = buildWsUrl()
    if (!url) {
      setError("Missing ACP connection configuration")
      updateState("error")
      return
    }

    // Close existing connection
    if (wsRef.current) {
      isClosingRef.current = true
      wsRef.current.close()
      wsRef.current = null
    }

    isClosingRef.current = false
    updateState("connecting")
    setError(null)

    try {
      const ws = new WebSocket(url)
      wsRef.current = ws

      ws.onopen = () => {
        reconnectAttemptsRef.current = 0
        setReconnectInfo(null)
        // State will be updated to "connected" when we receive the "connected" message
      }

      ws.onclose = (event) => {
        if (!isClosingRef.current) {
          // Unexpected close - attempt reconnect
          if (
            shouldRetryACPWebSocketClose(event.code) &&
            reconnectAttemptsRef.current < WS_CONFIG.MAX_RECONNECT_ATTEMPTS
          ) {
            const nextAttempt = reconnectAttemptsRef.current + 1
            setReconnectInfo({
              isReconnecting: true,
              attempt: nextAttempt,
              maxAttempts: WS_CONFIG.MAX_RECONNECT_ATTEMPTS,
            })
            const delay = Math.min(
              WS_CONFIG.RECONNECT_DELAY_MS * Math.pow(WS_CONFIG.RECONNECT_BACKOFF_MULTIPLIER, reconnectAttemptsRef.current),
              WS_CONFIG.MAX_RECONNECT_DELAY_MS
            )
            reconnectTimeoutRef.current = setTimeout(() => {
              reconnectAttemptsRef.current++
              connect()
            }, delay)
          } else {
            setReconnectInfo(null)
            updateState("disconnected")
            callbacksRef.current.onDisconnected?.()
          }
        } else {
          setReconnectInfo(null)
          updateState("disconnected")
          callbacksRef.current.onDisconnected?.()
        }
      }

      ws.onerror = () => {
        // Error will be followed by close event
        setError("WebSocket connection error")
      }

      ws.onmessage = handleMessage
    } catch (e) {
      setError(e instanceof Error ? e.message : "Connection failed")
      updateState("error")
    }
  }, [buildWsUrl, handleMessage, updateState])

  // Disconnect from WebSocket
  const disconnect = React.useCallback(() => {
    isClosingRef.current = true

    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current)
      reconnectTimeoutRef.current = null
    }
    clearPromptPollTimer()

    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }

    setReconnectInfo(null)
    updateState("disconnected")
    setPendingPermissions([])
  }, [clearPromptPollTimer, updateState])

  // Send a message via WebSocket
  const sendMessage = React.useCallback((message: Record<string, unknown>) => {
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      throw new Error("WebSocket not connected")
    }
    wsRef.current.send(JSON.stringify(message))
  }, [])

  // Send a prompt
  const sendPrompt = React.useCallback((
    messages: Array<{ role: "system" | "user" | "assistant"; content: string }>
  ): boolean => {
    if (!sessionIdRef.current) {
      throw new Error("No session ID")
    }
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      setError("WebSocket not connected")
      return false
    }
    if (isLinkedSessionRef.current) {
      if (!linkedGenerationRef.current || linkedGenerationRef.current < 1) {
        setError("Missing linked session generation; refresh the session before sending.")
        return false
      }
      if (pendingPromptKeyRef.current) {
        return false
      }
      const key = mintPromptIdempotencyKey()
      promptPollAttemptsRef.current = 0
      setPendingPrompt(key, "sent")
      sendMessage({
        type: "prompt",
        session_id: sessionIdRef.current,
        idempotency_key: key,
        generation: linkedGenerationRef.current,
        prompt: messages,
      })
      updateState("running")
      return true
    }
    sendMessage({
      type: "prompt",
      session_id: sessionIdRef.current,
      prompt: messages,
    })
    updateState("running")
    return true
  }, [sendMessage, setPendingPrompt, updateState])

  // Approve a permission request
  const approvePermission = React.useCallback((
    requestId: string,
    batchApproveTier?: ACPPermissionTier
  ) => {
    sendMessage({
      type: "permission_response",
      request_id: requestId,
      approved: true,
      batch_approve_tier: batchApproveTier,
    })
    // Remove the permission and check if we should transition state
    setPendingPermissions((prev) => {
      const filtered = prev.filter((p) => p.request_id !== requestId)
      if (filtered.length === 0) {
        updateState("running")
      }
      return filtered
    })
  }, [sendMessage, updateState])

  // Deny a permission request
  const denyPermission = React.useCallback((requestId: string) => {
    sendMessage({
      type: "permission_response",
      request_id: requestId,
      approved: false,
    })
    // Remove the permission and check if we should transition state
    setPendingPermissions((prev) => {
      const filtered = prev.filter((p) => p.request_id !== requestId)
      if (filtered.length === 0) {
        updateState("running")
      }
      return filtered
    })
  }, [sendMessage, updateState])

  // Cancel the current operation
  const cancel = React.useCallback(() => {
    if (!sessionIdRef.current) return
    sendMessage({
      type: "cancel",
      session_id: sessionIdRef.current,
    })
  }, [sendMessage])

  // Clear updates
  const clearUpdates = React.useCallback(() => {
    setUpdates([])
  }, [])

  // Equal config rehydration must not close a socket with an active prompt.
  React.useEffect(() => {
    if (autoConnect && sessionId && connectionConfig) {
      void connect()
    }
    return () => {
      disconnect()
    }
    // `connect` depends on message handlers and session state; re-running on every
    // callback identity change would thrash the ACP socket.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoConnect, Boolean(connectionConfig), connectionConfig?.serverUrl,
    connectionConfig?.authMode, connectionConfig?.apiKey, connectionConfig?.accessToken,
    connectionConfig?.refreshToken, connectionConfig?.orgId, connectionConfig?.authSource,
    disconnect, sessionId])

  // Cleanup on unmount
  React.useEffect(() => {
    return () => {
      disconnect()
    }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  return {
    state,
    isConnected: state === "connected" || state === "running" || state === "waiting_permission",
    agentCapabilities,
    updates,
    pendingPermissions,
    error,
    reconnectInfo,
    pendingPromptKey,
    pendingPromptState,
    connect,
    disconnect,
    sendPrompt,
    retryPendingPrompt,
    approvePermission,
    denyPermission,
    cancel,
    clearUpdates,
  }
}

export default useACPSession
