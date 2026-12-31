import { describe, expect, it, vi, beforeEach } from "vitest"
import { BrowserExecutionHostClient } from "../BrowserExecutionHostClient"
import type {
  ExecutionHostEventEnvelope,
  ExecutionHostPTYEvent,
} from "../execution-host-types"

describe("BrowserExecutionHostClient (D3 Hard Gate)", () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  it("degrades cleanly to tab_fallback when SharedWorker is unavailable and exposes capabilityMode", () => {
    const host = new BrowserExecutionHostClient({
      sharedWorkerFactory: () => null,
      broadcastChannelFactory: () => null,
    })
    expect(host.init()).toBe("tab_fallback")
    expect(host.getCapabilityMode()).toBe("tab_fallback")
    host.resetForTests()
  })

  it("uses shared_worker mode when SharedWorker factory provides a port", () => {
    const posted: unknown[] = []
    const fakePort = {
      postMessage: (msg: unknown) => posted.push(msg),
      start: vi.fn(),
      onmessage: null,
    } as unknown as MessagePort
    const host = new BrowserExecutionHostClient({
      sharedWorkerFactory: () => ({ port: fakePort }),
    })
    expect(host.init()).toBe("shared_worker")
    expect(host.getCapabilityMode()).toBe("shared_worker")
    expect(posted).toContainEqual({ type: "lease_acquire", requestedGeneration: 1 })
    host.resetForTests()
  })

  it("keeps active ACP run alive on view detach and replays missed events by sequence without duplicates", () => {
    const host = new BrowserExecutionHostClient({
      sharedWorkerFactory: () => null,
      broadcastChannelFactory: () => null,
    })
    host.init()

    const firstViewEvents: ExecutionHostEventEnvelope[] = []
    const detach1 = host.attachSession(
      "sess-1",
      (env) => firstViewEvents.push(env),
      { connectSocket: false }
    )

    host.ingestSessionEvent({
      sessionId: "sess-1",
      attemptId: "att-1",
      hostGeneration: 1,
      sequence: 1,
      timestamp: 1000,
      payload: {
        type: "update",
        session_id: "sess-1",
        update_type: "agent_message_chunk",
        prompt_active: true,
        data: { text: "step 1" },
      },
    })
    expect(firstViewEvents).toHaveLength(1)

    // Detach view 1 -> active run MUST remain active!
    detach1()
    expect(host.getSessionState("sess-1")?.activeRun).toBe(true)
    expect(host.getSessionState("sess-1")?.observerCount).toBe(0)

    // Events continue arriving while detached (including a duplicate seq 2)
    host.ingestSessionEvent({
      sessionId: "sess-1",
      attemptId: "att-1",
      hostGeneration: 1,
      sequence: 2,
      timestamp: 1100,
      payload: {
        type: "plan_update",
        session_id: "sess-1",
        attempt_id: "att-1",
        tasks: [{ id: "t1", title: "Inspect repo", status: "in_progress" }],
      },
    })
    host.ingestSessionEvent({
      sessionId: "sess-1",
      attemptId: "att-1",
      hostGeneration: 1,
      sequence: 2,
      timestamp: 1105,
      payload: {
        type: "plan_update",
        session_id: "sess-1",
        attempt_id: "att-1",
        tasks: [{ id: "t1", title: "Duplicate ignored", status: "completed" }],
      },
    })
    host.ingestSessionEvent({
      sessionId: "sess-1",
      attemptId: "att-1",
      hostGeneration: 1,
      sequence: 3,
      timestamp: 1200,
      payload: {
        type: "ask_user_request",
        request_id: "ask-1",
        session_id: "sess-1",
        attempt_id: "att-1",
        question: "Proceed with migration?",
        options: [{ id: "yes", label: "Yes" }],
        allow_free_text: false,
        multi_select: false,
        timeout_seconds: 120,
      },
    })

    // Reattach after sequence 1 -> replays ONLY seq 2 and seq 3, zero duplicates!
    const reattachedEvents: ExecutionHostEventEnvelope[] = []
    host.attachSession(
      "sess-1",
      (env) => reattachedEvents.push(env),
      { afterSequence: 1, connectSocket: false }
    )
    expect(reattachedEvents.map((e) => e.sequence)).toEqual([2, 3])
    expect(reattachedEvents[0].payload.type).toBe("plan_update")
    expect(reattachedEvents[1].payload.type).toBe("ask_user_request")
    host.resetForTests()
  })

  it("ignores stale host generation callbacks after lease rotation", () => {
    const host = new BrowserExecutionHostClient({
      sharedWorkerFactory: () => null,
      broadcastChannelFactory: () => null,
    })
    host.init()
    const received: ExecutionHostEventEnvelope[] = []
    host.attachSession("sess-lease", (env) => received.push(env), { connectSocket: false })

    const newGen = host.rotateHostGeneration()
    expect(newGen).toBe(2)

    // Stale generation 1 callback MUST be rejected
    const acceptedStale = host.ingestSessionEvent({
      sessionId: "sess-lease",
      hostGeneration: 1,
      sequence: 10,
      timestamp: 2000,
      payload: { type: "error", code: "stale", message: "stale callback" },
    })
    expect(acceptedStale).toBe(false)
    expect(received).toHaveLength(0)

    // Current generation 2 callback succeeds
    const acceptedFresh = host.ingestSessionEvent({
      sessionId: "sess-lease",
      hostGeneration: 2,
      sequence: 11,
      timestamp: 2010,
      payload: { type: "prompt_settled", session_id: "sess-lease" },
    })
    expect(acceptedFresh).toBe(true)
    expect(received).toHaveLength(1)
    host.resetForTests()
  })

  it("keeps persistent PTY alive across Zone 4 tab unmount and replays scrollback on remount", () => {
    const host = new BrowserExecutionHostClient({
      sharedWorkerFactory: () => null,
      broadcastChannelFactory: () => null,
    })
    host.init()

    const tab1Output: ExecutionHostPTYEvent[] = []
    const detachTab1 = host.attachTerminal(
      "ws-1",
      "pty-1",
      (ev) => tab1Output.push(ev),
      { connectSocket: false }
    )
    host.ingestTerminalEvent({
      type: "output",
      workspaceId: "ws-1",
      terminalId: "pty-1",
      hostGeneration: 1,
      seq: 1,
      data: "hello\r\n",
    })
    expect(tab1Output).toHaveLength(1)

    // Unmount terminal tab -> PTY remains alive!
    detachTab1()
    expect(host.isTerminalAlive("pty-1")).toBe(true)

    // Output arrives while tab is closed
    host.ingestTerminalEvent({
      type: "output",
      workspaceId: "ws-1",
      terminalId: "pty-1",
      hostGeneration: 1,
      seq: 2,
      data: "still running\r\n",
    })

    // Remount terminal tab -> replays full scrollback
    const tab2Output: ExecutionHostPTYEvent[] = []
    host.attachTerminal(
      "ws-1",
      "pty-1",
      (ev) => tab2Output.push(ev),
      { fromSeq: 0, connectSocket: false }
    )
    expect(tab2Output.map((e) => e.data)).toEqual(["hello\r\n", "still running\r\n"])
    host.resetForTests()
  })

  it("keeps BroadcastChannel active when no static sharedWorkerUrl is provided and deduplicates connecting PTY sockets with bearer subprotocol", async () => {
    const channelNames: string[] = []
    const createdSockets: Array<{ url: string; protocols?: string | string[]; socket: any }> = []

    const host = new BrowserExecutionHostClient({
      broadcastChannelFactory: (name) => {
        channelNames.push(name)
        return {
          onmessage: null,
          postMessage: vi.fn(),
          close: vi.fn(),
        } as unknown as BroadcastChannel
      },
      createWebSocket: (url, protocols) => {
        const socket = {
          readyState: 0, // CONNECTING
          send: vi.fn(),
          close: vi.fn(),
          onopen: null as (() => void) | null,
          onclose: null as ((ev: { code?: number; reason?: string }) => void) | null,
          onerror: null as ((ev: unknown) => void) | null,
          onmessage: null as ((ev: { data: string }) => void) | null,
        }
        createdSockets.push({ url, protocols, socket })
        return socket
      },
    })

    expect(host.init()).toBe("tab_fallback")
    expect(channelNames).toEqual(["tldw:execution-host:v1"])

    host.configure({
      serverUrl: "http://127.0.0.1:8000",
      getAuthHeaders: async () => ({}),
      getAuthParams: async () => ({ token: "secret-jwt-token" }),
    })

    // Two rapid attachTerminal calls while socket is still CONNECTING (readyState === 0)
    host.attachTerminal("ws-1", "pty-dedupe", vi.fn())
    host.attachTerminal("ws-1", "pty-dedupe", vi.fn())
    await Promise.resolve()
    await Promise.resolve()

    expect(createdSockets).toHaveLength(1)
    expect(createdSockets[0].url).not.toContain("token=")
    expect(createdSockets[0].url).not.toContain("secret-jwt-token")
    expect(createdSockets[0].protocols).toEqual(["bearer", "secret-jwt-token"])

    // Simulate close -> clears rec.socket so a subsequent explicit attach can reconnect
    createdSockets[0].socket.onclose?.({ code: 1006 })
    host.attachTerminal("ws-1", "pty-dedupe", vi.fn())
    await Promise.resolve()
    await Promise.resolve()
    expect(createdSockets).toHaveLength(2)

    host.resetForTests()
  })
})
