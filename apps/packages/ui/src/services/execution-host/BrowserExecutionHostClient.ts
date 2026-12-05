/**
 * BrowserExecutionHostClient (D3 Hard Gate)
 *
 * Singleton execution coordinator mounted outside `/chat` and Zone 4 tabs.
 * Key invariants:
 *  - Detaching a `/chat` view or closing a Zone 4 tab NEVER closes or cancels
 *    active ACP runs or persistent PTY sockets.
 *  - Reattaching replays missed events strictly ordered by `sequence` with zero duplicates.
 *  - Compare-and-set `hostGeneration` lease ignores stale callbacks after host rotation.
 *  - Cleanly detects `SharedWorker` vs `tab_fallback` with an honest capability mode.
 */

import { ACPRestClient, ACPWebSocketClient, type ACPClientConfig } from "@/services/acp/client"
import type { ACPWSServerMessage } from "@/services/acp/types"
import {
  resolveBrowserWebSocketBase,
  resolveCookieSessionWebSocketBase,
} from "@/services/tldw/browser-websocket"
import type {
  ExecutionHostApproveCommand,
  ExecutionHostAskUserCommand,
  ExecutionHostCapabilityMode,
  ExecutionHostEventEnvelope,
  ExecutionHostPTYChunk,
  ExecutionHostPTYEvent,
} from "./execution-host-types"

const MAX_SESSION_BUFFER = 500
const MAX_PTY_SCROLLBACK = 1500
const BROADCAST_CHANNEL_NAME = "tldw:execution-host:v1"

/**
 * Self-contained SharedWorker bootstrap script (CSP-safe via `worker-src 'self' blob:`).
 * Avoids bundler-specific `.ts` worker URL fetch errors in Next.js Pages router.
 */
const SHARED_WORKER_BLOB_SOURCE = `
const ports = new Set();
let gen = 1;
const buffers = new Map();
const seen = new Map();
self.onconnect = (ev) => {
  for (const port of ev.ports || []) {
    ports.add(port);
    port.onmessage = (e) => {
      const m = e.data;
      if (!m || typeof m !== "object") return;
      if (m.type === "lease_acquire") {
        if (typeof m.requestedGeneration === "number" && m.requestedGeneration > gen) gen = m.requestedGeneration;
        port.postMessage({ type: "lease_granted", hostGeneration: gen });
      } else if (m.type === "session_event" && m.envelope) {
        const env = m.envelope;
        if (env.hostGeneration < gen) return;
        if (env.hostGeneration > gen) gen = env.hostGeneration;
        let s = seen.get(env.sessionId);
        if (!s) { s = new Set(); seen.set(env.sessionId, s); }
        if (env.sequence > 0 && s.has(env.sequence)) return;
        if (env.sequence > 0) s.add(env.sequence);
        let b = buffers.get(env.sessionId);
        if (!b) { b = []; buffers.set(env.sessionId, b); }
        b.push(env);
        if (b.length > 500) b.splice(0, b.length - 500);
        for (const p of ports) { if (p !== port) { try { p.postMessage(m); } catch { ports.delete(p); } } }
      } else if (m.type === "pty_event" && m.event && m.event.hostGeneration >= gen) {
        for (const p of ports) { if (p !== port) { try { p.postMessage(m); } catch { ports.delete(p); } } }
      }
    };
    if (typeof port.start === "function") port.start();
  }
};
`

export type SessionEventListener = (envelope: ExecutionHostEventEnvelope) => void
export type TerminalEventListener = (event: ExecutionHostPTYEvent) => void

interface SocketLike {
  readyState: number
  send: (data: string) => void
  close: (code?: number, reason?: string) => void
  onopen: (() => void) | null
  onclose: ((ev: { code?: number; reason?: string }) => void) | null
  onerror: ((ev: unknown) => void) | null
  onmessage: ((ev: { data: string }) => void) | null
}

interface ManagedACPRecord {
  sessionId: string
  ws: ACPWebSocketClient | null
  observers: Set<SessionEventListener>
  buffer: ExecutionHostEventEnvelope[]
  seenSequences: Set<number>
  lastSequence: number
  activeRun: boolean
  attemptId: string | null
  generation: number
  connected: boolean
}

interface ManagedPTYRecord {
  workspaceId: string
  terminalId: string
  socket: SocketLike | null
  observers: Set<TerminalEventListener>
  scrollback: ExecutionHostPTYChunk[]
  seenSeqs: Set<number>
  lastSeq: number
  running: boolean
  cols: number
  rows: number
  authorityLane: "user_cli" | "agent_shell"
  closedExplicitly: boolean
}

export interface ExecutionHostOptions {
  createWebSocket?: (url: string) => SocketLike
  sharedWorkerFactory?: () => { port: MessagePort } | null
  broadcastChannelFactory?: (name: string) => BroadcastChannel | null
}

export class BrowserExecutionHostClient {
  private config: ACPClientConfig | null = null
  private restClient: ACPRestClient | null = null
  private capabilityMode: ExecutionHostCapabilityMode = "tab_fallback"
  private hostGeneration = 1
  private isLeaseOwner = true
  private sessions = new Map<string, ManagedACPRecord>()
  private terminals = new Map<string, ManagedPTYRecord>()
  private globalSessionListeners = new Set<SessionEventListener>()
  private globalTerminalListeners = new Set<TerminalEventListener>()
  private workerPort: MessagePort | null = null
  private broadcastChannel: BroadcastChannel | null = null
  private createWebSocketFn: (url: string) => SocketLike
  private initialized = false

  constructor(private options: ExecutionHostOptions = {}) {
    this.createWebSocketFn =
      options.createWebSocket ||
      ((url: string) => new WebSocket(url) as unknown as SocketLike)
  }

  /**
   * Initialize transport coordination (`SharedWorker` when supported, else `tab_fallback`).
   */
  init(): ExecutionHostCapabilityMode {
    if (this.initialized) {
      return this.capabilityMode
    }
    this.initialized = true

    // Attempt SharedWorker first if available and not disabled
    if (this.options.sharedWorkerFactory) {
      try {
        const worker = this.options.sharedWorkerFactory()
        if (worker && worker.port) {
          this.workerPort = worker.port
          this.capabilityMode = "shared_worker"
          this.bindWorkerPort(worker.port)
          return this.capabilityMode
        }
      } catch {
        this.capabilityMode = "tab_fallback"
      }
    } else if (
      typeof globalThis !== "undefined" &&
      typeof (globalThis as { SharedWorker?: unknown }).SharedWorker === "function" &&
      typeof Blob !== "undefined" &&
      typeof URL !== "undefined" &&
      typeof URL.createObjectURL === "function"
    ) {
      try {
        const SharedWorkerCtor = (globalThis as unknown as {
          SharedWorker: new (url: string | URL, opts?: { type?: "module" | "classic"; name?: string }) => { port: MessagePort }
        }).SharedWorker
        const blob = new Blob([SHARED_WORKER_BLOB_SOURCE], {
          type: "application/javascript",
        })
        const blobUrl = URL.createObjectURL(blob)
        const worker = new SharedWorkerCtor(blobUrl, {
          name: "tldw-execution-host",
        })
        if (worker?.port) {
          this.workerPort = worker.port
          this.capabilityMode = "shared_worker"
          this.bindWorkerPort(worker.port)
          return this.capabilityMode
        }
      } catch {
        // CSP / browser runtime fallback
        this.capabilityMode = "tab_fallback"
      }
    }

    // Tab fallback with optional BroadcastChannel cross-tab relay
    this.capabilityMode = "tab_fallback"
    try {
      if (this.options.broadcastChannelFactory) {
        this.broadcastChannel = this.options.broadcastChannelFactory(BROADCAST_CHANNEL_NAME)
      } else if (typeof BroadcastChannel !== "undefined") {
        this.broadcastChannel = new BroadcastChannel(BROADCAST_CHANNEL_NAME)
      }
      if (this.broadcastChannel) {
        this.broadcastChannel.onmessage = (ev: MessageEvent) => {
          const data = ev.data
          if (!data || typeof data !== "object") return
          if (data.type === "session_event" && data.envelope) {
            this.ingestSessionEvent(data.envelope, { relay: false })
          } else if (data.type === "pty_event" && data.event) {
            this.ingestTerminalEvent(data.event, { relay: false })
          }
        }
      }
    } catch {
      this.broadcastChannel = null
    }

    return this.capabilityMode
  }

  private bindWorkerPort(port: MessagePort): void {
    port.onmessage = (ev: MessageEvent) => {
      const msg = ev.data
      if (!msg || typeof msg !== "object") return
      if (msg.type === "lease_granted" && typeof msg.hostGeneration === "number") {
        if (msg.hostGeneration >= this.hostGeneration) {
          this.hostGeneration = msg.hostGeneration
        }
        this.isLeaseOwner = msg.isOwner !== false
      } else if (msg.type === "lease_revoked" && typeof msg.hostGeneration === "number") {
        if (msg.hostGeneration > this.hostGeneration) {
          this.hostGeneration = msg.hostGeneration
        }
        this.isLeaseOwner = false
      } else if (msg.type === "session_event" && msg.envelope) {
        this.ingestSessionEvent(msg.envelope, { relay: false })
      } else if (msg.type === "pty_event" && msg.event) {
        this.ingestTerminalEvent(msg.event, { relay: false })
      }
    }
    port.start?.()
    port.postMessage({ type: "lease_acquire", requestedGeneration: this.hostGeneration })
  }

  getCapabilityMode(): ExecutionHostCapabilityMode {
    if (!this.initialized) this.init()
    return this.capabilityMode
  }

  getHostGeneration(): number {
    return this.hostGeneration
  }

  /**
   * Rotate the compare-and-set host generation lease (invalidates stale callbacks).
   */
  rotateHostGeneration(): number {
    this.hostGeneration += 1
    this.workerPort?.postMessage({
      type: "lease_acquire",
      requestedGeneration: this.hostGeneration,
    })
    return this.hostGeneration
  }

  configure(config: ACPClientConfig | null): void {
    this.config = config
    this.restClient = config ? new ACPRestClient(config) : null
  }

  getRestClient(): ACPRestClient | null {
    return this.restClient
  }

  subscribeAllSessions(listener: SessionEventListener): () => void {
    this.globalSessionListeners.add(listener)
    return () => {
      this.globalSessionListeners.delete(listener)
    }
  }

  subscribeAllTerminals(listener: TerminalEventListener): () => void {
    this.globalTerminalListeners.add(listener)
    return () => {
      this.globalTerminalListeners.delete(listener)
    }
  }

  private ensureSessionRecord(sessionId: string): ManagedACPRecord {
    let rec = this.sessions.get(sessionId)
    if (!rec) {
      rec = {
        sessionId,
        ws: null,
        observers: new Set(),
        buffer: [],
        seenSequences: new Set(),
        lastSequence: 0,
        activeRun: false,
        attemptId: null,
        generation: 0,
        connected: false,
      }
      this.sessions.set(sessionId, rec)
    }
    return rec
  }

  /**
   * Attach a view observer to an ACP session. Replays buffered events after `afterSequence`
   * without duplicating already-seen sequences.
   */
  attachSession(
    sessionId: string,
    listener?: SessionEventListener,
    options?: { afterSequence?: number; connectSocket?: boolean }
  ): () => void {
    if (!this.initialized) this.init()
    const rec = this.ensureSessionRecord(sessionId)
    const afterSeq = options?.afterSequence ?? -1

    if (listener) {
      rec.observers.add(listener)
      for (const env of rec.buffer) {
        if (env.sequence > afterSeq) {
          listener(env)
        }
      }
    }

    // Request any buffered session events retained by the SharedWorker coordinator
    if (this.workerPort) {
      try {
        this.workerPort.postMessage({
          type: "replay_session",
          sessionId,
          afterSequence: Math.max(afterSeq, rec.lastSequence),
        })
      } catch {
        // Ignore worker port relay failure
      }
    }

    const shouldConnect = options?.connectSocket !== false && this.isLeaseOwner
    if (shouldConnect && this.config && (!rec.ws || !rec.ws.isConnected)) {
      const boundGeneration = this.hostGeneration
      const ws = new ACPWebSocketClient(this.config, {
        onOpen: () => {
          if (boundGeneration !== this.hostGeneration) return
          rec.connected = true
        },
        onClose: () => {
          if (boundGeneration !== this.hostGeneration) return
          rec.connected = false
        },
        onMessage: (message: ACPWSServerMessage) => {
          const seq =
            typeof (message as { sequence?: number }).sequence === "number"
              ? (message as { sequence: number }).sequence
              : rec.lastSequence + 1
          const attemptId =
            typeof (message as { attempt_id?: string | null }).attempt_id === "string"
              ? (message as { attempt_id: string }).attempt_id
              : rec.attemptId
          this.ingestSessionEvent({
            sessionId,
            attemptId,
            hostGeneration: boundGeneration,
            sequence: seq,
            timestamp: Date.now(),
            payload: message,
          })
        },
      })
      rec.ws = ws
      void ws.connect(sessionId, { lastSequence: rec.lastSequence }).catch(() => {
        rec.connected = false
      })
    }

    return () => {
      this.detachSession(sessionId, listener)
    }
  }

  /**
   * Observer-only detach: NEVER closes the server session or cancels an active run (D3/D5).
   */
  detachSession(sessionId: string, listener?: SessionEventListener): void {
    const rec = this.sessions.get(sessionId)
    if (!rec) return
    if (listener) {
      rec.observers.delete(listener)
    }
  }

  /**
   * Ingest an ACP session event with compare-and-set generation check & sequence deduplication.
   */
  ingestSessionEvent(
    envelope: ExecutionHostEventEnvelope,
    options: { relay?: boolean } = {}
  ): boolean {
    if (envelope.hostGeneration < this.hostGeneration) {
      // Stale host generation callback ignored by compare-and-set lease check!
      return false
    }
    if (envelope.hostGeneration > this.hostGeneration) {
      this.hostGeneration = envelope.hostGeneration
    }
    const rec = this.ensureSessionRecord(envelope.sessionId)
    if (envelope.sequence > 0 && rec.seenSequences.has(envelope.sequence)) {
      return false
    }
    if (envelope.sequence > 0) {
      rec.seenSequences.add(envelope.sequence)
      if (envelope.sequence > rec.lastSequence) {
        rec.lastSequence = envelope.sequence
      }
    }
    if (envelope.attemptId) {
      rec.attemptId = envelope.attemptId
    }
    const msg = envelope.payload
    if (msg.type === "connected" && msg.active_attempt) {
      rec.activeRun = true
      rec.attemptId = msg.active_attempt.attempt_id
      rec.generation = msg.active_attempt.generation
    } else if (msg.type === "update" && msg.prompt_active === true) {
      rec.activeRun = true
    } else if (msg.type === "prompt_settled" || msg.type === "prompt_complete") {
      rec.activeRun = false
    }

    rec.buffer.push(envelope)
    if (rec.buffer.length > MAX_SESSION_BUFFER) {
      rec.buffer.splice(0, rec.buffer.length - MAX_SESSION_BUFFER)
    }

    for (const obs of rec.observers) {
      obs(envelope)
    }
    for (const globalObs of this.globalSessionListeners) {
      globalObs(envelope)
    }

    if (options.relay !== false) {
      this.workerPort?.postMessage({ type: "session_event", envelope })
      this.broadcastChannel?.postMessage({ type: "session_event", envelope })
    }
    return true
  }

  getSessionState(sessionId: string): {
    connected: boolean
    activeRun: boolean
    lastSequence: number
    observerCount: number
    bufferedCount: number
    attemptId: string | null
  } | null {
    const rec = this.sessions.get(sessionId)
    if (!rec) return null
    return {
      connected: rec.connected,
      activeRun: rec.activeRun,
      lastSequence: rec.lastSequence,
      observerCount: rec.observers.size,
      bufferedCount: rec.buffer.length,
      attemptId: rec.attemptId,
    }
  }

  // ---------------------------------------------------------------------------
  // High-Level Agent Commands (WS if live, REST fallback otherwise)
  // ---------------------------------------------------------------------------

  async sendPrompt(
    sessionId: string,
    prompt: Array<{ role: "system" | "user" | "assistant"; content: string }>,
    commandId?: string
  ): Promise<void> {
    const rec = this.ensureSessionRecord(sessionId)
    rec.activeRun = true
    if (rec.ws?.isConnected) {
      rec.ws.sendPrompt(sessionId, prompt, { commandId })
      return
    }
    if (this.restClient) {
      await this.restClient.sendPrompt({ session_id: sessionId, prompt })
    }
  }

  async approveDecision(cmd: ExecutionHostApproveCommand): Promise<void> {
    const rec = this.sessions.get(cmd.sessionId)
    if (rec?.ws?.isConnected) {
      rec.ws.respondToPermission(cmd.requestId, cmd.approved, cmd.batchApproveTier, {
        scope: cmd.scope,
        attemptId: cmd.attemptId,
        generation: cmd.generation,
      })
      return
    }
    if (this.restClient) {
      await this.restClient.submitPermissionDecision(cmd.sessionId, cmd.requestId, {
        approved: cmd.approved,
        scope: cmd.scope,
        batch_approve_tier: cmd.batchApproveTier,
        attempt_id: cmd.attemptId,
        generation: cmd.generation,
      })
    }
  }

  async revokeSessionGrants(sessionId: string): Promise<void> {
    if (this.restClient) {
      await this.restClient.revokeSessionGrants(sessionId)
    }
  }

  async answerAskUser(cmd: ExecutionHostAskUserCommand): Promise<void> {
    const rec = this.sessions.get(cmd.sessionId)
    if (rec?.ws?.isConnected) {
      rec.ws.answerAskUser(cmd.requestId, {
        selectedOptionIds: cmd.selectedOptionIds,
        freeText: cmd.freeText,
        attemptId: cmd.attemptId,
        generation: cmd.generation,
      })
      return
    }
    if (this.restClient) {
      await this.restClient.answerAskUser(cmd.sessionId, cmd.requestId, {
        selected_option_ids: cmd.selectedOptionIds,
        free_text: cmd.freeText,
        attempt_id: cmd.attemptId,
        generation: cmd.generation,
      })
    }
  }

  async steerRun(
    sessionId: string,
    content: string,
    options?: { attemptId?: string | null; generation?: number; commandId?: string }
  ): Promise<void> {
    const rec = this.sessions.get(sessionId)
    if (rec?.ws?.isConnected) {
      rec.ws.sendSteer(sessionId, content, options)
      return
    }
    if (this.restClient) {
      await this.restClient.sendSteer(sessionId, {
        content,
        attempt_id: options?.attemptId,
        generation: options?.generation,
        command_id: options?.commandId,
      })
    }
  }

  async redirectRun(
    sessionId: string,
    content: string,
    options?: { attemptId?: string | null; generation?: number; commandId?: string }
  ): Promise<void> {
    const rec = this.sessions.get(sessionId)
    if (rec?.ws?.isConnected) {
      rec.ws.sendRedirect(sessionId, content, options)
      return
    }
    if (this.restClient) {
      await this.restClient.sendRedirect(sessionId, {
        content,
        attempt_id: options?.attemptId,
        generation: options?.generation,
        command_id: options?.commandId,
      })
    }
  }

  async setDispatchHold(sessionId: string, held: boolean, reason?: string | null): Promise<void> {
    const rec = this.sessions.get(sessionId)
    if (rec?.ws?.isConnected) {
      rec.ws.setDispatchHold(sessionId, held, reason)
      return
    }
    if (this.restClient) {
      await this.restClient.setDispatchHold(sessionId, { held, reason })
    }
  }

  async cancelAttempt(
    sessionId: string,
    attemptId?: string | null,
    generation?: number
  ): Promise<void> {
    const rec = this.sessions.get(sessionId)
    if (rec?.ws?.isConnected) {
      rec.ws.cancelOperation(sessionId, { attemptId, generation })
      return
    }
    if (this.restClient) {
      await this.restClient.cancelSession(sessionId)
    }
  }

  // ---------------------------------------------------------------------------
  // Persistent PTY Terminal Streams (Survive Zone 4 Tab Unmounts, W05-W06)
  // ---------------------------------------------------------------------------

  private ensureTerminalRecord(
    workspaceId: string,
    terminalId: string,
    authorityLane: "user_cli" | "agent_shell" = "user_cli"
  ): ManagedPTYRecord {
    let rec = this.terminals.get(terminalId)
    if (!rec) {
      rec = {
        workspaceId,
        terminalId,
        socket: null,
        observers: new Set(),
        scrollback: [],
        seenSeqs: new Set(),
        lastSeq: 0,
        running: true,
        cols: 120,
        rows: 32,
        authorityLane,
        closedExplicitly: false,
      }
      this.terminals.set(terminalId, rec)
    }
    return rec
  }

  /**
   * Attach a terminal UI view. Replays buffered scrollback after `fromSeq` without duplicating.
   */
  attachTerminal(
    workspaceId: string,
    terminalId: string,
    listener?: TerminalEventListener,
    options?: { fromSeq?: number; connectSocket?: boolean; authorityLane?: "user_cli" | "agent_shell" }
  ): () => void {
    if (!this.initialized) this.init()
    const rec = this.ensureTerminalRecord(
      workspaceId,
      terminalId,
      options?.authorityLane || "user_cli"
    )
    const fromSeq = options?.fromSeq ?? 0

    if (listener) {
      rec.observers.add(listener)
      for (const chunk of rec.scrollback) {
        if (chunk.seq > fromSeq) {
          listener({
            type: "output",
            terminalId,
            workspaceId,
            hostGeneration: this.hostGeneration,
            seq: chunk.seq,
            data: chunk.data,
          })
        }
      }
    }

    const shouldConnect = options?.connectSocket !== false
    if (shouldConnect && this.config && (!rec.socket || rec.socket.readyState !== 1) && !rec.closedExplicitly) {
      void this.connectTerminalSocket(rec)
    }

    return () => {
      this.detachTerminal(terminalId, listener)
    }
  }

  private async connectTerminalSocket(rec: ManagedPTYRecord): Promise<void> {
    if (!this.config) return
    const boundGeneration = this.hostGeneration
    const cookieBase = resolveCookieSessionWebSocketBase(this.config)
    const cookieSession = Boolean(cookieBase)
    const authParams = cookieSession ? {} : await this.config.getAuthParams()
    const wsBase = cookieBase || resolveBrowserWebSocketBase(this.config.serverUrl)
    const params = new URLSearchParams()
    params.set("from_seq", String(rec.lastSeq))
    if (authParams.token) params.set("token", authParams.token)
    if (authParams.api_key) params.set("api_key", authParams.api_key)
    const url = `${wsBase}/api/v1/workspaces/${encodeURIComponent(rec.workspaceId)}/terminals/${encodeURIComponent(rec.terminalId)}/stream?${params.toString()}`

    const socket = this.createWebSocketFn(url)
    rec.socket = socket
    socket.onmessage = (ev) => {
      try {
        const frame = JSON.parse(ev.data) as Record<string, unknown>
        const type = String(frame.type || "") as ExecutionHostPTYEvent["type"]
        if (type === "output") {
          this.ingestTerminalEvent({
            type: "output",
            terminalId: rec.terminalId,
            workspaceId: rec.workspaceId,
            hostGeneration: boundGeneration,
            seq: typeof frame.seq === "number" ? frame.seq : rec.lastSeq + 1,
            data: String(frame.data || ""),
          })
        } else if (type === "state" && frame.terminal && typeof frame.terminal === "object") {
          const meta = frame.terminal as Record<string, unknown>
          this.ingestTerminalEvent({
            type: "state",
            terminalId: rec.terminalId,
            workspaceId: rec.workspaceId,
            hostGeneration: boundGeneration,
            cols: typeof meta.cols === "number" ? meta.cols : rec.cols,
            rows: typeof meta.rows === "number" ? meta.rows : rec.rows,
            running: typeof meta.running === "boolean" ? meta.running : rec.running,
            exitCode: typeof meta.exit_code === "number" ? meta.exit_code : null,
            authorityLane:
              meta.authority_lane === "agent_shell" ? "agent_shell" : "user_cli",
          })
        } else if (type === "exited") {
          this.ingestTerminalEvent({
            type: "exited",
            terminalId: rec.terminalId,
            workspaceId: rec.workspaceId,
            hostGeneration: boundGeneration,
            exitCode: typeof frame.exit_code === "number" ? frame.exit_code : null,
            running: false,
          })
        } else if (type === "cleanup_warning" || type === "closed") {
          this.ingestTerminalEvent({
            type,
            terminalId: rec.terminalId,
            workspaceId: rec.workspaceId,
            hostGeneration: boundGeneration,
            running: false,
            warning: typeof frame.warning === "string" ? frame.warning : null,
          })
        } else if (type === "error") {
          this.ingestTerminalEvent({
            type: "error",
            terminalId: rec.terminalId,
            workspaceId: rec.workspaceId,
            hostGeneration: boundGeneration,
            code: String(frame.code || "terminal_error"),
          })
        }
      } catch {
        // Ignore malformed frames
      }
    }

    let reconnectAttempt = 0
    const scheduleTerminalReconnect = () => {
      if (rec.closedExplicitly || !rec.running || boundGeneration !== this.hostGeneration) {
        return
      }
      if (reconnectAttempt >= 5) return
      reconnectAttempt += 1
      const delayMs = Math.min(500 * Math.pow(2, reconnectAttempt - 1), 8000)
      setTimeout(() => {
        if (rec.closedExplicitly || !rec.running || boundGeneration !== this.hostGeneration) {
          return
        }
        if (rec.socket && rec.socket.readyState === 1) return
        void this.connectTerminalSocket(rec)
      }, delayMs)
    }

    socket.onclose = () => {
      if (rec.socket === socket) {
        rec.socket = null
      }
      scheduleTerminalReconnect()
    }
    socket.onerror = () => {
      // onclose will trigger bounded reconnect with retained lastSeq
    }
  }

  /**
   * Detach observer ONLY — PTY process and socket stay alive across Zone 4 tab switches!
   */
  detachTerminal(terminalId: string, listener?: TerminalEventListener): void {
    const rec = this.terminals.get(terminalId)
    if (!rec) return
    if (listener) {
      rec.observers.delete(listener)
    }
  }

  ingestTerminalEvent(
    event: ExecutionHostPTYEvent,
    options: { relay?: boolean } = {}
  ): boolean {
    if (event.hostGeneration < this.hostGeneration) {
      return false
    }
    const rec = this.ensureTerminalRecord(
      event.workspaceId,
      event.terminalId,
      event.authorityLane || "user_cli"
    )
    if (event.type === "output") {
      const seq = event.seq ?? rec.lastSeq + 1
      if (rec.seenSeqs.has(seq)) {
        return false
      }
      rec.seenSeqs.add(seq)
      if (seq > rec.lastSeq) rec.lastSeq = seq
      rec.scrollback.push({
        terminalId: event.terminalId,
        workspaceId: event.workspaceId,
        seq,
        data: event.data || "",
        timestamp: Date.now(),
      })
      if (rec.scrollback.length > MAX_PTY_SCROLLBACK) {
        rec.scrollback.splice(0, rec.scrollback.length - MAX_PTY_SCROLLBACK)
      }
    } else if (event.type === "state") {
      if (typeof event.cols === "number") rec.cols = event.cols
      if (typeof event.rows === "number") rec.rows = event.rows
      if (typeof event.running === "boolean") rec.running = event.running
      if (event.authorityLane) rec.authorityLane = event.authorityLane
    } else if (event.type === "exited" || event.type === "closed") {
      rec.running = false
    }

    for (const obs of rec.observers) {
      obs(event)
    }
    for (const globalObs of this.globalTerminalListeners) {
      globalObs(event)
    }
    if (options.relay !== false) {
      this.workerPort?.postMessage({ type: "pty_event", event })
      this.broadcastChannel?.postMessage({ type: "pty_event", event })
    }
    return true
  }

  sendTerminalInput(terminalId: string, data: string): boolean {
    const rec = this.terminals.get(terminalId)
    if (!rec?.socket || rec.socket.readyState !== 1) return false
    rec.socket.send(JSON.stringify({ type: "stdin", data, caller_lane: "user_cli" }))
    return true
  }

  resizeTerminal(terminalId: string, cols: number, rows: number): boolean {
    const rec = this.terminals.get(terminalId)
    if (!rec) return false
    rec.cols = cols
    rec.rows = rows
    if (!rec.socket || rec.socket.readyState !== 1) return false
    rec.socket.send(JSON.stringify({ type: "resize", cols, rows }))
    return true
  }

  sendTerminalSignal(terminalId: string, signal: "SIGINT" | "SIGTERM"): boolean {
    const rec = this.terminals.get(terminalId)
    if (!rec?.socket || rec.socket.readyState !== 1) return false
    rec.socket.send(JSON.stringify({ type: "signal", signal }))
    return true
  }

  closeTerminal(terminalId: string): void {
    const rec = this.terminals.get(terminalId)
    if (!rec) return
    rec.closedExplicitly = true
    rec.running = false
    if (rec.socket && rec.socket.readyState === 1) {
      rec.socket.send(JSON.stringify({ type: "close" }))
    }
    rec.socket?.close()
    rec.socket = null
  }

  getTerminalScrollback(terminalId: string): ExecutionHostPTYChunk[] {
    return [...(this.terminals.get(terminalId)?.scrollback || [])]
  }

  isTerminalAlive(terminalId: string): boolean {
    const rec = this.terminals.get(terminalId)
    return Boolean(rec && rec.running && !rec.closedExplicitly)
  }

  resetForTests(): void {
    for (const rec of this.sessions.values()) {
      rec.ws?.close()
    }
    for (const rec of this.terminals.values()) {
      rec.socket?.close()
    }
    this.sessions.clear()
    this.terminals.clear()
    this.globalSessionListeners.clear()
    this.globalTerminalListeners.clear()
    this.broadcastChannel?.close()
    this.broadcastChannel = null
    this.workerPort = null
    this.hostGeneration = 1
    this.initialized = false
    this.capabilityMode = "tab_fallback"
  }
}

export const browserExecutionHost = new BrowserExecutionHostClient()
