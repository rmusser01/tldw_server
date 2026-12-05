/**
 * SharedWorker coordinator for Browser Execution Host (D3).
 *
 * Coordinates cross-tab host generation leasing, monotonic sequence dedup,
 * and ACP/PTY event fan-out across open tabs.
 */

import type {
  ExecutionHostEventEnvelope,
  SharedWorkerInboundMessage,
  SharedWorkerOutboundMessage,
} from "./execution-host-types"

const MAX_BUFFERED_EVENTS_PER_SESSION = 500

interface WorkerPortLike {
  postMessage: (message: SharedWorkerOutboundMessage) => void
  onmessage: ((event: MessageEvent<SharedWorkerInboundMessage>) => void) | null
  start?: () => void
}

const ports = new Set<WorkerPortLike>()
let currentHostGeneration = 1
const sessionBuffers = new Map<string, ExecutionHostEventEnvelope[]>()
const seenSequences = new Map<string, Set<number>>()

function broadcast(message: SharedWorkerOutboundMessage, exclude?: WorkerPortLike): void {
  for (const port of ports) {
    if (port === exclude) continue
    try {
      port.postMessage(message)
    } catch {
      ports.delete(port)
    }
  }
}

function recordSessionEvent(envelope: ExecutionHostEventEnvelope): boolean {
  if (envelope.hostGeneration < currentHostGeneration) {
    return false
  }
  if (envelope.hostGeneration > currentHostGeneration) {
    currentHostGeneration = envelope.hostGeneration
  }
  let seen = seenSequences.get(envelope.sessionId)
  if (!seen) {
    seen = new Set<number>()
    seenSequences.set(envelope.sessionId, seen)
  }
  if (envelope.sequence > 0 && seen.has(envelope.sequence)) {
    return false
  }
  if (envelope.sequence > 0) {
    seen.add(envelope.sequence)
  }
  let buffer = sessionBuffers.get(envelope.sessionId)
  if (!buffer) {
    buffer = []
    sessionBuffers.set(envelope.sessionId, buffer)
  }
  buffer.push(envelope)
  if (buffer.length > MAX_BUFFERED_EVENTS_PER_SESSION) {
    buffer.splice(0, buffer.length - MAX_BUFFERED_EVENTS_PER_SESSION)
  }
  return true
}

function handlePort(port: WorkerPortLike): void {
  ports.add(port)
  port.onmessage = (event: MessageEvent<SharedWorkerInboundMessage>) => {
    const msg = event.data
    if (!msg || typeof msg !== "object") return

    if (msg.type === "lease_acquire") {
      if (typeof msg.requestedGeneration === "number" && msg.requestedGeneration > currentHostGeneration) {
        currentHostGeneration = msg.requestedGeneration
      }
      port.postMessage({ type: "lease_granted", hostGeneration: currentHostGeneration })
      return
    }

    if (msg.type === "session_event") {
      if (recordSessionEvent(msg.envelope)) {
        broadcast({ type: "session_event", envelope: msg.envelope }, port)
      }
      return
    }

    if (msg.type === "pty_event") {
      if (msg.event.hostGeneration >= currentHostGeneration) {
        broadcast({ type: "pty_event", event: msg.event }, port)
      }
      return
    }

    if (msg.type === "replay_session") {
      const buffer = sessionBuffers.get(msg.sessionId) || []
      for (const envelope of buffer) {
        if (envelope.sequence > msg.afterSequence) {
          port.postMessage({ type: "session_event", envelope })
        }
      }
    }
  }
  port.start?.()
}

if (typeof self !== "undefined") {
  ;(self as unknown as { onconnect?: (e: { ports: WorkerPortLike[] }) => void }).onconnect = (
    connectEvent
  ) => {
    for (const port of connectEvent.ports || []) {
      handlePort(port)
    }
  }
}

export { handlePort as __registerExecutionHostWorkerPort }
