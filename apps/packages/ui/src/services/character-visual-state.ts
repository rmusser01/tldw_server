import { z } from "zod"
import {
  isPersonaVisualBuiltinStateId,
  isPersonaVisualCustomStateIdText
} from "@/types/persona-visuals"
import {
  EMOTE_EVENT_LIMIT,
  isValidCharacterEmoteEvent,
  type CharacterEmoteEvent
} from "@/utils/character-emotes"

type CharacterTarget = {
  ownerKey: string
  conversationId: string
  characterId: string
}

type VisualHost = CharacterTarget & {
  presentationBlocked?: boolean
  shareableStates?: () => readonly string[]
  accepts: (state: string) => boolean
  present: (state: string, isCurrent: () => boolean) => void
  clear: () => void
}

// Each subscription is one mounted attachment and artwork revision. A later
// subscription with identical IDs must never inherit an in-flight request.
const hosts = new Set<VisualHost>()
let active: { cancel: () => void; detach: (host: VisualHost) => void } | undefined

const acknowledgement = z.object({
  tldw_visual_mode_v1: z.object({
    attempt_id: z.string(), mode: z.enum(["tool", "text"])
  }).strict()
}).strict()
const visualEvent = z.object({
  tldw_visual_state_v1: z.object({
    attempt_id: z.string(), call_id: z.string().regex(/^[A-Za-z0-9_-]{1,128}$/), state: z.string()
  }).strict()
}).strict()

// Decorative media failures must not interrupt a stream or trigger write recovery.
function tryArtwork<T>(render: () => T): T | undefined {
  try {
    return render()
  } catch {
    return undefined
  }
}

const hostListeners = new Set<() => void>()

export function subscribeVisualHosts(listener: () => void) {
  hostListeners.add(listener)
  return () => { hostListeners.delete(listener) }
}

export function subscribeCharacterVisualHost(host: VisualHost) {
  const binding = { ...host }
  hosts.add(binding)
  hostListeners.forEach(tryArtwork)
  return () => {
    if (!hosts.delete(binding)) return
    hostListeners.forEach(tryArtwork)
    active?.detach(binding)
    tryArtwork(binding.clear)
  }
}

export function retireCharacterVisualTurn() {
  active?.cancel()
}

function matchingHosts(ownerKey: string, conversationId: string, characterId: string) {
  return [...hosts].filter(host => host.ownerKey === ownerKey &&
    host.conversationId === conversationId && host.characterId === characterId)
}

// Each host can receive only a label it explicitly shared at admission.
// Sorting makes the permission preview and the bounded wire offer identical.
function snapshotArtwork(bindings: VisualHost[]) {
  const artwork = new Map<VisualHost, Set<string>>()
  const labels = new Set<string>()
  for (const host of bindings) {
    const states = tryArtwork(() => host.shareableStates?.()) ?? []
    for (const state of states) {
      if (typeof state !== "string" || isPersonaVisualBuiltinStateId(state) ||
          !isPersonaVisualCustomStateIdText(state) || !tryArtwork(() => host.accepts(state))) continue
      labels.add(state)
      if (!artwork.has(host)) artwork.set(host, new Set())
      artwork.get(host)!.add(state)
    }
  }
  return { artwork, states: [...labels].sort().slice(0, 16) }
}

export function shareableCharacterStates(ownerKey: string, conversationId: string, characterId: string) {
  return snapshotArtwork(matchingHosts(ownerKey, conversationId, characterId)).states
}

export function beginCharacterVisualTurn({
  ownerKey,
  conversationId,
  characterId,
  attemptId,
  signal,
  allowSharing,
  watchSharing,
  clearDraftState
}: CharacterTarget & {
  attemptId: string
  signal: AbortSignal
  allowSharing?: (states: readonly string[]) => boolean
  watchSharing?: (changed: () => void) => () => void
  clearDraftState?: () => void
}) {
  retireCharacterVisualTurn()
  // The permission preview includes busy hosts, but a turn can only offer
  // names that a host is available to present when the turn begins.
  const bindings = matchingHosts(ownerKey, conversationId, characterId)
    .filter(host => !host.presentationBlocked)
  const candidates = new Map<VisualHost, string | null>(bindings.map(host => [host, null]))
  const { artwork, states } = snapshotArtwork(allowSharing && !signal.aborted ? bindings : [])
  const permitted = () => tryArtwork(() => allowSharing?.(states)) === true
  // A UUID plus at most 16 ASCII IDs of at most 96 bytes fits the 2048-byte cap.
  const offer = states.length && z.string().uuid().safeParse(attemptId).success && permitted()
    ? JSON.stringify({ version: 1, attempt_id: attemptId, surface: "playground", states })
    : undefined
  let mode: "pending" | "text" | "tool" = offer ? "pending" : "text"
  const calls = new Set<string>()
  let live: string | null = null
  const clearLive = () => {
    if (live && clearDraftState) tryArtwork(clearDraftState)
    live = null
  }
  let stopWatching: (() => void) | undefined

  let lastOrdinal = -1
  let settled = false
  let expiry: ReturnType<typeof setTimeout> | undefined
  const cancel = () => {
    if (active?.cancel !== cancel) return
    active = undefined
    stopWatching?.()
    clearLive()
    signal.removeEventListener("abort", cancel)
    clearTimeout(expiry)
    for (const host of candidates.keys()) {
      if (hosts.has(host)) tryArtwork(host.clear)
    }
    candidates.clear()
  }
  active = {
    cancel,
    detach(host) {
      candidates.delete(host)
      artwork.delete(host)
      if (live && ![...candidates.values()].includes(live)) clearLive()
    }
  }
  const current = () => active?.cancel === cancel && !signal.aborted
  // A replacement permission is a new generation, even with the same names.
  if (offer && watchSharing) stopWatching = watchSharing(cancel)
  if (signal.aborted) cancel()
  else signal.addEventListener("abort", cancel, { once: true })

  return {
    cancel,
    offer,
    // undefined means legacy text. null means a negotiated turn at base.
    get liveState() {
      return mode === "tool" ? live : undefined
    },
    frame(chunk: unknown, admitted: boolean) {
      if (mode === "text" || settled) return
      if (mode === "pending") {
        const ack = acknowledgement.safeParse(chunk).data?.tldw_visual_mode_v1
        if (ack) {
          mode = ack.attempt_id === attemptId ? ack.mode : "text"
          return
        }
        // Admission may precede acknowledgement, but no provider delta may.
        if (admitted && chunk && typeof chunk === "object" &&
            Object.keys(chunk).length === 1 && "tldw_history_admission_v1" in chunk) return
        mode = "text"
        return
      }
      if (!current() || !admitted || calls.size >= EMOTE_EVENT_LIMIT || !chunk ||
          typeof chunk !== "object" || !("tldw_visual_state_v1" in chunk)) return
      const event = visualEvent.safeParse(chunk).data?.tldw_visual_state_v1
      if (!event || event.attempt_id !== attemptId || !states.includes(event.state) ||
          calls.has(event.call_id)) return
      if (!permitted()) return cancel()
      calls.add(event.call_id)
      for (const [host, eligible] of artwork) {
        if (eligible.has(event.state) && tryArtwork(() => host.accepts(event.state))) {
          candidates.set(host, event.state)
          live = event.state
        }
      }
    },
    event(event: CharacterEmoteEvent, ordinal: number) {
      if (mode === "tool" || !current() || settled || !Number.isInteger(ordinal) ||
          ordinal <= lastOrdinal || ordinal >= EMOTE_EVENT_LIMIT) return
      lastOrdinal = ordinal
      if (!isValidCharacterEmoteEvent(event) || isPersonaVisualBuiltinStateId(event.state) ||
          !isPersonaVisualCustomStateIdText(event.state)) return
      for (const host of candidates.keys()) {
        if (hosts.has(host) && tryArtwork(() => host.accepts(event.state))) candidates.set(host, event.state)
      }
    },
    settle(isCurrent: () => boolean) {
      if (!current() || settled) return
      settled = true
      if (!tryArtwork(isCurrent)) return cancel()
      if (mode === "tool" && (!permitted() || ![...candidates.values()].some(Boolean))) return cancel()
      // Bound the lifetime of the subscription references as well as the layer.
      // Hosts have one second to become idle and two seconds to display.
      expiry = setTimeout(cancel, 3000)
      for (const [host, state] of candidates) {
        if (state && hosts.has(host) && (mode !== "tool" || tryArtwork(() => host.accepts(state)))) {
          tryArtwork(() => host.present(state, () =>
            current() && hosts.has(host) && tryArtwork(isCurrent) === true &&
            (mode !== "tool" || permitted())
          ))
        }
      }
    }
  }
}

export type CharacterVisualTurn = ReturnType<typeof beginCharacterVisualTurn>
