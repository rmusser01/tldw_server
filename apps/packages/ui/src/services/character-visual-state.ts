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
  accepts: (state: string) => boolean
  present: (state: string, isCurrent: () => boolean) => void
  clear: () => void
}

// Each subscription is one mounted attachment and artwork revision. A later
// subscription with identical IDs must never inherit an in-flight request.
const hosts = new Set<VisualHost>()
let active: { attemptId: string; cancel: () => void } | undefined

// Decorative media failures must not interrupt a stream or trigger write recovery.
function tryArtwork<T>(render: () => T): T | undefined {
  try {
    return render()
  } catch {
    return undefined
  }
}

export function subscribeCharacterVisualHost(host: VisualHost) {
  const binding = { ...host }
  hosts.add(binding)
  return () => {
    hosts.delete(binding)
    tryArtwork(binding.clear)
  }
}

export function retireCharacterVisualTurn() {
  active?.cancel()
}

export function beginCharacterVisualTurn({
  ownerKey,
  conversationId,
  characterId,
  attemptId,
  signal
}: CharacterTarget & { attemptId: string; signal: AbortSignal }) {
  retireCharacterVisualTurn()
  const candidates = new Map<VisualHost, string | null>()
  for (const host of hosts) {
    if (host.ownerKey === ownerKey && host.conversationId === conversationId &&
        host.characterId === characterId) candidates.set(host, null)
  }

  let lastOrdinal = -1
  let settled = false
  let expiry: ReturnType<typeof setTimeout> | undefined
  const cancel = () => {
    if (active?.cancel !== cancel) return
    active = undefined
    signal.removeEventListener("abort", cancel)
    clearTimeout(expiry)
    for (const host of candidates.keys()) {
      if (hosts.has(host)) tryArtwork(host.clear)
    }
    candidates.clear()
  }
  active = { attemptId, cancel }
  const current = () => active?.attemptId === attemptId && active.cancel === cancel && !signal.aborted
  if (signal.aborted) cancel()
  else signal.addEventListener("abort", cancel, { once: true })

  return {
    cancel,
    event(event: CharacterEmoteEvent, ordinal: number) {
      if (!current() || settled || !Number.isInteger(ordinal) ||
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
      // Bound the lifetime of the subscription references as well as the layer.
      // Hosts have one second to become idle and two seconds to display.
      expiry = setTimeout(cancel, 3000)
      for (const [host, state] of candidates) {
        if (state && hosts.has(host)) {
          tryArtwork(() => host.present(state, () =>
            current() && hosts.has(host) && tryArtwork(isCurrent) === true
          ))
        }
      }
    }
  }
}

export type CharacterVisualTurn = ReturnType<typeof beginCharacterVisualTurn>
