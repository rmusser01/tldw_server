import { resolvePlayerDefault, type PlayerLibrary, type PlayerProfile } from "./player-personas"
import type { ChatDraftAddress } from "@/utils/chat-draft-address"

// A pre-send choice belongs to this window's fresh draft only. The server
// freezes the selected identity when the conversation is created.
const pins = new Map<string, string>()
const watchers = new Set<() => void>()
const key = (owner: string, character: string, address: ChatDraftAddress) =>
  JSON.stringify([owner, character, address.id])

export function watchDraftPlayer(refresh: () => void) {
  watchers.add(refresh)
  return () => {
    watchers.delete(refresh)
  }
}

export function setDraftPlayer(
  owner: string,
  character: string,
  address: ChatDraftAddress,
  id: string | null
) {
  if (address.kind !== "fresh" || address.temporary || address.scope.type !== "global") {
    throw new Error("A player can only be chosen on a personal tracked chat.")
  }
  const target = key(owner, character, address)
  if (id === null) pins.delete(target)
  else pins.set(target, id)
  watchers.forEach((refresh) => refresh())
}

export type ResolvedPlayer = { profile: PlayerProfile; source: "chat" | "character" | "account" }

export function resolveDraftPlayer(
  library: PlayerLibrary,
  owner: string,
  character: string,
  address: ChatDraftAddress | null | undefined
): ResolvedPlayer | null {
  if (address && (address.kind !== "fresh" || address.temporary || address.scope.type !== "global"))
    return null
  const id = address && pins.get(key(owner, character, address))
  const profile = id && library.profiles.find((item) => item.id === id)
  return profile ? { profile, source: "chat" } : resolvePlayerDefault(library, character)
}
