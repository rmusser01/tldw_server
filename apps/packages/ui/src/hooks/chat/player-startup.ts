import React from "react"
import { readPlayerLibrary, watchPlayerLibrary, type PlayerProfile } from "@/services/player-personas"
import { resolveDraftPlayer, watchDraftPlayer, type ResolvedPlayer } from "@/services/player-draft-pin"
import type { ChatDraftAddress } from "@/utils/chat-draft-address"

export type PlayerIdentity = Pick<PlayerProfile, "id" | "name" | "description">
type StartPlayer = { profile: PlayerIdentity; source: ResolvedPlayer["source"] }

/** Only the personal draft can supply a player. Portraits stay in the local library. */
export async function readPlayerForStart(
  ownerKey: string,
  characterId: string,
  address: ChatDraftAddress
): Promise<StartPlayer | null> {
  if (address.kind !== "fresh" || address.temporary || address.scope.type !== "global") return null
  try {
    const library = await readPlayerLibrary(ownerKey)
    const choice = resolveDraftPlayer(library, ownerKey, characterId, address)
    if (!choice) return null
    const { id, name, description } = choice.profile
    return { profile: { id, name, description }, source: choice.source }
  } catch (cause) {
    throw new Error("native_history_player_unavailable", { cause })
  }
}

/** Follow local edits, hiding the previous account's result immediately on a draft change. */
export function useDraftPlayerPreview(
  ownerKey: string | null | undefined,
  characterId: string | null,
  address: ChatDraftAddress | null | undefined
) {
  const [attempt, retry] = React.useReducer(value => value + 1, 0)
  const target = React.useMemo(() => (
    ownerKey && characterId && address?.kind === "fresh" && !address.temporary && address.scope.type === "global"
      ? { ownerKey, characterId, address }
      : null
  ), [ownerKey, characterId, address])
  const [result, setResult] = React.useState<{
    target: typeof target
    player: StartPlayer | null
    unavailable: boolean
  } | null>(null)

  React.useEffect(() => {
    if (!target) return
    let generation = 0
    const refresh = () => {
      const current = ++generation
      setResult(null)
      void readPlayerForStart(target.ownerKey, target.characterId, target.address).then(
        player => {
          if (current === generation) setResult({ target, player, unavailable: false })
        },
        () => {
          if (current === generation) setResult({ target, player: null, unavailable: true })
        }
      )
    }
    const unwatchLibrary = watchPlayerLibrary(target.ownerKey, refresh)
    const unwatchDraft = watchDraftPlayer(refresh)
    refresh()
    return () => {
      generation++
      unwatchLibrary()
      unwatchDraft()
    }
  }, [target, attempt])
  const active = target && result?.target === target ? result : null
  return {
    player: active?.player ?? null,
    loading: Boolean(target && !active),
    unavailable: active?.unavailable ?? false,
    retry
  }
}
