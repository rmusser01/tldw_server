import React from "react"
import { useTranslation } from "react-i18next"
import type { ResolvedPlayer } from "@/services/player-draft-pin"

type Props = {
  player?: { name: string; source: ResolvedPlayer["source"] } | null
  unavailable?: boolean
  retry: () => void
}

/** Name and scope for the player who will be pinned when this chat is created. */
export function DraftPlayerStatus({ player, unavailable, retry }: Props) {
  const { t } = useTranslation("sidepanel")
  if (unavailable) return (
    <p role="status" className="mt-2 text-xs text-text-muted">
      {t("greetingPicker.playerUnavailable", "Could not load your player. Your draft is still here.")}
      <button type="button" onClick={retry} className="ml-2 min-h-9 rounded-md border border-border px-3 py-2">
        {t("greetingPicker.retryPlayer", "Retry loading player")}
      </button>
    </p>
  )
  if (!player) return null
  const source = player.source === "chat"
    ? t("greetingPicker.playerChat", "This chat")
    : player.source === "character"
      ? t("greetingPicker.playerCharacter", "Character default")
      : t("greetingPicker.playerAccount", "Account default")
  return (
    <p className="mt-1 break-words text-xs text-text-muted">
      {t("greetingPicker.playingAs", "Playing as")} <strong>{player.name}</strong> · {source}
    </p>
  )
}
