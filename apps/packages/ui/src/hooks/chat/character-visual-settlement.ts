import type { NativeHistoryOwnerV1 } from "@/services/chat-history-selection"
import type { CharacterVisualTurn } from "@/services/character-visual-state"
import type { HistoryViewSelectionV1 } from "@/types/history-selection"
import {
  EMOTE_EVENT_LIMIT,
  isValidCharacterEmoteEvent,
  type CharacterEmoteEvent
} from "@/utils/character-emotes"
import type { HistorySelectionController } from "./useHistorySelection"

// A fork's address belongs to the conversation. Its completion receipt
// identifies the historical source card, which must never receive the cue.
export function isSnapshotAddress(id: string | undefined, owner: NativeHistoryOwnerV1) {
  return id === "snapshot:" + owner.conversation_id
}

// A receipt identifies the write. Only the installed, owner-bound history
// capture identifies what is actually on screen after following that write.
export function settleCharacterVisualTurn(
  turn: CharacterVisualTurn,
  controller: HistorySelectionController,
  owner: NativeHistoryOwnerV1,
  origin: HistoryViewSelectionV1,
  inputId: string,
  resultId: string,
  evidence: { savedText: string } & ({ streamed: CharacterEmoteEvent[] } | { historyVersion: number })
) {
  const { view, capture } = controller.getCurrent()
  if (
    !view || view.owner_key !== origin.owner_key ||
    view.conversation_id !== owner.conversation_id ||
    view.view_session_id !== origin.view_session_id ||
    view.cursor.kind !== "after_message" || view.cursor.message_id !== resultId ||
    capture?.status !== "captured"
  ) return turn.cancel()

  const row = capture.rows.at(-1)
  const content = capture.selected_content.at(-1)
  const metadata = content?.extra_metadata
  const events = metadata?.emote_events
  if (
    !row?.settled || row.role !== "assistant" || row.parent_id !== inputId ||
    row.id !== resultId || content?.id !== resultId || content.revision !== row.revision ||
    content.message !== evidence.savedText ||
    (metadata?.generation_status != null && metadata.generation_status !== "complete")
  ) return turn.cancel()

  // Tool evidence exists only on the admitted stream. Saved directives describe
  // the historical portrait and may be absent or disagree with the live cue.
  if (turn.liveState !== undefined) {
    if (!("streamed" in evidence) || !content.message.trim()) return turn.cancel()
  } else {
    if (
      !Array.isArray(events) || !events.length || events.length > EMOTE_EVENT_LIMIT ||
      !events.every((event, i) => isValidCharacterEmoteEvent(event) &&
        event.at_char <= content.message.length &&
        (!i || event.at_char >= events[i - 1].at_char)) ||
      metadata?.mood_label !== events.at(-1).state
    ) return turn.cancel()

    if ("streamed" in evidence) {
      if (events.length !== evidence.streamed.length ||
          events.some((event, i) => event.state !== evidence.streamed[i].state ||
            event.at_char !== evidence.streamed[i].at_char)) return turn.cancel()
    } else {
      if (capture.snapshot.fences.history !== String(evidence.historyVersion)) return turn.cancel()
      events.forEach((event, i) => turn.event(event, i))
    }
  }

  const stillSelected = controller.fence()
  turn.settle(() => {
    const current = controller.getCurrent()
    return stillSelected() && owner.validate_lease() &&
      current.status === "ready" && current.owner === owner && current.view === view
  })
}
