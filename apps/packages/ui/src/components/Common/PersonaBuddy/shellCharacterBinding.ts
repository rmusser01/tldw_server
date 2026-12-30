import { create } from "zustand"
import type { NativeHistoryOwnerV1 } from "@/services/chat-history-selection"
import type {
  PersonaProfile,
  ServerChatSummary
} from "@/services/tldw/TldwApiClient"
import type { VisualTarget } from "@/services/visual-state-permission"
import type { PersonaBuddySummary } from "@/types/persona-buddy"
import { chatDraftOwnerKey } from "@/utils/chat-draft-owner"

export type ShellCharacterBinding = VisualTarget & {
  requestScope: NativeHistoryOwnerV1["request_scope"]
  personaId: string
  buddySummary: PersonaBuddySummary
  revision: string
}
type Target = VisualTarget & { owner: NativeHistoryOwnerV1 }

const useLink = create<{ binding: ShellCharacterBinding | null }>(() => ({
  binding: null
}))
export const useShellCharacterBinding = () => useLink((state) => state.binding)

export function verifyVisualTarget(target: Target, chat: ServerChatSummary) {
  const { owner, ownerKey, conversationId, characterId } = target
  const snapshot = characterId === "snapshot:" + conversationId
  if (
    !target.isCurrent() ||
    !owner.validate_lease() ||
    chatDraftOwnerKey(owner.request_scope) !== ownerKey ||
    owner.scope?.type === "workspace" ||
    owner.documentTarget ||
    owner.conversation_id !== conversationId ||
    chat.id !== conversationId ||
    chat.scope_type !== "global" ||
    chat.workspace_id != null ||
    chat.assistant_kind !== "character" ||
    String(chat.assistant_id) !== characterId ||
    (snapshot
      ? chat.character_id != null
      : !/^[1-9][0-9]*$/.test(characterId) ||
        chat.parent_conversation_id != null ||
        String(chat.character_id) !== characterId)
  )
    throw new Error("unverified_character_chat")
}

/** Only the explicit link action supplies these two scope-pinned server reads. */
export function linkShellCharacter(
  target: Target,
  personaId: string,
  chat: ServerChatSummary,
  profile: PersonaProfile
) {
  verifyVisualTarget(target, chat)
  const buddySummary = profile.buddy_summary
  if (!personaId || profile.id !== personaId || !buddySummary?.has_buddy)
    throw new Error("unavailable_persona_buddy")
  const { owner, ownerKey, conversationId, characterId } = target
  const binding: ShellCharacterBinding = {
    ownerKey,
    conversationId,
    characterId,
    personaId,
    requestScope: owner.request_scope,
    buddySummary,
    revision: crypto.randomUUID(),
    isCurrent: () =>
      useLink.getState().binding === binding &&
      target.isCurrent() &&
      owner.validate_lease() &&
      chatDraftOwnerKey(owner.request_scope) === ownerKey
  }
  useLink.setState({ binding })
  return () => {
    if (useLink.getState().binding === binding)
      useLink.setState({ binding: null })
  }
}
