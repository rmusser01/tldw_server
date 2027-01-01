import type { HistoryOwnerV1 } from "@/services/chat-history-selection"
import type { State } from "@/store/option/types"
import {
  getAssistantSelectionMode,
  type AssistantSelection
} from "@/types/assistant-selection"

export type SwitchChat = Pick<
  State,
  | "serverChatId"
  | "historyId"
  | "temporaryChat"
  | "serverChatMetaLoaded"
  | "serverChatAssistantKind"
  | "serverChatAssistantId"
  | "serverChatCharacterId"
>
/** `present` is whether history selection exists; `ownerKind` is its current owner's kind, or null for none. */
export type SwitchHistory = {
  present: boolean
  ownerKind: HistoryOwnerV1["kind"] | null
}

export function assistantSelectionMatchesChat(
  selection: AssistantSelection | null,
  chat: SwitchChat
): boolean {
  if (selection?.kind === "character")
    return (
      chat.serverChatAssistantKind === "character" &&
      String(chat.serverChatCharacterId) === selection.id
    )
  if (selection?.kind === "persona")
    return (
      chat.serverChatAssistantKind === "persona" &&
      String(chat.serverChatAssistantId) === selection.id
    )
  return (
    chat.serverChatMetaLoaded &&
    chat.serverChatAssistantKind == null &&
    chat.serverChatAssistantId == null &&
    chat.serverChatCharacterId == null
  )
}

export function isNativeCharacterSwitch(
  selection: AssistantSelection | null,
  history: SwitchHistory,
  savedSettingsOnly = false
): boolean {
  return (
    !savedSettingsOnly &&
    history.present &&
    selection?.kind === "character" &&
    getAssistantSelectionMode(selection) !== "overlay"
  )
}

/** Whether applying `selection` moves to a new chat. The sheet labels picks with this, and apply routes by it. */
export function assistantSwitchStartsNewChat(
  selection: AssistantSelection | null,
  chat: SwitchChat,
  history: SwitchHistory,
  options: { savedSettingsOnly?: boolean; freshCharacterRoute?: boolean } = {}
): boolean {
  if (options.savedSettingsOnly) return false
  const nativeCharacter = isNativeCharacterSwitch(selection, history)
  if (
    nativeCharacter &&
    (options.freshCharacterRoute || chat.temporaryChat || history.ownerKind === "local")
  )
    return true
  return (
    !assistantSelectionMatchesChat(selection, chat) &&
    getAssistantSelectionMode(selection) !== "overlay" &&
    Boolean(
      chat.serverChatId ||
        (nativeCharacter && (chat.historyId || history.ownerKind !== null))
    )
  )
}
