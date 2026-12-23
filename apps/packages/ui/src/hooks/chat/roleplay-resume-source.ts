import {
  parseProviderQualifiedModelSelection,
  resolveExplicitProviderForSelectedModel
} from "@/utils/resolve-api-provider"
import { chatDraftOwnerKey } from "@/utils/chat-draft-owner"
import { wantsVisualStream } from "@/services/visual-state-permission"
import { useStoreMessageOption } from "@/store/option"
import type { HistoryTurnRecovery } from "@/db/dexie/types"
import type { HistorySelectionController } from "./useHistorySelection"
import { captureChatDraftSource } from "./chat-draft-transition"

export function captureRoleplayDraft(
  commandSessionIsCurrent: () => boolean,
  renderedDraftRevision: number
) {
  return captureChatDraftSource(
    () =>
      commandSessionIsCurrent() &&
      useStoreMessageOption.getState().chatDraftRevision === renderedDraftRevision
  )
}

/** A saved character routes to its protected contract before live setup preparation. */
export const isSavedRoleplayConversation = (
  controller?: HistorySelectionController | null
): boolean => {
  const state = useStoreMessageOption.getState()
  const owner = controller?.getCurrent().owner
  return (
    owner?.kind === "native" &&
    owner.scope?.type !== "workspace" &&
    state.serverChatId === owner.conversation_id &&
    !state.temporaryChat &&
    (state.serverChatAssistantKind === "character" ||
      (state.serverChatAssistantKind == null &&
        state.serverChatCharacterId != null))
  )
}

/** A separate explicit Playground choice uses native Chat for new plain turns.
 * Other surfaces and all sessions without an active grant retain saved Roleplay. */
export function shouldResumeRoleplay(
  controller: HistorySelectionController | null | undefined,
  surface: "playground" | "sidepanel",
  route?: {
    model: string | null
    currentModel?: string | null
    apiProvider?: string | null
  }
): boolean {
  if (!isSavedRoleplayConversation(controller)) return false
  const owner = controller?.getCurrent().owner
  const state = useStoreMessageOption.getState()
  const requested = route ? route.model : state.selectedModel
  const selected = parseProviderQualifiedModelSelection(requested)
  const provider = resolveExplicitProviderForSelectedModel({
    currentSelectedModel: route?.currentModel ?? requested,
    requestedSelectedModel: requested,
    explicitProvider: route?.apiProvider
  })
  return (
    provider !== "openai" ||
    surface !== "playground" ||
    owner?.kind !== "native" ||
    state.serverChatId !== owner.conversation_id ||
    !owner.validate_lease?.() ||
    !wantsVisualStream(
      chatDraftOwnerKey(owner.request_scope),
      owner.conversation_id,
      String(state.serverChatCharacterId ?? ""),
      selected.modelId.replace(/^tldw:/, "").trim()
    )
  )
}

/** Switching transport must not abandon an accepted input or duplicate a pending reply. */
export function requireSettledRoleplay(
  entries: readonly { turn: HistoryTurnRecovery }[]
) {
  if (
    entries.some(
      ({ turn }) =>
        turn.roleplay_resume &&
        turn.state !== "refused" &&
        turn.outcome !== "complete"
    )
  )
    throw new Error("roleplay_resume_review_required")
}
