import {
  beginCharacterVisualTurn,
  retireCharacterVisualTurn,
  type CharacterVisualTurn
} from "@/services/character-visual-state"
import { canShareVisualStates, captureVisualStreamPermission, subscribeVisualStatePermission } from "@/services/visual-state-permission"
import { isSnapshotAddress, settleCharacterVisualTurn } from "./character-visual-settlement"
import { createCharacterEmoteStream } from "./character-emote-stream"
import { isAbortLikeError, wasChatTurnStoppedByUser } from "./abort-turn-cleanup"
import { isSavedRoleplayConversation, requireSettledRoleplay, shouldResumeRoleplay } from "./roleplay-resume-source"
import type { NativeHistoryEditResend, NativeHistoryRegenerate } from "@/types/chat-modes"
import type { GreetingSeed } from "@/utils/character-greetings"
import { createChatWithRecovery, acknowledgeChatCreation, markChatCreationBound, readChatCreationRecovery, markChatCreationSettled } from "@/services/pending-chat-promotion"
import { chatDraftOwnerKey } from "@/hooks/useChatDraftOwner"
import { chatDraftAddressKey, isChatDraftHandle, type ChatDraftHandle } from "@/utils/chat-draft-address"
import type { Dispatch, SetStateAction } from "react"
import { captureChatDraftLoad, captureChatDraftSource } from "./chat-draft-transition"
import { useStoreMessageOption } from "@/store/option"
import { usePlaygroundSessionStore } from "@/store/playground-session"
import type { TFunction } from "i18next"
import { buildCharacterChatAssistantErrorContent } from "./useCharacterChatMode"
import type { Message, ToolChoice } from "@/store/option"
import type { ChatModelSettings } from "@/store/model"
import { useStoreChatModelSettings } from "@/store/model"
import { useMcpToolsStore } from "@/store/mcp-tools"
import type { ChatScope } from "@/types/chat-scope"
import type {
  HistoryLoadReceipt,
  HistorySelectionController
} from "./useHistorySelection"
import type { HistoryAdmissionV1 } from "@/types/history-selection"
import type { HistoryTurnRecovery } from "@/db/dexie/types"
import {
  loadHistoryTurnRecoveries,
  saveHistoryTurnRecovery,
  dismissHistoryTurnRecovery
} from "@/db/dexie/history-selection"
import { formatSelectedHistory } from "@/db/dexie/helpers"
import { copyActorSceneToBoundChat } from "@/services/actor-settings"
import { captureActorSceneSend, captureBoundActorSceneTarget, bindActorSceneAfterLoad, type ActorSceneSend } from "./actor-scene-source"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import { loadServicePromptSnapshot } from "@/services/service-prompts"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import { tldwModels } from "@/services/tldw/TldwModels"
import { isAutoModelId, parseProviderQualifiedModelSelection } from "@/utils/resolve-api-provider"
import {
  assertHistoryConversationTarget,
  captureHistorySnapshot,
  nativeHistoryNeedsBranchChoice,
  requireNativeHistoryEditAdmission,
  prepareHistoryContext,
  finalizeHistorySelection,
  parseNativeHistoryAdmission,
  historyAdmissionReference,
  isDefinitiveNativeBranchRejection,
  isDefinitiveNativeEditRejection,
  nativeEditResendView,
  nativeRegenerateView,
  nativeRegenerationMessage,
  parseNativeRegenerationAdmission,
  unsupportedSavedReplyActionCode
} from "@/services/chat-history-selection"
import {
  tldwClient,
  type ChatCompletionRequest
} from "@/services/tldw/TldwApiClient"
import { prepareChatCompletionRequest } from "@/services/tldw/TldwChat"
import { requireServerSettingsResponse } from "@/services/chat-settings"
import { NativeHistoryBranchChoice, NativeHistoryBranchRefusal, NativeHistoryContextRefusal, NativeHistoryEditRefusal, NativeHistorySettingsReadError, NativeHistoryRoleplaySendError, validateNativeCharacterConfiguration } from "./native-character-preflight"
import { extractStreamTransportInterruption } from "@/utils/extract-token-from-chunk"
import { isSavedReplyActionRefusal, rememberSavedReplyRefusal } from "./saved-reply-actions"
import { consumeStreamingChunk } from "@/utils/streaming-chunks"
import { existingInputCurrentMessages, PlainSavedQuestionRefusal, savedQuestionChatKindOf, type SavedQuestionInstructions } from "@/utils/saved-question-retry"
import { validatePlainActionConfiguration } from "./native-character-preflight"
import { loadHistoryRecoveryRetryContext } from "@/services/history-turn-retry"
import { pageAssistModel } from "@/models"
import { HumanMessage } from "@/types/messages"
import { systemPromptFormatter } from "@/utils/system-message"

import type { ChatSettingsRecord } from "@/types/chat-session-settings"

/** A reviewed saved question; a plain chat's review also carries its instructions (8B). */
export type NativeHistoryExistingInput = SavedQuestionInstructions & { id: string; revision: string; isCurrent: () => boolean }

export type NativeHistoryCharacterSendParams = {
  existingInput?: NativeHistoryExistingInput
  greetingSettings?: Pick<
    ChatSettingsRecord,
    "greetingEnabled" | "greetingSelectionId" | "greetingsChecksum" | "useCharacterDefault"
  >
  controller: HistorySelectionController
  /** An independent popup owns its draft and never binds the full composer. */
  privateDraft?: { handle: ChatDraftHandle; requestScope: ServicePromptRequestScope; isCurrent: () => boolean }
  actorSceneSend?: ActorSceneSend
  surface: "playground" | "sidepanel"
  originIsCurrent: () => boolean
  sourceIsCurrent?: () => boolean
  signal: AbortSignal
  temporary: boolean
  historyId?: string | null
  serverChatId?: string | null
  scope?: ChatScope
  characterId?: string | number | null
  model: string
  currentModel?: string | null
  toolChoice?: ToolChoice
  settings: ChatModelSettings
  plainReply?: boolean
  selectedSystemPrompt?: string | null
  systemPromptAppendix?: string | null
  message: string
  image: string
  /** Explicit assistant-only startup; never submitted as a user turn. */
  greetingSeed?: GreetingSeed
  greetingIsCurrent?: () => boolean
  historyEditResend?: NativeHistoryEditResend
  historyRegenerate?: NativeHistoryRegenerate
  t: TFunction
  unsupportedContext?: boolean
  setServerChatId: (id: string) => void
  onCreated?: (characterId: string | number) => void
  setMessages: Dispatch<SetStateAction<Message[]>>
  releaseActivity: () => void
}

// These current backend context refusals precede input admission and provider dispatch.
// A generic conflict, future code, or observed stream evidence cannot prove refusal.
const isSavedContextRefusal = (error: unknown): boolean => {
  const response = error as {
    status?: unknown
    details?: { detail?: { status?: unknown; code?: unknown } }
  } | null
  const detail = response?.details?.detail
  return (
    response?.status === 409 &&
    detail?.status === "unsupported_history_capability" &&
    typeof detail.code === "string" &&
    [
      "invalid_materialized_behavior",
      "saved_settings",
      "materialized_binding",
      "behavior_controls",
      "author_note",
      "assistant_overlay",
      "world_books",
      "memory",
      "greeting",
      "unbound_snapshot",
      "persona",
      "snapshot_missing",
      "snapshot_invalid",
      "participants",
      "source_identity",
      "exemplars",
      "default_memory",
      "generation_defaults",
      "prompt_extensions",
      "character_extensions",
      "prompt_preset",
      "unbound_sampling",
      "skills_registry",
      "skills_unresolved",
      "skills_recovery",
      "skills_installed",
      "prompt_template"
    ].some((suffix) => detail.code === `unsupported_history_context_${suffix}`)
  )
}

/** One native dispatch owns admission and settlement. Browser cancellation is never a rollback receipt. */
export const sendNativeHistoryCharacter = async (
  params: NativeHistoryCharacterSendParams
): Promise<{ content: string; matchesPreview: boolean } | void> => {
  const { controller, signal } = params
  const navigation = usePlaygroundSessionStore.getState()
  const navigationIsCurrent = () =>
    usePlaygroundSessionStore.getState().restoreRevision === navigation.restoreRevision &&
    usePlaygroundSessionStore.getState().serverChatSelectionIntent === navigation.serverChatSelectionIntent
  retireCharacterVisualTurn()
  const existing = params.existingInput
  // A plain Retry carries its reviewed instructions; a character Retry has none and no character is plain.
  if (existing && (params.temporary || params.image || params.unsupportedContext || params.historyEditResend || params.historyRegenerate || params.greetingSeed || params.privateDraft || !existing.isCurrent() ||
      (existing.instructions ? params.characterId != null : params.settings.systemPrompt?.trim())))
    throw new Error("native_history_existing_input_review_changed")
  if (existing && !params.serverChatId && !params.historyId) throw new Error("native_history_existing_input_owner_required")
  const editResend = params.historyEditResend
  const regenerate = params.historyRegenerate
  const explicitAction = editResend ?? regenerate
  if (regenerate && (editResend || params.greetingSeed || params.privateDraft ||
      controller.getCurrent().status !== "ready" || controller.getCurrent().owner?.kind !== "native"))
    throw new Error(unsupportedSavedReplyActionCode(regenerate))
  const greetingSeed = params.greetingSeed ? structuredClone(params.greetingSeed) : undefined
  const privateHandle = params.privateDraft ? structuredClone(params.privateDraft.handle) : undefined
  if (privateHandle && (!isChatDraftHandle(privateHandle) || privateHandle.address.kind !== "fresh" || privateHandle.address.temporary))
    throw new Error("chat_creation_source_invalid")
  const privateCurrent = () => params.privateDraft?.isCurrent() !== false
  const source = useStoreMessageOption.getState()
  const sourceAddress = privateHandle ? privateHandle.address : source.chatDraftAddress
  // Saved reply actions carry the selected message pair, not a live card.
  // Use only that conversation's binding, which the server checks at admission.
  const savedCharacterId = regenerate && source.serverChatId === regenerate.conversation_id &&
    source.serverChatAssistantKind === "character" ? source.serverChatCharacterId : null
  const plainAction = existing?.instructions !== undefined || (!!regenerate && params.plainReply === true)
  const actionChat = regenerate?.conversation_id ?? params.serverChatId
  const plainOwnerIsCurrent = () => !plainAction || (!!actionChat && params.characterId == null &&
    savedQuestionChatKindOf(useStoreMessageOption.getState(), actionChat) === "plain")
  if (!plainOwnerIsCurrent()) throw new Error("stale_selection")
  const sourceDraft = sourceAddress ? structuredClone(sourceAddress) : null
  const creationScope = params.scope ? structuredClone(params.scope) : (privateHandle || greetingSeed) && sourceDraft?.kind === "fresh" ? structuredClone(sourceDraft.scope) : undefined
  if (privateHandle && params.scope && chatDraftAddressKey({ ...privateHandle.address, scope: params.scope } as ChatDraftHandle["address"]) !== chatDraftAddressKey(privateHandle.address))
    throw new Error("chat_creation_source_invalid")
  const acceptDraftBind = !privateHandle && !params.historyId && !params.serverChatId && sourceDraft?.kind === "fresh" ? captureChatDraftLoad("bind") : null
  const capturedDraftIsCurrent = privateHandle ? privateCurrent : acceptDraftBind?.isCurrent ?? captureChatDraftSource().isCurrent
  const draftIsCurrent = () => navigationIsCurrent() && params.sourceIsCurrent?.() !== false && capturedDraftIsCurrent()
  if (!greetingSeed && !regenerate && !params.message.trim()) throw new Error("native_history_input_required")
  if (greetingSeed && (params.message || !greetingSeed.rawText?.trim() ||
      params.historyId || params.serverChatId || sourceDraft?.kind !== "fresh" ||
      controller.getCurrent().status !== "idle" || controller.getCurrent().owner))
    throw new Error("native_history_greeting_requires_fresh")
  if (!params.originIsCurrent() || !draftIsCurrent()) throw new Error("stale_selection")
  const greetingCurrent = () => !greetingSeed || params.greetingIsCurrent?.() !== false
  if (!greetingCurrent()) throw new Error("stale_selection")
  const resumeOrigin = controller.getCurrent()
  const resumeForModel = () => shouldResumeRoleplay(controller, params.surface, {
    model: params.model, currentModel: params.currentModel, apiProvider: params.settings.apiProvider
  })
  if (
    !explicitAction && !existing &&
    !greetingSeed &&
    resumeOrigin.owner?.kind === "native" &&
    (resumeForModel() || params.privateDraft)
  ) {
    const owner = resumeOrigin.owner, view = resumeOrigin.view
    const originalPreparationIsCurrent = () => params.originIsCurrent() && draftIsCurrent() && owner.validate_lease() &&
      controller.getCurrent().owner === owner && controller.getCurrent().view === view
    try {
      const { sendSavedRoleplay } = await import("./roleplay-resume-send")
      if (!originalPreparationIsCurrent()) throw new Error("stale_selection")
      if (privateHandle && (privateHandle.ownerHash !== chatDraftOwnerKey(owner.request_scope) ||
          privateHandle.ownerHash !== chatDraftOwnerKey(params.privateDraft!.requestScope)))
        throw createServicePromptScopeChangedError()
      const attempt = privateHandle ? await readChatCreationRecovery(privateHandle) : undefined
      if (!originalPreparationIsCurrent()) throw new Error("stale_selection")
      const saved = await sendSavedRoleplay({
        controller,
        signal,
        originIsCurrent: originalPreparationIsCurrent,
        sourceIsCurrent: () =>
          draftIsCurrent() && params.sourceIsCurrent?.() !== false,
        serverChatId: params.serverChatId,
        historyId: params.historyId,
        message: params.message,
        image: params.image,
        unsupportedContext: params.unsupportedContext,
        setMessages: params.setMessages
      }).catch(error => {
        if (error instanceof NativeHistoryBranchRefusal || error instanceof NativeHistoryContextRefusal || error instanceof NativeHistorySettingsReadError) throw error
        throw new NativeHistoryRoleplaySendError(error, () => !signal.aborted && originalPreparationIsCurrent() && draftIsCurrent())
      })
      if (saved && privateHandle && attempt?.state === "bound" &&
          attempt.chatId === owner.conversation_id && attempt.inputText === params.message)
        await markChatCreationSettled(privateHandle, owner.conversation_id, attempt.operationId)
      return
    } finally {
      params.releaseActivity()
    }
  }
  // Bypassing saved Roleplay changes which model receives the message. Pin
  // that choice through preparation even when this turn has no artwork offer.
  const routeIsCurrent = !explicitAction && !existing && !greetingSeed && isSavedRoleplayConversation(controller)
    ? captureVisualStreamPermission()
    : null
  if (routeIsCurrent) {
    const { view, bookmarkScope, owner } = resumeOrigin
    const current = () => routeIsCurrent() && params.originIsCurrent() && draftIsCurrent() &&
      owner?.kind === "native" && owner.validate_lease() &&
      controller.getCurrent().owner === owner && controller.getCurrent().view === view
    try {
      if (!view || !bookmarkScope || !current()) throw new Error("stale_selection")
      requireSettledRoleplay(await loadHistoryTurnRecoveries(bookmarkScope, view))
      if (!current()) throw new Error("stale_selection")
    } catch (error) {
      params.releaseActivity()
      throw new NativeHistoryRoleplaySendError(error, current)
    }
  }
  const settingsState = useStoreChatModelSettings.getState()
  const toolsState = useMcpToolsStore.getState()
  const capturedSettings = { ...params.settings }
  const initialOwner = controller.getCurrent().owner
  const sceneCapture = params.actorSceneSend || privateHandle ? null : captureActorSceneSend(controller, () => params.originIsCurrent() && draftIsCurrent())
  const actorSceneSend = params.actorSceneSend ?? await sceneCapture?.read()
  if (!actorSceneSend) throw new Error("actor_settings_unavailable")
  if (!actorSceneSend.isCurrent()) throw new Error("actor_settings_scope_changed")
  const configuration = {
    ...params,
    unsupportedContext: params.unsupportedContext || (!plainAction && !!params.selectedSystemPrompt),
    image: regenerate ? "" : params.image,
    settings: capturedSettings,
    temporary: params.temporary || params.historyId === "temp",
    clientToolCount: toolsState.tools.length,
    actorEnabled: actorSceneSend.scene.settings.isEnabled
  }
  let resolved: ReturnType<typeof validateNativeCharacterConfiguration | typeof validatePlainActionConfiguration>
  try {
    resolved = plainAction ? validatePlainActionConfiguration(configuration) : validateNativeCharacterConfiguration(configuration)
  } catch (error) {
    // A plain Retry refused by these settings checks gets plain-chat copy, not character copy.
    const refuse = (cause: unknown) => existing?.instructions && cause instanceof Error
      ? new PlainSavedQuestionRefusal(cause.message, { cause }) : cause
    if (plainAction || !(error instanceof Error) || error.message !== "native_history_explicit_model_provider_required") throw refuse(error)
    const model = parseProviderQualifiedModelSelection(params.model).modelId.replace(/^tldw:/, "").trim()
    if (!model || isAutoModelId(model)) throw refuse(error)
    const catalog = await tldwModels.getModels(true, { requireFresh: true })
    signal.throwIfAborted()
    if (!params.originIsCurrent() || !actorSceneSend.isCurrent() || !draftIsCurrent() ||
        useStoreChatModelSettings.getState() !== settingsState || useMcpToolsStore.getState() !== toolsState)
      throw new Error("stale_selection")
    const providers = new Set(catalog.filter(entry => entry.id === model).map(entry => {
      const binding = parseProviderQualifiedModelSelection(`${entry.provider}:${model}`)
      return binding.modelId === model ? binding.provider : undefined
    }))
    const provider = providers.size === 1 ? providers.values().next().value : undefined
    if (!provider) throw refuse(error)
    resolved = validateNativeCharacterConfiguration({ ...configuration, settings: { ...capturedSettings, apiProvider: provider } })
  }
  const { model, provider, settings } = resolved
  if (!params.originIsCurrent()) throw new Error("stale_selection")
  if (initialOwner?.kind === "local")
    throw new Error("native_history_requires_server_owner")
  if (initialOwner?.kind === "unavailable") throw new Error(initialOwner.code)
  const snapshot = await loadServicePromptSnapshot([], {
    signal,
    requestScope: actorSceneSend.requestScope
  })
  const freshChat = !params.serverChatId && !params.historyId
  let greetingCommitted = false
  const authValid = () => !snapshot.scopeInvalidatedSignal.aborted
  const snapshotOwnerKey = chatDraftOwnerKey(snapshot.requestScope)
  const scopeChanged = !authValid() || chatDraftOwnerKey(actorSceneSend.requestScope) !== snapshotOwnerKey ||
    (privateHandle && (privateHandle.ownerHash !== snapshotOwnerKey ||
      chatDraftOwnerKey(params.privateDraft!.requestScope) !== snapshotOwnerKey))
  if (scopeChanged || !actorSceneSend.isCurrent()) {
    snapshot.release()
    throw scopeChanged
      ? createServicePromptScopeChangedError()
      : new Error("actor_settings_scope_changed")
  }
  const leaseValid = () =>
    draftIsCurrent() && plainOwnerIsCurrent() && acceptDraftBind?.isCurrent() !== false && privateCurrent() &&
    (!privateHandle || params.originIsCurrent()) &&
    authValid() &&
    (!existing || existing.isCurrent()) &&
    !signal.aborted &&
    (!freshChat || greetingCommitted || !params.greetingIsCurrent || params.greetingIsCurrent()) &&
    useStoreChatModelSettings.getState() === settingsState &&
    useMcpToolsStore.getState() === toolsState
  const throwIfStoppedOrStale = (): never => {
    if (authValid() && signal.aborted && wasChatTurnStoppedByUser(signal)) signal.throwIfAborted()
    throw new Error("stale_selection")
  }
  let greetingResult: { content: string; matchesPreview: boolean } | undefined
  let releaseCreation: (() => void) | undefined
  try {
    if (!params.originIsCurrent() || !greetingCurrent() || !leaseValid())
      throwIfStoppedOrStale()
    let creationHandle: ChatDraftHandle | undefined
    let current = controller.getCurrent()
    let selectionCurrent = params.originIsCurrent
    let targetChatId = params.serverChatId
    if (!current.owner && current.status === "idle") {
      if (!params.originIsCurrent() || !greetingCurrent() || !leaseValid())
        throwIfStoppedOrStale()
      let chatId = params.serverChatId
      let createdCharacterId: string | number | undefined
      if (!chatId && !params.historyId) {
        if (!params.characterId)
          throw new Error("native_history_character_required")
        if (!sourceDraft || sourceDraft.kind !== "fresh") throw new Error("chat_creation_source_invalid")
        creationHandle = privateHandle ?? { address: sourceDraft, ownerHash: chatDraftOwnerKey(snapshot.requestScope) }
        const created = await createChatWithRecovery({
          retainUntilBinding: release => { releaseCreation = release },
          snapshot,
          handle: creationHandle,
          scope: creationScope,
          surface: params.surface,
          inputText: params.message,
          setup: {
            characterId: params.characterId,
            provider,
            model,
            temperature: settings.temperature,
            topP: settings.topP
          },
          isCurrent: () =>
            params.originIsCurrent() && greetingCurrent() && leaseValid(),
          create: (id) =>
            tldwClient.createChat(
              {
                id,
                character_id: params.characterId,
                provider,
                model,
                ...(settings.temperature != null
                  ? { temperature: settings.temperature }
                  : {}),
                ...(settings.topP != null ? { top_p: settings.topP } : {})
              },
              {
                scope: creationScope,
                signal: snapshot.scopeSignal,
                requestScope: snapshot.requestScope,
                ...(greetingSeed
                  ? {
                      seedFirstMessage: true,
                      greetingStrategy: greetingSeed.greetingStrategy,
                      ...(greetingSeed.greetingStrategy === "alternate_index"
                        ? { alternateIndex: greetingSeed.alternateIndex }
                        : {})
                    }
                  : {})
              }
            )
        })

        // A late creation ACK must never bind the newly opened view or account.
        if (!params.originIsCurrent() || !greetingCurrent() || !leaseValid())
          throw new Error("stale_selection")
        // The acknowledged conversation now owns its greeting, not draft settings.
        greetingCommitted = true
        chatId = created.id
        createdCharacterId = params.characterId
        if (!chatId) throw new Error("native_history_creation_unacknowledged")
      }
      if (greetingSeed) {
        const chat = await tldwClient.getChat(chatId!, { scope: creationScope, requestScope: snapshot.requestScope, signal: snapshot.scopeSignal })
        if (!params.originIsCurrent() || !greetingCurrent() || !leaseValid()) throw new Error("stale_selection")
        if (chat.id !== chatId || String(chat.character_id) !== String(params.characterId))
          throw new Error("owner_conversation_mismatch")
      }
      let receipt: HistoryLoadReceipt | undefined
      let adoptionIsCurrent: (() => boolean) | undefined
      let loadPhase: "preparing" | "accepted" | "rejected" = "preparing"
      const loading = controller.loadConversation(
        {
          historyId: params.historyId,
          serverChatId: chatId,
          scope: creationScope,
          ...(greetingSeed ? { qualifyCapture: (capture, owner) => {
            if (!greetingCurrent() || !leaseValid()) throw new Error("stale_selection")
            if (owner.kind !== "native" || owner.conversation_id !== chatId || !owner.validate_lease() ||
                chatDraftOwnerKey(owner.request_scope) !== chatDraftOwnerKey(snapshot.requestScope))
              throw new Error("owner_conversation_mismatch")
            if (capture.status !== "captured") throw new Error(capture.code)
            const row = capture.rows[0]
            const content = capture.selected_content[0]
            if (capture.snapshot.nodes.length !== 1 || capture.rows.length !== 1 || capture.selected_content.length !== 1 ||
                row.role !== "assistant" || !row.settled || row.parent_id !== null ||
                (row.conversation_id != null && row.conversation_id !== chatId) || content.id !== row.id ||
                content.revision !== row.revision || !content.message.trim() || content.images.length)
              throw new Error("native_history_greeting_not_stored")
            greetingResult = { content: content.message, matchesPreview: content.message === greetingSeed.rawText }
          } } : {}),
          // Preparation ends at the qualified bind; later settings or Stop
          // must not revoke the saved owner's independent account lease.
          isCurrent: () => acceptDraftBind?.isCurrent() !== false && privateCurrent() &&
            (loadPhase === "accepted" || (loadPhase === "preparing" && greetingCurrent() && leaseValid() &&
              (!privateHandle || params.originIsCurrent())))
        },
        null,
        (value) => {
          loadPhase = "rejected"
          const now = controller.getCurrent()
          if (!greetingCurrent() || !leaseValid() || (privateHandle && (!params.originIsCurrent() ||
              value.owner.kind !== "native" || chatDraftOwnerKey(value.owner.request_scope) !== privateHandle.ownerHash)) ||
            now.owner !== value.owner || now.view !== value.view ||
            (chatId && (value.owner.kind !== "native" || value.owner.conversation_id !== chatId))) return
          // The binding receipt validates the owner through this same guard.
          loadPhase = "preparing"
          if (acceptDraftBind && !acceptDraftBind(value)) {
            loadPhase = "rejected"
            return
          }
          receipt = value
          loadPhase = "accepted"
          adoptionIsCurrent = controller.fence()
          if (chatId) params.setServerChatId(chatId)
          if (createdCharacterId != null) params.onCreated?.(createdCharacterId)
        }
      )
      try {
        const loaded = await loading
        current = controller.getCurrent()
        if (
          !loaded ||
          !receipt ||
          current.owner !== receipt.owner ||
          current.view !== receipt.view ||
          !adoptionIsCurrent?.() ||
          !leaseValid()
        )
          throw new Error(
            loaded && !receipt && current.status !== "ready" && current.error &&
            params.originIsCurrent() && greetingCurrent() && leaseValid() &&
            current.owner?.kind === "native" && current.owner.validate_lease() &&
            (!chatId || current.owner.conversation_id === chatId) &&
            chatDraftOwnerKey(current.owner.request_scope) === chatDraftOwnerKey(snapshot.requestScope)
              ? current.error
              : "stale_selection"
          )
      } finally {
        // Inspect the failed load while its lease still belongs to this attempt.
        if (!receipt) loadPhase = "rejected"
      }
      if (
        chatId &&
        (receipt.owner.kind !== "native" ||
          receipt.owner.conversation_id !== chatId)
      )
        throw new Error("owner_conversation_mismatch")
      selectionCurrent = controller.fence()
      if (creationHandle && chatId) await markChatCreationBound(creationHandle, chatId)
      releaseCreation?.()
      if (!leaseValid() || !selectionCurrent() || controller.getCurrent().owner !== receipt.owner || controller.getCurrent().view !== receipt.view) throw new Error("stale_selection")
      if ((acceptDraftBind || privateHandle) && actorSceneSend.scene.target.address?.kind === "fresh") {
        const acceptedReceipt = receipt
        const bindingIsCurrent = () => (privateHandle ? privateCurrent() : acceptDraftBind!.isCurrent()) &&
          actorSceneSend.scene.target.account?.isCurrent() === true &&
          controller.getCurrent().owner === acceptedReceipt.owner &&
          controller.getCurrent().view?.owner_key === acceptedReceipt.view.owner_key &&
          controller.getCurrent().view?.conversation_id === acceptedReceipt.view.conversation_id
        const scenePreparationIsCurrent = () => bindingIsCurrent() && leaseValid() &&
          adoptionIsCurrent?.() === true && controller.getCurrent().view === acceptedReceipt.view
        let copied: boolean
        if (privateHandle) {
          const destination = captureBoundActorSceneTarget(actorSceneSend.scene.target, acceptedReceipt, bindingIsCurrent)
          copied = Boolean(destination && scenePreparationIsCurrent() &&
            (actorSceneSend.scene.originalRecord === null ||
              await copyActorSceneToBoundChat(actorSceneSend.scene, destination, scenePreparationIsCurrent)))
        } else copied = await bindActorSceneAfterLoad(actorSceneSend.scene, acceptedReceipt, bindingIsCurrent, scenePreparationIsCurrent)
        if (!copied || !scenePreparationIsCurrent()) throw new Error("actor_settings_bind_not_committed")
      }
      targetChatId = chatId
    }
    if (current.owner?.kind !== "native")
      throw new Error("native_history_requires_server_owner")
    if (!current.owner.validate_lease())
      throw createServicePromptScopeChangedError()
    if (
      current.status !== "ready" ||
      !current.view ||
      !current.bookmarkScope ||
      current.capture?.status !== "captured"
    )
      throw new Error(current.error || "history_selection_not_ready")
    await assertHistoryConversationTarget(current.owner, { historyId: params.historyId, serverChatId: targetChatId })
    if (!selectionCurrent() || !leaseValid() || controller.getCurrent().owner !== current.owner || controller.getCurrent().view !== current.view)
      throw new Error("stale_selection")
    if (greetingSeed) {
      if (!creationHandle || !greetingResult) throw new Error("native_history_greeting_not_stored")
      await markChatCreationSettled(creationHandle, current.owner.conversation_id)
      if (!selectionCurrent() || !leaseValid() || controller.getCurrent().owner !== current.owner || controller.getCurrent().view !== current.view)
        throw new Error("stale_selection")
      return greetingResult
    }
    const originOwner = current.owner
    const originalCapture = current.capture
    const originView = current.view
    const historyBranch = Boolean(explicitAction || controller.takeBranchIntent?.(originView))
    const historyEdit = editResend ? Object.freeze({ version: 1 as const, message_id: editResend.message_id, message_revision: editResend.message_revision }) : undefined
    const view = editResend
      ? nativeEditResendView(
          current.owner,
          originView,
          current.capture,
          editResend
        )
      : regenerate
        ? nativeRegenerateView(current.owner, originView, current.capture, regenerate)
        : structuredClone(originView)
    const scope = { ...current.bookmarkScope }
    const owner = {
      ...current.owner,
      scope: current.owner.scope ? { ...current.owner.scope } : undefined,
      owner_key: view.owner_key,
      request_scope: snapshot.requestScope,
      validate_lease: authValid
    }
    if (params.serverChatId && params.serverChatId !== owner.conversation_id)
      throw new Error("owner_conversation_mismatch")
    if (privateHandle && !creationHandle) {
      const attempt = await readChatCreationRecovery(privateHandle)
      if (attempt?.state === "bound" && attempt.chatId === owner.conversation_id && attempt.inputText === params.message)
        creationHandle = privateHandle
    }
    const sameView = () => {
      const now = controller.getCurrent().view
      return (
        authValid() && navigationIsCurrent() && params.sourceIsCurrent?.() !== false &&
        !!now &&
        now.owner_key === originView.owner_key &&
        now.conversation_id === originView.conversation_id &&
        now.view_session_id === originView.view_session_id &&
        now.selection_revision === originView.selection_revision
      )
    }
    const preparingIsCurrent = () =>
      (!routeIsCurrent || routeIsCurrent()) &&
      sameView() &&
      selectionCurrent() &&
      leaseValid() &&
      (!explicitAction ||
        (explicitAction.isCurrent() && explicitAction.isOriginCurrent())) &&
      controller.getCurrent().owner === originOwner &&
      controller.getCurrent().view === originView &&
      originOwner.validate_lease()
    const assertPreparingCurrent = () => {
      if (!preparingIsCurrent()) throwIfStoppedOrStale()
    }
    assertPreparingCurrent()
    if (
      !explicitAction && !existing &&
      (resumeForModel() ||
        privateHandle ||
        (creationHandle && owner.scope?.type !== "workspace"))
    ) {
      const { sendSavedRoleplay } = await import("./roleplay-resume-send")
      let saved: boolean
      try {
        saved = await sendSavedRoleplay({
          controller,
          signal: snapshot.scopeSignal,
          originIsCurrent: preparingIsCurrent,
          sourceIsCurrent: () =>
            authValid() && params.sourceIsCurrent?.() !== false && draftIsCurrent(),
          serverChatId: owner.conversation_id,
          message: params.message,
          image: params.image,
          unsupportedContext: params.unsupportedContext,
          setMessages: params.setMessages
        })
      } catch (error) {
        if (error instanceof NativeHistoryBranchRefusal || error instanceof NativeHistoryContextRefusal || error instanceof NativeHistorySettingsReadError) throw error
        throw new NativeHistoryRoleplaySendError(error, () => preparingIsCurrent() && draftIsCurrent())
      }
      if (saved && creationHandle)
        await markChatCreationSettled(creationHandle, owner.conversation_id)
      return
    }
    let savedSettings: Record<string, unknown>
    try {
      savedSettings = requireServerSettingsResponse(owner.conversation_id,
        await tldwClient.getChatSettings(owner.conversation_id, {
          scope: owner.scope, requestScope: owner.request_scope, signal: snapshot.scopeSignal
        }))
    } catch (cause) {
      throw new NativeHistorySettingsReadError(cause, preparingIsCurrent)
    }
    assertPreparingCurrent()
    const preferred = savedSettings.chatGenerationOverride
    const legacy = savedSettings.generationOverrides
    const overrides =
      preferred && typeof preferred === "object" && !Array.isArray(preferred)
        ? (preferred as Record<string, unknown>)
        : legacy && typeof legacy === "object" && !Array.isArray(legacy)
          ? (legacy as Record<string, unknown>)
          : null
    const usesSavedSampler = (field: "temperature" | "top_p") =>
      overrides?.enabled !== false && typeof overrides?.[field] === "number" && Number.isFinite(overrides[field])
    let inputVersion: number | undefined
    if (regenerate) {
      const input = originalCapture.rows.at(-2)!
      const content = originalCapture.selected_content.at(-2)!
      if (params.message !== content.message || params.image !== (content.images[0] ?? ""))
        throw new Error("message_changed")
      const row = await tldwClient.getMessage(input.id, {
        scope: owner.scope, requestScope: owner.request_scope, signal: snapshot.scopeSignal
      })
      assertPreparingCurrent()
      if (!row || row.id !== input.id || row.conversation_id !== owner.conversation_id || row.sender !== "user" ||
          row.parent_message_id !== input.parent_id || row.content !== content.message ||
          row.has_image !== Boolean(content.images.length) || !Number.isSafeInteger(row.version) ||
          row.version <= 0 || row.version >= Number.MAX_SAFE_INTEGER)
        throw new Error("message_changed")
      inputVersion = row.version
    }
    const capture = await captureHistorySnapshot(
      owner,
      view,
      "send",
      snapshot.scopeSignal,
      existing ? "tldw_history_server_existing_input_v1" : undefined
    )
    if (capture.status !== "captured") throw new Error(capture.code)
    assertPreparingCurrent()
    if (editResend) nativeEditResendView(owner, originView, capture, editResend, originalCapture)
    if (regenerate) {
      nativeRegenerateView(owner, originView, capture, regenerate)
      for (const id of [regenerate.input_message_id, regenerate.message_id]) {
        if (JSON.stringify(originalCapture.selected_content.find(row => row.id === id)) !==
            JSON.stringify(capture.selected_content.find(row => row.id === id)))
          throw new Error("message_changed")
      }
    }
    const userMessage = regenerate ? nativeRegenerationMessage(capture, regenerate, inputVersion!)
      : { role: "user" as const, content: params.message }
    if (existing) {
      const question = capture.rows.at(-1)
      const content = capture.selected_content.at(-1)
      if (!current.settingsQualified || view.cursor.kind !== "after_message" || view.cursor.message_id !== existing.id ||
          !question || question.role !== "user" || question.id !== existing.id || question.revision !== existing.revision ||
          !content || content.id !== existing.id || content.message !== params.message || content.images.length ||
          capture.snapshot.nodes.some(node => node.role === "assistant" && node.parent_id === existing.id))
        throw new Error("native_history_existing_input_changed")
    }
    // The review compares and shows the instructions as written; like an ordinary
    // send, they go out with their placeholders ({model}, {current_year}, ...) filled.
    const instructions = existing
      ? existingInputCurrentMessages(capture, existing).map(row => row.content)
      : plainAction ? (await loadHistoryRecoveryRetryContext({
          model: params.model, selectedSystemPrompt: params.selectedSystemPrompt ?? null,
          systemPrompt: settings.systemPrompt, systemPromptAppendix: params.systemPromptAppendix
        }, preparingIsCurrent)).systemPrompts : []
    const prompts = await Promise.all(instructions.map(content => systemPromptFormatter({ content })))
    assertPreparingCurrent()
    const savedReply = {
      regenerateFromMessageId: regenerate?.action === "continue" ? undefined : regenerate?.message_id,
      continueFromMessageId: regenerate?.action === "continue" ? regenerate.message_id : undefined
    }
    let request: ChatCompletionRequest
    if (plainAction) {
      const client = await pageAssistModel({
        model: params.model, apiProvider: provider, toolChoice: params.toolChoice,
        signal: snapshot.scopeSignal, requestScope: snapshot.requestScope,
        scope: owner.scope, saveToDb: true, conversationId: owner.conversation_id,
        refreshImageCapability: Array.isArray(userMessage.content) && userMessage.content.some((part) => part.type === "image_url")
      })
      assertPreparingCurrent()
      request = client.prepareNativeHistoryRequest([...prompts, new HumanMessage(userMessage.content)], savedReply)
      if (usesSavedSampler("temperature")) delete request.temperature
      if (usesSavedSampler("top_p")) delete request.top_p
    } else request = prepareChatCompletionRequest(
      [
        ...(settings.systemPrompt?.trim()
          ? [{ role: "system" as const, content: settings.systemPrompt }]
          : []),
        userMessage
      ],
      {
        model,
        apiProvider: provider,
        saveToDb: true,
        conversationId: owner.conversation_id,
        ...savedReply,
        temperature: usesSavedSampler("temperature") ? undefined : settings.temperature,
        maxTokens: settings.numPredict,
        topP: usesSavedSampler("top_p") ? undefined : settings.topP,
        frequencyPenalty: settings.frequencyPenalty,
        presencePenalty: settings.presencePenalty,
        reasoningEffort: settings.reasoningEffort as
          | "low"
          | "medium"
          | "high"
          | undefined,
        thinkingBudgetTokens: settings.llamaThinkingBudgetTokens,
        grammarMode: settings.llamaGrammarMode,
        grammarId: settings.llamaGrammarId,
        grammarInline: settings.llamaGrammarInline,
        grammarOverride: settings.llamaGrammarOverride,
        jsonMode: settings.jsonMode,
        slashCommandInjectionMode: settings.slashCommandInjectionMode
      }
    )
    if (existing) request.messages = prompts.map(prompt => ({ role: "system", content: String(prompt.content) }))
    const characterId = String(params.characterId ?? savedCharacterId ?? "")
    // A fork's local address identifies the attached host. The server resolves
    // its frozen character from owned history, without a live card override.
    const liveCard = /^[1-9][0-9]*$/.test(characterId)
    const emotes = liveCard || isSnapshotAddress(characterId, owner) ? createCharacterEmoteStream() : null
    if (liveCard) request.character_id = characterId
    const prepared = prepareHistoryContext(request, preparingIsCurrent)
    const selection = finalizeHistorySelection(
      owner,
      capture,
      prepared,
      explicitAction ? view : controller.getCurrent().view!
    )
    const operationId = crypto.randomUUID()
    const displayId = `native-draft-${operationId}`
    const createdAt = Date.now()
    const base = formatSelectedHistory(capture)
    let admission: HistoryAdmissionV1 | undefined
    let resultId: string | undefined
    let content = ""
    let apiReasoning = false
    let visualTurn: CharacterVisualTurn | undefined
    let eventIndex = 0
    let completed = false
    const publish = () => {
      if (emotes && (admission || existing)) {
        while (eventIndex < emotes.events.length) {
          visualTurn?.event(emotes.events[eventIndex], eventIndex)
          eventIndex++
        }
      }
      const liveVisualState = visualTurn?.liveState
      const moodLabel = liveVisualState === undefined ? emotes?.events.at(-1)?.state : undefined
      if (!explicitAction && sameView() && (admission || existing) && (content || moodLabel))
        params.setMessages([
          ...base.messages,
          ...(!existing && admission ? [{
            id: admission.input_message_id,
            isBot: false,
            name: "You",
            message: params.message,
            sources: [],
            createdAt
          }] : []),
          {
            id: displayId,
            isBot: true,
            name: "Assistant",
            message: content,
            ...(liveVisualState !== undefined ? { liveVisualState } : {}),
            ...(moodLabel && emotes ? {
              moodLabel,
              metadataExtra: { mood_label: moodLabel, emote_events: [...emotes.events] }
            } : {}),
            sources: [],
            createdAt
          }
        ])
    }
    let dispatched = false
    let streamStarted = false
    let followAttempted = false
    let resultFollowed = false
    const record = (
      state: HistoryTurnRecovery["state"]
    ): HistoryTurnRecovery => ({
      operation_id: operationId,
      ...(editResend ? { action: "edit_resend" as const }
        : regenerate ? { action: regenerate.action === "continue" ? "continue" as const : "regenerate" as const } : {}),
      persistence: "server",
      origin_view: view,
      owner_key: view.owner_key,
      conversation_id: view.conversation_id,
      selection_digest: selection.selection_digest,
      request_context_digest: selection.request_context_digest,
      created_at: createdAt,
      input_text: params.message,
      input_images: regenerate ? [...capture.selected_content.at(-2)!.images] : [],
      result_text: content,
      state,
      ...(existing ? {input_id: existing.id, existing_selection: selection} : {}),
      ...(admission
        ? {
            input_id: admission.input_message_id,
            admission: historyAdmissionReference(admission)
          }
        : {}),
      ...(resultId ? { assistant_id: resultId } : {})
    })
    const finishSettled = async () => {
      if (explicitAction) {
        // A saved result remains recoverable when newer editor input prevents following it.
        await saveHistoryTurnRecovery(scope, view, {
          ...record("generated_unsaved"),
          outcome: "complete",
          settled_message_id: resultId!
        })
        if (
          sameView() &&
          selectionCurrent() &&
          explicitAction.isOriginCurrent() &&
          explicitAction.isCurrent() &&
          !followAttempted
        ) {
          followAttempted = true
          resultFollowed =
            (await controller.followResult(
              originView,
              resultId!,
              () => navigationIsCurrent() && explicitAction.isCurrent()
            )) !== false
        }
        if (resultFollowed)
          await dismissHistoryTurnRecovery(
            scope,
            view,
            operationId,
            "completed"
          )
        else if (sameView() && explicitAction.isOriginCurrent())
          await controller.refreshRecovery()
      } else {
        await dismissHistoryTurnRecovery(scope, view, operationId, "completed")
        if (sameView() && !followAttempted) {
          followAttempted = true
          resultFollowed = (await controller.followResult(originView, resultId!, navigationIsCurrent)) !== false
        }
      }
      if (creationHandle) await markChatCreationSettled(creationHandle, owner.conversation_id)
    }
    try {
      assertPreparingCurrent()
      if (historyEdit) await requireNativeHistoryEditAdmission(owner, capture, "completion", {
        signal: snapshot.scopeSignal, validate_lease: preparingIsCurrent
      })
      if (
        !historyBranch &&
        (await nativeHistoryNeedsBranchChoice(owner, capture, "completion", {
          signal: snapshot.scopeSignal,
          validate_lease: preparingIsCurrent
        }))
      )
        throw new NativeHistoryBranchChoice(
          () =>
            sameView() &&
            selectionCurrent() &&
            privateCurrent() &&
            draftIsCurrent() &&
            originOwner.validate_lease()
        )

      await saveHistoryTurnRecovery(scope, view, record("dispatching"))
      assertPreparingCurrent()
      if (emotes && !explicitAction && !existing) {
        const ownerKey = chatDraftOwnerKey(owner.request_scope)
        const mayOffer = !historyBranch && params.surface === "playground" && provider === "openai" &&
          owner.scope?.type !== "workspace" && params.scope?.type !== "workspace"
        visualTurn = beginCharacterVisualTurn({
          ownerKey,
          conversationId: owner.conversation_id,
          characterId,
          attemptId: operationId,
          allowSharing: mayOffer ? states =>
            canShareVisualStates(ownerKey, owner.conversation_id, characterId, states, model) : undefined,
          watchSharing: subscribeVisualStatePermission,
          clearDraftState: () => params.setMessages(rows => {
            const draft = rows.at(-1)
            return draft?.id === displayId && draft.liveVisualState
              ? [...rows.slice(0, -1), { ...draft, liveVisualState: null }] : rows
          }),
          signal
        })
      }
      const permissionIsCurrent = routeIsCurrent ??
        (visualTurn?.offer ? captureVisualStreamPermission() : null)
      if (permissionIsCurrent && !permissionIsCurrent()) throw new Error("stale_selection")
      dispatched = true
      // The transport sets stream=true. Never give it the frozen provenance object.
      const payload = structuredClone(prepared.payload) as ChatCompletionRequest
      const wire = {
        ...payload,
        ...(capture.native_completion_v1?.reasoning_history_supported === true
          ? { metadata: { ...payload.metadata, tldw_retain_reasoning_history_v1: true } }
          : {}),
        ...(existing ? { tldw_history_server_existing_input_v1: structuredClone(selection) } : {
        tldw_history_selection_v1: structuredClone(selection),
        tldw_history_branch: historyBranch,
        ...(historyEdit ? { tldw_history_edit_v1: historyEdit } : {})
        })
      }
      for await (const chunk of tldwClient.streamChatCompletion(wire, {
        signal: snapshot.scopeSignal,
        requestScope: snapshot.requestScope,
        scope: owner.scope,
        ...(visualTurn?.offer ? { visualOffer: visualTurn.offer } : {}),
        // The transport awaits extension/config lookups before fetch or postMessage.
        onDispatch: () => {
          if (permissionIsCurrent && !permissionIsCurrent()) {
            dispatched = false
            throw new Error("stale_selection")
          }
        },
        streamIdleTimeoutMs: 60_000
      })) {
        streamStarted = true
        if (!authValid()) throw new Error("native_history_consumption_interrupted")
        signal.throwIfAborted()
        if (extractStreamTransportInterruption(chunk))
          throw new Error("native_history_stream_interrupted")
        if (chunk?.error)
          throw new Error("native_history_stream_interrupted", { cause: chunk.error })
        if (chunk?.tldw_history_admission_v1 !== undefined) {
          if (existing) throw new Error("unexpected_history_admission")
          const accepted = regenerate
            ? parseNativeRegenerationAdmission(owner, capture, inputVersion!, chunk.tldw_history_admission_v1)
            : parseNativeHistoryAdmission(owner, selection, chunk.tldw_history_admission_v1)
          if (
            admission &&
            JSON.stringify(admission) !== JSON.stringify(accepted)
          )
            throw new Error("invalid_history_admission")
          admission = accepted
          await saveHistoryTurnRecovery(scope, view, record("accepted_unsent"))
        }
        if (!resultId) visualTurn?.frame(chunk, !!admission)
        if (chunk?.tldw_message_id !== undefined) {
          if (
            (!admission && !existing) ||
            typeof chunk.tldw_message_id !== "string" ||
            !chunk.tldw_message_id.trim() ||
            chunk.tldw_conversation_id !== owner.conversation_id ||
            chunk.tldw_message_id === (existing?.id ?? admission?.input_message_id) ||
            (regenerate && originalCapture.snapshot.nodes.some(row => row.id === chunk.tldw_message_id)) ||
            (resultId && resultId !== chunk.tldw_message_id)
          )
            throw new Error("invalid_history_settlement")
          resultId = chunk.tldw_message_id
          if (chunk.success === true) completed = true
        }
        const accumulated = consumeStreamingChunk(
          { fullText: content, contentToSave: content, apiReasoning },
          chunk
        )
        if (chunk?.success === false) visualTurn?.cancel()
        content = emotes ? emotes.sanitizeChunk(accumulated).fullText : accumulated.fullText
        apiReasoning = accumulated.apiReasoning
        publish()
      }
      if (emotes) {
        const tail = emotes.flush({ fullText: content, contentToSave: content })
        content = tail.fullText
        if (tail.visibleText || tail.emoteEvents.length) publish()
      }
      if (existing && !resultId) signal.throwIfAborted()
      if ((!admission && !existing) || !resultId)
        throw new Error("native_history_persistence_unacknowledged")
      await finishSettled()
      // Following the result retires the original draft. Validate the new
      // selection and the original owner lease instead of the old draft fence.
      if (visualTurn && emotes && completed && resultFollowed && admission && authValid()) {
        settleCharacterVisualTurn(
          visualTurn, controller, originOwner, originView,
          admission.input_message_id, resultId, { streamed: emotes.events, savedText: content }
        )
      } else visualTurn?.cancel()
    } catch (error) {
      visualTurn?.cancel()
      if ((admission || existing) && resultId) {
        // A later disconnect cannot erase an already verified owner settlement.
        await finishSettled()
        return
      }
      if (
        (error instanceof NativeHistoryBranchChoice || dispatched) &&
        !streamStarted &&
        !admission &&
        !resultId &&
        content === "" &&
        (error instanceof NativeHistoryBranchChoice ||
          isSavedContextRefusal(error) ||
          (!historyBranch && isDefinitiveNativeBranchRejection(error, selection)) ||
          (historyEdit && isDefinitiveNativeEditRejection(error, selection, historyEdit)))
      ) {
        const acceptedOwner = current.owner
        const branchRefusal =
          !historyBranch &&
          (error instanceof NativeHistoryBranchChoice ||
            isDefinitiveNativeBranchRejection(error, selection))
        const Refusal = historyEdit && isDefinitiveNativeEditRejection(error, selection, historyEdit)
          ? NativeHistoryEditRefusal
          : branchRefusal ? NativeHistoryBranchRefusal : NativeHistoryContextRefusal
        const refusal =
          error instanceof NativeHistoryBranchChoice
            ? error
            : new Refusal(
                error,
                () =>
                  selectionCurrent() &&
                  privateCurrent() &&
                  draftIsCurrent() &&
                  sameView() &&
                  acceptedOwner.validate_lease()
              )
        try {
          // Composer retention is not an acknowledged write; keep the only durable input.
          await saveHistoryTurnRecovery(scope, view, record("refused"))
        } catch {
          // The earlier dispatch record remains recoverable if storage or its account retired.
          console.warn("Could not retain a native input that was not admitted.")
        }
        if (refusal.isCurrent()) {
          if (branchRefusal) controller.holdStaleSend?.(originView, draftIsCurrent)
          try {
            await controller.refreshRecovery()
          } catch {
            console.warn("Could not display retained native input.")
          }
        }
        throw refusal
      }

      if (regenerate && dispatched && !streamStarted && !admission && !resultId && content === "" &&
          isSavedReplyActionRefusal(error)) {
        // CM-01: the server refused before admitting or generating anything, so
        // there is nothing to recover; the reply's actions now say why.
        rememberSavedReplyRefusal(regenerate, error)
        await dismissHistoryTurnRecovery(scope, view, operationId)
        throw error
      }

      if (dispatched) {
        // Stop before any visible reply leaves the already saved input reviewable.
        const stoppedRetry = existing && !content.trim() && authValid() && signal.aborted && wasChatTurnStoppedByUser(signal) &&
          (error === signal.reason || isAbortLikeError(error))
        if (stoppedRetry) content = ""
        await saveHistoryTurnRecovery(
          scope,
          view,
          {
            ...record(
              content
                ? "generated_unsaved"
                : admission || existing
                  ? "accepted_unsent"
                  : "unknown"
            ),
            ...(stoppedRetry ? { stopped_before_reply: true as const } : {})
          }
        )
        if (sameView()) {
          // This error is display-only; the retained receipt owns any uncertain outcome.
          if (stoppedRetry) params.setMessages(base.messages)
          else if (!explicitAction)
            params.setMessages([
              ...base.messages,
              {
                id: displayId,
                isBot: true,
                name: "Assistant",
                sources: [],
                createdAt,
                message: buildCharacterChatAssistantErrorContent(
                  undefined,
                  error,
                  params.t
                )
              }
            ])
          await controller.refreshRecovery()
        }
        if (stoppedRetry) return
      } else await dismissHistoryTurnRecovery(scope, view, operationId)
      throw error
    }
  } finally {
    releaseCreation?.()
    snapshot.release()
    params.releaseActivity()
  }
}


/** Explicit recovery only loads actual owned rows; it never creates or submits retained input. */
export const reviewNativeChatCreation = async (params: {
  controller: HistorySelectionController
  handle: ChatDraftHandle
  expectedOperationId: string
  expectedClientChatId?: string
  isCurrent: () => boolean
  onAccepted: (chat: Awaited<ReturnType<typeof tldwClient.getChat>>) => void
  retainInput?: () => Promise<boolean>
  copyInput?: () => Promise<boolean>
  inputText?: string
}) => {
  const source = useStoreMessageOption.getState()
  const address = source.chatDraftAddress
  if (
    !address ||
    address.kind !== "fresh" ||
    chatDraftAddressKey(address) !== chatDraftAddressKey(params.handle.address)
  )
    return false
  const session = usePlaygroundSessionStore.getState()
  if (session.serverChatSelectionIntent) return false
  const sourceFence = params.controller.fence()
  const navigationCurrent = () =>
    useStoreMessageOption.getState().serverChatId === source.serverChatId &&
    usePlaygroundSessionStore.getState().serverChatSelectionIntent ===
      session.serverChatSelectionIntent &&
    usePlaygroundSessionStore.getState().restoreRevision ===
      session.restoreRevision &&
    usePlaygroundSessionStore.getState().sourceSelectionRevision ===
      session.sourceSelectionRevision
  let bind = captureChatDraftLoad("bind")
  if (params.retainInput && !(await params.retainInput())) return false
  if (
    !bind.isCurrent() ||
    !params.isCurrent() ||
    !sourceFence() ||
    !navigationCurrent()
  )
    return false
  const snapshot = await loadServicePromptSnapshot([])
  const authCurrent = () =>
    !snapshot.scopeSignal.aborted && !snapshot.scopeInvalidatedSignal.aborted
  const current = () =>
    bind.isCurrent() &&
    params.isCurrent() &&
    authCurrent() &&
    navigationCurrent()
  const preparing = () => sourceFence() && current()
  try {
    if (
      !preparing() ||
      chatDraftOwnerKey(snapshot.requestScope) !== params.handle.ownerHash ||
      params.handle.address.kind !== "fresh"
    )
      return false
    const attempt = await readChatCreationRecovery(params.handle)
    if (
      !attempt ||
      attempt.handle.address.kind !== "fresh" ||
      attempt.operationId !== params.expectedOperationId ||
      attempt.clientChatId !== params.expectedClientChatId ||
      !preparing()
    )
      return false
    const chatId =
      attempt.chatId ??
      (attempt.state === "unconfirmed" ? attempt.clientChatId : undefined)
    if (!chatId) return false
    const sameAttempt = async () => {
      const now = await readChatCreationRecovery(params.handle)
      return (
        now?.operationId === attempt.operationId &&
        now.clientChatId === attempt.clientChatId &&
        chatDraftAddressKey(now.handle.address) ===
          chatDraftAddressKey(attempt.handle.address) &&
        (now.chatId ??
          (now.state === "unconfirmed" ? now.clientChatId : undefined)) ===
          chatId
      )
    }
    if (
      attempt.state === "settled" ||
      (params.inputText !== undefined && params.inputText !== attempt.inputText)
    ) {
      // Different retained input is a separate draft, not this chat's original first-ID bind.
      if (!params.copyInput || !(await params.copyInput()) || !preparing())
        return false
      bind = captureChatDraftLoad("switch")
    }
    if (!(await sameAttempt()) || !preparing()) return false
    const scope = structuredClone(attempt.handle.address.scope)
    const chat = await tldwClient.getChat(chatId, {
      scope,
      requestScope: snapshot.requestScope,
      signal: snapshot.scopeSignal
    })
    if (
      !preparing() ||
      chat.id !== chatId ||
      !(await sameAttempt()) ||
      !preparing()
    )
      return false
    if (
      !(await acknowledgeChatCreation(attempt, chatId)) ||
      !(await sameAttempt()) ||
      !preparing()
    )
      return false
    let acceptedReceipt: HistoryLoadReceipt | undefined
    let phase: "preparing" | "accepted" | "rejected" = "preparing"
    const loaded = await params.controller.loadConversation(
      {
        serverChatId: chatId,
        scope,
        isCurrent: () =>
          bind.isCurrent() &&
          (phase === "accepted" || (phase === "preparing" && current()))
      },
      null,
      (receipt) => {
        phase = "rejected"
        const now = params.controller.getCurrent()
        if (
          !current() ||
          receipt.owner !== now.owner ||
          receipt.view !== now.view ||
          receipt.owner.kind !== "native" ||
          receipt.owner.conversation_id !== chatId ||
          chatDraftOwnerKey(receipt.owner.request_scope) !==
            params.handle.ownerHash
        )
          return
        phase = "preparing"
        if (!receipt.owner.validate_lease() || !bind(receipt)) {
          phase = "rejected"
          return
        }
        acceptedReceipt = receipt
        phase = "accepted"
        params.onAccepted(chat)
      }
    )
    if (!loaded || !acceptedReceipt || !bind.isCurrent()) return false
    const destination = params.controller.fence()
    await markChatCreationBound(attempt.handle, chatId, attempt.operationId)
    const now = params.controller.getCurrent()
    return (
      destination() &&
      bind.isCurrent() &&
      now.owner === acceptedReceipt.owner &&
      now.view === acceptedReceipt.view
    )
  } finally {
    snapshot.release()
  }
}
