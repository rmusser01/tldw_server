import type { NotePurgeResult, NotesEmptyTrashResult } from "@/services/notes-trash-types"
import { classifyBackendUnreachableError } from "@/services/backend-unreachable"
import type { DictationErrorClass } from "@/hooks/useDictationStrategy"
import { getStructuredApiErrorCode, isNotesProvenancePolicyUnavailable } from "@/services/tldw/api-error"
import { isRequestConfigScopeChangedError } from "@/services/tldw/request-scope-change"
import type { VoiceConversationRuntimeError } from "@/services/tldw/voice-conversation-types"
import { reportsScopeChange } from "@/utils/request-scope-copy"
import { formatErrorMessage } from "@/utils/format-error-message"

const MAX_ERROR_LENGTH = 220
type RequestErrorTranslator = (key: string, options: { defaultValue: string; count?: number; title?: string; saved?: number; total?: number }) => string

const requestRecoveryCopy = {
  signInAgain: "Sign in again or check your API key in Settings.",
  forbidden: "Your account does not have permission for this action.",
  tooLarge: "Try again with less content.",
  rateLimited: "Wait a moment and try again.",
  scopeChanged: "The active server or account changed. Reopen the page and try again.",
  connection: "Check the server connection and try again.",
  retry: "Try again.",
  browseQuickChatGuides: "Try again or switch to Browse Guides.",
  reattach: "Remove the file and attach it again.",
  checkCharacterFile: "Check that the file is a valid character card, or choose another file.",
  reviewCharacterImport: "Check the character list before importing again.",
  reloadCharacterList: "Reload the character list before trying again.",
  reviewSavedReplyNote: "Check Notes before trying again.",
  reviewSavedReplyFlashcard: "Check Flashcards and Notes before trying again.",
  reopenChatForSave: "Reopen this chat and try again.",
  reviewSyncCopies: "Check both copies before trying again.",
  reviewMacroRun: "Check the run details before trying again.",
  macroModelRecovery: "Check the model and provider before trying again.",
  macroTokenRecovery: "Try again with a shorter input.",
  macroSetupRecovery: "Check the steps in the macro before trying again.",
  macroMergeRecovery: "Review the individual branch results.",
  reviewChatSave: "Check your chat history before trying again.",
  reviewFollowUpResearch: "Check linked research runs before starting another.",
  reviewWorkspaces: "Check your workspaces before trying again.",
  reviewFleet: "Check the subagent or worktree status before trying again.",
  reviewTerminals: "Check the terminal list before trying again.",
  reviewUndo: "Check what was restored before trying again.",
  chatRestoreSyncUnavailable: "Chat restore is unavailable while synchronization is active on this server.",
  reviewChatRemoval: "Refresh Chat history and check Trash before trying again.",
  chatTrashSyncUnavailable: "This chat cannot be moved to Trash with its current synchronization settings.",
  chatTrashSyncNotApplied: "The server accepted the move to Trash. Chat history could not be updated. Refresh Chat history and Trash before trying again.",
  chatDeleteSyncUnavailable: "Permanent deletion is unavailable while chat synchronization is active on this server.",
  settingsReviewFailed: "Couldn't read the previous settings change.",
  settingsReviewChanged: "The previous change was updated elsewhere. Check the latest settings before reviewing it again.",
  settingsApplyFailed: "Couldn't confirm the chat changes.",
  settingsRefreshFailed: "Settings were applied, but the chat could not be refreshed.",
  settingsReload: "Reload this saved chat before changing its details.",
  settingsLocalMemory: "This server cannot change per-character memory here. Use a local chat for these edits.",
  settingsConflict: "This chat changed elsewhere. Cancel and reload before editing.",
  settingsUnconfirmed: "The server has not confirmed this change.",
  settingsRejected: "The server rejected the settings change. Check the settings before trying again.",
  settingsUnsupported: "The server has not confirmed this change. This chat cannot resend these settings. Review the saved setup or start a compatible chat.",
  settingsDeviceFailed: "Couldn't save the settings on this device. Check browser storage and review the saved settings before trying again.",
  settingsTooLarge: "These settings are too large. Shorten the text before trying again.",
  settingsDetailsFailed: "The server did not confirm the chat details. Reload before retrying.",
  reviewChatMetadata: "Refresh Chat history and check the saved chat before trying again.",
  checkSelectedSources: "Check that the selected sources are ready, then try again.",
  reviewShareLinks: "Refresh the share links and check what changed before trying again.",
  reviewPersonalContext: "Check Personal Context before trying again.",
  reviewContextSelection: "Check the selected options before trying again.",
  reviewBranch: "Check History before creating another branch.",
  unsupportedComparisonBranch: "This server does not support branching from compared answers.",
  reviewChatFolderCreate: "Check the folder list before trying again.",
  checkChatAvailability: "Check whether the chat is still in History.",
  checkDeviceHistory: "Check device history and try again.",
  reviewChatFolderChanges: "Check the selected chats' folders before trying again.",
  reviewChatTagChanges: "Check the tags on the selected chats before trying again.",
  reviewWikilinks: "Check the renamed note and its links before trying again.",
  wikilinksAlreadyResolve: "The note still has this title, so links to it already resolve.",
  chooseUniqueNoteTitle: "Another note has the same title. Choose a unique title and try again.",
  chooseLinkableNoteTitle: "Choose a title that can be used in a link and try again.",
  checkRenamedNote: "Reload Notes and check whether the renamed note is still available.",
  checkNoteAvailability: "Reload Notes and check whether this note is still available.",
  draftSourceHistoryUnavailable: "Source history is unavailable. Try again when the server supports it.",
  noteSaveScopeChanged: "The active server or account changed. Copy your edits before reopening Notes.",
  reviewNoteContent: "Check the title and content before trying again.",
  noteContentInvalid: "Content is invalid. Check the note and try again.",
  noteContentRejected: "Note content was rejected. Check the note and try again.",
  reviewNoteTasks: "Check Tasks and the note before trying again.",
  noteTaskChanged: "The task changed. Refresh Tasks and check the note before trying again.",
  reviewTrashMoves: "Check Notes and Trash before trying again.",
  reviewNoteTags: "Refresh Notes and check the tags before trying again.",
  reviewNotesTrash: "Refresh Trash and check which notes remain before trying again.",
  reloadNoteCollections: "Reload Collections before trying again.",
  reviewNoteCollectionChange: "Reload Collections and check what changed before trying again.",
  chooseSmallerNoteAttachment: "Choose a smaller file.",
  chooseNoteAttachment: "Check the file or choose a different one.",
  reviewNoteAttachments: "Check Active and Deleted before trying again.",
  reviewNoteAttachmentUpload: "Use Insert uploaded attachment to check before uploading again.",
  allowMicrophone: "Allow microphone access in your browser, then try again.",
  chooseMicrophone: "Connect a microphone or choose another input, then try again.",
  checkMicrophone: "Check the microphone in your device settings, then try again.",
  checkVoiceSpeech: "Check your speech model and voice in Settings, then try again.",
  chooseAnotherChatModel: "Choose another chat model and try again.",
  checkVoiceProviderCredentials: "Check the credentials for your chat provider in Settings.",
  checkAudioLimits: "Check the audio limits for your account before trying again.",
  checkDictationModel: "Check the transcription model in Settings, then try again.",
  checkDictationAvailability: "Check that your server supports dictation.",
  checkDictationNetwork: "Check your network connection and try dictation again.",
  retryDictationSpeech: "Speak into the microphone and try again.",
  allowClipPlayback: "Allow audio playback in your browser, then try again.",
  downloadClipForPlayback: "Download it and open it in another audio player.",
  chooseSpeechFormat: "Try another speech provider or choose MP3 or WAV in Settings.",
  checkReadAloudSetup: "Check the speech provider, its credentials, and the voice in Settings."
}

type RequestRecovery = keyof typeof requestRecoveryCopy

const requestRecoveryByStatus: Partial<Record<number, RequestRecovery>> = {
  401: "signInAgain",
  403: "forbidden",
  413: "tooLarge",
  429: "rateLimited"
}

export const getRequestRecovery = (
  error: unknown,
  defaultRecovery: RequestRecovery = "retry",
  connectionRecovery: RequestRecovery = "connection"
): RequestRecovery => {
  const failure = classifyBackendUnreachableError(error)
  const connectionIssue = failure.kind === "backend_unreachable" &&
    failure.subtype !== "timeout" && failure.subtype !== "server_error"
  return reportsScopeChange(error)
    ? "scopeChanged"
    : requestRecoveryByStatus[failure.status ?? 0] ??
      (connectionIssue ? connectionRecovery : defaultRecovery)
}

export const translateRequestRecovery = (recovery: RequestRecovery, translate: RequestErrorTranslator): string =>
  translate(`common:requestError.${recovery}`, {
    defaultValue: requestRecoveryCopy[recovery]
  })

/** Combine an action summary with a recovery hint from the shared request classification. */
export const formatServerRequestErrorToast = (
  error: unknown,
  summary: string,
  translate: RequestErrorTranslator,
  defaultRecovery: RequestRecovery = "retry",
  options?: { connectionRecovery?: RequestRecovery }
): string => `${summary} ${translateRequestRecovery(getRequestRecovery(error, defaultRecovery, options?.connectionRecovery), translate)}`

export function describeConversationSettingsFailure(
  error: unknown,
  stage: "review" | "apply" | "refresh",
  translate: RequestErrorTranslator
): string {
  const copy = (key: RequestRecovery) => translateRequestRecovery(key, translate)
  if (stage === "refresh") return formatServerRequestErrorToast(error, copy("settingsRefreshFailed"), translate)
  const code = getStructuredApiErrorCode(error) ?? (error instanceof Error ? error.message : error)
  if (stage === "review") {
    return code === "chat_settings_recovery_changed" ? copy("settingsReviewChanged")
      : formatServerRequestErrorToast(error, copy("settingsReviewFailed"), translate)
  }

  switch (code) {
    case "chat_settings_owner_unavailable":
    case "chat_settings_reload_required": return copy("settingsReload")
    case "chat_settings_local_memory": return copy("settingsLocalMemory")
    case "chat_settings_details_unconfirmed": return copy("settingsDetailsFailed")
    case "chat_settings_pending_changed":
    case "chat_settings_changed_after_acknowledgement":
    case "chat_settings_recovery_changed": return copy("settingsConflict")
    case "chat_settings_recovery_requires_compatible_path": return copy("settingsUnsupported")
    case "chat_settings_device_save_unavailable":
    case "chat_settings_device_save_failed": return copy("settingsDeviceFailed")
    case "chat_settings_size_exceeded": return copy("settingsTooLarge")
    case "chat_settings_server_rejected":
    case "chat_settings_server_unconfirmed": {
      const summary = copy(code === "chat_settings_server_rejected" ? "settingsRejected" : "settingsUnconfirmed")
      const recovery = getRequestRecovery(error instanceof Error ? error.cause ?? error : error)
      return recovery === "retry" ? summary : summary + " " + copy(recovery)
    }
    default: return formatServerRequestErrorToast(error, copy("settingsApplyFailed"), translate)
  }
}

export const describeChatBranchFailure = (
  failures: readonly { state: string; code: unknown }[],
  translate: RequestErrorTranslator
) => {
  const uncertain = failures.some(({ state }) => state === "unknown" || state === "partial")
  const message = uncertain
    ? translate("common:requestError.branchUnconfirmed", { defaultValue: "Could not confirm the new branch" })
    : translate("common:requestError.branchFailed", { defaultValue: "Could not create a branch" })
  let recovery: RequestRecovery = "reopenChatForSave"
  if (failures.some(({ code }) => reportsScopeChange(code))) recovery = "scopeChanged"
  else if (uncertain) recovery = "reviewBranch"
  else if (failures.every(({ code }) => code === "native_comparison_fork_unsupported")) {
    recovery = "unsupportedComparisonBranch"
  } else if (failures.length === 1) {
    recovery = getRequestRecovery(failures[0].code, recovery)
  }
  return { message, description: translateRequestRecovery(recovery, translate) }
}

export const describeServerBranchFailure = (
  stage: "source" | "create" | "copy",
  error: unknown,
  translate: RequestErrorTranslator
) => {
  // A lost create response or a failed copy can leave a branch in History.
  const { status } = classifyBackendUnreachableError(error)
  const rejected = status != null && status >= 400 && status < 500 && status !== 408
  const state = stage === "copy" ? "partial" : stage === "create" && !rejected ? "unknown" : "rejected"
  return describeChatBranchFailure([{ state, code: error }], translate)
}

const personalContextSummaries = {
  personalContextLoadFailed: "Could not load all Personal Context details.",
  personalContextSettingUnconfirmed: "Could not confirm the Personal Context setting.",
  personalContextReviewUnconfirmed: "Could not confirm the proposal review."
}

export type PersonalContextFailure = {
  action: keyof typeof personalContextSummaries
  errors: unknown[]
}

export function describePersonalContextFailure(
  { action, errors }: PersonalContextFailure,
  translate: RequestErrorTranslator
): string {
  const summary = translate(`common:requestError.${action}`, {
    defaultValue: personalContextSummaries[action]
  })
  const error = errors.find(reportsScopeChange) ?? errors[0]
  if (action === "personalContextLoadFailed") return formatServerRequestErrorToast(error, summary, translate)
  return formatServerRequestErrorToast(error, summary, translate, "reviewPersonalContext", {
    connectionRecovery: "reviewPersonalContext"
  })
}

/** Knowledge can return warnings alongside usable sources, or reject the request. */
export const describeKnowledgeRequestError = (
  error: unknown,
  translate: RequestErrorTranslator,
  kind: "search" | "partial" | "answer" | "files"
): string => {
  const errors = Array.isArray(error) ? error : [error]
  const scopeChanged = errors.some(reportsScopeChange)
  const recovery = scopeChanged
    ? "scopeChanged"
    : getRequestRecovery(error)
  if (kind === "answer" && recovery === "retry") {
    return translate("sidepanel:qaSearch.generateAnswerFailed", {
      defaultValue: "Couldn't generate an answer. Try again, or check the model in Settings."
    })
  }
  const [key, defaultValue] = {
    answer: ["sidepanel:qaSearch.answerFailed", "Couldn't generate an answer."],
    partial: ["sidepanel:qaSearch.partialResults", "Some search results may be missing."],
    search: ["sidepanel:qaSearch.searchFailed", "Could not search Knowledge."],
    files: ["sidepanel:fileSearch.searchFailed", "Could not search files."]
  }[kind]
  const summary = translate(key, { defaultValue })
  return `${summary} ${translateRequestRecovery(recovery, translate)}`
}

export type CommandPaletteSearchFailure = { providerId: string; error: unknown }

export const describeCommandPaletteSearchFailures = (
  failures: readonly CommandPaletteSearchFailure[],
  translate: RequestErrorTranslator
): string => {
  const providersByRecovery = new Map<RequestRecovery, Set<string>>()
  for (const { providerId, error } of failures) {
    const recovery = getRequestRecovery(error)
    const providers = providersByRecovery.get(recovery) ?? new Set()
    providers.add(providerId)
    providersByRecovery.set(recovery, providers)
  }

  return Array.from(providersByRecovery, ([recovery, providers]) => {
    let summary: string
    if (providers.size === 2 && providers.has("chats") && providers.has("notes")) {
      summary = translate("common:commandPalette.contentSearchFailed", { defaultValue: "Chats and notes could not be searched." })
    } else if (providers.size === 1 && providers.has("chats")) {
      summary = translate("common:commandPalette.chatSearchFailed", { defaultValue: "Could not search chats." })
    } else if (providers.size === 1 && providers.has("notes")) {
      summary = translate("common:commandPalette.noteSearchFailed", { defaultValue: "Could not search notes." })
    } else {
      summary = translate("common:commandPalette.someContentSearchFailed", { defaultValue: "Some content could not be searched." })
    }
    return `${summary} ${translateRequestRecovery(recovery, translate)}`
  }).join(" ")
}

/** A user-facing outcome assembled from an undo attempt's results. */
export class UndoOutcomeError extends Error {
  constructor(description: string, readonly partiallyRestored = false) {
    super(description)
    this.name = "UndoOutcomeError"
  }
}

export const describeUndoRequestError = (
  error: unknown,
  translate: RequestErrorTranslator,
  summary = translate("common:requestError.undoUnconfirmed", { defaultValue: "Could not confirm the undo." })
): string => formatServerRequestErrorToast(error, summary, translate, "reviewUndo", { connectionRecovery: "reviewUndo" })

const chatHistoryRecoveryByCode = new Map<string, RequestRecovery>([
  ["sync_v2_chat_restore_not_supported", "chatRestoreSyncUnavailable"],
  ["sync_v2_chat_hard_delete_not_supported", "chatDeleteSyncUnavailable"],
  ["sync_server_frontend_client_private_disabled", "chatTrashSyncUnavailable"],
  ["sync_server_origin_materialization_failed", "chatTrashSyncNotApplied"]
])
const chatHistorySyncRecoveries = new Set(chatHistoryRecoveryByCode.values())

const getChatHistoryRecovery = (
  error: unknown,
  fallback: "reviewUndo" | "reviewChatRemoval"
): RequestRecovery | "chatVersionChanged" => {
  if (reportsScopeChange(error)) return "scopeChanged"
  const code = getStructuredApiErrorCode(error)
  const syncRecovery = code && chatHistoryRecoveryByCode.get(code)
  if (syncRecovery) return syncRecovery
  const { status } = classifyBackendUnreachableError(error)
  if (status === 409 && code !== "sync_server_origin_idempotency_conflict") return "chatVersionChanged"
  return getRequestRecovery(error, fallback, fallback)
}

const describeChatHistoryRequestErrors = (
  errors: readonly unknown[],
  translate: RequestErrorTranslator,
  summary: string,
  fallback: "reviewUndo" | "reviewChatRemoval"
): string => {
  const [first, ...others] = errors
  const firstRecovery = getChatHistoryRecovery(first, fallback)
  const recovery = others.every((error) => getChatHistoryRecovery(error, fallback) === firstRecovery)
    ? firstRecovery
    : fallback
  if (recovery === "chatVersionChanged") {
    return translate("common:chatChangedRetryFailed", {
      defaultValue: "This chat changed on the server. Refresh and try again."
    })
  }
  const guidance = translateRequestRecovery(recovery, translate)
  return chatHistorySyncRecoveries.has(recovery) ? guidance : `${summary} ${guidance}`
}

export const describeChatRestoreRequestErrors = (
  errors: readonly unknown[],
  translate: RequestErrorTranslator,
  { title, undo = false }: { title?: string; undo?: boolean } = {}
): string => {
  const name = title?.trim()
  const summary = name ? translate("common:chatSidebar.undoNamedUnconfirmed", {
    defaultValue: 'Could not confirm the restore of "{{title}}".',
    title: name
  }) : undo
    ? translate("common:requestError.undoUnconfirmed", { defaultValue: "Could not confirm the undo." })
    : translate("common:requestError.chatRestoreUnconfirmed", { defaultValue: "Could not confirm the chat restore." })
  return describeChatHistoryRequestErrors(errors, translate, summary, "reviewUndo")
}

export const describeChatDeleteRequestErrors = (
  errors: readonly unknown[],
  translate: RequestErrorTranslator,
  { title, permanent = false }: { title?: string; permanent?: boolean } = {}
): string => {
  const name = title?.trim()
  const summary = permanent
    ? (name ? translate("common:requestError.chatNamedDeleteUnconfirmed", {
      defaultValue: 'Could not confirm whether "{{title}}" was permanently deleted.',
      title: name
    }) : translate("common:requestError.chatDeleteUnconfirmed", { defaultValue: "Could not confirm permanent deletion." }))
    : (name ? translate("common:requestError.chatNamedTrashUnconfirmed", {
      defaultValue: 'Could not confirm whether "{{title}}" moved to Trash.',
      title: name
    }) : translate("common:requestError.chatTrashUnconfirmed", { defaultValue: "Could not confirm the move to Trash." }))
  return describeChatHistoryRequestErrors(errors, translate, summary, "reviewChatRemoval")
}

export const describeChatMetadataRequestError = (
  error: unknown,
  translate: RequestErrorTranslator,
  field: "title" | "topic" | "status"
): string => {
  if (!reportsScopeChange(error)) {
    const code = getStructuredApiErrorCode(error)
    if (code === "sync_server_frontend_client_private_disabled") {
      return translate("common:requestError.chatMetadataSyncUnavailable", {
        defaultValue: "This chat cannot be edited with its current synchronization settings."
      })
    }
    if (code === "sync_server_origin_materialization_failed") {
      const summary = translate("common:requestError.chatMetadataSyncNotApplied", {
        defaultValue: "The server accepted the chat change. Chat history could not be updated."
      })
      return `${summary} ${translateRequestRecovery("reviewChatMetadata", translate)}`
    }
    if (classifyBackendUnreachableError(error).status === 409 && code !== "sync_server_origin_idempotency_conflict") {
      return translate("common:chatChangedRetryFailed", {
        defaultValue: "This chat changed on the server. Refresh and try again."
      })
    }
  }
  const summary = field === "title"
    ? translate("common:requestError.chatTitleChangeUnconfirmed", { defaultValue: "Could not confirm the chat title change." })
    : field === "topic"
      ? translate("common:requestError.chatTopicChangeUnconfirmed", { defaultValue: "Could not confirm the chat topic change." })
      : translate("common:requestError.chatStatusChangeUnconfirmed", { defaultValue: "Could not confirm the chat status change." })
  return formatServerRequestErrorToast(error, summary, translate, "reviewChatMetadata", { connectionRecovery: "reviewChatMetadata" })
}

export const describeChatTitleRequestError = (error: unknown, translate: RequestErrorTranslator, isServerChat: boolean): string =>
  isServerChat
    ? describeChatMetadataRequestError(error, translate, "title")
    : translate("common:requestError.localChatTitleChangeUnconfirmed", {
      defaultValue: "Could not confirm the title on this device. Reopen the chat and try again."
    })

export const describeChatTitleDeviceCopyFailure = (translate: RequestErrorTranslator): string =>
  translate("common:requestError.chatTitleDeviceCopyFailed", {
    defaultValue: "Chat title saved. The copy on this device could not be updated."
  })

export const describeChatShareLinkRequestError = (
  error: unknown,
  translate: RequestErrorTranslator,
  action: "list" | "create" | "revoke"
): string => {
  if (action === "list") {
    return formatServerRequestErrorToast(error, translate("common:requestError.shareLinksLoadFailed", {
      defaultValue: "Could not load share links."
    }), translate)
  }
  const summary = action === "create"
    ? translate("common:requestError.chatShareCreateUnconfirmed", { defaultValue: "Could not confirm that a share link was created." })
    : translate("common:requestError.chatShareRevokeUnconfirmed", { defaultValue: "Could not confirm that the share link was revoked." })
  return formatServerRequestErrorToast(error, summary, translate, "reviewShareLinks", { connectionRecovery: "reviewShareLinks" })
}

export const describeChatExportRequestError = (error: unknown, translate: RequestErrorTranslator): string => {
  const { status } = classifyBackendUnreachableError(error)
  return formatServerRequestErrorToast(error, translate("common:requestError.chatExportFailed", {
    defaultValue: "Could not export this chat."
  }), translate, status === 404 || status === 410 ? "checkChatAvailability" : "retry")
}

const chatLoadRecoveryByCode = new Map<string, RequestRecovery>([
  ["service_prompt_scope_unresolved", "signInAgain"],
  ["server_chat_access_denied", "forbidden"],
  ["server_chat_not_found", "checkChatAvailability"],
  ["server_chat_scope_mismatch", "checkChatAvailability"],
  ["owner_conversation_mismatch", "checkChatAvailability"]
])

/** Keep a safe recovery key in state so the view can translate it at render time. */
export const getChatHistoryLoadRecovery = (
  error: unknown,
  source: "server" | "device"
): RequestRecovery => {
  const code = typeof error === "string" ? error : getStructuredApiErrorCode(error)
  const knownRecovery = code ? chatLoadRecoveryByCode.get(code) : undefined
  const { status } = classifyBackendUnreachableError(error)
  return knownRecovery ?? getRequestRecovery(error, source === "device"
    ? "checkDeviceHistory"
    : status === 404 || status === 410 ? "checkChatAvailability" : "reopenChatForSave")
}

/** Share the same plain recovery wherever a saved chat fails to load. */
export const describeChatHistoryLoadError = (
  error: unknown,
  translate: RequestErrorTranslator,
  source: "server" | "device" = "server"
): { message: string; description: string } => {
  const recovery = getChatHistoryLoadRecovery(error, source)
  return {
    message: source === "device"
      ? translate("common:requestError.deviceChatLoadFailed", { defaultValue: "Could not open this chat on this device." })
      : translate("playground:serverChatLoadFailure.title", { defaultValue: "Could not load this chat." }),
    description: translateRequestRecovery(recovery, translate)
  }
}

export const describeChatFolderOpenRequestError = (error: unknown, translate: RequestErrorTranslator): string => {
  const { status } = classifyBackendUnreachableError(error)
  return formatServerRequestErrorToast(error, translate("common:requestError.chatFolderOpenFailed", {
    defaultValue: "Could not open this chat."
  }), translate, status === 404 || status === 410 ? "checkChatAvailability" : "retry")
}

export const describeChatFolderCreateRequestError = (error: unknown, translate: RequestErrorTranslator) => {
  const recovery = getRequestRecovery(error, "reviewChatFolderCreate", "reviewChatFolderCreate")
  const summary = translate("common:requestError.chatFolderCreateUnconfirmed", {
    defaultValue: "Could not confirm that the folder was created."
  })
  return { copy: `${summary} ${translateRequestRecovery(recovery, translate)}`, checkList: recovery === "reviewChatFolderCreate" }
}

export const describeChatOrganizationLoadError = (
  error: unknown,
  translate: RequestErrorTranslator,
  target: "folders" | "tags"
): string => {
  const summary = target === "folders"
    ? translate("common:requestError.chatFoldersLoadFailed", { defaultValue: "Could not load folders." })
    : translate("common:requestError.chatTagsLoadFailed", { defaultValue: "Could not load tags." })
  return formatServerRequestErrorToast(error, summary, translate)
}

export const describeChatOrganizationRequestErrors = (
  errors: readonly unknown[],
  translate: RequestErrorTranslator,
  kind: "folders" | "tags",
  { saved, total }: { saved: number; total: number }
) => {
  const check = kind === "folders" ? "reviewChatFolderChanges" : "reviewChatTagChanges"
  const recoveries = errors
    .flatMap((error) => error instanceof AggregateError ? error.errors as unknown[] : [error])
    .map((error) => getRequestRecovery(error, check, check))
  const [first, ...remaining] = recoveries
  const guidance = recoveries.includes("scopeChanged") ? "scopeChanged"
    : first && remaining.every((recovery) => recovery === first) ? first : check
  const summary = kind === "folders"
    ? saved > 0
      ? translate("common:requestError.chatFolderChangesPartial", { defaultValue: "Saved {{saved}} of {{total}} folder changes.", saved, total })
      : translate("common:requestError.chatFolderChangesUnconfirmed", { defaultValue: "Could not confirm the folder changes." })
    : saved > 0
      ? translate("common:requestError.chatTagChangesPartial", { defaultValue: "Applied {{saved}} of {{total}} tag changes.", saved, total })
      : translate("common:requestError.chatTagChangesUnconfirmed", { defaultValue: "Could not confirm the tag updates." })
  return { copy: `${summary} ${translateRequestRecovery(guidance, translate)}`, checkList: guidance === check }
}

export const getOrganizationRequestFailures = (results: readonly PromiseSettledResult<boolean | object | null>[]): unknown[] =>
  results.flatMap((result) => result.status === "rejected" ? [result.reason] : result.value ? [] : [undefined])

// Older servers send these fixed wikilink refusals as plain HTTP details.
const wikilinkRecoveryByDetail = new Map<string, RequestRecovery>([
  ["The note still has this title, so links to it already resolve.", "wikilinksAlreadyResolve"],
  ["Another note has the same title, so a link to this title would open that note.", "chooseUniqueNoteTitle"],
  ["The note's title cannot be written as a wikilink.", "chooseLinkableNoteTitle"],
  ["Note not found", "checkRenamedNote"]
])

export const describeWikilinkRewriteError = (error: unknown, summary: string, translate: RequestErrorTranslator): string => {
  const details = typeof error === "object" && error !== null && "details" in error ? error.details : undefined
  const recovery = wikilinkRecoveryByDetail.get(normalizeRawError(details)) ??
    wikilinkRecoveryByDetail.get(normalizeRawError(error)) ?? "reviewWikilinks"
  return formatServerRequestErrorToast(error, summary, translate, recovery, { connectionRecovery: "reviewWikilinks" })
}

// Draft queues survive browser restarts. Store a recovery key, never a server
// message, and translate it in the current language when the draft is opened.
const draftRecoveries = [
  "noteSaveScopeChanged", "signInAgain", "forbidden", "tooLarge", "rateLimited",
  "checkNoteAvailability", "reviewNoteContent", "draftSourceHistoryUnavailable", "connection"
] as const satisfies readonly RequestRecovery[]

export const normalizeDraftRecovery = (value: unknown) =>
  draftRecoveries.find(key => key === value) ?? null

export const getDraftSyncRecovery = (error: unknown) => {
  const recovery = getRequestRecovery(error, "connection")
  if (recovery === "scopeChanged") return "noteSaveScopeChanged"
  if (isNotesProvenancePolicyUnavailable(error)) return "draftSourceHistoryUnavailable"
  const { status } = classifyBackendUnreachableError(error)
  if (status === 400 || status === 422) return "reviewNoteContent"
  if (status === 404 || status === 410) return "checkNoteAvailability"
  return recovery
}

export const describeDraftSyncFailure = (key: unknown, translate: RequestErrorTranslator): string => {
  const summary = translate("common:requestError.draftSyncUnconfirmed", {
    defaultValue: "Could not confirm that this draft synced. Your edits are still on this device."
  })
  return [summary, translateRequestRecovery(normalizeDraftRecovery(key) ?? "connection", translate)].join(" ")
}

/** Only known validation details are suitable for the editor's live alert. */
export const describeNoteSaveRejection = (
  failure: { status: number | null; message: string },
  translate: RequestErrorTranslator
): string => {
  if (failure.message === "request_config_scope_changed") return translateRequestRecovery("noteSaveScopeChanged", translate)
  if (failure.status === 413) return translateRequestRecovery("tooLarge", translate)
  switch (failure.message) {
    case "Content is invalid": return translateRequestRecovery("noteContentInvalid", translate)
    case "Note content was rejected": return translateRequestRecovery("noteContentRejected", translate)
    default: return translateRequestRecovery("reviewNoteContent", translate)
  }
}

const taskWriteSummaries = {
  taskCreateUnconfirmed: "Could not confirm the task was created.",
  taskStatusUnconfirmed: "Could not confirm the task status.",
  taskUpdateUnconfirmed: "Could not confirm the task update.",
  taskDeleteUnconfirmed: "Could not confirm the task was deleted.",
  taskRelinkUnconfirmed: "Could not confirm the task was linked again.",
  taskRecheckUnconfirmed: "Could not confirm the results of the task check.",
  taskChoiceUnconfirmed: "Could not confirm that your choice was applied."
} as const

export const describeNoteTaskWriteError = (
  error: unknown,
  action: keyof typeof taskWriteSummaries,
  translate: RequestErrorTranslator
): string => {
  const summary = translate(`option:notesSearch.requestErrors.${action}`, { defaultValue: taskWriteSummaries[action] })
  const { status } = classifyBackendUnreachableError(error)
  const recovery = status === 409 ? "noteTaskChanged" : "reviewNoteTasks"
  return formatServerRequestErrorToast(error, summary, translate, recovery, { connectionRecovery: "reviewNoteTasks" })
}

export const describeNotesBulkWriteError = (
  errors: readonly unknown[],
  summary: string,
  translate: RequestErrorTranslator,
  fallback: "reviewTrashMoves" | "reviewNoteTags" | "reviewNotesTrash"
): string => {
  const hints = new Set(errors.map(error => getRequestRecovery(error, fallback, fallback)))
  const recovery = hints.has("scopeChanged") ? "scopeChanged" : hints.size === 1 ? [...hints][0] : fallback
  return `${summary} ${translateRequestRecovery(recovery, translate)}`
}

export const describeNotesTrashError = (
  error: unknown,
  action: "restoreNote" | "purgeNote" | "emptyTrash",
  translate: RequestErrorTranslator
): string => {
  if (action === "restoreNote") {
    const { status } = classifyBackendUnreachableError(error)
    if (reportsScopeChange(error) || (status && status >= 400 && status < 500 && status !== 408)) {
      return formatServerRequestErrorToast(error, translate("option:notesSearch.requestErrors.restoreNote", {
        defaultValue: "Could not restore the note."
      }), translate)
    }
    return formatServerRequestErrorToast(error, translate("option:notesSearch.requestErrors.restoreNoteUnconfirmed", {
      defaultValue: "Could not confirm whether the note was restored."
    }), translate, "reviewNotesTrash", { connectionRecovery: "reviewNotesTrash" })
  }
  const summary = action === "purgeNote"
    ? translate("option:notesSearch.requestErrors.purgeNote", { defaultValue: "Could not confirm permanent deletion of the note." })
    : translate("option:notesSearch.requestErrors.emptyTrash", { defaultValue: "Could not confirm whether Trash was emptied." })
  return formatServerRequestErrorToast(error, summary, translate, "reviewNotesTrash", {
    connectionRecovery: "reviewNotesTrash"
  })
}

const trashCounts = {
  trashDeleted: ["Permanently deleted {{count}} note.", "Permanently deleted {{count}} notes."],
  trashSkipped: ["Skipped {{count}} changed note.", "Skipped {{count}} changed notes."],
  trashFailed: ["Could not delete {{count}} note.", "Could not delete {{count}} notes."],
  trashWaiting: ["{{count}} deletion is waiting to sync.", "{{count}} deletions are waiting to sync."],
} as const

const trashCount = (key: keyof typeof trashCounts, count: number, t: RequestErrorTranslator) =>
  t(`option:notesSearch.${key}`, { count, defaultValue: trashCounts[key][count === 1 ? 0 : 1] })

const syncNotice = (published: boolean | undefined, queued: number | undefined, t: RequestErrorTranslator) => {
  const parts: string[] = []
  if (published === true) parts.push(t("option:notesSearch.trashPublished", { defaultValue: "Synced devices will delete their copies." }))
  if (queued) parts.push(trashCount("trashWaiting", queued, t))
  // Older servers only report queued deletions in free-form text.
  if (queued === undefined && !published) {
    parts.push(t("option:notesSearch.trashSyncUnknown", { defaultValue: "Synced devices may take time to remove their copies." }))
  }
  return parts
}

type TrashOutcome = { kind: "success" | "warning"; text: string }

export const describeNotePurgeResult = (result: NotePurgeResult, id: string, t: RequestErrorTranslator): TrashOutcome => {
  if (result?.purged !== true || result.note_id !== id) {
    return { kind: "warning", text: describeNotesTrashError(undefined, "purgeNote", t) }
  }
  const queued = result.sync_tombstone_queued
  const text = [
    t("option:notesSearch.purgeNoteSuccess", { defaultValue: "Note permanently deleted." }),
    ...syncNotice(result.sync_tombstone_published, typeof queued === "boolean" ? Number(queued) : undefined, t)
  ].join(" ")
  return { kind: "success", text }
}

const validCount = (value: unknown): value is number =>
  typeof value === "number" && Number.isSafeInteger(value) && value >= 0

export const describeEmptyTrashResult = (result: NotesEmptyTrashResult, t: RequestErrorTranslator): TrashOutcome => {
  const { purged_count: deleted, skipped_count: skipped = 0, failed_count: failed = 0, sync_queued_count: queued } = result ?? {}
  if (!validCount(deleted) || !validCount(skipped) || !validCount(failed) ||
      (queued !== undefined && (!validCount(queued) || queued > deleted))) {
    return { kind: "warning", text: describeNotesTrashError(undefined, "emptyTrash", t) }
  }
  if (!deleted && !skipped && !failed) {
    return { kind: "success", text: t("option:notesSearch.trashAlreadyEmpty", { defaultValue: "Trash is already empty." }) }
  }
  const parts = deleted
    ? [trashCount("trashDeleted", deleted, t), ...syncNotice(result.sync_tombstone_published, queued, t)]
    : [t("option:notesSearch.trashNoneDeleted", { defaultValue: "No notes were deleted." })]
  if (skipped) parts.push(trashCount("trashSkipped", skipped, t))
  if (failed) parts.push(trashCount("trashFailed", failed, t))
  if (skipped || failed) parts.push(translateRequestRecovery("reviewNotesTrash", t))
  return { kind: skipped || failed ? "warning" : "success", text: parts.join(" ") }
}

const collectionRefusals = new Set([400, 401, 403, 404, 409, 410, 413, 422, 429])

export const describeNotesCollectionWriteError = (
  error: unknown,
  refusedSummary: string,
  translate: RequestErrorTranslator
): string => {
  const { status } = classifyBackendUnreachableError(error)
  if (collectionRefusals.has(status ?? 0) || isRequestConfigScopeChangedError(error)) {
    const recovery = status === 404 || status === 409 || status === 410 ? "reloadNoteCollections" : "retry"
    return formatServerRequestErrorToast(error, refusedSummary, translate, recovery)
  }
  return formatServerRequestErrorToast(
    error,
    translate("option:notesSearch.requestErrors.collectionChangeUnconfirmed", {
      defaultValue: "Could not confirm the collection change."
    }),
    translate,
    "reviewNoteCollectionChange",
    { connectionRecovery: "reviewNoteCollectionChange" }
  )
}

export const describeChatDocumentHandoffError = (error: unknown, translate: RequestErrorTranslator): string => {
  const recovery = getRequestRecovery(error)
  return recovery === "retry"
    ? translate("sidepanel:composer.documentHandoffFailedDescription", {
        defaultValue: "Try again, or remove the files and open chat without them."
      })
    : translateRequestRecovery(recovery, translate)
}

export const describeAttachmentCheckError = (error: unknown, translate: RequestErrorTranslator): string =>
  formatServerRequestErrorToast(error, translate("common:requestError.attachmentCheckFailed", {
    defaultValue: "Could not check this attachment."
  }), translate, "reattach")

const noteAttachmentRefusals = new Set([400, 401, 403, 404, 413, 415, 422, 429])

export const describeNotesAttachmentUploadFailures = (
  failures: readonly unknown[],
  translate: RequestErrorTranslator
): string => {
  const groups = new Map<RequestRecovery, number>()
  for (const error of failures) {
    const { status } = classifyBackendUnreachableError(error)
    let recovery: RequestRecovery = 'reviewNoteAttachmentUpload'
    if (status === 413) {
      recovery = 'chooseSmallerNoteAttachment'
    } else if (noteAttachmentRefusals.has(status ?? 0) || reportsScopeChange(error)) {
      const fallback = status === 404 ? 'checkNoteAvailability' : 'chooseNoteAttachment'
      recovery = getRequestRecovery(error, fallback)
    }
    groups.set(recovery, (groups.get(recovery) ?? 0) + 1)
  }
  return Array.from(groups, ([recovery, count]) => {
    const summary = recovery === 'reviewNoteAttachmentUpload'
      ? translate('option:notesSearch.attachmentUploadUnconfirmed', {
          count, defaultValue: count === 1 ? 'Could not confirm one upload.' : 'Could not confirm {{count}} uploads.'
        })
      : translate('option:notesSearch.attachmentUploadRejected', {
          count, defaultValue: count === 1 ? 'Could not upload one attachment.' : 'Could not upload {{count}} attachments.'
        })
    return `${summary} ${translateRequestRecovery(recovery, translate)}`
  }).join(' ')
}

export const describeChatReplySaveError = (
  error: unknown,
  translate: RequestErrorTranslator,
  destination: "notes" | "flashcards"
): string => {
  const summary = destination === "notes"
    ? translate("common:requestError.saveReplyToNotesFailed", { defaultValue: "Could not confirm the save to Notes." })
    : translate("common:requestError.saveReplyToFlashcardsFailed", { defaultValue: "Could not confirm the save to Flashcards." })
  const recovery = destination === "notes" ? "reviewSavedReplyNote" : "reviewSavedReplyFlashcard"
  return formatServerRequestErrorToast(error, summary, translate, recovery, { connectionRecovery: recovery })
}

const chatSaveCopy = {
  preflight: ["chatSaveStartFailed", "Could not start saving this chat.", "reopenChatForSave"],
  unconfirmed: ["chatSaveUnconfirmed", "Could not confirm the chat save.", "reviewChatSave"],
  incomplete: ["chatSaveIncomplete", "Earlier messages still need to be saved.", "retry"]
} as const

export const describeChatSaveError = (
  error: unknown,
  translate: RequestErrorTranslator,
  stage: keyof typeof chatSaveCopy
): string => {
  const [key, defaultValue, recovery] = chatSaveCopy[stage]
  return formatServerRequestErrorToast(
    error,
    translate(`common:requestError.${key}`, { defaultValue }),
    translate,
    recovery,
    stage === "unconfirmed" ? { connectionRecovery: recovery } : undefined
  )
}

export const describeFollowUpResearchError = (error: unknown, translate: RequestErrorTranslator): string =>
  formatServerRequestErrorToast(error, translate("common:requestError.followUpResearchUnconfirmed", {
    defaultValue: "Could not confirm the follow-up research run."
  }), translate, "reviewFollowUpResearch", { connectionRecovery: "reviewFollowUpResearch" })

const getBrowserErrorName = (error: unknown) =>
  typeof error === "object" && error !== null && "name" in error ? error.name : undefined

const getMicrophoneRecovery = (error: unknown): RequestRecovery | undefined => {
  switch (getBrowserErrorName(error)) {
    case "NotAllowedError":
    case "SecurityError":
      return "allowMicrophone"
    case "NotFoundError":
    case "OverconstrainedError":
      return "chooseMicrophone"
    case "NotReadableError":
      return "checkMicrophone"
  }
}

const getAudioCredentialRecovery = (message: string): RequestRecovery | undefined => {
  switch (message) {
    case "Not authenticated. Configure tldw credentials in Settings.":
    case "Invalid or expired credentials":
      return "signInAgain"
    case "Credential not permitted":
      return "forbidden"
  }
}

const getVoiceChatRecovery = (message: string, cause: unknown): RequestRecovery => {
  const credentialRecovery = getAudioCredentialRecovery(message)
  if (credentialRecovery) return credentialRecovery
  if (message.startsWith("Unable to resolve provider for model ")) return "chooseAnotherChatModel"

  const code = typeof cause === "object" && cause !== null && "code" in cause ? cause.code : undefined
  switch (code) {
    case "rate_limited":
      return "rateLimited"
    case "quota_exceeded":
      return "checkAudioLimits"
    case "model_unavailable":
      return "checkDictationModel"
    case "provider_authentication_failed":
    case "invalid_provider_credentials":
    case "missing_provider_credentials":
      return "checkVoiceProviderCredentials"
    case "provider_disabled":
    case "model_denied":
    case "model_not_allowed":
    case "model_not_available":
      return "chooseAnotherChatModel"
    default:
      return "retry"
  }
}

const voiceChatInterruptionCopy = new Map<string, readonly [string, string]>([
  ["voice_chat_disconnected", ["voiceChatDisconnected", "Voice chat disconnected."]],
  ["voice_chat_tts_error", ["voiceReplyAudioFailed", "Could not play the voice reply."]],
  ["voice_chat_error", ["voiceChatStopped", "Voice chat stopped."]]
])

export const formatChatInterruptionReason = (reason: string, translate: RequestErrorTranslator): string => {
  const copy = voiceChatInterruptionCopy.get(reason)
  if (!copy) return reason
  const [key, defaultValue] = copy
  return translate(`common:requestError.${key}`, { defaultValue })
}

export const describeVoiceConversationError = (
  { message, reason }: VoiceConversationRuntimeError,
  cause: unknown,
  translate: RequestErrorTranslator
): string => {
  const format = (summary: string, recovery: RequestRecovery) =>
    formatServerRequestErrorToast(cause, summary, translate, recovery)
  const microphoneRecovery = getMicrophoneRecovery(cause)
  if (microphoneRecovery) {
    return format(translate("common:requestError.microphoneUnavailable", {
      defaultValue: "Could not access the microphone."
    }), microphoneRecovery)
  }
  if (message === "Voice chat connection timed out") {
    return format(translate("common:requestError.voiceChatConnectionFailed", {
      defaultValue: "Could not connect to voice chat."
    }), "connection")
  }
  if (message === "Voice conversation needs a server TTS model and voice." ||
      message === "Voice conversation TTS provider is unsupported") {
    return format(translate("common:requestError.voiceChatSpeechSetup", {
      defaultValue: "Voice chat needs a supported speech model and voice."
    }), "checkVoiceSpeech")
  }
  const summary = formatChatInterruptionReason(reason, translate)
  if (reason === "voice_chat_disconnected" || message === "Voice chat websocket error") {
    return format(summary, "connection")
  }
  if (reason === "voice_chat_tts_error") {
    return format(summary, "checkVoiceSpeech")
  }
  return format(summary, getVoiceChatRecovery(message, cause))
}

export const describeVoiceConversationWarning = (warningType: string | undefined, translate: RequestErrorTranslator): string => {
  switch (warningType) {
    case "vad_unavailable":
      return translate("common:requestError.voiceChatAutoSendUnavailable", {
        defaultValue: "Voice chat may miss when you stop speaking. If your message doesn't send, type it in Chat."
      })
    case "persistence_unavailable":
      return translate("common:requestError.voiceChatHistoryUnavailable", {
        defaultValue: "Your voice message or the reply may be missing from chat history. Copy anything you want to keep."
      })
    default:
      return translate("common:requestError.voiceChatWarning", {
        defaultValue: "Voice chat is still running. If it stops responding, start it again."
      })
  }
}

const dictationRecoveryByClass: Partial<Record<DictationErrorClass, RequestRecovery>> = {
  permission_denied: "allowMicrophone",
  unsupported_api: "checkDictationAvailability",
  auth_error: "signInAgain",
  quota_error: "checkAudioLimits",
  model_unavailable: "checkDictationModel",
  empty_transcript: "retryDictationSpeech"
}

const dictationSummary = (microphone: boolean, translate: RequestErrorTranslator) =>
  microphone
    ? translate("common:requestError.microphoneUnavailable", { defaultValue: "Could not access the microphone." })
    : translate("common:requestError.dictationFailed", { defaultValue: "Could not transcribe your speech." })

export const describeBrowserDictationError = (
  event: { error?: string; cause?: unknown },
  translate: RequestErrorTranslator
): string => {
  const microphone = getMicrophoneRecovery(event.cause) ??
    (event.error === "not-allowed" ? "allowMicrophone" :
      event.error === "audio-capture" ? "checkMicrophone" : undefined)
  const summary = dictationSummary(Boolean(microphone), translate)
  const recovery = microphone ?? (event.error === "no-speech" ? "retryDictationSpeech" :
    event.error === "network" ? "checkDictationNetwork" : "retry")
  return `${summary} ${translateRequestRecovery(recovery, translate)}`
}

export const describeServerDictationError = (
  error: unknown,
  errorClass: DictationErrorClass,
  translate: RequestErrorTranslator,
  fallback: "retry" | "connection" = "retry"
): string => {
  const microphoneRecovery = getMicrophoneRecovery(error)
  const summary = dictationSummary(Boolean(microphoneRecovery) || errorClass === "permission_denied", translate)
  const recovery = microphoneRecovery ?? dictationRecoveryByClass[errorClass] ??
    getAudioCredentialRecovery(normalizeRawError(error)) ?? fallback
  return formatServerRequestErrorToast(error, summary, translate, recovery)
}

const getAudioPlaybackRecovery = (
  error: unknown,
  unsupportedFormatRecovery: "downloadClipForPlayback" | "chooseSpeechFormat"
): RequestRecovery | undefined => {
  const name = getBrowserErrorName(error)
  if (name === "NotAllowedError") return "allowClipPlayback"
  if (name === "NotSupportedError" || (
    typeof MediaError !== "undefined" && error instanceof MediaError &&
    error.code === MediaError.MEDIA_ERR_SRC_NOT_SUPPORTED
  )) return unsupportedFormatRecovery
}

export const describeClipPlaybackError = (error: unknown, translate: RequestErrorTranslator): string => {
  const recovery = getAudioPlaybackRecovery(error, "downloadClipForPlayback")
  return formatServerRequestErrorToast(undefined, translate("common:requestError.clipPlayFailed", {
    defaultValue: "Could not play this clip."
  }), translate, recovery)
}

const getReadAloudRecovery = (error: unknown): RequestRecovery => {
  const playbackRecovery = getAudioPlaybackRecovery(error, "chooseSpeechFormat")
  if (playbackRecovery) return playbackRecovery

  const message = normalizeRawError(error)
  if (message === "not-allowed") return "allowClipPlayback"
  if (message === "ElevenLabs request failed with status 429") return "rateLimited"
  if (
    message === "Missing ElevenLabs configuration" ||
    /^ElevenLabs request failed with status 40[13]$/.test(message) ||
    message.startsWith("Unsupported TTS provider: ") ||
    message === "voice-unavailable" || message === "language-unavailable"
  ) return "checkReadAloudSetup"

  return "retry"
}

export const describeReadAloudError = (error: unknown, translate: RequestErrorTranslator): string =>
  formatServerRequestErrorToast(error, translate("common:requestError.readAloudFailed", {
    defaultValue: "Could not read this text aloud."
  }), translate, getReadAloudRecovery(error))

export const describeCharacterImportError = (error: unknown, translate: RequestErrorTranslator): string => {
  const { status } = classifyBackendUnreachableError(error)
  return formatServerRequestErrorToast(error, translate("common:requestError.characterImportFailed", {
    defaultValue: "Could not confirm the character import."
  }), translate, status === 400 || status === 422 ? "checkCharacterFile" : "reviewCharacterImport")
}

export const describeCharacterChangeError = (
  error: unknown,
  translate: RequestErrorTranslator,
  change: "portrait" | "favorite"
): string => {
  const summary = change === "portrait"
    ? translate("common:requestError.portraitChangeFailed", { defaultValue: "Could not confirm the character portrait change." })
    : translate("common:requestError.favoriteChangeFailed", { defaultValue: "Could not confirm the favorite change." })
  return formatServerRequestErrorToast(error, summary, translate, "reloadCharacterList")
}

const describeChatCreationError = (error: unknown, translate: RequestErrorTranslator): string | null => {
  // Retrying an unconfirmed creation can duplicate a chat already saved on the server.
  if (error instanceof Error && "code" in error) {
    if (error.code === "chat_creation_unconfirmed") {
      const summary = translate("playground:draftRecovery.creationUnconfirmed", {
        defaultValue: "Server save unconfirmed"
      })
      const help = translate("playground:draftRecovery.creationHelp", {
        defaultValue: "The server may have created this chat. Check your conversations before starting another."
      })
      return `${summary}. ${help}`
    }
    if (error.code === "chat_creation_recovery_unavailable") {
      return translate("playground:draftRecovery.creationStorageUnavailable", {
        defaultValue: "Creation recovery could not be read. Keep your draft and check retained drafts before starting again."
      })
    }
  }
  return null
}

export const getCharacterPortraitFailureNotice = (error: unknown, translate: RequestErrorTranslator, saved: boolean) => {
  if (saved) {
    return {
      severity: "warning" as const,
      message: translate("common:requestError.portraitChangedRefresh", {
        defaultValue: "Portrait change saved. Reload the page to see the latest portrait."
      })
    }
  }
  return {
    severity: "error" as const,
    message: translate("common:error.label", { defaultValue: "Error" }),
    description: describeCharacterChangeError(error, translate, "portrait")
  }
}

export const describeChatSyncConflictError = (error: unknown, translate: RequestErrorTranslator): string => {
  switch (getStructuredApiErrorCode(error)) {
    case "device_revoked":
      return translate("common:requestError.syncDeviceRevoked", {
        defaultValue: "This device no longer has permission to sync. Check your Sync settings."
      })
    case "device_not_registered":
      return translate("common:requestError.syncDeviceNotRegistered", {
        defaultValue: "This device is not registered for sync. Check your Sync settings."
      })
    case "sync_consent_revision_stale":
      return translate("common:requestError.syncSettingsChanged", {
        defaultValue: "Sync settings changed. Review them before trying again."
      })
    case "sync_disabled_by_consent_fence":
      return translate("common:requestError.syncDisabled", {
        defaultValue: "Sync is turned off. Review your Sync settings before trying again."
      })
    case "conflict_already_resolved":
      return translate("common:requestError.syncConflictResolved", {
        defaultValue: "This conflict was already resolved. Refresh Chat and check the result."
      })
    case "conflict_not_found":
      return translate("common:requestError.syncConflictMissing", {
        defaultValue: "This conflict is no longer available. Refresh Chat and check both copies."
      })
  }
  return formatServerRequestErrorToast(error, translate("common:requestError.syncConflictUnconfirmed", {
    defaultValue: "Could not confirm which version was saved."
  }), translate, "reviewSyncCopies", { connectionRecovery: "reviewSyncCopies" })
}

export const describeChatRetryRefusal = (error: unknown, translate: RequestErrorTranslator): string | null => {
  if (isRequestConfigScopeChangedError(error)) return translateRequestRecovery("scopeChanged", translate)
  const code = getStructuredApiErrorCode(error) ?? (error instanceof Error ? error.message : error)
  switch (code) {
    case "request_config_scope_changed":
    case "owner_conversation_mismatch":
      return translateRequestRecovery("scopeChanged", translate)
    case "history_selection_not_ready":
    case "history_selection_changed":
    case "history_recovery_changed":
    case "history_recovery_not_retryable":
    case "invalid_history_retry":
      return translate("common:requestError.reviewLatestQuestion", {
        defaultValue: "Review the saved question again in the latest version of this chat."
      })
    case "retry_context_review_required":
      return translate("common:requestError.reviewRetryPrompt", {
        defaultValue: "Review the current model and instructions before trying again."
      })
    case "history_recovery_retry_not_submitted":
    case "history_recovery_retry_failed":
      return translate("common:requestError.checkRetryReply", {
        defaultValue: "Check the chat for a reply before trying again."
      })
    default:
      return null
  }
}

const bareRecoveryByCode = new Map<string, RequestRecovery>([
  ["notes_provenance_encryption_unsupported", "draftSourceHistoryUnavailable"],
  ["notes_note_version_conflict", "reviewSyncCopies"],
  ["notes_provenance_version_conflict", "reviewSyncCopies"],
  ["notes_organization_version_conflict", "reviewSyncCopies"],
  ["sync_server_origin_materialization_failed", "reviewSyncCopies"],
  ["rate_limited", "rateLimited"]
])

/** A generic sync error alone cannot tell us that a move to Chat Trash succeeded. */
export const describeBareRequestCode = (code: string, translate: RequestErrorTranslator): string | null => {
  if (/^chat_settings_[a-z_]+$/.test(code)) return describeConversationSettingsFailure(code, "apply", translate)
  const recovery = bareRecoveryByCode.get(code) ?? chatLoadRecoveryByCode.get(code) ??
    (code.startsWith("sync_v2_chat_") ? chatHistoryRecoveryByCode.get(code) : undefined)
  return recovery ? translateRequestRecovery(recovery, translate) : describeChatRetryRefusal(code, translate)
}

export const describeMacroRequestError = (
  action: "cancel" | "load",
  error: unknown,
  translate: RequestErrorTranslator
): string => {
  if (classifyBackendUnreachableError(error).status === 404 && !reportsScopeChange(error)) {
    return translate("common:requestError.macroNotFound", { defaultValue: "This run is no longer available." })
  }
  if (action === "load") {
    return formatServerRequestErrorToast(error, translate("common:requestError.macroLoadFailed", {
      defaultValue: "Could not load the macro run."
    }), translate)
  }
  return formatServerRequestErrorToast(error, translate("common:requestError.macroCancelUnconfirmed", {
    defaultValue: "Could not confirm the cancellation."
  }), translate, "reviewMacroRun", { connectionRecovery: "reviewMacroRun" })
}

export const describeMacroFailure = (
  kind: "branch" | "run",
  result: { status: string; error_code?: string | null; error?: string | null },
  translate: RequestErrorTranslator
): string | null => {
  const code = result.error_code
  if (result.status === "cancelled" || code === "cancelled") return null
  if (result.status !== "failed" && !code && !result.error) return null
  const summary = kind === "branch"
    ? translate("common:requestError.macroBranchFailed", { defaultValue: "This branch did not finish." })
    : translate("common:requestError.macroRunFailed", { defaultValue: "The macro did not finish." })
  const recovery = (): RequestRecovery => {
    switch (code) {
      case "provider_error":
      case "model_unavailable": return "macroModelRecovery"
      case "token_cap_exceeded": return "macroTokenRecovery"
      case "no_branches_planned":
      case "branch_limit_exceeded": return "macroSetupRecovery"
      case "merge_failed": return "macroMergeRecovery"
      default: return "retry"
    }
  }
  return formatServerRequestErrorToast(code || result.error, summary, translate, recovery())
}

export const describeChatRequestError = (error: unknown, translate: RequestErrorTranslator): string =>
  describeChatCreationError(error, translate) ??
  formatServerRequestErrorToast(error, translate("common:requestError.chatRequestFailed", {
    defaultValue: "Could not complete the chat request."
  }), translate)

export const describeWorkspaceChatError = (
  action: "send" | "scope" | "models",
  error: unknown,
  translate: RequestErrorTranslator
): string => {
  if (action === "send") return describeChatRetryRefusal(error, translate) ?? describeChatRequestError(error, translate)
  const summary = action === "scope"
    ? translate("common:requestError.workspaceScopeFailed", { defaultValue: "Could not verify the server and account." })
    : translate("common:requestError.workspaceModelsFailed", { defaultValue: "Could not load models." })
  return formatServerRequestErrorToast(error, summary, translate)
}

export const describeChatRequestScopeChange = (
  error: unknown,
  translate: RequestErrorTranslator,
  beforeAdmission = false
): string | null => {
  if (!isRequestConfigScopeChangedError(error)) return null
  if (!beforeAdmission) return describeChatRequestError(error, translate)
  const summary = translate("common:requestError.chatMessageNotAdded", { defaultValue: "Your message wasn't added to the chat." })
  return formatServerRequestErrorToast(error, summary, translate)
}

const normalizeWhitespace = (value: string): string =>
  value.replace(/\s+/g, " ").trim()

const normalizeRawError = (error: unknown): string =>
  formatErrorMessage(error, "").trim()

/**
 * Sanitize backend error details before rendering them in user-facing UI.
 * Preserves a concise first-line message and redacts endpoints/paths.
 */
export const sanitizeServerErrorMessage = (
  error: unknown,
  fallbackMessage: string
): string => {
  const raw = formatErrorMessage(error, fallbackMessage)
  if (!raw.trim()) return fallbackMessage

  const firstLine = raw
    .split("\n")
    .map((line) => line.trim())
    .find((line) => line.length > 0)

  let cleaned = normalizeWhitespace((firstLine || raw).replace(/^Error:\s*/i, ""))

  cleaned = cleaned.replace(
    /\b(GET|POST|PUT|PATCH|DELETE)\s+\/api\/v1\/[^\s)]+/gi,
    "$1 [server-endpoint]"
  )
  cleaned = cleaned.replace(/\/api\/v1\/[^\s)]+/gi, "[server-endpoint]")
  cleaned = cleaned.replace(/\bhttps?:\/\/[^\s)]+/gi, "[server-url]")

  cleaned = cleaned.replace(
    /\/(?:Users|home|var|etc|opt|tmp|private|srv)\/[^\s)]+/g,
    "[redacted-path]"
  )
  cleaned = cleaned.replace(
    /[A-Za-z]:\\(?:[^\\\s]+\\)+[^\\\s)]+/g,
    "[redacted-path]"
  )
  cleaned = cleaned.replace(
    /\b([A-Za-z0-9_-]*(?:token|api[_-]?key|secret|password|authorization))\s*=\s*([^\s)]+)/gi,
    "$1=[redacted-secret]"
  )
  cleaned = cleaned.replace(
    /\bAuthorization:\s*Bearer\s+[A-Za-z0-9._~+/_=-]{6,}\b/gi,
    "[redacted bearer token]"
  )
  cleaned = cleaned.replace(
    /\bBearer\s+[A-Za-z0-9._~+/_=-]{6,}\b/gi,
    "Bearer [redacted-secret]"
  )
  cleaned = cleaned.replace(
    /\b(?:sk|rk|pk|api|token)[_-][A-Za-z0-9_-]{6,}\b/g,
    "[redacted-secret]"
  )

  if (cleaned.length > MAX_ERROR_LENGTH) {
    cleaned = `${cleaned.slice(0, MAX_ERROR_LENGTH - 3)}...`
  }

  return cleaned || fallbackMessage
}

export const extractServerCorrelationId = (error: unknown): string | null => {
  const raw = normalizeRawError(error)
  if (!raw) return null

  const patterns = [
    /(?:request[_\s-]?id|correlation[_\s-]?id)\s*[:=]\s*([a-zA-Z0-9-]{6,})/i,
    /\btrace[_\s-]?id\s*[:=]\s*([a-zA-Z0-9-]{6,})/i
  ]

  for (const pattern of patterns) {
    const match = raw.match(pattern)
    if (match?.[1]) {
      return match[1]
    }
  }
  return null
}

export const buildServerLogHint = (
  error: unknown,
  fallbackHint: string
): string => {
  const correlationId = extractServerCorrelationId(error)
  if (!correlationId) return fallbackHint
  return `Check server logs with correlation ID: ${correlationId}.`
}

/**
 * Map common backend error patterns to user-friendly messages.
 * Returns null if no known pattern is matched.
 */
// TODO(i18n): extract user-facing strings to i18n resources
export const humanizeBackendError = (error: unknown): string | null => {
  const raw = normalizeRawError(error)
  if (!raw) return null
  const lower = raw.toLowerCase()

  if (
    lower.includes("chunkererror") ||
    lower.includes("chunker error") ||
    lower.includes("chunking failed")
  ) {
    return "This file couldn't be processed. Try a different format."
  }
  if (
    lower.includes("timeouterror") ||
    lower.includes("timed out") ||
    lower.includes("request timeout") ||
    lower.includes("gateway timeout")
  ) {
    return "Processing took too long. Try a smaller file."
  }
  if (
    lower.includes("connectionerror") ||
    lower.includes("connection refused") ||
    lower.includes("econnrefused") ||
    lower.includes("failed to fetch") ||
    lower.includes("network error")
  ) {
    return "Lost connection to the server."
  }
  if (
    lower.includes("413") ||
    lower.includes("payload too large") ||
    lower.includes("request entity too large")
  ) {
    return "File is too large for the server to accept."
  }
  if (
    lower.includes("unsupported") &&
    (lower.includes("format") || lower.includes("type"))
  ) {
    return "This file format is not supported."
  }

  return null
}
