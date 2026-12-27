import { isAbortLikeError } from "./abort-turn-cleanup";
import { getStructuredApiErrorDetail } from "@/services/tldw/api-error";
import type { ChatModelSettings } from '@/store/model';
import type { ToolChoice } from '@/store/option';
import { PlainSavedQuestionRefusal, plainSavedQuestionRefusalMessage } from '@/utils/saved-question-retry';
import { getChatRequestScopeChangedCopy } from '@/utils/chat-error-copy';
import {
  isAutoModelId,
  parseProviderQualifiedModelSelection,
  resolveExplicitProviderForSelectedModel,
} from '@/utils/resolve-api-provider';

export type NativeCharacterConfiguration = {
  temporary: boolean;
  image?: string;
  unsupportedContext?: boolean;
  toolChoice?: ToolChoice;
  clientToolCount: number;
  actorEnabled?: boolean;
  settings: ChatModelSettings;
  model: string;
  currentModel?: string | null;
};

const validateNativeContext = (params: NativeCharacterConfiguration) => {
  if (params.temporary) throw new Error('temporary_history_unavailable');
  if (params.image) throw new Error('native_history_assets_unsupported');
  if (params.unsupportedContext) throw new Error('native_history_explicit_context_unsupported');
}

/** Plain actions delegate model, sampler and tool resolution to the ordinary send builder. */
export const validatePlainActionConfiguration = (params: NativeCharacterConfiguration) => {
  validateNativeContext(params)
  if (params.actorEnabled) throw new Error('native_history_actor_context_unsupported')
  const { settings } = params
  if (settings.extraBody?.trim() || settings.extraHeaders?.trim())
    throw new Error('native_history_extra_parameters_unsupported')
  const { modelId, provider } = parseProviderQualifiedModelSelection(params.model)
  if (!modelId.trim()) throw new Error('native_history_explicit_model_provider_required')
  return { model: modelId, provider: provider ?? settings.apiProvider, settings }
}

/** Validate intended configuration without treating the source owner as a destination. */
export const validateNativeCharacterConfiguration = (params: NativeCharacterConfiguration) => {
  validateNativeContext(params)
  if (params.toolChoice === 'required' || (params.clientToolCount && params.toolChoice !== 'none'))
    throw new Error('native_history_client_tools_unsupported');
  const settings = { ...params.settings };
  const unsupportedSettings: Array<keyof ChatModelSettings> = [
    'f16KV',
    'keepAlive',
    'logitsAll',
    'mirostat',
    'mirostatEta',
    'mirostatTau',
    'numBatch',
    'numCtx',
    'numGpu',
    'numGqa',
    'numKeep',
    'numThread',
    'penalizeNewline',
    'repeatLastN',
    'repeatPenalty',
    'ropeFrequencyBase',
    'ropeFrequencyScale',
    'tfsZ',
    'topK',
    'typicalP',
    'useMLock',
    'useMMap',
    'useMlock',
    'vocabOnly',
    'seed',
    'minP',
    'thinking',
    'historyMessageLimit',
    'historyMessageOrder',
  ];
  const unsupportedSetting = unsupportedSettings.find(
    (key) => settings[key] !== undefined && settings[key] !== null
  );
  if (unsupportedSetting)
    throw new Error(`native_history_setting_unsupported:${unsupportedSetting}`);
  if (settings.reasoningEffort && !['low', 'medium', 'high'].includes(settings.reasoningEffort))
    throw new Error('native_history_reasoning_effort_unsupported');
  if (settings.extraBody?.trim() || settings.extraHeaders?.trim())
    throw new Error('native_history_extra_parameters_unsupported');
  if (settings.systemPromptTemplateId)
    throw new Error('native_history_prompt_template_unsupported');
  if (params.actorEnabled) throw new Error('native_history_actor_context_unsupported');
  const selected = parseProviderQualifiedModelSelection(params.model);
  const model = selected.modelId.replace(/^tldw:/, '').trim();
  const provider = resolveExplicitProviderForSelectedModel({
    currentSelectedModel: params.currentModel ?? params.model,
    requestedSelectedModel: params.model,
    explicitProvider: settings.apiProvider,
  });
  if (!model || isAutoModelId(model) || !provider)
    throw new Error('native_history_explicit_model_provider_required');
  return { model, provider, settings };
};

/** A confirmed original-turn refusal retains transport evidence and its accepted view guard. */
export class NativeHistoryContextRefusal extends Error {
  constructor(
    cause: unknown,
    readonly isCurrent: () => boolean
  ) {
    super('native_history_context_refused', { cause });
  }
}

/** A changed original Edit target retains input without granting a generic Branch action. */
export class NativeHistoryEditRefusal extends NativeHistoryContextRefusal {
  constructor(cause: unknown, isCurrent: () => boolean) {
    super(cause, isCurrent)
    this.message = "native_history_edit_target_changed"
  }
}

/** A confirmed no-admission outcome; feedback still belongs to its source. */
export class NativeHistoryBranchRefusal extends Error {
  constructor(
    cause: unknown,
    readonly isCurrent: () => boolean
  ) {
    super("native_history_branch_changed", { cause })
  }
}

/** A client hold is not a server refusal or evidence of a dispatched request. */
export class NativeHistoryBranchChoice extends NativeHistoryBranchRefusal {
  constructor(isCurrent: () => boolean) {
    super(new Error("strict_native_admission_unavailable"), isCurrent)
    this.message = "native_history_branch_choice_required"
  }
}

/** Only a failed pre-dispatch settings read can certify that no input was sent. */
export class NativeHistorySettingsReadError extends Error {
  constructor(cause: unknown, readonly isCurrent: () => boolean) {
    super('native_history_settings_unverified', { cause });
  }
}

/** A delegated roleplay failure keeps its accepted source without asserting admission certainty. */
export class NativeHistoryRoleplaySendError extends Error {
  constructor(cause: unknown, readonly isCurrent: () => boolean) {
    super(cause instanceof Error ? cause.message : "Saved roleplay request failed", { cause })
  }
}

export const nativeHistoryFailureSourceGuard = (error: unknown): (() => boolean) | undefined => {
  if (error instanceof NativeHistoryBranchRefusal || error instanceof NativeHistoryContextRefusal ||
      error instanceof NativeHistorySettingsReadError || error instanceof NativeHistoryRoleplaySendError)
    return () => error.isCurrent();
};

export const nativeSettingsDraftRestoreGuard = (error: unknown, composerIsCurrent?: () => boolean) => {
  if (!(error instanceof NativeHistorySettingsReadError) || !composerIsCurrent) return undefined;
  const isCurrent = () => error.isCurrent() && composerIsCurrent();
  return isCurrent() ? isCurrent : undefined;
};

export const isStoppedNativeSettingsRead = (error: unknown, signal: AbortSignal): boolean =>
  signal.aborted && error instanceof NativeHistorySettingsReadError;

export const isStoppedNativeHistoryAction = (error: unknown, signal: AbortSignal): boolean =>
  isStoppedNativeSettingsRead(error, signal) || (signal.aborted && isAbortLikeError(error));

export const nativeCharacterPreflightMessage = (
  error: unknown,
  t: (key: string, fallback: string, options?: { setting: string }) => string
): string | null => {
  if (error instanceof NativeHistoryRoleplaySendError) return nativeCharacterPreflightMessage(error.cause, t)
  const code = error instanceof Error ? error.message : '';
  if (code === 'actor_settings_unavailable') return t(
    'playground:composer.sceneLoadError',
    'Scene settings could not be loaded. Existing chat setup was left unchanged.'
  );
  if (
    error instanceof NativeHistorySettingsReadError &&
    error.cause instanceof Error &&
    error.cause.message.startsWith("roleplay_resume_")
  )
    return nativeCharacterPreflightMessage(error.cause, t)
  // A plain saved-question Retry refused before dispatch gets plain-chat copy (8B).
  if (error instanceof PlainSavedQuestionRefusal) return plainSavedQuestionRefusalMessage(code, t);
  const plainRefusal = plainSavedQuestionRefusalMessage(code, t);
  if (plainRefusal && code.startsWith("native_history_existing_input_")) return plainRefusal;
  if (code === "roleplay_resume_server_unsupported")
    return t(
      "playground:composer.roleplayResumeUnsupported",
      "This server cannot safely continue saved roleplay yet. Your message is kept. Update the server before retrying."
    )
  if (code === "roleplay_resume_unavailable")
    return t(
      "playground:composer.roleplayResumeUnavailable",
      "The saved character setup could not be verified. Your message is kept. Reload this conversation before retrying."
    )
  if (code === "roleplay_resume_tail_required")
    return t(
      "playground:composer.roleplayResumeTail",
      "Open the latest reply before continuing this saved roleplay. Your message is kept."
    )
  if (code === "roleplay_resume_review_required")
    return t(
      "playground:composer.roleplayResumeReview",
      "Review the earlier roleplay request under Retained outcomes before sending another message."
    )
  if (code === "roleplay_resume_explicit_context_unsupported")
    return t(
      "playground:composer.roleplayResumeContext",
      "This conversation uses its saved roleplay setup. Start a new chat to add extra context, tools or another mode. Your message is kept."
    )
  if (error instanceof NativeHistorySettingsReadError)
    return t(
      'playground:composer.native_history_settings_unverified',
      'Conversation settings could not be verified. Your message has not been sent. Reload this saved chat or try again.'
    );
  if (code === "native_history_edit_unsupported")
    return t(
      "playground:composer.native_history_edit_unsupported",
      "This server does not support protected Edit and resend yet. Your edit was not sent and your edited text is kept. Copy it before cancelling, or upgrade the server."
    )
  if (code === "native_history_edit_target_changed")
    return t(
      "playground:composer.native_history_edit_target_changed",
      "The original message changed. Your edit was not sent and your edited text is kept. Copy it, then cancel and reload this conversation to review the latest version."
    )

  if (error instanceof NativeHistoryBranchChoice)
    return t(
      "playground:composer.native_history_branch_choice_required",
      "The selected messages already have a continuation. Your message was not sent. Load the latest messages or choose Branch here."
    )

  if (error instanceof NativeHistoryBranchRefusal)
    return t(
      "playground:composer.native_history_branch_changed",
      "This conversation changed in another window or tab. Your message was not added. Load the latest messages or choose Branch here; your input is kept in review."
    );
  if (error instanceof NativeHistoryContextRefusal)
    return t(
      'playground:composer.native_history_context_refused',
      'Your message was not added because this saved chat uses unsupported context. Your input is kept separately; copy it and review the saved setup or start a compatible chat.'
    );

  if (code.startsWith('native_history_setting_unsupported:')) {
    return t(
      'playground:composer.characterUnsupportedSetting',
      '{{setting}} is not supported in saved character chat. Change it in Advanced model settings before starting; your current chat and draft are still here.',
      {
        setting: code.slice('native_history_setting_unsupported:'.length),
      }
    );
  }
  const messages: Record<string, string> = {
    native_history_persona_unsupported:
      'Persona conversations are not supported with saved history on this server yet. Your message has not been sent. Use the persona as a prompt overlay or choose a character; your chat and draft are still here.',
    assistant_selection_restore_failed:
      'Assistant preferences could not be restored. Your chat and draft are still here; try choosing the assistant again.',
    native_history_greeting_requires_fresh:
      'Start a new saved character chat before choosing an opening. Your current chat and draft are still here.',
    native_history_greeting_not_stored:
      'The server did not save an opening. Your message has not been sent. Review the saved chat in retained drafts before starting again.',
    native_history_response_pending:
      'Wait for the current response to finish before starting a character chat. Your chat and draft are still here.',
    native_history_draft_not_retained:
      'Your draft could not be retained. Keep or copy your message before starting the character opening.',
    stale_selection:
      'The chat or setup changed while saving the opening. Your message has not been sent. Review retained drafts before starting again.',

    temporary_history_unavailable:
      'Start a new saved chat before applying this character. Keep or copy your temporary conversation first.',
    native_history_assets_unsupported:
      'Image attachments are not supported in saved character chat. Keep the attachment in this chat or remove it before starting.',
    native_history_explicit_context_unsupported:
      'Research, files, prompts, or other added context are not supported in saved character chat. Review the active context before starting.',
    native_history_client_tools_unsupported:
      'Client tools are not supported in saved character chat. Set tools to None before starting.',
    native_history_reasoning_effort_unsupported:
      'Choose Low, Medium, or High reasoning effort before starting this character chat.',
    native_history_extra_parameters_unsupported:
      'Extra request parameters are not supported in saved character chat. Review model settings before starting.',
    native_history_prompt_template_unsupported:
      'Behavior templates are not supported in saved character chat. Clear the behavior template before starting.',
    native_history_actor_context_unsupported:
      'Scene overrides are not supported in saved character chat. Turn off scene overrides before starting.',
    native_history_explicit_model_provider_required:
      'Choose a specific model and provider before starting this character chat.',
    native_history_server_unavailable:
      'Connect to your server before starting this character chat. Your current chat and draft are still here.',
    native_history_model_unavailable:
      'Choose an available model with a configured provider before starting this character chat. Your current chat and draft are still here.',
  };
  if (messages[code]) return t(`playground:composer.${code}`, messages[code]);

  const scopeChanged = getChatRequestScopeChangedCopy(error, t);
  return scopeChanged ? `${scopeChanged.summary} ${scopeChanged.hint}` : null;
};


/** Plain copy for a saved-reply action that keeps the saved exchange (Regenerate or native Continue). */
const savedReplyActionCopy = {
  regenerate: {
    settings: "Conversation settings could not be verified. No new reply was requested. Reload this saved chat or try again; your original exchange and draft are kept.",
    context: "The server refused regeneration because this saved chat uses unsupported context. Review the saved setup or start a compatible chat; your original exchange and draft are kept.",
    changed: "The saved message or conversation changed. Your original exchange and draft are kept. Reload the intended chat before regenerating again.",
    scope: "The server or signed-in account changed. Your original exchange and draft are kept. Return to the intended server and account and reload this chat.",
    unsupported: "This reply or its active setup does not support regeneration yet. Your original exchange and draft are kept. Review conversation and response settings or start a compatible saved chat.",
    failed: "We could not confirm the new reply. Your original exchange and draft are kept. Reload this chat and review recovery before regenerating again."
  },
  continue: {
    settings: "Conversation settings could not be verified, so the reply was not continued. Reload this saved chat or try again; your original exchange and draft are kept.",
    context: "The server could not continue this reply because this saved chat uses unsupported context. Review the saved setup or start a compatible chat; your original exchange and draft are kept.",
    changed: "The saved message or conversation changed. Your original exchange and draft are kept. Reload the chat before continuing the reply.",
    scope: "The server or signed-in account changed. Your original exchange and draft are kept. Return to the intended server and account and reload this chat.",
    unsupported: "This reply can't be continued here. Your original exchange and draft are kept. To keep going, use New Branch on this reply or send a follow-up message.",
    failed: "We could not confirm the continued reply. Your original exchange and draft are kept. Reload this chat and check for the saved reply before trying again."
  }
} as const;

/** Regeneration keeps the saved exchange; an uncertain transport never certifies rollback. */
export const nativeRegenerationFeedback = (
  error: unknown,
  t: (key: string, fallback: string) => string,
  action: "regenerate" | "continue" = "regenerate"
): string => {
  const copy = savedReplyActionCopy[action];
  const namespace = action === "continue" ? "common:continueMessage" : "common:regenerateMessage";
  const say = (key: keyof typeof copy) => t(`${namespace}.${key}`, copy[key]);
  if (error instanceof NativeHistorySettingsReadError) return say("settings");
  if (error instanceof NativeHistoryContextRefusal) return say("context");
  const value = error && typeof error === "object" ? error as { message?: unknown; details?: unknown; code?: unknown; reason?: unknown } : {};
  const detail = getStructuredApiErrorDetail(value.details);
  const code = [value.code, value.reason, detail?.code, detail?.error_code, value.message].find(v => typeof v === "string") as string | undefined;
  if (["message_changed", "version_conflict", "stale_snapshot", "stale_projection", "stale_selection", "retry_context_changed"].includes(code ?? ""))
    return say("changed");
  if (["request_config_scope_changed", "owner_lease_expired", "owner_conversation_mismatch"].includes(code ?? ""))
    return say("scope");
  if (code?.startsWith("unsupported_history_") ||
      code === "native_history_requires_server_owner" ||
      code === "native_history_explicit_model_provider_required" ||
      code === "native_history_persistence_required" ||
      code === "temporary_history_unavailable" ||
      code === "retry_prompt_unavailable" ||
      code?.startsWith("native_history_setting_unsupported:") ||
      /^native_history_.*unsupported$/.test(code ?? ""))
    return say("unsupported");
  return say("failed");
};
