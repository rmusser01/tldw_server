import type { ChatStyleValues, ChatToolStateRecord } from "@/db/dexie/types"
import { useStoreChatModelSettings } from "@/store/model"
import { useStoreMessageOption } from "@/store/option"
import type { State } from "@/store/option/types"

/** What a chat keeps for its life, without its key and timestamp. */
export type ChatToolValues = Omit<ChatToolStateRecord, "history_id" | "updatedAt">

export const CHAT_STYLE_KEYS = [
  "temperature",
  "topP",
  "topK",
  "frequencyPenalty",
  "presencePenalty",
  "repeatPenalty"
] as const satisfies ReadonlyArray<keyof ChatStyleValues>

/** The model-store keys whose changes belong to the open chat's record. */
export const CHAT_TOOL_MODEL_KEYS = ["systemPrompt", "systemPromptTemplateId", ...CHAT_STYLE_KEYS] as const

/** True while /chat owns each chat's values (its flag is set); shared loaders skip their own prompt restore then. */
export const chatToolStateOwned = (): boolean =>
  useStoreChatModelSettings.getState().chatLevelKeys.length > 0

/** Reads the live values from the two stores. */
export function captureChatToolValues(): ChatToolValues {
  const option = useStoreMessageOption.getState()
  const model = useStoreChatModelSettings.getState()
  const style: ChatStyleValues = {}
  for (const key of CHAT_STYLE_KEYS) {
    if (typeof model[key] === "number") style[key] = model[key]
  }
  return {
    webSearch: Boolean(option.webSearch),
    toolChoice: option.toolChoice ?? "none",
    instructions: {
      systemPrompt: model.systemPrompt ?? "",
      templateId: model.systemPromptTemplateId ?? null,
      selectedSystemPrompt: option.selectedSystemPrompt ?? null
    },
    style
  }
}

/** Puts a chat's values into the live stores, which the send path already reads. */
export function applyChatToolValues(values: ChatToolValues): void {
  const option = useStoreMessageOption.getState()
  option.setWebSearch(values.webSearch)
  option.setToolChoice(values.toolChoice)
  // The selection first, then the typed text and template, as Instructions' Save does.
  option.setSelectedSystemPrompt(values.instructions.selectedSystemPrompt)
  const style = Object.fromEntries(CHAT_STYLE_KEYS.map((key) => [key, values.style[key]]))
  useStoreChatModelSettings.getState().updateSettings({
    systemPrompt: values.instructions.systemPrompt,
    systemPromptTemplateId: values.instructions.templateId ?? undefined,
    ...style
  })
}

/** A chat saved before per-chat values existed: defaults, plus its last used prompt. */
export function legacyChatToolValues(
  lastUsedPrompt?: { prompt_id?: string; prompt_content?: string } | null,
  libraryContent?: string | null
): ChatToolValues {
  return {
    webSearch: false,
    toolChoice: "none",
    instructions: {
      systemPrompt: lastUsedPrompt?.prompt_content || libraryContent || "",
      templateId: null,
      selectedSystemPrompt: lastUsedPrompt?.prompt_id || null
    },
    style: {}
  }
}

const TOOL_CHOICES: ReadonlyArray<ChatToolValues["toolChoice"]> = ["none", "auto", "required"]
const textOrNull = (value: unknown): string | null => (typeof value === "string" ? value : null)

/** A stored record's values, each field checked: an imported or damaged one opens with defaults where it is wrong. */
export function chatToolValuesFrom(record: Partial<ChatToolStateRecord>): ChatToolValues {
  const defaults = legacyChatToolValues(null)
  const instructions: Partial<Record<keyof ChatToolValues["instructions"], unknown>> =
    record.instructions && typeof record.instructions === "object" ? record.instructions : {}
  const style: ChatStyleValues = {}
  for (const key of CHAT_STYLE_KEYS) {
    const value = (record.style as Record<string, unknown> | undefined)?.[key]
    if (typeof value === "number" && Number.isFinite(value)) style[key] = value
  }
  return {
    webSearch: typeof record.webSearch === "boolean" ? record.webSearch : defaults.webSearch,
    toolChoice: TOOL_CHOICES.find((choice) => choice === record.toolChoice) ?? defaults.toolChoice,
    instructions: {
      systemPrompt: textOrNull(instructions.systemPrompt) ?? defaults.instructions.systemPrompt,
      templateId: textOrNull(instructions.templateId),
      selectedSystemPrompt: textOrNull(instructions.selectedSystemPrompt)
    },
    style
  }
}

/**
 * How a saved chat with no record arrived. "opened": the draft system's last transition was a
 * switch to this chat. "created": anything else (a bind, or a save that never moved the address),
 * so the draft's live values are this new chat's own.
 */
export function newChatArrival(
  state: Pick<State, "chatDraftTransition" | "chatDraftAddress" | "serverChatId">,
  historyId: string
): "opened" | "created" {
  const address = state.chatDraftAddress
  if (state.chatDraftTransition?.kind !== "switch" || !address) return "created"
  if (address.kind === "local" && address.id === historyId) return "opened"
  if (address.kind === "native" && address.id === state.serverChatId) return "opened"
  return "created"
}
