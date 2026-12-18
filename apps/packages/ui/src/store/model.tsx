import { createWithEqualityFn } from "zustand/traditional"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import {
  mergeGlobalAndScopedSettings,
  normalizeModelSettingsScope,
  stripUndefinedScopedSettings
} from "./model-settings-scope"

/**
 * Chat model settings - state values only (no actions)
 */
export type ChatModelSettings = {
  // Inference parameters
  f16KV?: boolean;
  frequencyPenalty?: number;
  keepAlive?: string;
  logitsAll?: boolean;
  mirostat?: number;
  mirostatEta?: number;
  mirostatTau?: number;
  numBatch?: number;
  numCtx?: number;
  numGpu?: number;
  numGqa?: number;
  numKeep?: number;
  numPredict?: number;
  numThread?: number;
  penalizeNewline?: boolean;
  presencePenalty?: number;
  repeatLastN?: number;
  repeatPenalty?: number;
  ropeFrequencyBase?: number;
  ropeFrequencyScale?: number;
  temperature?: number;
  tfsZ?: number;
  topK?: number;
  topP?: number;
  typicalP?: number;
  useMLock?: boolean;
  useMMap?: boolean;
  useMlock?: boolean;
  vocabOnly?: boolean;
  seed?: number;
  minP?: number;

  // System configuration
  systemPrompt?: string;
  systemPromptTemplateId?: string;
  reasoningEffort?: string;
  thinking?: boolean;
  ocrLanguage?: string;

  // History & injection settings
  historyMessageLimit?: number;
  historyMessageOrder?: string;
  slashCommandInjectionMode?: string;

  // API configuration
  apiProvider?: string;
  extraHeaders?: string;
  extraBody?: string;
  llamaThinkingBudgetTokens?: number;
  llamaGrammarMode?: "none" | "library" | "inline";
  llamaGrammarId?: string;
  llamaGrammarInline?: string;
  llamaGrammarOverride?: string;

  // Response format
  jsonMode?: boolean;
};

/** Settings that belong to the chat in /chat, not to the model (opt-in; the side panel keeps per-model scoping). */
export const CHAT_LEVEL_SETTING_KEYS = ["systemPrompt", "systemPromptTemplateId", "temperature", "topP",
  "topK", "frequencyPenalty", "presencePenalty", "repeatPenalty"] as const

/**
 * Store type combining settings with actions
 */
type ChatModelSettingsStore = ChatModelSettings & {
  activeSettingsScope?: string
  globalSettings: ChatModelSettings
  scopedSettingsByModelKey: Record<string, Partial<ChatModelSettings>>
  /** Keys written to and read from `globalSettings` only, whatever the active model scope. */
  chatLevelKeys: readonly string[]
  /** While /chat owns chat-level keys: the shared values when it took them, put back when it lets go. */
  chatLevelBaseline?: ChatModelSettings
  /** A Prompts action for the next Chat draft, independent of the active model. */
  pendingChatPrompt?: { value?: string }
  setChatDraftPrompt: (value: string | undefined) => void
  setChatLevelKeys: (keys: readonly string[], prompt?: { value?: string }) => void

  setActiveSettingsScope: (scopeKey?: string | null) => void
  updateScopedSetting: <K extends keyof ChatModelSettings>(
    scopeKey: string,
    key: K,
    value: ChatModelSettings[K]
  ) => void
  getEffectiveSettings: (scopeKey?: string | null, updates?: Partial<ChatModelSettings>) => ChatModelSettings

  // Generic typed update method (replaces setX)
  updateSetting: <K extends keyof ChatModelSettings>(
    key: K,
    value: ChatModelSettings[K],
  ) => void;
  updateSettings: (updates: Partial<ChatModelSettings>) => void;
  reset: (apiProvider?: string) => void;

  // Individual setters (for backwards compatibility)
  setF16KV: (value: boolean) => void;
  setFrequencyPenalty: (value: number) => void;
  setKeepAlive: (value: string) => void;
  setLogitsAll: (value: boolean) => void;
  setMirostat: (value: number) => void;
  setMirostatEta: (value: number) => void;
  setMirostatTau: (value: number) => void;
  setNumBatch: (value: number) => void;
  setNumCtx: (value: number) => void;
  setNumGpu: (value: number) => void;
  setNumGqa: (value: number) => void;
  setNumKeep: (value: number) => void;
  setNumPredict: (value: number | undefined) => void;
  setNumThread: (value: number) => void;
  setPenalizeNewline: (value: boolean) => void;
  setPresencePenalty: (value: number) => void;
  setRepeatLastN: (value: number) => void;
  setRepeatPenalty: (value: number) => void;
  setRopeFrequencyBase: (value: number) => void;
  setRopeFrequencyScale: (value: number) => void;
  setTemperature: (value: number) => void;
  setTfsZ: (value: number) => void;
  setTopK: (value: number) => void;
  setTopP: (value: number) => void;
  setTypicalP: (value: number) => void;
  setUseMLock: (value: boolean) => void;
  setUseMMap: (value: boolean) => void;
  setUseMlock: (value: boolean) => void;
  setVocabOnly: (value: boolean) => void;
  setSeed: (value: number | undefined) => void;
  setMinP: (value: number) => void;
  setSystemPrompt: (value: string | undefined) => void;
  setReasoningEffort: (value: string) => void;
  setThinking: (value: boolean) => void;
  setOcrLanguage: (value: string) => void;
  setHistoryMessageLimit: (value: number) => void;
  setHistoryMessageOrder: (value: string) => void;
  setSlashCommandInjectionMode: (value: string) => void;
  setApiProvider: (value: string) => void;
  setExtraHeaders: (value: string) => void;
  setExtraBody: (value: string) => void;
  setLlamaThinkingBudgetTokens: (value: number | undefined) => void;
  setLlamaGrammarMode: (
    value: "none" | "library" | "inline" | undefined,
  ) => void;
  setLlamaGrammarId: (value: string | undefined) => void;
  setLlamaGrammarInline: (value: string | undefined) => void;
  setLlamaGrammarOverride: (value: string | undefined) => void;
  setJsonMode: (value: boolean | undefined) => void;
};

const INITIAL_STATE: ChatModelSettings = {
  f16KV: undefined,
  frequencyPenalty: undefined,
  keepAlive: undefined,
  logitsAll: undefined,
  mirostat: undefined,
  mirostatEta: undefined,
  mirostatTau: undefined,
  numBatch: undefined,
  numCtx: undefined,
  numGpu: undefined,
  numGqa: undefined,
  numKeep: undefined,
  numPredict: undefined,
  numThread: undefined,
  penalizeNewline: undefined,
  presencePenalty: undefined,
  repeatLastN: undefined,
  repeatPenalty: undefined,
  ropeFrequencyBase: undefined,
  ropeFrequencyScale: undefined,
  temperature: undefined,
  tfsZ: undefined,
  topK: undefined,
  topP: undefined,
  typicalP: undefined,
  useMLock: undefined,
  useMMap: undefined,
  useMlock: undefined,
  vocabOnly: undefined,
  seed: undefined,
  minP: undefined,
  systemPrompt: undefined,
  systemPromptTemplateId: undefined,
  reasoningEffort: undefined,
  thinking: undefined,
  ocrLanguage: undefined,
  historyMessageLimit: undefined,
  historyMessageOrder: undefined,
  slashCommandInjectionMode: undefined,
  apiProvider: undefined,
  extraHeaders: undefined,
  extraBody: undefined,
  llamaThinkingBudgetTokens: undefined,
  llamaGrammarMode: undefined,
  llamaGrammarId: undefined,
  llamaGrammarInline: undefined,
  llamaGrammarOverride: undefined,
  jsonMode: undefined,
};

const EMPTY_GLOBAL_SETTINGS: ChatModelSettings = {}

const trimScopeKey = (scopeKey?: string | null) => {
  if (typeof scopeKey !== "string") return undefined
  const trimmed = scopeKey.trim()
  if (trimmed.length === 0) return undefined

  const separatorIndex = trimmed.indexOf(":")
  if (separatorIndex <= 0 || separatorIndex === trimmed.length - 1) {
    return trimmed.toLowerCase()
  }

  return (
    normalizeModelSettingsScope(
      trimmed.slice(0, separatorIndex),
      trimmed.slice(separatorIndex + 1)
    ) ?? trimmed.toLowerCase()
  )
}

const withScopedSettings = (
  current: Record<string, Partial<ChatModelSettings>>,
  scopeKey: string,
  settings: Partial<ChatModelSettings>
) => {
  const next = { ...current }
  if (Object.keys(settings).length === 0) {
    delete next[scopeKey]
  } else {
    next[scopeKey] = settings
  }
  return next
}

const pickKeys = (settings: ChatModelSettings, keys: readonly string[]): ChatModelSettings =>
  Object.fromEntries(Object.entries(settings).filter(([key]) => keys.includes(key))) as ChatModelSettings

const withoutKeys = <T extends object>(settings: T, keys: readonly string[]): T => {
  const next = { ...settings }
  for (const key of keys) delete (next as Record<string, unknown>)[key]
  return next
}

const getEffectiveSettingsState = (
  globalSettings: ChatModelSettings,
  scopedSettingsByModelKey: Record<string, Partial<ChatModelSettings>>,
  activeSettingsScope?: string,
  chatLevelKeys: readonly string[] = []
): ChatModelSettings => {
  const scoped = activeSettingsScope ? scopedSettingsByModelKey[activeSettingsScope] : undefined
  return {
    ...INITIAL_STATE,
    // A chat-level key comes from the chat's value only, never from an older per-model one.
    ...mergeGlobalAndScopedSettings(globalSettings, scoped && withoutKeys(scoped, chatLevelKeys))
  }
}

type SettingsRouting = Pick<
  ChatModelSettingsStore,
  "globalSettings" | "scopedSettingsByModelKey" | "activeSettingsScope" | "chatLevelKeys"
>

/**
 * The one place every write goes through. Chat-level keys land in `globalSettings` (model scopes
 * keep their own values, masked while the keys are chat-level); the rest go to `scopeKey`
 * (the active scope by default) or, without one, global.
 */
const routeSettingsUpdate = (
  state: SettingsRouting,
  updates: Partial<ChatModelSettings>,
  scopeKey: string | undefined = trimScopeKey(state.activeSettingsScope)
) => {
  const normalizedUpdates = { ...updates }
  if (
    Object.prototype.hasOwnProperty.call(normalizedUpdates, "systemPrompt") &&
    String(normalizedUpdates.systemPrompt || "").trim().length === 0
  ) {
    normalizedUpdates.systemPromptTemplateId = undefined
  }
  const chatKeys = Object.keys(normalizedUpdates).filter((key) => state.chatLevelKeys.includes(key))
  const chatUpdates = Object.fromEntries(chatKeys.map((key) => [key, normalizedUpdates[key as keyof ChatModelSettings]]))
  const scopedUpdates = withoutKeys(normalizedUpdates, chatKeys)

  let globalSettings = state.globalSettings
  let scopedSettingsByModelKey = state.scopedSettingsByModelKey
  if (chatKeys.length > 0) {
    globalSettings = stripUndefinedScopedSettings({ ...globalSettings, ...chatUpdates })
  }
  if (Object.keys(scopedUpdates).length > 0) {
    if (scopeKey) {
      scopedSettingsByModelKey = withScopedSettings(
        scopedSettingsByModelKey,
        scopeKey,
        stripUndefinedScopedSettings({ ...(scopedSettingsByModelKey[scopeKey] || {}), ...scopedUpdates })
      )
    } else {
      globalSettings = stripUndefinedScopedSettings({ ...globalSettings, ...scopedUpdates })
    }
  }

  return {
    globalSettings,
    scopedSettingsByModelKey,
    ...getEffectiveSettingsState(
      globalSettings,
      scopedSettingsByModelKey,
      trimScopeKey(state.activeSettingsScope),
      state.chatLevelKeys
    )
  }
}

const applyActiveSettingsUpdate = (
  state: SettingsRouting,
  updates: Partial<ChatModelSettings>
) => routeSettingsUpdate(state, updates)

export const useStoreChatModelSettings = createWithEqualityFn<ChatModelSettingsStore>(
  (set, get) => ({
    ...INITIAL_STATE,
    activeSettingsScope: undefined,
    globalSettings: EMPTY_GLOBAL_SETTINGS,
    scopedSettingsByModelKey: {},
    chatLevelKeys: [],

    setChatDraftPrompt: (value) =>
      set((state) => {
        if (state.chatLevelKeys.length) {
          return applyActiveSettingsUpdate(state, { systemPrompt: value, systemPromptTemplateId: undefined })
        }
        // Selecting a library id still retires the previous temporary override.
        const cleared = value === undefined ? applyActiveSettingsUpdate(state, { systemPrompt: undefined }) : {}
        return { ...cleared, pendingChatPrompt: { value } }
      }),

    setChatLevelKeys: (keys, prompt) =>
      set((state) => {
        // Restore shared settings on exit, keeping explicit draft instructions out of other pages.
        const handoff = prompt ?? state.pendingChatPrompt
        let { globalSettings, chatLevelBaseline } = state
        if (keys.length > 0 && state.chatLevelKeys.length === 0) {
          chatLevelBaseline = pickKeys(globalSettings, keys)
          if (handoff) {
            globalSettings = stripUndefinedScopedSettings({
              ...globalSettings, systemPrompt: handoff.value, systemPromptTemplateId: undefined
            })
          }
        } else if (keys.length === 0 && state.chatLevelKeys.length > 0) {
          globalSettings = { ...withoutKeys(globalSettings, state.chatLevelKeys), ...chatLevelBaseline }
          chatLevelBaseline = undefined
        }
        return {
          chatLevelKeys: keys,
          pendingChatPrompt: undefined,
          globalSettings,
          chatLevelBaseline,
          ...getEffectiveSettingsState(globalSettings, state.scopedSettingsByModelKey, state.activeSettingsScope, keys)
        }
      }),
    setActiveSettingsScope: (scopeKey) =>
      set((state) => {
        const activeSettingsScope = trimScopeKey(scopeKey)
        if (state.activeSettingsScope === activeSettingsScope) return state

        return {
          activeSettingsScope,
          ...getEffectiveSettingsState(
            state.globalSettings,
            state.scopedSettingsByModelKey,
            activeSettingsScope,
            state.chatLevelKeys
          )
        }
      }),
    updateScopedSetting: (scopeKey, key, value) =>
      set((state) => {
        const normalizedScopeKey = trimScopeKey(scopeKey)
        if (!normalizedScopeKey) return state
        return routeSettingsUpdate(state, { [key]: value }, normalizedScopeKey)
      }),
    getEffectiveSettings: (scopeKey, updates) => {
      const state = get()
      const activeSettingsScope = trimScopeKey(scopeKey) || state.activeSettingsScope
      const projected = updates
        ? { ...state, ...applyActiveSettingsUpdate({ ...state, activeSettingsScope }, updates) }
        : state
      return getEffectiveSettingsState(
        projected.globalSettings,
        projected.scopedSettingsByModelKey,
        activeSettingsScope,
        state.chatLevelKeys
      )
    },

    // Generic typed update methods
    updateSetting: (key, value) =>
      set((state) => applyActiveSettingsUpdate(state, { [key]: value })),
    updateSettings: (updates) =>
      set((state) => applyActiveSettingsUpdate(state, updates)),
    reset: (apiProvider) =>
      set({
        ...INITIAL_STATE,
        apiProvider,
        activeSettingsScope: undefined,
        globalSettings: apiProvider === undefined ? EMPTY_GLOBAL_SETTINGS : { apiProvider },
        scopedSettingsByModelKey: {},
        // Everything starts over, so nothing set aside comes back either.
        pendingChatPrompt: undefined,
        chatLevelBaseline: undefined
      }),

    // Individual setters
    setF16KV: (value) => set((state) => applyActiveSettingsUpdate(state, { f16KV: value })),
    setFrequencyPenalty: (value) =>
      set((state) =>
        applyActiveSettingsUpdate(state, { frequencyPenalty: value })
      ),
    setKeepAlive: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { keepAlive: value })),
    setLogitsAll: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { logitsAll: value })),
    setMirostat: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { mirostat: value })),
    setMirostatEta: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { mirostatEta: value })),
    setMirostatTau: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { mirostatTau: value })),
    setNumBatch: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { numBatch: value })),
    setNumCtx: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { numCtx: value })),
    setNumGpu: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { numGpu: value })),
    setNumGqa: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { numGqa: value })),
    setNumKeep: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { numKeep: value })),
    setNumPredict: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { numPredict: value })),
    setNumThread: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { numThread: value })),
    setPenalizeNewline: (value) =>
      set((state) =>
        applyActiveSettingsUpdate(state, { penalizeNewline: value })
      ),
    setPresencePenalty: (value) =>
      set((state) =>
        applyActiveSettingsUpdate(state, { presencePenalty: value })
      ),
    setRepeatLastN: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { repeatLastN: value })),
    setRepeatPenalty: (value) =>
      set((state) =>
        applyActiveSettingsUpdate(state, { repeatPenalty: value })
      ),
    setRopeFrequencyBase: (value) =>
      set((state) =>
        applyActiveSettingsUpdate(state, { ropeFrequencyBase: value })
      ),
    setRopeFrequencyScale: (value) =>
      set((state) =>
        applyActiveSettingsUpdate(state, { ropeFrequencyScale: value })
      ),
    setTemperature: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { temperature: value })),
    setTfsZ: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { tfsZ: value })),
    setTopK: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { topK: value })),
    setTopP: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { topP: value })),
    setTypicalP: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { typicalP: value })),
    setUseMLock: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { useMLock: value })),
    setUseMMap: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { useMMap: value })),
    setUseMlock: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { useMlock: value })),
    setVocabOnly: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { vocabOnly: value })),
    setSeed: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { seed: value })),
    setMinP: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { minP: value })),
    setSystemPrompt: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { systemPrompt: value })),
    setReasoningEffort: (value) =>
      set((state) =>
        applyActiveSettingsUpdate(state, { reasoningEffort: value })
      ),
    setThinking: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { thinking: value })),
    setOcrLanguage: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { ocrLanguage: value })),
    setHistoryMessageLimit: (value) =>
      set((state) =>
        applyActiveSettingsUpdate(state, { historyMessageLimit: value })
      ),
    setHistoryMessageOrder: (value) =>
      set((state) =>
        applyActiveSettingsUpdate(state, { historyMessageOrder: value })
      ),
    setSlashCommandInjectionMode: (value) =>
      set((state) =>
        applyActiveSettingsUpdate(state, { slashCommandInjectionMode: value })
      ),
    setApiProvider: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { apiProvider: value })),
    setExtraHeaders: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { extraHeaders: value })),
    setExtraBody: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { extraBody: value })),
    setLlamaThinkingBudgetTokens: (value) =>
      set((state) =>
        applyActiveSettingsUpdate(state, { llamaThinkingBudgetTokens: value })
      ),
    setLlamaGrammarMode: (value) =>
      set((state) =>
        applyActiveSettingsUpdate(state, { llamaGrammarMode: value })
      ),
    setLlamaGrammarId: (value) =>
      set((state) =>
        applyActiveSettingsUpdate(state, { llamaGrammarId: value })
      ),
    setLlamaGrammarInline: (value) =>
      set((state) =>
        applyActiveSettingsUpdate(state, { llamaGrammarInline: value })
      ),
    setLlamaGrammarOverride: (value) =>
      set((state) =>
        applyActiveSettingsUpdate(state, { llamaGrammarOverride: value })
      ),
    setJsonMode: (value) =>
      set((state) => applyActiveSettingsUpdate(state, { jsonMode: value }))
  })
)

const stopWatchingAccount = watchChatAccountChanges((invalidated) => {
  if (!invalidated) return
  // Inactive models must not resurrect another account's instructions later.
  const withoutPrompt = (settings: ChatModelSettings): ChatModelSettings => {
    const next = { ...settings }
    delete next.systemPrompt
    delete next.systemPromptTemplateId
    return next
  }
  useStoreChatModelSettings.setState((state) => ({
    systemPrompt: undefined,
    systemPromptTemplateId: undefined,
    globalSettings: withoutPrompt(state.globalSettings),
    pendingChatPrompt: undefined,
    chatLevelBaseline: state.chatLevelBaseline && withoutPrompt(state.chatLevelBaseline),
    scopedSettingsByModelKey: Object.fromEntries(
      Object.entries(state.scopedSettingsByModelKey).map(([key, settings]) => [key, withoutPrompt(settings)])
    )
  }))
})
const hot = (import.meta as { hot?: { dispose: (callback: () => void) => void } }).hot
hot?.dispose(stopWatchingAccount)

// Expose for Playwright tests and debugging (development only)
if (typeof window !== "undefined" && import.meta?.env?.DEV) {
  (window as any).__tldw_useStoreChatModelSettings = useStoreChatModelSettings;
}
