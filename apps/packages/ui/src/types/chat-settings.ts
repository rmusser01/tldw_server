export type ChatMenuDensity = "comfortable" | "compact"
export type ChatRichTextMode = "safe_markdown" | "st_compat"
export type ChatRichTextStylePreset =
  | "default"
  | "muted"
  | "high_contrast"
  | "custom"
export type ChatRichTextColorOption =
  | "default"
  | "text"
  | "muted"
  | "primary"
  | "accent"
  | "success"
  | "warn"
  | "danger"
export type ChatRichTextFontOption = "default" | "sans" | "serif" | "mono"

export interface ChatSettingsConfig {
  copilotResumeLastChat: boolean
  defaultChatWithWebsite: boolean
  webUIResumeLastChat: boolean
  restoreLastChatModel: boolean
  hideCurrentChatModelSettings: boolean
  hideQuickChatHelper: boolean
  titleGenEnabled: boolean
  checkWideMode: boolean
  openReasoning: boolean
  userChatBubble: boolean
  autoCopyResponseToClipboard: boolean
  useMarkdownForUserMessage: boolean
  renderMermaidDiagrams: boolean
  chatRichTextMode: ChatRichTextMode
  chatRichTextStylePreset: ChatRichTextStylePreset
  chatRichItalicColor: ChatRichTextColorOption
  chatRichItalicFont: ChatRichTextFontOption
  chatRichBoldColor: ChatRichTextColorOption
  chatRichBoldFont: ChatRichTextFontOption
  chatRichQuoteTextColor: ChatRichTextColorOption
  chatRichQuoteFont: ChatRichTextFontOption
  chatRichQuoteBorderColor: ChatRichTextColorOption
  chatRichQuoteBackgroundColor: ChatRichTextColorOption
  copyAsFormattedText: boolean
  tabMentionsEnabled: boolean
  pasteLargeTextAsFile: boolean
  sidepanelTemporaryChat: boolean
  menuDensity: ChatMenuDensity
  chatUserTextColor: string
  chatAssistantTextColor: string
  chatUserTextFont: string
  chatAssistantTextFont: string
  chatUserTextSize: "sm" | "md" | "lg"
  chatAssistantTextSize: "sm" | "md" | "lg"
  removeReasoningTagFromCopy: boolean
  promptSearchIncludeServer: boolean
  stickyChatInput: boolean
  allowExternalImages: boolean
  maxToolCallsPerTurn: number
}

export const DEFAULT_CHAT_SETTINGS: ChatSettingsConfig = {
  copilotResumeLastChat: false,
  defaultChatWithWebsite: false,
  webUIResumeLastChat: false,
  restoreLastChatModel: false,
  hideCurrentChatModelSettings: false,
  hideQuickChatHelper: false,
  titleGenEnabled: false,
  checkWideMode: false,
  openReasoning: false,
  userChatBubble: true,
  autoCopyResponseToClipboard: false,
  useMarkdownForUserMessage: false,
  renderMermaidDiagrams: true,
  chatRichTextMode: "safe_markdown",
  chatRichTextStylePreset: "default",
  chatRichItalicColor: "default",
  chatRichItalicFont: "default",
  chatRichBoldColor: "default",
  chatRichBoldFont: "default",
  chatRichQuoteTextColor: "default",
  chatRichQuoteFont: "default",
  chatRichQuoteBorderColor: "default",
  chatRichQuoteBackgroundColor: "default",
  copyAsFormattedText: false,
  tabMentionsEnabled: false,
  pasteLargeTextAsFile: false,
  sidepanelTemporaryChat: false,
  menuDensity: "comfortable",
  chatUserTextColor: "default",
  chatAssistantTextColor: "default",
  chatUserTextFont: "default",
  chatAssistantTextFont: "default",
  chatUserTextSize: "md",
  chatAssistantTextSize: "md",
  removeReasoningTagFromCopy: true,
  promptSearchIncludeServer: false,
  stickyChatInput: false,
  allowExternalImages: false,
  maxToolCallsPerTurn: 250
}

export const MAX_TOOL_CALLS_PER_TURN_KEY = "maxToolCallsPerTurn"

export const normalizeMaxToolCallsPerTurn = (value: unknown): number | undefined => {
  if (typeof value === "number" && Number.isFinite(value)) {
    const truncated = Math.trunc(value)
    return truncated >= 1 ? truncated : undefined
  }
  if (typeof value === "string") {
    const trimmed = value.trim()
    if (!trimmed) return undefined
    const parsed = Number(trimmed)
    if (Number.isFinite(parsed)) {
      const truncated = Math.trunc(parsed)
      return truncated >= 1 ? truncated : undefined
    }
  }
  return undefined
}

/**
 * The side panel is short, so its composer stays pinned below the messages
 * unless the user turns it off (XS-09). It has its own storage key: the
 * full-page `stickyChatInput` setting defaults to off, and sharing that key
 * made Settings show Off while the side panel behaved as On.
 */
export const SIDEPANEL_STICKY_CHAT_INPUT_KEY = "sidepanelStickyChatInput"
export const SIDEPANEL_STICKY_CHAT_INPUT_DEFAULT = true
