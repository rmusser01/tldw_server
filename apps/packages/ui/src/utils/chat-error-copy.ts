import type { ChatErrorPayload } from "@/utils/chat-error-message"
import { reportsScopeChange, scopeChangedCode } from "./request-scope-copy"

export const getChatRequestScopeChangedCopy = (
  error: unknown,
  t: (key: string, fallback: string) => string
) => {
  if (!reportsScopeChange(error)) return null

  return {
    summary: t("common:error.chatRequestScopeChangedSummary", "The chat or its connection changed."),
    hint: t("common:error.chatRequestScopeChangedHint", "Check your server and sign-in, then open the chat or draft you want to use."),
    detail: scopeChangedCode
  }
}

// Reply, clipboard and speech actions must never include the diagnostics.
export const formatChatErrorActionText = (
  { summary, hint }: ChatErrorPayload,
  t: (key: string, fallback: string) => string
) => [summary, hint].filter(Boolean).join("\n").trim() ||
  t("common:requestError.chatRequestFailed", "Could not complete the chat request.")
