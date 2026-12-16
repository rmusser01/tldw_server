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

export const formatChatErrorActionText = ({ summary, hint, detail }: ChatErrorPayload) => {
  const publicDetail = detail === scopeChangedCode ? "" : detail
  return [summary, hint, publicDetail].filter(Boolean).join("\n")
}
