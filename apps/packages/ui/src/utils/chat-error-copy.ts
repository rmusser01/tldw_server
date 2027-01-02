import { publicChatErrorText, type ChatErrorPayload } from "./chat-error-payload"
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
  payload: ChatErrorPayload | null,
  t: (key: string, fallback: string) => string
) => (payload && publicChatErrorText(payload)) ||
  t("common:requestError.chatRequestFailed", "Could not complete the chat request.")
