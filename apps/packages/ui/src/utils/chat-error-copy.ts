import { isRequestConfigScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import type { ChatErrorPayload } from "@/utils/chat-error-message"

const scopeChangedCode = "request_config_scope_changed"

/** Legacy clients report the scope change as an exact message without an HTTP status. */
export const getChatRequestScopeChangedCopy = (
  error: unknown,
  t: (key: string, fallback: string) => string
) => {
  const record = typeof error === "object" && error !== null
    ? error as { message?: unknown; status?: unknown; statusCode?: unknown }
    : null
  const message = record ? record.message : error
  const legacyScopeChange = record?.status == null &&
    record?.statusCode == null &&
    typeof message === "string" &&
    message.trim() === scopeChangedCode
  if (!legacyScopeChange && !isRequestConfigScopeChangedError(error)) return null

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
