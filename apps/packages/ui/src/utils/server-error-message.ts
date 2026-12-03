import { classifyBackendUnreachableError } from "@/services/backend-unreachable"
import { isRequestConfigScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import { formatErrorMessage } from "@/utils/format-error-message"

const MAX_ERROR_LENGTH = 220
type RequestErrorTranslator = (key: string, options: { defaultValue: string }) => string

const requestRecoveryCopy = {
  signInAgain: "Sign in again or check your API key in Settings.",
  forbidden: "Your account does not have permission for this action.",
  tooLarge: "Try again with less content.",
  rateLimited: "Wait a moment and try again.",
  scopeChanged: "The active server or account changed. Reopen the page and try again.",
  connection: "Check the server connection and try again.",
  retry: "Try again.",
  reattach: "Remove the file and attach it again.",
  checkCharacterFile: "Check that the file is a valid character card, or choose another file.",
  reviewCharacterImport: "Check the character list before importing again.",
  reloadCharacterList: "Reload the character list before trying again.",
  reviewSavedReplyNote: "Check Notes before trying again.",
  reviewSavedReplyFlashcard: "Check Flashcards and Notes before trying again.",
  reopenChatForSave: "Reopen this chat and try again.",
  reviewChatSave: "Check your chat history before trying again.",
  reviewFollowUpResearch: "Check linked research runs before starting another."
}

type RequestRecovery = keyof typeof requestRecoveryCopy

const requestRecoveryByStatus: Partial<Record<number, RequestRecovery>> = {
  401: "signInAgain",
  403: "forbidden",
  413: "tooLarge",
  429: "rateLimited"
}

/** Combine an action summary with a recovery hint from the shared request classification. */
export const formatServerRequestErrorToast = (
  error: unknown,
  summary: string,
  translate: RequestErrorTranslator,
  defaultRecovery: RequestRecovery = "retry",
  options?: { connectionRecovery?: RequestRecovery }
): string => {
  const failure = classifyBackendUnreachableError(error)
  const connectionIssue = failure.kind === "backend_unreachable" &&
    failure.subtype !== "timeout" && failure.subtype !== "server_error"
  const recovery = isRequestConfigScopeChangedError(error)
    ? "scopeChanged"
    : requestRecoveryByStatus[failure.status ?? 0] ??
      (connectionIssue ? options?.connectionRecovery ?? "connection" : defaultRecovery)
  return `${summary} ${translate(`common:requestError.${recovery}`, {
    defaultValue: requestRecoveryCopy[recovery]
  })}`
}

export const describeAttachmentCheckError = (error: unknown, translate: RequestErrorTranslator): string =>
  formatServerRequestErrorToast(error, translate("common:requestError.attachmentCheckFailed", {
    defaultValue: "Could not check this attachment."
  }), translate, "reattach")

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

export const describeChatRequestError = (error: unknown, translate: RequestErrorTranslator): string =>
  formatServerRequestErrorToast(error, translate("common:requestError.chatRequestFailed", {
    defaultValue: "Could not complete the chat request."
  }), translate)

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
