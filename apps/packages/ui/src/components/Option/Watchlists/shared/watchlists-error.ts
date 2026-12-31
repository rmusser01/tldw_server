import { formatErrorMessage } from "@/utils/format-error-message"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import { UndoOutcomeError } from "@/utils/server-error-message"

type ErrorSeverity = "warning" | "error"
type ErrorKind =
  | "network"
  | "dns"
  | "tls"
  | "timeout"
  | "validation"
  | "auth"
  | "rate_limit"
  | "not_found"
  | "server"
  | "unknown"

type Translator = (...args: any[]) => unknown

const toText = (value: unknown, fallback = ""): string =>
  typeof value === "string" && value.trim().length > 0 ? value : fallback

export const createWatchlistsUndoScopeChangedError = () =>
  Object.assign(createServicePromptScopeChangedError("Watchlists account changed"), { name: "AbortError" })

export interface WatchlistsMappedError {
  kind: ErrorKind
  severity: ErrorSeverity
  status: number | null
  title: string
  description: string
  rawMessage: string
}

interface MapWatchlistsErrorOptions {
  context: string
  fallbackMessage?: string
  operationLabel?: string
  t: Translator
}

const asRecord = (value: unknown): Record<string, unknown> | null => {
  if (typeof value === "object" && value !== null && !Array.isArray(value)) {
    return value as Record<string, unknown>
  }
  return null
}

const toFiniteNumber = (value: unknown): number | null => {
  const parsed =
    typeof value === "number"
      ? value
      : typeof value === "string"
        ? Number(value)
        : Number.NaN
  return Number.isFinite(parsed) ? parsed : null
}

export const getWatchlistsErrorStatus = (error: unknown): number | null => {
  const direct = asRecord(error)
  if (!direct) return null

  const directStatus = toFiniteNumber(direct.status)
  if (directStatus != null) return directStatus

  const response = asRecord(direct.response)
  if (response) {
    const responseStatus = toFiniteNumber(response.status)
    if (responseStatus != null) return responseStatus
  }

  const details = asRecord(direct.details)
  if (details) {
    const detailsStatus = toFiniteNumber(details.status)
    if (detailsStatus != null) return detailsStatus
  }

  return null
}

const classifyError = (status: number | null, rawMessage: string): ErrorKind => {
  const normalized = rawMessage.toLowerCase()

  if (
    status === 401 ||
    status === 403 ||
    normalized.includes("forbidden") ||
    normalized.includes("unauthorized") ||
    normalized.includes("permission denied") ||
    normalized.includes("token expired")
  ) {
    return "auth"
  }

  if (
    status === 429 ||
    normalized.includes("rate limit") ||
    normalized.includes("too many requests")
  ) {
    return "rate_limit"
  }

  if (status === 408 || status === 504) {
    return "timeout"
  }

  if (
    status === 400 ||
    status === 422 ||
    normalized.includes("validation error") ||
    normalized.includes("watchlists_validation_error") ||
    normalized.includes("invalid input") ||
    normalized.includes("invalid payload") ||
    normalized.includes("unprocessable")
  ) {
    return "validation"
  }

  if (status === 404) {
    return "not_found"
  }

  if (status != null && status >= 500) {
    return "server"
  }

  if (
    normalized.includes("dnsresolutionerror") ||
    normalized.includes("name resolution") ||
    normalized.includes("dns")
  ) {
    return "dns"
  }

  if (
    normalized.includes("tls") ||
    normalized.includes("ssl") ||
    normalized.includes("certificate")
  ) {
    return "tls"
  }

  if (
    normalized.includes("timeout") ||
    normalized.includes("timed out") ||
    normalized.includes("aborterror")
  ) {
    return "timeout"
  }

  if (
    normalized.includes("failed to fetch") ||
    normalized.includes("networkerror") ||
    normalized.includes("network request failed") ||
    normalized.includes("econnrefused") ||
    normalized.includes("offline") ||
    normalized.includes("unreachable") ||
    normalized.includes("cors")
  ) {
    return "network"
  }

  return "unknown"
}

const toSeverity = (kind: ErrorKind): ErrorSeverity => {
  if (
    kind === "auth" ||
    kind === "rate_limit" ||
    kind === "not_found" ||
    kind === "validation"
  ) {
    return "warning"
  }
  return "error"
}

const isGeneric = (value: string): boolean => {
  const normalized = value.trim().toLowerCase()
  if (!normalized) return true
  return (
    normalized === "request failed" ||
    normalized === "failed to load" ||
    normalized === "unknown error"
  )
}

const isPublishedTemplateReadOnlyError = (status: number | null, rawMessage: string): boolean => {
  const normalized = rawMessage.toLowerCase()
  return (
    normalized.includes("published_template_read_only") ||
    (status === 403 && normalized.includes("published") && normalized.includes("read-only"))
  )
}

const getNextStep = (
  kind: ErrorKind,
  t: Translator,
  context: string,
  status?: number | null,
  rawMessage = ""
): string => {
  if (isPublishedTemplateReadOnlyError(status ?? null, rawMessage)) {
    return toText(
      t(
        "watchlists:errors.next.publishedTemplateReadOnly",
        "Published default templates are read-only. Use Save as copy to create an editable template."
      ),
      "Published default templates are read-only. Use Save as copy to create an editable template."
    )
  }
  if (kind === "auth") {
    return toText(
      t(
        "watchlists:errors.next.auth",
        "Verify your login/API key permissions for {{context}}, then retry.",
        { context }
      ),
      "Verify your login/API key permissions for {{context}}, then retry."
    )
  }
  if (kind === "rate_limit") {
    return toText(
      t(
        "watchlists:errors.next.rateLimit",
        "Reduce monitor frequency or wait briefly before retrying.",
        { context }
      ),
      "Reduce monitor frequency or wait briefly before retrying."
    )
  }
  if (kind === "timeout") {
    return toText(
      t(
        "watchlists:errors.next.timeout",
        "Retry now. If this continues, reduce scope or schedule intensity.",
        { context }
      ),
      "Retry now. If this continues, reduce scope or schedule intensity."
    )
  }
  if (kind === "validation") {
    return toText(
      t(
        "watchlists:errors.next.validation",
        "Review highlighted values for {{context}}, then retry.",
        { context }
      ),
      "Review highlighted values for {{context}}, then retry."
    )
  }
  if (kind === "dns") {
    return toText(
      t(
        "watchlists:errors.next.dns",
        "Verify the source host resolves correctly and retry.",
        { context }
      ),
      "Verify the source host resolves correctly and retry."
    )
  }
  if (kind === "tls") {
    return toText(
      t(
        "watchlists:errors.next.tls",
        "Verify TLS certificate settings for the endpoint and retry.",
        { context }
      ),
      "Verify TLS certificate settings for the endpoint and retry."
    )
  }
  if (kind === "network") {
    return toText(
      t(
        "watchlists:errors.next.network",
        "Check server connection and try again.",
        { context }
      ),
      "Check server connection and try again."
    )
  }
  if (kind === "server") {
    return toText(
      t(
        "watchlists:errors.next.server",
        "Retry in a moment. If this keeps failing, check server logs.",
        { context }
      ),
      "Retry in a moment. If this keeps failing, check server logs."
    )
  }
  if (kind === "not_found") {
    return toText(
      t(
        "watchlists:errors.next.notFound",
        "Refresh the list and confirm the requested records still exist.",
        { context }
      ),
      "Refresh the list and confirm the requested records still exist."
    )
  }
  return toText(
    t(
      "watchlists:errors.next.generic",
      "Retry the request. If the problem continues, review server diagnostics.",
      { context }
    ),
    "Retry the request. If the problem continues, review server diagnostics."
  )
}

export const toWatchlistsUndoError = (error: unknown, t: Translator, context: string): unknown => {
  switch (getWatchlistsErrorStatus(error)) {
    case 404:
      return new UndoOutcomeError(getNextStep("not_found", t, context))
    case 410: {
      const fallback = "This Undo window ended. Refresh the list to see the latest changes."
      return new UndoOutcomeError(toText(t("common:undo.expired", fallback), fallback))
    }
    default:
      return error
  }
}

export const mapWatchlistsError = (
  error: unknown,
  options: MapWatchlistsErrorOptions
): WatchlistsMappedError => {
  const {
    context,
    fallbackMessage = "Request failed",
    operationLabel,
    t
  } = options
  const status = getWatchlistsErrorStatus(error)
  const rawMessage = formatErrorMessage(error, fallbackMessage)
  const kind = classifyError(status, rawMessage)
  const severity = toSeverity(kind)
  const operation =
    operationLabel ||
    toText(t("watchlists:errors.operation.load", "load"), "load")
  const title = toText(
    t("watchlists:errors.title", "Could not {{operation}} {{context}}.", {
      operation,
      context
    }),
    `Could not ${operation} ${context}.`
  )
  const nextStep = getNextStep(kind, t, context, status, rawMessage)
  const details = isGeneric(rawMessage)
    ? ""
    : toText(
        t("watchlists:errors.details", "Details: {{message}}", {
          message: rawMessage
        }),
        `Details: ${rawMessage}`
      )
  const description = details ? `${nextStep} ${details}` : nextStep

  return {
    kind,
    severity,
    status,
    title,
    description,
    rawMessage
  }
}
