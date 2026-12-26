import i18n from "i18next"
import { formatErrorMessage } from "@/utils/format-error-message"
import { parseBillingLimitError } from "@/utils/billing-error"
import { sanitizeServerErrorMessage } from "@/utils/server-error-message"
import { getChatRequestScopeChangedCopy } from "@/utils/chat-error-copy"
import { ChatStreamTimeoutError } from "@/services/tldw/chat-timeouts"
import { chatProviderFailureKind } from "@/utils/chat-model-readiness"

export const TLDW_ERROR_BUBBLE_PREFIX = "__tldw_error__:"

// Only this local pretransport error can establish that server Retry is not
// required. A provider's matching message or arbitrary object cannot do so.
export class ImageSupportUnconfirmedError extends Error {
  constructor(readonly serverRetryRequired: boolean) {
    super("Image support is not confirmed for this model.")
    this.name = "ImageSupportUnconfirmedError"
  }
}

export type ChatErrorPayload = {
  summary: string
  hint: string
  detail: string
  provider?: string
  upgradeUrl?: string
  category?: string
  recoveryAction?: "open-model-selector" | "open-model-settings"
  recoveryLabel?: string
  serverRetryRequired?: boolean
}

export const encodeChatErrorPayload = (payload: ChatErrorPayload): string =>
  `${TLDW_ERROR_BUBBLE_PREFIX}${JSON.stringify(payload)}`

const providerKey = (value: unknown): string | undefined =>
  typeof value === "string" && /^[a-z0-9][a-z0-9._-]{0,63}$/i.test(value) ? value : undefined

export const decodeChatErrorPayload = (
  message: string
): ChatErrorPayload | null => {
  if (!message || !message.startsWith(TLDW_ERROR_BUBBLE_PREFIX)) {
    return null
  }
  const raw = message.slice(TLDW_ERROR_BUBBLE_PREFIX.length)
  try {
    const parsed = JSON.parse(raw)
    if (!parsed || typeof parsed.summary !== "string" || typeof parsed.hint !== "string") {
      return null
    }
    return {
      summary: parsed.summary,
      hint: parsed.hint,
      detail: typeof parsed.detail === "string" ? parsed.detail : "",
      provider: providerKey(parsed.provider),
      upgradeUrl: typeof parsed.upgradeUrl === "string" ? parsed.upgradeUrl : undefined,
      category: typeof parsed.category === "string" ? parsed.category : undefined,
      recoveryAction:
        parsed.recoveryAction === "open-model-selector" ||
        parsed.recoveryAction === "open-model-settings"
          ? parsed.recoveryAction
          : undefined,
      recoveryLabel:
        typeof parsed.recoveryLabel === "string" ? parsed.recoveryLabel : undefined,
      serverRetryRequired:
        typeof parsed.serverRetryRequired === "boolean" ? parsed.serverRetryRequired : undefined,
    }
  } catch {
    return null
  }
}

const interpolate = (text: string, values: Record<string, string>): string =>
  text.replace(/\{\{(\w+)\}\}/g, (match, name: string) => values[name] ?? match)

const translateErrorText = (
  key: string,
  fallback: string,
  values: Record<string, string> = {}
): string => {
  const translated = i18n.t(key, fallback, values)
  return typeof translated === "string" && translated.trim().length > 0
    ? translated
    : interpolate(fallback, values)
}

const findRecoveryServerError = (error: unknown): unknown => {
  const seen = new Set<unknown>()
  let current = error
  while (current && typeof current === "object" && !seen.has(current)) {
    seen.add(current)
    const record = current as {
      details?: { detail?: unknown }
      detail?: unknown
      cause?: unknown
      status?: unknown
    }
    if (record.status === 413 || [record, record.details, record.details?.detail, record.detail].some(
      value => value && typeof value === "object" &&
        (value as { error_code?: unknown }).error_code === "model_not_available"
    )) return current
    current = record.cause
  }
  return undefined
}

/** What the failing request was for, when the caller knows it. */
export type ChatErrorContext = {
  /** The model's one-line label, e.g. "gemma3:1b (Ollama)" (formatChatModelLabel). */
  modelLabel?: string
  provider?: string
}

export const getChatProviderErrorPayload = (error: unknown, context: ChatErrorContext): ChatErrorPayload | null => {
  const kind = chatProviderFailureKind(error, context.provider)
  if (!kind) return null
  const model = context.modelLabel?.trim()
  const provider = kind === "gateway" ? undefined : providerKey(context.provider)
  if (kind === "credentials" || kind === "rate-limit") {
    const values = { model: model || translateErrorText("common:error.selectedModel", "the selected model") }
    if (kind === "credentials") {
      return {
        provider,
        summary: translateErrorText("common:error.providerKeySummary", "The provider rejected the credentials for {{model}}.", values),
        hint: translateErrorText("common:error.providerKeyHint", "Check the provider key and its access to this model, then retry."),
        detail: "",
        recoveryAction: "open-model-settings",
        recoveryLabel: translateErrorText("common:error.openModelSettings", "Open model settings")
      }
    }
    return {
      provider,
      summary: translateErrorText("common:error.providerQuotaSummary", "The provider reached a rate limit or quota for {{model}}.", values),
      hint: translateErrorText("common:error.providerQuotaHint", "Check the provider's quota or billing. For a temporary rate limit, retry later or switch models."),
      detail: "",
      recoveryAction: "open-model-selector",
      recoveryLabel: translateErrorText("common:error.switchModel", "Switch model")
    }
  }
  return {
    provider,
    summary: model
      ? translateErrorText("common:error.providerUnavailableSummary", "Couldn't reach {{model}}.", { model })
      : translateErrorText("common:error.providerUnavailableSummaryGeneric", "Couldn't reach this model's provider."),
    hint: kind === "provider"
      ? translateErrorText("common:error.providerUnavailableHint", "Your tldw server is fine, but this model's provider didn't respond. Start the provider or switch models.")
      : translateErrorText("common:error.gatewayUnavailableHint", "The model's provider, or a proxy in front of your tldw server, didn't respond. Check that both are running, or switch models."),
    detail: kind === "gateway" ? sanitizeServerErrorMessage(error, "Gateway unavailable.") : "",
    recoveryAction: "open-model-selector",
    recoveryLabel: translateErrorText("common:error.switchModel", "Switch model")
  }
}

export const buildFriendlyErrorMessage = (
  rawError: unknown,
  context: ChatErrorContext = {}
): string => {
  let detail = formatErrorMessage(rawError, "Request failed")
  const lower = detail.toLowerCase()
  // Ordinary chat wraps the direct transport error in Error.cause. Preserve
  // its model-selection guidance without changing unrelated error handling.
  const recoveryError = findRecoveryServerError(rawError)
  const tooLarge = (recoveryError as { status?: unknown } | undefined)?.status === 413
  const modelUnavailable = tooLarge ? undefined : recoveryError

  if (tooLarge) {
    return encodeChatErrorPayload({
      summary: translateErrorText("common:error.friendlyMessageTooLargeSummary", "Your message is too large."),
      hint: translateErrorText("common:error.friendlyMessageTooLargeHint", "Use a smaller image or shorten your message, then try again."),
      detail: sanitizeServerErrorMessage(recoveryError, "Your message is too large.")
    })
  }

  if (rawError instanceof ChatStreamTimeoutError) {
    const startup = rawError.phase === "startup"
    const modelLabel = context.modelLabel?.trim()
    return encodeChatErrorPayload({
      // A reply that never started names its model and the wait (CM-06).
      summary: startup && modelLabel
        ? translateErrorText(
            "common:error.chatStartupTimeoutModelSummary",
            "No response from {{model}} after {{seconds}} seconds.",
            { model: modelLabel, seconds: String(Math.round(rawError.timeoutMs / 1_000)) }
          )
        : translateErrorText(
            startup ? "common:error.chatStartupTimeoutSummary" : "common:error.chatIdleTimeoutSummary",
            startup ? "The model did not start responding in time." : "The response stopped progressing."
          ),
      hint: translateErrorText(
        startup ? "common:error.chatStartupTimeoutHint" : "common:error.chatIdleTimeoutHint",
        startup
          ? "Retry, or adjust Chat startup timeout in Settings → tldw server → Advanced timeouts."
          : "Retry or continue from the partial response. To allow longer pauses, adjust Chat stream idle timeout in Settings."
      ),
      detail
    })
  }

  if (rawError instanceof ImageSupportUnconfirmedError) {
    return encodeChatErrorPayload({
      summary: translateErrorText(
        "common:error.imageSupportUnconfirmedSummary",
        "Image support is not confirmed for this model."
      ),
      hint: translateErrorText(
        "common:error.imageSupportUnconfirmedHint",
        "Choose a model that supports images, or start a new text-only conversation."
      ),
      detail,
      recoveryAction: "open-model-selector",
      recoveryLabel: translateErrorText(
        "common:error.chooseAnotherModel",
        "Choose another model"
      ),
      serverRetryRequired: rawError.serverRetryRequired
    })
  }

  const scopeChanged = getChatRequestScopeChangedCopy(rawError, translateErrorText)
  if (scopeChanged) return encodeChatErrorPayload(scopeChanged)

  const providerFailure = getChatProviderErrorPayload(rawError, context)
  if (providerFailure) return encodeChatErrorPayload(providerFailure)

  let summary: string
  let hint: string
  let recoveryAction: ChatErrorPayload["recoveryAction"] | undefined
  let recoveryLabel: string | undefined

  if (lower.includes("invalid x-api-key")) {
    summary = translateErrorText("common:error.unattributedKeySummary", "An API key was rejected.")
    hint = translateErrorText("common:error.unattributedKeyHint", "Check the key used for this request, then retry.")
    detail = ""
  } else if (
    modelUnavailable ||
    lower.includes("model_not_available") ||
    lower.includes("not a valid model id") ||
    lower.includes("invalid model id") ||
    lower.includes("model_not_found") ||
    lower.includes("no such model")
  ) {
    detail = sanitizeServerErrorMessage(modelUnavailable ?? rawError, "The selected model is not available.")
    summary = translateErrorText(
      "common:error.friendlyModelUnavailableSummary",
      "The selected model is not available."
    )
    hint = translateErrorText(
      "common:error.friendlyModelUnavailableHint",
      "Choose a different model or refresh the model list, then try again."
    )
    recoveryAction = "open-model-selector"
    recoveryLabel = translateErrorText(
      "common:error.chooseAnotherModel",
      "Choose another model"
    )
  } else if (
    lower.includes("/api/v1/files/create") &&
    (lower.includes("body.file_type") ||
      lower.includes("file_type") ||
      lower.includes("unsupported_file_type") ||
      lower.includes("unsupported_export_format"))
  ) {
    summary = translateErrorText(
      "common:error.imageArtifactsUnsupportedSummary",
      "Your tldw server doesn't support image generation yet."
    )
    hint = translateErrorText(
      "common:error.imageArtifactsUnsupportedHint",
      "Update to a tldw_server2 build with file artifacts enabled, then try again."
    )
  } else if (lower.includes("image_backend_unavailable")) {
    summary = translateErrorText(
      "common:error.imageBackendUnavailableSummary",
      "Image generation isn't available on your server."
    )
    hint = translateErrorText(
      "common:error.imageBackendUnavailableHint",
      "Enable an image backend (e.g., Flux-Klein or ZTurbo) in your tldw server config, then try again."
    )
  } else if (
    lower.includes("no_provider_configured") ||
    lower.includes("no llm providers are configured") ||
    lower.includes("no providers configured") ||
    lower.includes("provider_not_configured") ||
    (lower.includes("provider") &&
      (lower.includes("not configured") || lower.includes("no api key")))
  ) {
    summary = translateErrorText(
      "common:error.friendlyNoProviderSummary",
      "No LLM provider is configured on your server."
    )
    hint = translateErrorText(
      "common:error.friendlyNoProviderHint",
      "Add an API key for OpenAI, Anthropic, or another provider in your server's .env file, then restart the server and try again."
    )
  } else if (lower.includes("stream timeout: no updates received")) {
    summary = translateErrorText(
      "common:error.friendlyTimeoutSummary",
      "Your chat timed out."
    )
    hint = translateErrorText(
      "common:error.friendlyTimeoutHint",
      "The server stopped streaming responses. Try again, or open Health & diagnostics to check server status."
    )
  } else if (
    lower.includes("no response text was returned") ||
    lower.includes("empty response")
  ) {
    summary = translateErrorText(
      "common:error.friendlyEmptyResponseSummary",
      "No response was returned."
    )
    hint = translateErrorText(
      "common:error.friendlyEmptyResponseHint",
      "The model finished without text. Retry, or choose a different model."
    )
    recoveryAction = "open-model-selector"
    recoveryLabel = translateErrorText(
      "common:error.chooseAnotherModel",
      "Choose another model"
    )
  } else if (
    lower.includes("chunkererror") ||
    lower.includes("chunker error") ||
    lower.includes("chunking failed") ||
    lower.includes("unable to chunk")
  ) {
    summary = translateErrorText(
      "common:error.friendlyChunkerSummary",
      "This file couldn't be processed."
    )
    hint = translateErrorText(
      "common:error.friendlyChunkerHint",
      "The server had trouble splitting the file into chunks. Try a different format or a smaller file."
    )
  } else if (
    lower.includes("timeouterror") ||
    lower.includes("timed out") ||
    lower.includes("request timeout") ||
    lower.includes("gateway timeout") ||
    lower.includes("504")
  ) {
    summary = translateErrorText(
      "common:error.friendlyProcessingTimeoutSummary",
      "Processing took too long."
    )
    hint = translateErrorText(
      "common:error.friendlyProcessingTimeoutHint",
      "Try a smaller file, or increase the timeout in Settings."
    )
  } else if (
    lower.includes("connectionerror") ||
    lower.includes("connection refused") ||
    lower.includes("econnrefused") ||
    lower.includes("network error") ||
    lower.includes("failed to fetch") ||
    lower.includes("err_connection")
  ) {
    summary = translateErrorText(
      "common:error.friendlyConnectionSummary",
      "Lost connection to the server."
    )
    hint = translateErrorText(
      "common:error.friendlyConnectionHint",
      "Check that the server is running, then try again. Open Health & diagnostics for more details."
    )
  } else if (
    lower.includes("limit_exceeded") ||
    lower.includes("feature_not_available") ||
    lower.includes("quota exceeded") ||
    lower.includes("upgrade your plan")
  ) {
    const billingInfo = parseBillingLimitError(rawError)
    summary = translateErrorText(
      "common:error.billingLimitSummary",
      "You've reached a plan limit."
    )
    hint = billingInfo?.category
      ? translateErrorText(
          "common:error.billingLimitHint",
          "Your {{category}} usage has reached the limit for your current plan. Upgrade to continue.",
          { category: billingInfo.category.replace(/_/g, " ") }
        )
      : translateErrorText(
          "common:error.billingFeatureHint",
          "This feature is not available on your current plan. Upgrade to unlock it."
        )
    return encodeChatErrorPayload({
      summary,
      hint,
      detail,
      upgradeUrl: billingInfo?.upgradeUrl || "/billing/plans",
      category: billingInfo?.category,
    })
  } else {
    summary = translateErrorText(
      "common:error.friendlyGenericSummary",
      "Something went wrong while talking to your tldw server."
    )
    hint = translateErrorText(
      "common:error.friendlyGenericHint",
      "Try again in a moment, or open Health & diagnostics to inspect server health."
    )
  }

  return encodeChatErrorPayload({
    summary,
    hint,
    detail,
    recoveryAction,
    recoveryLabel
  })
}

export const buildAssistantErrorContent = (
  botMessage: string | undefined,
  rawError: unknown,
  context?: ChatErrorContext
): string => {
  if (botMessage && String(botMessage).trim().length > 0) {
    return String(botMessage)
  }
  return buildFriendlyErrorMessage(rawError, context)
}
