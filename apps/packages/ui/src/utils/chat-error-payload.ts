// Keep the stored error format usable by previews without importing the Chat client.
export const TLDW_ERROR_BUBBLE_PREFIX = "__tldw_error__:"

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

export const providerKey = (value: unknown): string | undefined =>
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

export const publicChatErrorText = ({ summary, hint }: ChatErrorPayload): string =>
  [summary, hint].filter(Boolean).join("\n").trim()

/** A clipped history record can retain the marker but lose the closing JSON. */
export const isChatErrorRecord = (value: string): boolean =>
  value.startsWith(TLDW_ERROR_BUBBLE_PREFIX)
