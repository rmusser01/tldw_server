export const RETAINED_THINKING_KEY = "retained_thinking_v1" as const
export const PROVIDER_CONTINUATION_KEY = "provider_continuation_v1" as const

export type RetainedThinkingBlock = {
  type: "thinking" | "redacted_thinking" | "reasoning"
  text?: string
  signature?: string
  data?: string
  format?: string
}

export type RetainedThinkingV1 = {
  blocks: RetainedThinkingBlock[]
  provider?: string
  model_id?: string
  signature_intact: boolean
}

export type ProviderContinuationV1 = {
  provider: string
  model_id?: string
  response_id?: string
  previous_response_id?: string
  thread_id?: string
  state_token?: string
  run_scoped: true
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === "object" && !Array.isArray(value)

const normalizeModelFamily = (modelId?: string | null): string => {
  if (!modelId) return ""
  let cleaned = modelId.trim().toLowerCase()
  const slashIdx = cleaned.lastIndexOf("/")
  if (slashIdx >= 0) cleaned = cleaned.slice(slashIdx + 1)
  for (const sep of [":", "@"]) {
    const idx = cleaned.indexOf(sep)
    if (idx >= 0) cleaned = cleaned.slice(0, idx)
  }
  return cleaned
}

export const sanitizeRetainedThinking = (
  value: unknown
): RetainedThinkingV1 | null => {
  if (!isRecord(value) || !Array.isArray(value.blocks)) return null
  const blocks: RetainedThinkingBlock[] = []
  for (const item of value.blocks.slice(0, 32)) {
    if (!isRecord(item)) continue
    const type = item.type
    if (
      type !== "thinking" &&
      type !== "redacted_thinking" &&
      type !== "reasoning"
    ) {
      continue
    }
    const block: RetainedThinkingBlock = { type }
    if (typeof item.text === "string" && item.text.length > 0) {
      block.text = item.text
    }
    if (typeof item.signature === "string" && item.signature.length > 0) {
      block.signature = item.signature
    }
    if (typeof item.data === "string" && item.data.length > 0) {
      block.data = item.data
    }
    if (typeof item.format === "string" && item.format.trim().length > 0) {
      block.format = item.format.trim()
    }
    if (type === "redacted_thinking") {
      if (!block.data) continue
    } else if (!block.text && !block.data) {
      continue
    }
    blocks.push(block)
  }
  if (blocks.length === 0) return null

  const out: RetainedThinkingV1 = {
    blocks,
    signature_intact:
      typeof value.signature_intact === "boolean"
        ? value.signature_intact
        : false
  }
  if (typeof value.provider === "string" && value.provider.trim().length > 0) {
    out.provider = value.provider.trim()
  }
  if (typeof value.model_id === "string" && value.model_id.trim().length > 0) {
    out.model_id = value.model_id.trim()
  }
  return out
}

export const sanitizeProviderContinuation = (
  value: unknown
): ProviderContinuationV1 | null => {
  if (!isRecord(value)) return null
  const provider =
    typeof value.provider === "string" ? value.provider.trim() : ""
  if (!provider) return null
  const out: ProviderContinuationV1 = { provider, run_scoped: true }
  if (typeof value.model_id === "string" && value.model_id.trim().length > 0) {
    out.model_id = value.model_id.trim()
  }
  let hasHandle = false
  for (const key of [
    "response_id",
    "previous_response_id",
    "thread_id",
    "state_token"
  ] as const) {
    const raw = value[key]
    if (typeof raw === "string" && raw.trim().length > 0) {
      out[key] = raw.trim()
      hasHandle = true
    }
  }
  return hasHandle ? out : null
}

export const isRetainedThinkingReplayEligible = (
  retainedThinking: unknown,
  options?: { targetProvider?: string | null; targetModel?: string | null }
): boolean => {
  const cleaned = sanitizeRetainedThinking(retainedThinking)
  if (!cleaned || !cleaned.signature_intact) return false

  const allBlocksSignedOrRedacted = cleaned.blocks.every((block) =>
    block.type === "redacted_thinking"
      ? Boolean(block.data && block.data.trim().length > 0)
      : Boolean(block.signature && block.signature.trim().length > 0)
  )
  if (!allBlocksSignedOrRedacted) return false

  const sourceProvider = (cleaned.provider ?? "").trim().toLowerCase()
  const targetProvider = (options?.targetProvider ?? "").trim().toLowerCase()
  if (!sourceProvider || !targetProvider || sourceProvider !== targetProvider) {
    return false
  }

  const sourceFamily = normalizeModelFamily(cleaned.model_id)
  if (!sourceFamily) return false
  const targetFamily = normalizeModelFamily(options?.targetModel)
  if (targetFamily && sourceFamily !== targetFamily) {
    return false
  }
  return true
}

export const buildRetainedThinkingReplayKwargs = (
  retainedThinking: unknown,
  options?: { targetProvider?: string | null; targetModel?: string | null }
): Record<string, unknown> => {
  if (!isRetainedThinkingReplayEligible(retainedThinking, options)) return {}
  const cleaned = sanitizeRetainedThinking(retainedThinking)
  if (!cleaned) return {}
  const textParts = cleaned.blocks
    .map((block) => block.text)
    .filter((text): text is string => typeof text === "string" && text.length > 0)
  const kwargs: Record<string, unknown> = {}
  if (textParts.length > 0) {
    kwargs.reasoning_content = textParts.join("\n")
  }
  if (
    cleaned.blocks.some(
      (block) =>
        Boolean(block.signature) ||
        block.type === "redacted_thinking" ||
        cleaned.blocks.length > 1
    )
  ) {
    kwargs.reasoning_details = cleaned.blocks.map((block) => ({ ...block }))
  }
  return kwargs
}

export const stripProviderContinuationForFork = (
  metadataExtra?: Record<string, unknown> | null
): Record<string, unknown> | undefined => {
  if (!metadataExtra) return undefined
  if (!(PROVIDER_CONTINUATION_KEY in metadataExtra)) return { ...metadataExtra }
  const next = { ...metadataExtra }
  delete next[PROVIDER_CONTINUATION_KEY]
  return Object.keys(next).length > 0 ? next : undefined
}
