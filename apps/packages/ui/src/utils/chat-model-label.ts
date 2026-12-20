/**
 * One way to name a chat model in the UI (CC-06, #3111).
 *
 * The composer chip, the picker, the streaming message header and the context
 * rails used to show the same model as "Provider / mod…", "provider_key:model"
 * or "tldw:model". Everything user-facing goes through these helpers: the model
 * name comes first and the provider's display name second. Raw provider keys
 * and the internal `tldw:` prefix never reach a label.
 */
import { removeModelSuffix } from "@/db/model-provider-utils"
import { getProviderDisplayName } from "@/utils/provider-registry"
import { normalizeProviderAvailabilityKey } from "@/services/tldw/model-provider-availability"
import { splitChatModelId, stripInternalModelPrefix } from "@/utils/chat-model-id"

type ModelDescriptor = Record<string, unknown> | null | undefined

export type ChatModelLabelParts = {
  /** The model's nickname or id, without any provider prefix. */
  modelName: string
  /** The provider's display name, or "" when the provider is unknown. */
  providerName: string
}

const toText = (value: unknown): string => {
  if (typeof value !== "string" && typeof value !== "number") return ""
  return String(value).trim()
}

// "tldw" is the server transport, not a model provider.
const UNKNOWN_PROVIDERS = new Set(["", "unknown", "other", "default", "tldw"])

/** The display name for a provider key such as `custom_openai_api` or `ollama`. */
export const formatChatProviderName = (provider: unknown): string => {
  const raw = toText(provider)
  if (UNKNOWN_PROVIDERS.has(raw.toLowerCase())) return ""
  const direct = getProviderDisplayName(raw)
  if (direct && direct !== raw) return direct
  const normalized = normalizeProviderAvailabilityKey(raw)
  if (normalized) {
    const viaAlias = getProviderDisplayName(normalized)
    if (viaAlias && viaAlias !== normalized) return viaAlias
  }
  return raw
}

/**
 * Split a model into its display name and provider name. Accepts a catalog
 * descriptor, a provider-qualified id (`ollama:llama3`, `tldw:llama3`) or both.
 * A bare Ollama id such as `mistral:latest` keeps its family (see
 * `splitChatModelId`).
 */
export const getChatModelLabelParts = ({
  model,
  modelId,
  provider
}: {
  model?: ModelDescriptor
  modelId?: unknown
  provider?: unknown
}): ChatModelLabelParts => {
  const rawId = stripInternalModelPrefix(
    toText(modelId) || toText(model?.model) || toText(model?.id) || toText(model?.name)
  )
  const suppliedProviders = [
    provider,
    model?.provider,
    (model?.details as Record<string, unknown> | undefined)?.provider
  ]
  const providerHint = suppliedProviders.find((candidate) => formatChatProviderName(candidate))
  const parts = splitChatModelId(rawId, providerHint)
  const nickname = stripInternalModelPrefix(toText(model?.nickname))
  const modelName = nickname || parts.modelId || rawId
  let providerName = ""
  for (const candidate of [...suppliedProviders, parts.provider]) {
    providerName = formatChatProviderName(candidate)
    if (providerName) break
  }
  return { modelName, providerName }
}

/** "gemma3:1b (Ollama)": the one-line model label used outside the picker. */
export const formatChatModelLabel = (
  input: Parameters<typeof getChatModelLabelParts>[0]
): string => {
  const { modelName, providerName } = getChatModelLabelParts(input)
  if (!modelName) return providerName
  return providerName ? `${modelName} (${providerName})` : modelName
}

const ACCOUNT_MODEL_PATH = /accounts\/[^/]+\/models\//g

/**
 * The name in an assistant message header. A streaming reply is named after
 * the selected model key (`custom_openai_api:mock-gpt-4o`), a finished one
 * after the model (`mistral:latest`); both read as the model name. Character
 * and assistant names pass through unchanged.
 */
export const formatChatMessageAuthorName = (name: unknown): string => {
  const raw = removeModelSuffix(toText(name).replace(ACCOUNT_MODEL_PATH, ""))
  const parts = splitChatModelId(raw)
  if (!/^tldw:/i.test(raw) && !parts.provider) return raw
  return removeModelSuffix(parts.modelId.replace(ACCOUNT_MODEL_PATH, ""))
}

export const validReplyModelId = (value: unknown): string | undefined => {
  const model =
    typeof value === "string" ? value.trim() : ""
  if (
    model &&
    [...model].length <= 256 &&
    !/[\p{C}\p{Z}]/u.test(model.replaceAll(" ", ""))
  )
    return model
}

export const usableReplyModel = (value: unknown) => {
  const id = validReplyModelId(value)
  if (!id) return
  const label = formatChatMessageAuthorName(id).toLowerCase()
  if (label && label !== "auto" && label !== "unknown") return id
}

const reportedModels = (value: unknown) => {
  const info = value as Record<string, unknown> | undefined
  const routing = info?.routing as Record<string, unknown> | undefined
  return {
    resolved: usableReplyModel(info?.resolved_model) ??
      usableReplyModel(info?.resolvedModel) ??
      usableReplyModel(routing?.resolved_model) ??
      usableReplyModel(routing?.resolvedModel),
    generic: usableReplyModel(info?.model) ??
      usableReplyModel(info?.model_name) ??
      usableReplyModel(routing?.model)
  }
}

/** A router can record both the requested model and the one that answered. */
export const resolveReplyModel = (
  savedModel: unknown,
  generationInfo: unknown,
  ...legacy: unknown[]
): string | undefined => {
  const saved = usableReplyModel(savedModel)
  if (saved) return saved
  const info = reportedModels(generationInfo)
  const id = info.resolved ?? info.generic ?? legacy.map(usableReplyModel).find(Boolean)
  return id && removeModelSuffix(id.replace(ACCOUNT_MODEL_PATH, ""))
}

/** Late frames can repeat the request model after the router identified the reply. */
export const observeReplyModel = (onChange: (model: string) => void) => {
  let resolved: string | undefined
  let last: string | undefined
  return (frame: unknown) => {
    const info = reportedModels(frame)
    resolved = info.resolved ?? resolved
    const model = resolved ?? info.generic
    if (model && model !== last) {
      last = model
      onChange(model)
    }
  }
}

export const resolveStoredReplyModel = (row: {
  metadataExtra?: Record<string, unknown>
  generationInfo?: unknown
  modelName?: string
  modelId?: string
  name?: string
}) => resolveReplyModel(
  row.metadataExtra?.model_id,
  row.generationInfo,
  row.modelName === row.name ? undefined : row.modelName,
  row.modelId
)
