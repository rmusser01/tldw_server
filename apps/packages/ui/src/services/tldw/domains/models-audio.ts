import { requestScopeFields, type ServicePromptRequestScope } from "./service-prompts"
import {
  bgRequest,
  sanitizeResponseData
} from "@/services/background-proxy"
import { sanitizeServerErrorMessage } from "@/utils/server-error-message"
import { buildQuery } from "../client-utils"
import { getNormalizedTldwModels } from "../model-normalization"
import { appendPathQuery } from "../path-utils"
import {
  type TldwProvidersResponse
} from "../model-provider-availability"
import type {
  LlamacppAsset,
  LlamacppAcquisitionJobListResponse,
  LlamacppAcquisitionJobResponse,
  LlamacppAssetDownloadRequest,
  LlamacppAssetImportPreviewResponse,
  LlamacppAssetsResponse,
  LlamacppConfigResponse,
  LlamacppConfigUpdateRequest,
  LlamacppHardwareSnapshotResponse,
  LlamacppInventoryItem,
  LlamacppInventoryResponse,
  LlamacppLifecycleActionResponse,
  LlamacppLogTailResponse,
  LlamacppProfile,
  LlamacppProfileCreateRequest,
  LlamacppProfileListResponse,
  LlamacppProfileUpdateRequest,
  LlamacppRuntimeListResponse,
  LlamacppUseInChatResponse,
  LlamacppValidationRequest,
  LlamacppValidationResponse
} from "@/types/llamacpp-admin"
import type {
  TldwModel,
  ImageBackend,
  TldwEmbeddingModel,
  TldwEmbeddingModelsResponse,
  TldwEmbeddingProvidersConfig,
  MediaIngestionBudgetDiagnostics,
  MlxStatus,
  MlxLoadRequest,
  MlxUnloadRequest,
  TtsProviderUnloadResponse,
  TldwConfig,
} from "../TldwApiClient"
import type {
  AudioPresetCreatePayload,
  AudioPresetKind,
  AudioPresetListResponse,
  AudioPresetUpdatePayload,
  AudioPresetValidationResponse,
  AudioPreset
} from "@/types/audio-presets"

/**
 * Minimal interface for the TldwApiClient methods referenced via `this`.
 */
export interface TldwApiClientCore {
  getModelsMetadata(options?: { refreshOpenRouter?: boolean }): Promise<any>
  getProviders(): Promise<TldwProvidersResponse>
  createImageArtifact(request: any): Promise<any>
  ensureConfigForRequest(requireAuth: boolean): Promise<any>
  request<T>(init: any, requireAuth?: boolean): Promise<T>
  requestWithCurrentConfig<T>(
    init: any | ((config: TldwConfig) => any),
    requireAuth?: boolean
  ): Promise<T>
  upload<T>(init: any, requireAuth?: boolean): Promise<T>
}

export type LlamacppRequestOptions = { configSnapshot?: TldwConfig; abortSignal?: AbortSignal }

export type TldwSpeechOptions = {
  voice?: string
  model?: string
  responseFormat?: string
  speed?: number
  language?: string
  normalizationOptions?: Record<string, unknown>
  extraParams?: Record<string, unknown>
  backend?: string
  requireExplicitBackend?: boolean
  allowFallback?: boolean
  stream?: boolean
  returnDownloadLink?: boolean
  requestScope?: ServicePromptRequestScope
  signal?: AbortSignal
  timeoutMs?: number
}

export type TldwSpeechDetailedResult = {
  buffer: ArrayBuffer
  generatedFileId?: number
  actualBackend?: string
  fallbackUsed: boolean
}

const TTS_CAPABILITY_TTL_MS = 30_000
const TTS_CAPABILITY_MAX_SCOPES = 64
const ttsCapabilityCache = new Map<
  string,
  { supported: boolean; expiresAt: number }
>()
const ttsCapabilityInFlight = new Map<
  string,
  Promise<{ supported: boolean; cacheable: boolean }>
>()
let lastFallbackClock = 0

const monotonicNow = (): number => {
  if (
    typeof performance !== "undefined" &&
    typeof performance.now === "function"
  ) {
    const value = performance.now()
    if (Number.isFinite(value)) return value
  }
  lastFallbackClock = Math.max(lastFallbackClock, Date.now())
  return lastFallbackClock
}

const pruneTtsCapabilityCache = (now: number): void => {
  for (const [scope, entry] of ttsCapabilityCache) {
    if (entry.expiresAt <= now) ttsCapabilityCache.delete(scope)
  }
}

const cacheTtsCapability = (
  scope: string,
  supported: boolean,
  now: number
): void => {
  pruneTtsCapabilityCache(now)
  ttsCapabilityCache.delete(scope)
  while (ttsCapabilityCache.size >= TTS_CAPABILITY_MAX_SCOPES) {
    const oldest = ttsCapabilityCache.keys().next().value
    if (oldest === undefined) break
    ttsCapabilityCache.delete(oldest)
  }
  ttsCapabilityCache.set(scope, {
    supported,
    expiresAt: now + TTS_CAPABILITY_TTL_MS
  })
}

const sanitizeServerUrlForScope = (value: unknown): string => {
  const raw = typeof value === "string" ? value.trim() : ""
  if (!raw) return "same-origin"
  try {
    const url = new URL(raw)
    url.username = ""
    url.password = ""
    url.search = ""
    url.hash = ""
    const path = url.pathname.replace(/\/+$/, "")
    return `${url.protocol}//${url.host}${path}`
  } catch {
    let hash = 2166136261
    for (let index = 0; index < raw.length; index += 1) {
      hash = Math.imul(hash ^ raw.charCodeAt(index), 16777619)
    }
    return `invalid:${(hash >>> 0).toString(16)}`
  }
}

const getTtsCapabilityScope = (config: unknown): string => {
  const record = (config && typeof config === "object"
    ? config
    : {}) as Record<string, unknown>
  const authMode = record.authMode === "multi-user" ? "multi-user" : "single-user"
  const orgId = record.orgId == null ? "none" : String(record.orgId)
  return `${sanitizeServerUrlForScope(record.serverUrl)}|${authMode}|${orgId}`
}

const supportsExplicitTtsBackend = async (
  client: TldwApiClientCore,
  config: unknown,
  options?: { requestScope?: ServicePromptRequestScope; signal?: AbortSignal }
): Promise<boolean> => {
  if (options?.requestScope) {
    options.signal?.throwIfAborted()
    const response = await bgRequest<{ supports_explicit_backend?: boolean }>({
      path: "/api/v1/audio/providers", method: "GET",
      ...requestScopeFields(options.requestScope), abortSignal: options.signal, timeoutMs: 15000,
    })
    options.signal?.throwIfAborted()
    return response?.supports_explicit_backend === true
  }
  const scope = getTtsCapabilityScope(config)
  const now = monotonicNow()
  pruneTtsCapabilityCache(now)
  const cached = ttsCapabilityCache.get(scope)
  if (cached) {
    ttsCapabilityCache.delete(scope)
    ttsCapabilityCache.set(scope, cached)
    return cached.supported
  }

  const existing = ttsCapabilityInFlight.get(scope)
  if (existing) return (await existing).supported

  const query = (async (): Promise<{
    supported: boolean
    cacheable: boolean
  }> => {
    const beforeConfig = await client.ensureConfigForRequest(true)
    if (getTtsCapabilityScope(beforeConfig) !== scope) {
      return { supported: false, cacheable: false }
    }

    let supported = false
    try {
      const response = await client.requestWithCurrentConfig<unknown>({
        path: "/api/v1/audio/providers",
        method: "GET",
        returnResponse: true
      })
      const responseRecord =
        response && typeof response === "object"
          ? (response as Record<string, unknown>)
          : null
      const failedEnvelope =
        responseRecord &&
        Object.prototype.hasOwnProperty.call(responseRecord, "ok") &&
        responseRecord.ok !== true
      const payload =
        responseRecord?.data && typeof responseRecord.data === "object"
          ? (responseRecord.data as Record<string, unknown>)
          : responseRecord
      supported = !failedEnvelope && payload?.supports_explicit_backend === true
    } catch {
      supported = false
    }

    const afterConfig = await client.ensureConfigForRequest(true)
    const cacheable = getTtsCapabilityScope(afterConfig) === scope
    return {
      supported: cacheable ? supported : false,
      cacheable
    }
  })()

  const shouldTrack = ttsCapabilityInFlight.size < TTS_CAPABILITY_MAX_SCOPES
  if (shouldTrack) ttsCapabilityInFlight.set(scope, query)
  try {
    const result = await query
    if (result.cacheable) {
      cacheTtsCapability(scope, result.supported, monotonicNow())
    }
    return result.supported
  } finally {
    if (ttsCapabilityInFlight.get(scope) === query) {
      ttsCapabilityInFlight.delete(scope)
    }
  }
}

const normalizeArrayBuffer = async (value: unknown): Promise<ArrayBuffer | null> => {
  if (!value) return null
  if (value instanceof ArrayBuffer) return value
  if (typeof SharedArrayBuffer !== "undefined" && value instanceof SharedArrayBuffer) {
    return new Uint8Array(value).slice(0).buffer
  }
  if (ArrayBuffer.isView(value)) {
    const view = value as ArrayBufferView
    if (
      typeof SharedArrayBuffer !== "undefined" &&
      view.buffer instanceof SharedArrayBuffer
    ) {
      const copy = new Uint8Array(view.byteLength)
      copy.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength))
      return copy.buffer
    }
    if (view.buffer instanceof ArrayBuffer) {
      return view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength)
    }
  }
  if (typeof Blob !== "undefined" && value instanceof Blob) {
    const blob = value as Blob & {
      arrayBuffer?: () => Promise<ArrayBuffer>
    }
    if (typeof blob.arrayBuffer === "function") {
      return await blob.arrayBuffer()
    }
    if (typeof FileReader !== "undefined") {
      return await new Promise<ArrayBuffer | null>((resolve) => {
        const reader = new FileReader()
        reader.onload = () =>
          resolve(reader.result instanceof ArrayBuffer ? reader.result : null)
        reader.onerror = () => resolve(null)
        reader.readAsArrayBuffer(blob)
      })
    }
    if (typeof Response !== "undefined") {
      return await new Response(blob).arrayBuffer()
    }
    return null
  }
  const tag = Object.prototype.toString.call(value)
  if (tag === "[object ArrayBuffer]" && typeof (value as any).slice === "function") {
    return (value as any).slice(0)
  }
  if (Array.isArray(value) && value.every((entry) => typeof entry === "number")) {
    return new Uint8Array(value).buffer
  }
  if (typeof value === "object") {
    const record = value as Record<string, any>
    if (
      typeof record.type === "string" &&
      record.type.toLowerCase() === "buffer" &&
      Array.isArray(record.data)
    ) {
      return new Uint8Array(record.data).buffer
    }
    if (
      typeof record.ok === "boolean" &&
      Object.prototype.hasOwnProperty.call(record, "data")
    ) {
      const nested = await normalizeArrayBuffer(record.data)
      if (nested) return nested
    }
    if (
      typeof record.byteLength === "number" &&
      typeof record.slice === "function"
    ) {
      try {
        const sliced = record.slice(0)
        if (
          typeof SharedArrayBuffer !== "undefined" &&
          sliced instanceof SharedArrayBuffer
        ) {
          return new Uint8Array(sliced).slice(0).buffer
        }
        return sliced
      } catch {
        // ignore and continue
      }
    }
    if (typeof record.arrayBuffer === "function") {
      return await record.arrayBuffer()
    }
    if (record.data !== undefined) {
      const nested = await normalizeArrayBuffer(record.data)
      if (nested) return nested
    }
    if (record.buffer !== undefined) {
      const nested = await normalizeArrayBuffer(record.buffer)
      if (nested) return nested
    }
    if (typeof record.length === "number") {
      const maybeArray = Array.from(record as ArrayLike<unknown>)
      if (maybeArray.length > 0 && maybeArray.every((entry) => typeof entry === "number")) {
        return new Uint8Array(maybeArray).buffer
      }
    }
  }
  return null
}

type TldwSpeechTransportError = Error & {
  status?: number
  code?: string
  details?: unknown
}

const readErrorMetadata = (
  response: Record<string, any>,
  key: "code" | "name"
): string | undefined => {
  const details = response.details ?? response.data
  const nested =
    details && typeof details === "object"
      ? (details as Record<string, unknown>)[key]
      : undefined
  const value = response[key] ?? nested
  if (typeof value !== "string") return undefined
  const trimmed = value.trim()
  return /^[A-Za-z][A-Za-z0-9_.-]{0,79}$/.test(trimmed)
    ? trimmed
    : undefined
}

const createSpeechTransportError = (
  response: Record<string, any>
): TldwSpeechTransportError => {
  const status =
    typeof response.status === "number" && Number.isFinite(response.status)
      ? response.status
      : undefined
  const fallback = `TTS request failed: ${status ?? 0}`
  const rawMessage =
    typeof response.error === "string" && response.error.trim()
      ? response.error
      : fallback
  const message = sanitizeServerErrorMessage(rawMessage, fallback)
  const suppliedName = readErrorMetadata(response, "name")
  const suppliedCode = readErrorMetadata(response, "code")
  const isAbort =
    suppliedName === "AbortError" ||
    suppliedCode === "REQUEST_ABORTED" ||
    rawMessage.toLowerCase().includes("abort")
  const error = new Error(message) as TldwSpeechTransportError
  error.name = isAbort ? "AbortError" : suppliedName || error.name
  error.status = isAbort ? status ?? 0 : status
  error.code = isAbort ? "REQUEST_ABORTED" : suppliedCode
  const rawDetails = Object.prototype.hasOwnProperty.call(response, "details")
    ? response.details
    : response.data
  if (rawDetails !== undefined) {
    error.details = sanitizeResponseData(rawDetails)
  }
  return error
}

export const readResponseHeader = (headers: unknown, name: string): string | undefined => {
  if (!headers) return undefined
  const getter = (headers as { get?: (key: string) => unknown }).get
  if (typeof getter === "function") {
    const value = getter.call(headers, name) ?? getter.call(headers, name.toLowerCase())
    if (value != null) return String(value)
  }
  if (Array.isArray(headers)) {
    for (const entry of headers) {
      if (
        Array.isArray(entry) &&
        String(entry[0]).toLowerCase() === name.toLowerCase()
      ) {
        return entry[1] == null ? undefined : String(entry[1])
      }
    }
    return undefined
  }
  if (typeof headers === "object") {
    for (const [key, value] of Object.entries(headers as Record<string, unknown>)) {
      if (key.toLowerCase() === name.toLowerCase()) {
        return value == null ? undefined : String(value)
      }
    }
  }
  return undefined
}

export const modelsAudioMethods = {
  // ── LLM Models & Providers ──

  async getModels(
    this: TldwApiClientCore,
    options?: {
      refreshOpenRouter?: boolean
    }
  ): Promise<TldwModel[]> {
    return await getNormalizedTldwModels(this, options)
  },

  async getProviders(): Promise<TldwProvidersResponse> {
    return await bgRequest<TldwProvidersResponse>({
      path: '/api/v1/llm/providers',
      method: 'GET'
    })
  },

  async getModelsMetadata(options?: {
    refreshOpenRouter?: boolean
  }): Promise<any> {
    // tldw_server returns either an array or an object
    // of the form { models: [...], total: N }.
    const query = options?.refreshOpenRouter ? "?refresh_openrouter=true" : ""
    const path = appendPathQuery("/api/v1/llm/models/metadata", query)
    return await bgRequest<any>({ path, method: 'GET' })
  },

  async getImageBackends(
    this: TldwApiClientCore
  ): Promise<ImageBackend[]> {
    try {
      const meta = await this.getModelsMetadata()
      const list: any[] =
        Array.isArray(meta) && meta.length > 0
          ? meta
          : meta && typeof meta === "object" && Array.isArray((meta as any).models)
            ? (meta as any).models
            : []

      return list
        .filter((m: any) => m.type === "image")
        .map((m: any) => ({
          id: String(m.name || m.id || "").replace(/^image\//, ""),
          name: String(m.name || m.id || ""),
          is_configured: Boolean(m.is_configured),
          supported_formats: Array.isArray(m.supported_formats) ? m.supported_formats : undefined
        }))
        .filter((b) => b.id.length > 0)
    } catch (e) {
      if (import.meta.env?.DEV) {
        console.warn("tldw_server: getImageBackends failed", e)
      }
      return []
    }
  },

  async generateImage(
    this: TldwApiClientCore,
    payload: {
      backend: string
      prompt: string
      negative_prompt?: string
      width?: number
      height?: number
      steps?: number
      cfg_scale?: number
      format?: "png" | "jpg" | "webp"
      persist?: boolean
      timeoutMs?: number
    }
  ): Promise<{ content_b64: string; content_type: string }> {
    const response = await this.createImageArtifact({
      backend: payload.backend,
      prompt: payload.prompt,
      negativePrompt: payload.negative_prompt,
      width: payload.width,
      height: payload.height,
      steps: payload.steps,
      cfgScale: payload.cfg_scale,
      format: payload.format,
      persist: payload.persist,
      timeoutMs: payload.timeoutMs
    })
    const exportInfo = response?.artifact?.export
    const content_b64 = exportInfo?.content_b64
    if (!content_b64) {
      throw new Error("Image generation returned no data.")
    }
    const content_type =
      exportInfo?.content_type ||
      (exportInfo?.format ? `image/${exportInfo.format}` : "image/png")
    return { content_b64, content_type }
  },

  // Embeddings - Models & Providers
  async getEmbeddingModelsList(): Promise<TldwEmbeddingModel[]> {
    try {
      const data = await bgRequest<TldwEmbeddingModelsResponse | TldwEmbeddingModel[]>({
        path: "/api/v1/embeddings/models",
        method: "GET"
      })

      const list: any[] = Array.isArray(data)
        ? data
        : Array.isArray((data as TldwEmbeddingModelsResponse)?.data)
          ? (data as TldwEmbeddingModelsResponse).data!
          : []

      return list
        .map((item) => ({
          provider: String((item as any).provider || "unknown"),
          model: String((item as any).model || ""),
          allowed:
            typeof (item as any).allowed === "boolean"
              ? Boolean((item as any).allowed)
              : true,
          default: Boolean((item as any).default)
        }))
        .filter((m) => m.model.length > 0)
    } catch (e) {
      if (import.meta.env?.DEV) {
        console.warn("tldw_server: GET /api/v1/embeddings/models failed", e)
      }
      return []
    }
  },

  async getEmbeddingProvidersConfig(): Promise<TldwEmbeddingProvidersConfig | null> {
    try {
      const cfg = await bgRequest<TldwEmbeddingProvidersConfig>({
        path: "/api/v1/embeddings/providers-config",
        method: "GET"
      })
      return cfg
    } catch (e) {
      if (import.meta.env?.DEV) {
        console.warn(
          "tldw_server: GET /api/v1/embeddings/providers-config failed",
          e
        )
      }
      return null
    }
  },

  // Admin / diagnostics helpers
  async getSystemStats(options?: {
    timeoutMs?: number;
    configSnapshot?: TldwConfig;
    abortSignal?: AbortSignal;
  }): Promise<any> {
    return await bgRequest<any>({
      path: "/api/v1/admin/stats",
      method: "GET",
      ...(options?.configSnapshot ? { configSnapshot: options.configSnapshot } : {}),
      ...(options?.abortSignal ? { abortSignal: options.abortSignal } : {}),
      ...(options?.timeoutMs ? { timeoutMs: options.timeoutMs } : {})
    });
  },

  async getMediaIngestionBudgetDiagnostics(params: {
    userId: number
    policyId?: string
  }): Promise<MediaIngestionBudgetDiagnostics> {
    const query = buildQuery({
      user_id: params.userId,
      policy_id: params.policyId || "media.default"
    })
    return await bgRequest<MediaIngestionBudgetDiagnostics>({
      path: `/api/v1/resource-governor/diag/media-budget${query}`,
      method: "GET"
    })
  },

  async getLlamacppStatus(options?: LlamacppRequestOptions): Promise<any> {
    return await bgRequest<any>({
      ...options,
      path: "/api/v1/llamacpp/status",
      method: "GET",
      // 503 means the managed backend is deliberately not configured -
      // callers surface that state in the UI; no console noise (#2896).
      expectedStatuses: [503]
    })
  },

  async listLlamacppModels(options?: LlamacppRequestOptions): Promise<any> {
    return await bgRequest<any>({
      ...options,
      path: "/api/v1/llamacpp/models",
      method: "GET"
    })
  },

  async getLlamacppConfig(options?: LlamacppRequestOptions): Promise<LlamacppConfigResponse> {
    return await bgRequest<LlamacppConfigResponse>({
      ...options,
      path: "/api/v1/llamacpp/config",
      method: "GET"
    })
  },

  async updateLlamacppConfig(
    payload: LlamacppConfigUpdateRequest, options?: LlamacppRequestOptions
  ): Promise<LlamacppConfigResponse> {
    return await bgRequest<LlamacppConfigResponse>({
      ...options,
      path: "/api/v1/llamacpp/config",
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: payload
    })
  },

  async validateLlamacpp(
    payload: LlamacppValidationRequest, options?: LlamacppRequestOptions
  ): Promise<LlamacppValidationResponse> {
    return await bgRequest<LlamacppValidationResponse>({
      ...options,
      path: "/api/v1/llamacpp/validate",
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload
    })
  },

  async getLlamacppInventory(options?: LlamacppRequestOptions): Promise<LlamacppInventoryResponse> {
    return await bgRequest<LlamacppInventoryResponse>({
      ...options,
      path: "/api/v1/llamacpp/inventory",
      method: "GET"
    })
  },

  async getLlamacppAssets(options?: LlamacppRequestOptions): Promise<LlamacppAssetsResponse> {
    return await bgRequest<LlamacppAssetsResponse>({
      ...options,
      path: "/api/v1/llamacpp/assets",
      method: "GET"
    })
  },

  async registerLlamacppModelPath(path: string, options?: LlamacppRequestOptions): Promise<LlamacppInventoryItem> {
    return await bgRequest<LlamacppInventoryItem>({
      ...options,
      path: "/api/v1/llamacpp/models/register-path",
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: { path }
    })
  },

  async registerLlamacppAssetPath(path: string, options?: LlamacppRequestOptions): Promise<LlamacppAsset> {
    return await bgRequest<LlamacppAsset>({
      ...options,
      path: "/api/v1/llamacpp/assets/register-path",
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: { path }
    })
  },

  async importLlamacppAssetFolder(path: string, options?: LlamacppRequestOptions): Promise<LlamacppAsset> {
    return await bgRequest<LlamacppAsset>({
      ...options,
      path: "/api/v1/llamacpp/assets/import-folder",
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: { path }
    })
  },

  async previewLlamacppAssetFolder(
    path: string, options?: LlamacppRequestOptions
  ): Promise<LlamacppAssetImportPreviewResponse> {
    return await bgRequest<LlamacppAssetImportPreviewResponse>({
      ...options,
      path: "/api/v1/llamacpp/assets/import-folder/preview",
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: { path }
    })
  },

  async startLlamacppAssetDownload(
    payload: LlamacppAssetDownloadRequest, options?: LlamacppRequestOptions
  ): Promise<LlamacppAcquisitionJobResponse> {
    return await bgRequest<LlamacppAcquisitionJobResponse>({
      ...options,
      path: "/api/v1/llamacpp/assets/downloads",
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload
    })
  },

  async listLlamacppAssetDownloads(options?: LlamacppRequestOptions): Promise<LlamacppAcquisitionJobListResponse> {
    return await bgRequest<LlamacppAcquisitionJobListResponse>({
      ...options,
      path: "/api/v1/llamacpp/assets/downloads",
      method: "GET"
    })
  },

  async getLlamacppAssetDownload(
    jobId: string | number, options?: LlamacppRequestOptions
  ): Promise<LlamacppAcquisitionJobResponse> {
    return await bgRequest<LlamacppAcquisitionJobResponse>({
      ...options,
      path: `/api/v1/llamacpp/assets/downloads/${encodeURIComponent(String(jobId))}`,
      method: "GET"
    })
  },

  async cancelLlamacppAssetDownload(
    jobId: string | number, options?: LlamacppRequestOptions
  ): Promise<LlamacppAcquisitionJobResponse> {
    return await bgRequest<LlamacppAcquisitionJobResponse>({
      ...options,
      path: `/api/v1/llamacpp/assets/downloads/${encodeURIComponent(String(jobId))}`,
      method: "DELETE"
    })
  },

  async startLlamacppServer(
    modelFilename: string,
    serverArgs?: Record<string, any>, options?: LlamacppRequestOptions
  ): Promise<any> {
    return await bgRequest<any>({
      ...options,
      path: "/api/v1/llamacpp/start_server",
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: {
        model_filename: modelFilename,
        server_args: serverArgs || {}
      }
    })
  },

  async startLlamacppModel(
    modelId: string,
    serverArgs?: Record<string, unknown>, options?: LlamacppRequestOptions
  ): Promise<Record<string, unknown>> {
    return await bgRequest<Record<string, unknown>>({
      ...options,
      path: "/api/v1/llamacpp/start-by-model",
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: {
        model_id: modelId,
        server_args: serverArgs || {}
      }
    })
  },

  async stopLlamacppServer(options?: LlamacppRequestOptions): Promise<any> {
    return await bgRequest<any>({
      ...options,
      path: "/api/v1/llamacpp/stop_server",
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: {}
    })
  },

  async useLlamacppInChat(options?: LlamacppRequestOptions): Promise<LlamacppUseInChatResponse> {
    return await bgRequest<LlamacppUseInChatResponse>({
      ...options,
      path: "/api/v1/llamacpp/use-in-chat",
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: {}
    })
  },

  async tailLlamacppLogs(lines?: number, options?: LlamacppRequestOptions): Promise<LlamacppLogTailResponse> {
    const query = buildQuery(lines === undefined ? {} : { lines })
    return await bgRequest<LlamacppLogTailResponse>({
      ...options,
      path: `/api/v1/llamacpp/logs/tail${query}`,
      method: "GET"
    })
  },

  async listLlamacppProfiles(options?: LlamacppRequestOptions): Promise<LlamacppProfileListResponse> {
    return await bgRequest<LlamacppProfileListResponse>({
      ...options,
      path: "/api/v1/llamacpp/profiles",
      method: "GET"
    })
  },

  async createLlamacppProfile(
    payload: LlamacppProfileCreateRequest, options?: LlamacppRequestOptions
  ): Promise<LlamacppProfile> {
    return await bgRequest<LlamacppProfile>({
      ...options,
      path: "/api/v1/llamacpp/profiles",
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload
    })
  },

  async updateLlamacppProfile(
    profileId: string,
    payload: LlamacppProfileUpdateRequest, options?: LlamacppRequestOptions
  ): Promise<LlamacppProfile> {
    return await bgRequest<LlamacppProfile>({
      ...options,
      path: `/api/v1/llamacpp/profiles/${encodeURIComponent(profileId)}`,
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: payload
    })
  },

  async deleteLlamacppProfile(
    profileId: string, options?: LlamacppRequestOptions
  ): Promise<{ profile_id: string; deleted: boolean }> {
    return await bgRequest<{ profile_id: string; deleted: boolean }>({
      ...options,
      path: `/api/v1/llamacpp/profiles/${encodeURIComponent(profileId)}`,
      method: "DELETE"
    })
  },

  async startLlamacppProfile(
    profileId: string, options?: LlamacppRequestOptions
  ): Promise<LlamacppLifecycleActionResponse> {
    return await bgRequest<LlamacppLifecycleActionResponse>({
      ...options,
      path: `/api/v1/llamacpp/profiles/${encodeURIComponent(profileId)}/start`,
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: {}
    })
  },

  async stopLlamacppProfile(
    profileId: string, options?: LlamacppRequestOptions
  ): Promise<LlamacppLifecycleActionResponse> {
    return await bgRequest<LlamacppLifecycleActionResponse>({
      ...options,
      path: `/api/v1/llamacpp/profiles/${encodeURIComponent(profileId)}/stop`,
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: {}
    })
  },

  async pauseLlamacppProfile(
    profileId: string, options?: LlamacppRequestOptions
  ): Promise<LlamacppLifecycleActionResponse> {
    return await bgRequest<LlamacppLifecycleActionResponse>({
      ...options,
      path: `/api/v1/llamacpp/profiles/${encodeURIComponent(profileId)}/pause`,
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: {}
    })
  },

  async resumeLlamacppProfile(
    profileId: string, options?: LlamacppRequestOptions
  ): Promise<LlamacppLifecycleActionResponse> {
    return await bgRequest<LlamacppLifecycleActionResponse>({
      ...options,
      path: `/api/v1/llamacpp/profiles/${encodeURIComponent(profileId)}/resume`,
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: {}
    })
  },

  async useLlamacppProfileInChat(
    profileId: string, options?: LlamacppRequestOptions
  ): Promise<LlamacppUseInChatResponse> {
    return await bgRequest<LlamacppUseInChatResponse>({
      ...options,
      path: `/api/v1/llamacpp/profiles/${encodeURIComponent(profileId)}/use-in-chat`,
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: {}
    })
  },

  async listLlamacppInstances(options?: LlamacppRequestOptions): Promise<LlamacppRuntimeListResponse> {
    return await bgRequest<LlamacppRuntimeListResponse>({
      ...options,
      path: "/api/v1/llamacpp/instances",
      method: "GET"
    })
  },

  async tailLlamacppInstanceLogs(
    profileId: string,
    lines?: number, options?: LlamacppRequestOptions
  ): Promise<LlamacppLogTailResponse> {
    const query = buildQuery(lines === undefined ? {} : { lines })
    return await bgRequest<LlamacppLogTailResponse>({
      ...options,
      path: `/api/v1/llamacpp/instances/${encodeURIComponent(profileId)}/logs/tail${query}`,
      method: "GET"
    })
  },

  async getLlamacppHardware(options?: LlamacppRequestOptions): Promise<LlamacppHardwareSnapshotResponse> {
    return await bgRequest<LlamacppHardwareSnapshotResponse>({
      ...options,
      path: "/api/v1/llamacpp/hardware",
      method: "GET"
    })
  },

  async getLlmProviders(
    includeDeprecated = false
  ): Promise<any> {
    const query = buildQuery(includeDeprecated ? { include_deprecated: true } : {})
    return await bgRequest<any>({
      path: `/api/v1/llm/providers${query}`,
      method: "GET"
    })
  },

  // MLX admin helpers
  async getMlxStatus(): Promise<MlxStatus> {
    return await bgRequest<MlxStatus>({
      path: "/api/v1/llm/providers/mlx/status",
      method: "GET"
    })
  },

  async loadMlxModel(payload: MlxLoadRequest): Promise<MlxStatus> {
    return await bgRequest<MlxStatus>({
      path: "/api/v1/llm/providers/mlx/load",
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload
    })
  },

  async unloadMlxModel(payload?: MlxUnloadRequest): Promise<{ message?: string }> {
    return await bgRequest<{ message?: string }>({
      path: "/api/v1/llm/providers/mlx/unload",
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload || {}
    })
  },

  async unloadTtsProvider(provider: string): Promise<TtsProviderUnloadResponse> {
    const normalizedProvider = String(provider || "").trim()
    if (!normalizedProvider) {
      throw new Error("provider is required to unload a TTS provider.")
    }

    return await bgRequest<TtsProviderUnloadResponse>({
      path: `/api/v1/audio/tts/providers/${encodeURIComponent(normalizedProvider)}/unload`,
      method: "POST"
    })
  },

  // ── Audio: Transcription & TTS ──

  async getTranscriptionModels(
    this: TldwApiClientCore,
    options?: { timeoutMs?: number }
  ): Promise<any> {
    await this.ensureConfigForRequest(true)
    return await bgRequest<any>({
      path: "/api/v1/media/transcription-models",
      method: "GET",
      timeoutMs: options?.timeoutMs
    })
  },

  async getTranscriptionModelHealth(
    this: TldwApiClientCore,
    model: string
  ): Promise<any> {
    await this.ensureConfigForRequest(true)
    const query = buildQuery({ model })
    return await bgRequest<any>({
      path: `/api/v1/audio/transcriptions/health${query}`,
      method: "GET"
    })
  },

  async getTranscriptionCapabilities(
    this: TldwApiClientCore,
    options?: { timeoutMs?: number }
  ): Promise<any> {
    await this.ensureConfigForRequest(true)
    return await bgRequest<any>({
      path: "/api/v1/audio/transcriptions/capabilities",
      method: "GET",
      timeoutMs: options?.timeoutMs
    })
  },

  async listAudioPresets(
    this: TldwApiClientCore,
    options?: {
      kind?: AudioPresetKind
      favorite?: boolean
      is_default?: boolean
      limit?: number
      offset?: number
      timeoutMs?: number
      signal?: AbortSignal
    }
  ): Promise<AudioPresetListResponse> {
    const query = buildQuery({
      kind: options?.kind,
      favorite: options?.favorite,
      is_default: options?.is_default,
      limit: options?.limit,
      offset: options?.offset
    })
    return await this.requestWithCurrentConfig<AudioPresetListResponse>(() => ({
      path: `/api/v1/audio/presets${query}`,
      method: "GET",
      timeoutMs: options?.timeoutMs,
      abortSignal: options?.signal
    }))
  },

  async createAudioPreset(
    this: TldwApiClientCore,
    payload: AudioPresetCreatePayload,
    options?: { signal?: AbortSignal }
  ): Promise<AudioPreset> {
    return await this.requestWithCurrentConfig<AudioPreset>(() => ({
      path: "/api/v1/audio/presets",
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload,
      abortSignal: options?.signal
    }))
  },

  async updateAudioPreset(
    this: TldwApiClientCore,
    presetId: string,
    payload: AudioPresetUpdatePayload,
    options?: { signal?: AbortSignal }
  ): Promise<AudioPreset> {
    return await this.requestWithCurrentConfig<AudioPreset>(() => ({
      path: `/api/v1/audio/presets/${encodeURIComponent(presetId)}`,
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: payload,
      abortSignal: options?.signal
    }))
  },

  async deleteAudioPreset(
    this: TldwApiClientCore,
    presetId: string,
    options?: { signal?: AbortSignal }
  ): Promise<void> {
    await this.requestWithCurrentConfig<void>(() => ({
      path: `/api/v1/audio/presets/${encodeURIComponent(presetId)}`,
      method: "DELETE",
      abortSignal: options?.signal
    }))
  },

  async validateAudioPreset(
    this: TldwApiClientCore,
    presetId: string,
    options?: { signal?: AbortSignal }
  ): Promise<AudioPresetValidationResponse> {
    return await this.requestWithCurrentConfig<AudioPresetValidationResponse>(() => ({
      path: `/api/v1/audio/presets/${encodeURIComponent(presetId)}/validate`,
      method: "POST",
      abortSignal: options?.signal
    }))
  },

  async transcribeAudio(
    this: TldwApiClientCore,
    audioFile: File | Blob,
    options?: any
  ): Promise<any> {
    options?.signal?.throwIfAborted()
    await this.ensureConfigForRequest(true)
    options?.signal?.throwIfAborted()
    const fields: Record<string, any> = {}
    if (options) {
      if (options.model != null) fields.model = options.model
      if (options.language != null) fields.language = options.language
      if (options.prompt != null) fields.prompt = options.prompt
      if (options.response_format != null) fields.response_format = options.response_format
      if (options.temperature != null) fields.temperature = options.temperature
      if (options.task != null) fields.task = options.task
      if (options.timestamp_granularities != null) {
        fields.timestamp_granularities = options.timestamp_granularities
      }
      if (options.segment != null) fields.segment = options.segment
      if (options.seg_K != null) fields.seg_K = options.seg_K
      if (options.seg_min_segment_size != null) {
        fields.seg_min_segment_size = options.seg_min_segment_size
      }
      if (options.seg_lambda_balance != null) {
        fields.seg_lambda_balance = options.seg_lambda_balance
      }
      if (options.seg_utterance_expansion_width != null) {
        fields.seg_utterance_expansion_width = options.seg_utterance_expansion_width
      }
      if (options.seg_embeddings_provider != null) {
        fields.seg_embeddings_provider = options.seg_embeddings_provider
      }
      if (options.seg_embeddings_model != null) {
        fields.seg_embeddings_model = options.seg_embeddings_model
      }
    }
    const data = await audioFile.arrayBuffer()
    options?.signal?.throwIfAborted()
    const name = (typeof File !== 'undefined' && audioFile instanceof File && (audioFile as File).name) ? (audioFile as File).name : 'audio'
    const type = (audioFile as any)?.type || 'application/octet-stream'
    // Local ASR can exceed the generic ten-second request budget.
    // A distinct URL makes older servers fail closed instead of ignoring an option.
    const path = options?.ephemeral === true ? "/api/v1/audio/transcriptions/ephemeral" : "/api/v1/audio/transcriptions"
    return await this.upload<any>({ path, method: 'POST', ...requestScopeFields(options?.requestScope), abortSignal: options?.signal, timeoutMs: options?.timeoutMs ?? 180000, fields, file: { name, type, data } })
  },

  async synthesizeSpeech(
    this: TldwApiClientCore,
    text: string,
    options?: TldwSpeechOptions
  ): Promise<ArrayBuffer> {
    const result = await modelsAudioMethods.synthesizeSpeechDetailed.call(
      this,
      text,
      options
    )
    return result.buffer
  },

  async synthesizeSpeechDetailed(
    this: TldwApiClientCore,
    text: string,
    options?: TldwSpeechOptions
  ): Promise<TldwSpeechDetailedResult> {
    options?.signal?.throwIfAborted()
    if (options?.returnDownloadLink && options.stream === true) {
      throw new Error("Stored speech requires non-streaming audio.")
    }
    const config = options?.requestScope?.config ?? await this.ensureConfigForRequest(true)
    const body: Record<string, any> = { input: text, text }
    if (options?.voice) body.voice = options.voice
    if (options?.model) body.model = options.model
    if (options?.responseFormat) body.response_format = options.responseFormat
    if (options?.speed != null) body.speed = options.speed
    if (options?.language) body.lang_code = options.language
    if (options?.normalizationOptions) {
      body.normalization_options = options.normalizationOptions
    }
    if (options?.extraParams) body.extra_params = options.extraParams
    if (options?.stream != null) body.stream = options.stream
    if (options?.returnDownloadLink) {
      body.return_download_link = true
      body.stream = false
    }
    const negotiatedScope =
      options?.backend && await supportsExplicitTtsBackend(this, config, options)
        ? getTtsCapabilityScope(config)
        : undefined
    options?.signal?.throwIfAborted()
    if (options?.requireExplicitBackend && !negotiatedScope) {
      throw new Error("The selected TTS backend could not be confirmed.")
    }
    const accept = (() => {
      switch ((options?.responseFormat || "").trim().toLowerCase()) {
        case "wav":
          return "audio/wav"
        case "opus":
          return "audio/opus"
        case "aac":
          return "audio/aac"
        case "flac":
          return "audio/flac"
        case "ogg":
          return "audio/ogg"
        case "webm":
          return "audio/webm"
        case "ulaw":
          return "audio/basic"
        case "pcm":
          return "audio/L16; rate=24000; channels=1"
        case "mp3":
        default:
          return "audio/mpeg"
      }
    })()
    const buildRequest = (dispatchConfig: TldwConfig) => {
      options?.signal?.throwIfAborted()
        const dispatchBody = { ...body }
        if (
          negotiatedScope &&
          getTtsCapabilityScope(dispatchConfig) === negotiatedScope
        ) {
          dispatchBody.backend = options?.backend
          dispatchBody.allow_fallback = options?.allowFallback ?? true
      } else if (options?.requireExplicitBackend) {
        throw new Error("The connection changed before the selected TTS backend could be used.")
        }
        const cfgTtsTimeout = Number(
          (dispatchConfig as any)?.ttsRequestTimeoutMs
        )
        const timeoutMs =
          options?.timeoutMs ??
          (Number.isFinite(cfgTtsTimeout) && cfgTtsTimeout > 0
            ? cfgTtsTimeout
            : 120000)
        return {
          path: "/api/v1/audio/speech",
          method: "POST",
          headers: { Accept: accept },
          body: dispatchBody,
          responseType: "arrayBuffer" as const,
          abortSignal: options?.signal,
          timeoutMs,
          returnResponse: true
        }
      }
    const response = options?.requestScope
      ? await bgRequest<unknown>({ ...buildRequest(config), ...requestScopeFields(options.requestScope),
          path: "/api/v1/audio/speech", method: "POST",
          headers: { Accept: accept, ...requestScopeFields(options.requestScope).headers } })
      : await this.requestWithCurrentConfig<any>(buildRequest, true)
    const responseRecord =
      response &&
      typeof response === "object" &&
      !ArrayBuffer.isView(response) &&
      !(response instanceof ArrayBuffer) &&
      !(typeof Blob !== "undefined" && response instanceof Blob) &&
      (Object.prototype.hasOwnProperty.call(response, "data") ||
        Object.prototype.hasOwnProperty.call(response, "headers") ||
        Object.prototype.hasOwnProperty.call(response, "ok"))
        ? (response as Record<string, any>)
        : null
    if (responseRecord?.ok === false) {
      throw createSpeechTransportError(responseRecord)
    }
    const data = responseRecord ? responseRecord.data : response
    const normalized = await normalizeArrayBuffer(data)
    if (!normalized) {
      // eslint-disable-next-line no-console
      try {
        // eslint-disable-next-line no-console
        console.error("[tldw][tts] Invalid audio buffer from /api/v1/audio/speech", {
          type: typeof data,
          tag: Object.prototype.toString.call(data),
          constructor:
            typeof data === "object" && data ? (data as any).constructor?.name : undefined,
          keys:
            typeof data === "object" && data
              ? Object.keys(data as object).slice(0, 10)
              : [],
          dataType: typeof (data as any)?.data,
          dataTag:
            typeof (data as any)?.data !== "undefined"
              ? Object.prototype.toString.call((data as any).data)
              : undefined,
          dataKeys:
            (data as any)?.data && typeof (data as any).data === "object"
              ? Object.keys((data as any).data).slice(0, 10)
              : undefined
        })
        if (typeof data === "object" && data) {
          // eslint-disable-next-line no-console
          console.error(
            "[tldw][tts] Invalid audio buffer payload sample",
            JSON.stringify(data, null, 2).slice(0, 2000)
          )
        }
      } catch (e) {
        // eslint-disable-next-line no-console
        console.error("[tldw][tts] Failed to log invalid audio buffer payload", e)
      }
      throw new Error("TTS returned an invalid audio buffer.")
    }
    const actualBackend = readResponseHeader(
      responseRecord?.headers,
      "X-TLDW-TTS-Backend"
    )?.trim() || undefined
    const fallbackHeader = readResponseHeader(
      responseRecord?.headers,
      "X-TLDW-TTS-Fallback-Used"
    )
    let generatedFileId: number | undefined
    if (options?.returnDownloadLink) {
      const id = readResponseHeader(responseRecord?.headers, "X-Generated-File-Id")?.trim() || ""
      generatedFileId = Number(id)
      if (!/^[1-9][0-9]*$/.test(id) || !Number.isSafeInteger(generatedFileId)) {
        throw new Error("Speech audio was not acknowledged as a saved file.")
      }
      const contentType = readResponseHeader(responseRecord?.headers, "Content-Type")?.trim().toLowerCase()
      if (!normalized.byteLength || !contentType?.startsWith("audio/")) {
        throw new Error("Stored speech did not return usable audio.")
      }
    }
    return {
      buffer: normalized,
      actualBackend,
      fallbackUsed: fallbackHeader?.trim().toLowerCase() === "true",
      ...(options?.returnDownloadLink ? { generatedFileId } : {})
    }
  },

  async createTtsJob(payload: {
    input: string
    model?: string
    voice?: string
    response_format?: string
    speed?: number
    lang_code?: string
    normalization_options?: Record<string, any>
    extra_params?: Record<string, any>
    backend?: string
    allow_fallback?: boolean
  }, options?: { signal?: AbortSignal; requestScope?: ServicePromptRequestScope }): Promise<{ job_id: number; status: string }> {
    const scope = requestScopeFields(options?.requestScope)
    return await bgRequest<{ job_id: number; status: string }>({
      path: "/api/v1/audio/speech/jobs",
      method: "POST",
      ...scope,
      abortSignal: options?.signal,
      headers: { "Content-Type": "application/json", ...scope.headers },
      body: payload
    })
  },

  async getTtsJobArtifacts(jobId: number, options?: { signal?: AbortSignal; requestScope?: ServicePromptRequestScope }): Promise<{
    job_id: number
    artifacts: Array<{
      output_id: number
      format: string
      type: string
      title: string
      download_url: string
      metadata?: Record<string, any>
    }>
  }> {
    const id = encodeURIComponent(String(jobId))
    return await bgRequest({
      path: `/api/v1/audio/speech/jobs/${id}/artifacts`,
      ...requestScopeFields(options?.requestScope),
      abortSignal: options?.signal,
      method: "GET"
    })
  },
}

export type ModelsAudioMethods = typeof modelsAudioMethods
