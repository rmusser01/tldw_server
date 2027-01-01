import {
  getElevenLabsApiKey,
  getElevenLabsModel,
  getElevenLabsVoiceId,
  getOpenAITTSModel,
  getOpenAITTSVoice,
  getRemoveReasoningTagTTS,
  getSpeechPlaybackSpeed,
  getTTSProvider,
  getTldwTTSSelection,
  getTldwTTSSpeed,
  getVoice,
  isSSMLEnabled,
  isSupportedTldwTtsResponseFormat,
  normalizeTldwTtsResponseFormat
} from "@/services/tts"
import { isCanonicalTtsGateway, LEGACY_TTS_SELECTION, restoreTtsBackendSelection } from "@/services/settings/tts-backend-preferences"
import { getAuthConnectionRevision } from "@/services/tldw/auth-connection-target"
import { readTtsCatalog, runTtsCatalogAction } from "@/hooks/useTtsCatalogScope"
import { markdownToSSML } from "@/utils/markdown-to-ssml"
import { removeReasoning } from "@/libs/reasoning"
import { markdownToText } from "@/utils/markdown-to-text"
import { generateSpeech } from "@/services/elevenlabs"
import { generateOpenAITTS } from "@/services/openai-tts"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { fetchTtsProviders, type TldwTtsModelCapabilities } from "@/services/tldw/audio-providers"
import { inferProviderFromModel } from "@/utils/provider-registry"
import {
  TTS_PROVIDER_VALUES,
  type TtsProviderValue
} from "@/services/tts-providers"

export type TtsProviderKey = TtsProviderValue

export type TtsProviderOverrides = {
  provider?: string
  elevenLabsModel?: string
  elevenLabsVoiceId?: string
  elevenLabsSpeed?: number
  tldwModel?: string
  tldwVoice?: string
  tldwBackend?: string
  tldwGatewayCapabilities?: Pick<TldwTtsModelCapabilities, "supports_speed" | "supports_language">
  tldwAllowFallback?: boolean
  tldwResponseFormat?: string
  tldwSpeed?: number
  tldwLanguage?: string
  tldwNormalizationOptions?: {
    normalize?: boolean
    unit_normalization?: boolean
    url_normalization?: boolean
    email_normalization?: boolean
    phone_normalization?: boolean
    optional_pluralization_normalization?: boolean
  }
  tldwExtraParams?: Record<string, any>
  openAiModel?: string
  openAiVoice?: string
  openAiSpeed?: number
}

export type TtsSynthesisResult = {
  buffer: ArrayBuffer
  format: string
  mimeType: string
  actualBackend?: string
  fallbackUsed?: boolean
}

export type TtsSynthesizeOptions = {
  signal?: AbortSignal
}

export type TtsFormatInfo = {
  requested?: string | null
  resolved: string
  isFallback: boolean
}

export type TtsCacheSettings = {
  provider: string
  backend?: string | null
  cacheable?: boolean
  model?: string | null
  voice?: string | null
  speed?: number | null
  format?: string | null
  language?: string | null
}

export type TtsTextNormalizer = (text: string) => string

export type TtsProviderContext = {
  provider: string
  utterance: string
  normalizeText: TtsTextNormalizer
  playbackSpeed: number
  supported: boolean
  browserVoiceName?: string | null
  synthesize?: (
    text: string,
    options?: TtsSynthesizeOptions
  ) => Promise<TtsSynthesisResult>
  formatInfo?: TtsFormatInfo
  cacheSettings?: TtsCacheSettings
}

const SUPPORTED_TTS_PROVIDERS = new Set<TtsProviderKey>(TTS_PROVIDER_VALUES)

export const formatToMimeType = (format: string): string => {
  switch (format) {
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
}

const normalizeUtteranceWithSettings = (
  text: string,
  {
    shouldRemoveReasoning,
    ssmlEnabled
  }: {
    shouldRemoveReasoning: boolean
    ssmlEnabled: boolean
  }
): string => {
  let utterance = text
  if (shouldRemoveReasoning) {
    utterance = removeReasoning(utterance)
  }

  if (ssmlEnabled) {
    return markdownToSSML(utterance)
  }

  return markdownToText(utterance)
}

export const resolveTtsTextNormalizer = async (): Promise<TtsTextNormalizer> => {
  const [shouldRemoveReasoning, ssmlEnabled] = await Promise.all([
    getRemoveReasoningTagTTS(),
    isSSMLEnabled()
  ])

  return (text: string) =>
    normalizeUtteranceWithSettings(text, { shouldRemoveReasoning, ssmlEnabled })
}

export const applyBrowserSpeechSynthesisVoice = (
  utterance: SpeechSynthesisUtterance,
  synthesis: SpeechSynthesis | null | undefined,
  voiceName?: string | null
): (() => void) => {
  const noop = () => undefined
  const targetVoiceName = String(voiceName || "").trim()
  if (
    !targetVoiceName ||
    !synthesis ||
    typeof synthesis.getVoices !== "function"
  ) {
    return noop
  }

  let cleanup: () => void = noop
  let cleanedUp = false
  const applyVoice = () => {
    if (cleanedUp) return
    const selectedVoice = synthesis
      .getVoices()
      .find((voice) => voice.name === targetVoiceName)
    if (selectedVoice) {
      utterance.voice = selectedVoice
    }
  }

  applyVoice()
  if (utterance.voice) return noop

  if (
    typeof synthesis.addEventListener !== "function" ||
    typeof synthesis.removeEventListener !== "function"
  ) {
    return noop
  }

  const handleVoicesChanged = () => {
    applyVoice()
    if (utterance.voice) {
      cleanup()
    }
  }

  cleanup = () => {
    if (cleanedUp) return
    cleanedUp = true
    synthesis.removeEventListener("voiceschanged", handleVoicesChanged)
  }
  synthesis.addEventListener("voiceschanged", handleVoicesChanged)
  return cleanup
}

export const inferTldwProviderFromModel = (
  model?: string | null
): string | null => inferProviderFromModel(model, "tts")

export const resolveTtsProviderContext = async (
  text: string,
  overrides?: TtsProviderOverrides
): Promise<TtsProviderContext> => {
  const revision = getAuthConnectionRevision()
  const rawProvider = overrides?.provider ?? (await getTTSProvider())
  const provider = String(rawProvider || '').trim().toLowerCase()
  const normalizeText = await resolveTtsTextNormalizer()
  const utterance = normalizeText(text)
  const playbackSpeed = await getSpeechPlaybackSpeed()

  if (!SUPPORTED_TTS_PROVIDERS.has(provider as TtsProviderKey)) {
    return {
      provider,
      utterance,
      normalizeText,
      playbackSpeed,
      supported: false
    }
  }

  if (provider === "browser") {
    const browserVoiceName = await getVoice()
    return {
      provider,
      utterance,
      normalizeText,
      playbackSpeed,
      supported: true,
      browserVoiceName
    }
  }

  if (provider === "elevenlabs") {
    const apiKey = await getElevenLabsApiKey()
    const baseModel = await getElevenLabsModel()
    const baseVoice = await getElevenLabsVoiceId()
    const modelId = overrides?.elevenLabsModel || baseModel
    const voiceId = overrides?.elevenLabsVoiceId || baseVoice
    const speed = overrides?.elevenLabsSpeed

    if (!apiKey || !modelId || !voiceId) {
      throw new Error("Missing ElevenLabs configuration")
    }

    return {
      provider,
      utterance,
      normalizeText,
      playbackSpeed,
      supported: true,
      cacheSettings: {
        provider,
        model: modelId,
        voice: voiceId,
        speed,
        format: "mp3"
      },
      synthesize: async (segment: string, _options?: TtsSynthesizeOptions) => ({
        buffer: await generateSpeech(apiKey, segment, voiceId, modelId, speed, {
          signal: _options?.signal
        }),
        format: "mp3",
        mimeType: "audio/mpeg",
        fallbackUsed: false
      })
    }
  }

  if (provider === "openai") {
    const baseModel = await getOpenAITTSModel()
    const baseVoice = await getOpenAITTSVoice()
    const model = overrides?.openAiModel || baseModel
    const voice = overrides?.openAiVoice || baseVoice
    const speed = overrides?.openAiSpeed

    return {
      provider,
      utterance,
      normalizeText,
      playbackSpeed,
      supported: true,
      cacheSettings: {
        provider,
        model,
        voice,
        speed,
        format: "mp3"
      },
      synthesize: async (segment: string, _options?: TtsSynthesizeOptions) => ({
        buffer: await generateOpenAITTS({
          text: segment,
          model,
          voice,
          speed,
          signal: _options?.signal
        }),
        format: "mp3",
        mimeType: "audio/mpeg",
        fallbackUsed: false
      })
    }
  }

  const explicitBackend = overrides?.tldwBackend
  let defaults = explicitBackend === "" ? await getTldwTTSSelection("legacy") : await getTldwTTSSelection()
  let requestedBackend = explicitBackend ?? (defaults.backend === "legacy" ? "" : defaults.backend)
  let gatewayCaps = overrides?.tldwGatewayCapabilities
  if (explicitBackend === undefined && isCanonicalTtsGateway(requestedBackend)) {
    const catalog = await readTtsCatalog(revision, () => fetchTtsProviders({ throwOnError: true }))
    if (!catalog) throw new Error("Could not verify the saved speech backend.")
    const capability = catalog.supports_explicit_backend === true ? catalog.providers[requestedBackend] : undefined
    if (capability) {
      defaults = restoreTtsBackendSelection(defaults, { ...LEGACY_TTS_SELECTION, backend: requestedBackend }, capability)
      gatewayCaps = capability.model_capabilities?.[overrides?.tldwModel ?? defaults.model]
    } else {
      requestedBackend = ""
      defaults = await getTldwTTSSelection("legacy")
    }
  }
  if ((requestedBackend || "legacy") !== defaults.backend) defaults = LEGACY_TTS_SELECTION
  const isGateway = isCanonicalTtsGateway(requestedBackend)
  const allowFallback = overrides?.tldwAllowFallback ?? defaults.allowFallback
  const rawResponseFormat = overrides?.tldwResponseFormat ?? defaults.format
  const responseFormat = normalizeTldwTtsResponseFormat(rawResponseFormat)
  const model = overrides?.tldwModel ?? defaults.model
  const voice = overrides?.tldwVoice ?? defaults.voice
  let speed = overrides?.tldwSpeed ?? (await getTldwTTSSpeed())
  const language = overrides?.tldwLanguage
  if (isGateway && explicitBackend !== undefined && !gatewayCaps &&
      (overrides?.tldwSpeed !== undefined || language)) {
    const catalog = await readTtsCatalog(revision, () => fetchTtsProviders())
    if (catalog?.supports_explicit_backend === true) {
      gatewayCaps = catalog.providers[requestedBackend]?.model_capabilities?.[model]
    }
  }
  const normalizationOptions = overrides?.tldwNormalizationOptions
  const extraParams = overrides?.tldwExtraParams
  if (inferTldwProviderFromModel(model) === "kokoro" && Number.isFinite(speed)) {
    speed = Math.min(2, Math.max(0.5, speed))
  }
  const mimeType = formatToMimeType(responseFormat)
  const formatInfo: TtsFormatInfo = {
    requested: rawResponseFormat,
    resolved: responseFormat,
    isFallback: Boolean(rawResponseFormat) &&
      !isSupportedTldwTtsResponseFormat(rawResponseFormat)
  }

  return {
    provider,
    utterance,
    normalizeText,
    playbackSpeed,
    supported: true,
    formatInfo,
    cacheSettings: {
      provider,
      backend: requestedBackend || undefined,
      cacheable: !requestedBackend,
      model,
      voice,
      speed,
      format: responseFormat,
      language
    },
    synthesize: async (segment: string, options?: TtsSynthesizeOptions) => {
      const result = await runTtsCatalogAction(revision, (signal) => tldwClient.synthesizeSpeechDetailed(segment, {
        model,
        voice,
        responseFormat,
        ...(!isGateway || gatewayCaps?.supports_speed ? { speed } : {}),
        ...(!isGateway || gatewayCaps?.supports_language ? { language } : {}),
        normalizationOptions,
        extraParams,
        backend: requestedBackend || undefined,
        requireExplicitBackend: isGateway,
        allowFallback,
        stream: false,
        signal
      }), options?.signal)
      return {
        buffer: result.buffer,
        format: responseFormat,
        mimeType,
        actualBackend: result.actualBackend,
        fallbackUsed: result.fallbackUsed
      }
    }
  }
}
