import { useQuery } from "@tanstack/react-query"
import { useServerCapabilities } from "@/hooks/useServerCapabilities"
import { useServerOnline } from "@/hooks/useServerOnline"
import { readTtsCatalog, useTtsCatalogScope, useTtsProvidersCatalog } from "@/hooks/useTtsCatalogScope"
import { getModels, getVoices, type Model, type Voice } from "@/services/elevenlabs"
import type { TldwTtsVoiceInfo } from "@/services/tldw/audio-providers"
import { fetchTldwTtsModels, type TldwTtsModel } from "@/services/tldw/audio-models"
import { pickMixFields } from "@/services/tldw/voice-mix-fields"
import { fetchTldwVoiceCatalog } from "@/services/tldw/audio-voices"
import { toServerTtsProviderKey } from "@/services/tldw/tts-provider-keys"

const ELEVENLABS_METADATA_TIMEOUT_MS = 10_000

export const OPENAI_TTS_MODELS = [
  { label: "tts-1", value: "tts-1" },
  { label: "tts-1-hd", value: "tts-1-hd" }
]

export const OPENAI_TTS_VOICES: Record<string, { label: string; value: string }[]> = {
  "tts-1": [
    { label: "alloy", value: "alloy" },
    { label: "echo", value: "echo" },
    { label: "fable", value: "fable" },
    { label: "onyx", value: "onyx" },
    { label: "nova", value: "nova" },
    { label: "shimmer", value: "shimmer" }
  ],
  "tts-1-hd": [
    { label: "alloy", value: "alloy" },
    { label: "echo", value: "echo" },
    { label: "fable", value: "fable" },
    { label: "onyx", value: "onyx" },
    { label: "nova", value: "nova" },
    { label: "shimmer", value: "shimmer" }
  ]
}

type ElevenLabsData = {
  voices: Voice[]
  models: Model[]
} | null

type UseTtsProviderDataArgs = {
  provider?: string
  backend?: string
  model?: string
  elevenLabsApiKey?: string | null
  inferredProviderKey?: string | null
  scope?: ReturnType<typeof useTtsCatalogScope>
}

export const useTtsProviderData = ({
  provider,
  backend,
  model,
  elevenLabsApiKey,
  inferredProviderKey,
  scope
}: UseTtsProviderDataArgs) => {
  const { capabilities, loading: capsLoading } = useServerCapabilities()
  const isOnline = useServerOnline()
  const hasAudio =
    isOnline &&
    !capsLoading &&
    Boolean(capabilities?.hasTts ?? capabilities?.hasAudio)

  const standaloneScope = useTtsCatalogScope(hasAudio && !scope)
  const catalogScope = scope ? { ...scope, ready: scope.ready && hasAudio } : standaloneScope
  const {
    data: providersInfo,
    error: providersError,
    isLoading: providersLoading,
    isFetching: providersRefreshing,
    refetch: refetchTtsProviders
  } = useTtsProvidersCatalog(catalogScope)

  const explicitBackend =
    providersInfo?.supports_explicit_backend === true && backend && providersInfo.providers[backend]
      ? backend
      : undefined

  const { data: tldwTtsModels } = useQuery<TldwTtsModel[]>({
    queryKey: ["tldw-tts-models", ...catalogScope.key, explicitBackend],
    queryFn: () => readTtsCatalog(catalogScope.revision, () => fetchTldwTtsModels(explicitBackend)),
    enabled: catalogScope.ready,
    placeholderData: undefined
  })

  const catalogProvider = explicitBackend
    ? explicitBackend
    : inferredProviderKey
      ? toServerTtsProviderKey(inferredProviderKey)
      : null
  const catalogModel = explicitBackend ? model : undefined

  const { data: tldwVoiceCatalog } = useQuery<TldwTtsVoiceInfo[]>({
    queryKey: ["tldw-voice-catalog", ...catalogScope.key, catalogProvider, catalogModel],
    queryFn: () => readTtsCatalog(catalogScope.revision, async () => {
      if (!catalogProvider) return []
      const voices = await fetchTldwVoiceCatalog(
        catalogProvider,
        catalogModel ? { model: catalogModel } : undefined
      )
      return voices.map((v) => ({
        id: v.voice_id || v.id || v.name,
        name: v.name || v.voice_id || v.id,
        language: v.language,
        gender: v.gender,
        description: v.description,
        preview_url: v.preview_url,
        ...pickMixFields(v)
      })) as TldwTtsVoiceInfo[]
    }),
    enabled: catalogScope.ready && provider === "tldw" && Boolean(catalogProvider),
    placeholderData: undefined
  })

  const {
    data: elevenLabsData,
    isLoading: elevenLabsLoading,
    error: elevenLabsError,
    refetch: refetchElevenLabs
  } =
    useQuery<ElevenLabsData>({
      queryKey: ["tts-playground-elevenlabs", provider, elevenLabsApiKey],
      queryFn: async () => {
        if (provider !== "elevenlabs" || !elevenLabsApiKey) {
          return null
        }
        const [voices, models] = await Promise.all([
          getVoices(elevenLabsApiKey, { timeoutMs: ELEVENLABS_METADATA_TIMEOUT_MS }),
          getModels(elevenLabsApiKey, { timeoutMs: ELEVENLABS_METADATA_TIMEOUT_MS })
        ])
        return { voices, models }
      },
      enabled: provider === "elevenlabs" && Boolean(elevenLabsApiKey),
      retry: false
    })

  return {
    hasAudio,
    ffmpegAvailable: capabilities?.ffmpegAvailable ?? null,
    providersInfo,
    providersError,
    providersLoading: hasAudio && (!catalogScope.ready || providersLoading),
    providersRefreshing,
    refetchTtsProviders,
    catalogScope,
    tldwTtsModels,
    tldwVoiceCatalog,
    elevenLabsData,
    elevenLabsLoading,
    elevenLabsError,
    refetchElevenLabs
  }
}
