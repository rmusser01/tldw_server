import { useSyncExternalStore } from "react"
import { useQuery } from "@tanstack/react-query"
import { useTranslation } from "react-i18next"
import { getChatModelsCacheGeneration, subscribeChatModelsInvalidation } from "@/services/chat-models-invalidation"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { buildProviderAvailabilityMap, normalizeProviderAvailabilityKey } from "@/services/tldw/model-provider-availability"

/** Resolve the configured origin for the current viewer without saving it in the transcript. */
export function ChatProviderEndpoint({ provider }: { provider: string }) {
  const { t } = useTranslation("common")
  const generation = useSyncExternalStore(subscribeChatModelsInvalidation, getChatModelsCacheGeneration, getChatModelsCacheGeneration)
  const key = normalizeProviderAvailabilityKey(provider)
  const { data: origin } = useQuery({
    queryKey: ["chat:provider-endpoints", generation],
    queryFn: () => buildProviderAvailabilityMap(async () => {
      await tldwClient.initialize()
      return tldwClient.getProviders()
    }),
    select: providers => key ? providers.get(key)?.endpointOrigin ?? null : null,
    enabled: Boolean(key),
    retry: false,
    staleTime: 60_000
  })
  if (!origin) return null
  return <p className="mt-1 text-xs">
    {t("error.configuredProviderEndpoint", "Configured provider endpoint")} <code>{origin}</code>
  </p>
}
