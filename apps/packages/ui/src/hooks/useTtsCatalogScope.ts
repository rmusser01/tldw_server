import { useSyncExternalStore } from "react"
import { useQuery } from "@tanstack/react-query"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import { resolveRecipePersistenceOwnerView } from "@/services/recipe-persistence-uncertainty"
import { fetchTtsProviders } from "@/services/tldw/audio-providers"
import { getAuthConnectionRevision } from "@/services/tldw/auth-connection-target"
import { LEGACY_TTS_SELECTION, readSavedTtsSelection } from "@/services/settings/tts-backend-preferences"

const subscribe = (notify: () => void) =>
  watchChatAccountChanges((changed) => { if (changed) notify() })

export const useTtsCatalogRevision = () =>
  useSyncExternalStore(subscribe, getAuthConnectionRevision, () => 0)

/** Fence the returned data even if the transport cannot cancel a pending read. */
export async function readTtsCatalog<T>(revision: number, read: () => Promise<T>): Promise<T> {
  const assertCurrent = () => {
    if (revision !== getAuthConnectionRevision()) throw new Error("TTS catalog scope changed")
  }
  assertCurrent()
  const value = await read()
  assertCurrent()
  return value
}

/** A preview must stop before dispatch if its catalog's account changes. */
export async function runTtsCatalogAction<T>(
  revision: number,
  action: (signal: AbortSignal) => Promise<T>,
  callerSignal?: AbortSignal
): Promise<T> {
  const controller = new AbortController()
  const stop = watchChatAccountChanges((changed) => { if (changed) controller.abort() })
  const signal = callerSignal ? AbortSignal.any([callerSignal, controller.signal]) : controller.signal
  try {
    return await readTtsCatalog(revision, async () => {
      signal.throwIfAborted()
      const result = await action(signal)
      signal.throwIfAborted()
      return result
    })
  } finally {
    stop()
  }
}

export function useTtsCatalogScope(enabled: boolean) {
  const revision = useTtsCatalogRevision()
  const { data: owner, isSuccess } = useQuery({
    queryKey: ["tldw-tts-catalog-owner", revision],
    queryFn: () => readTtsCatalog(revision, resolveRecipePersistenceOwnerView),
    enabled,
    // An unavailable owner is not proof that this connection is anonymous.
    staleTime: (query) => query.state.data ? Infinity : 0,
    refetchOnWindowFocus: true,
    refetchOnReconnect: true,
    retry: false,
    placeholderData: undefined
  })
  return {
    revision,
    key: [revision, owner?.ownerId ?? null, owner?.authorizationRevision ?? null] as const,
    ready: enabled && isSuccess
  }
}

export function useTtsProvidersCatalog(scope: ReturnType<typeof useTtsCatalogScope>) {
  return useQuery({
    queryKey: ["tldw-tts-providers", ...scope.key],
    queryFn: () => readTtsCatalog(scope.revision, () => fetchTtsProviders({ throwOnError: true })),
    enabled: scope.ready,
    retry: false,
    refetchOnWindowFocus: true,
    refetchOnReconnect: true,
    placeholderData: undefined
  })
}

export function useSavedTtsSelection(enabled: boolean, mode: "active" | "legacy" = "active") {
  const scope = useTtsCatalogScope(enabled)
  const { data } = useQuery({
    queryKey: ["fetchTTSSettings", "selection", mode, ...scope.key],
    queryFn: () => readSavedTtsSelection(scope.key, mode),
    enabled: scope.ready,
    placeholderData: undefined
  })
  return data ?? LEGACY_TTS_SELECTION
}

/** The realtime voice protocol cannot select an explicit speech gateway. */
export const useLegacyTtsSelection = (enabled: boolean) => useSavedTtsSelection(enabled, "legacy")
