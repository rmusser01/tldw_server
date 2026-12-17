import { QueryClient } from "@tanstack/react-query"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"

const RATE_LIMIT_PATTERN = /(429|rate limit|too many requests)/i
const MAX_QUERY_RETRIES = 1

const isRateLimitError = (error: unknown): boolean => {
  if (!error) return false
  const msg =
    error instanceof Error ? error.message : String(error || "")
  return RATE_LIMIT_PATTERN.test(msg)
}

const buildQueryClient = (): QueryClient =>
  new QueryClient({
    defaultOptions: {
      queries: {
        refetchOnWindowFocus: false,
        refetchOnReconnect: false,
        retry: (failureCount, error) => {
          if (isRateLimitError(error)) return false
          return failureCount < MAX_QUERY_RETRIES
        }
      }
    }
  })

let singleton: QueryClient | null = null
let accountGeneration = 0
const accountListeners = new Set<() => void>()

export const getQueryAccountGeneration = () => accountGeneration
export const subscribeQueryAccount = (listener: () => void) => {
  accountListeners.add(listener)
  return () => { accountListeners.delete(listener) }
}

const stopWatchingAccount = watchChatAccountChanges((invalidated, _config, source) => {
  if (!invalidated) return
  if (source instanceof CustomEvent && source.type === "tldw:config-updated" && source.detail?.firstConnection === true) {
    // No previous account: a first connection, or a browser that was signed out or never connected.
    // Nothing is isolated, so reset in place and keep the mounted page.
    void singleton?.resetQueries()
    return
  }
  const previous = singleton
  singleton = null
  accountGeneration += 1
  previous?.clear()
  for (const listener of accountListeners) listener()
})
const queryClientHot = (import.meta as { hot?: { dispose: (callback: () => void) => void } }).hot
queryClientHot?.dispose(stopWatchingAccount)

export const getQueryClient = (): QueryClient => {
  if (!singleton) {
    singleton = buildQueryClient()
  }
  return singleton
}

export const createQueryClient = (): QueryClient => buildQueryClient()

/** A held first page must retire before a write's finder refresh starts. */
export const invalidateServerChatHistory = async (
  queryClient: QueryClient,
  isCurrent: () => boolean = () => true
): Promise<void> => {
  if (!isCurrent()) return;
  const filters = { queryKey: ['serverChatHistory'] };
  await queryClient.cancelQueries(filters);
  if (isCurrent()) await queryClient.invalidateQueries(filters);
};
