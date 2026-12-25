// Shared capability probe: answers "does this server expose path X" from the
// server's openapi.json. The spec (historically ~1.4 MB - see
// ./openapi-guard.ts) is fetched at most once per server URL per session;
// in-flight requests are deduplicated by storing the promise, and failures
// are held against a short TTL so an unreachable server is not hammered.

export type ServerPathMethods = Readonly<Record<string, readonly string[]>>

const specCache = new Map<string, Promise<ServerPathMethods | null>>()
const failures = new Map<string, number>()
const FAILURE_RETRY_MS = 60_000
const httpMethods = new Set(["get", "put", "post", "delete", "options", "head", "patch", "trace"])

async function fetchServerPathMethods(serverUrl: string): Promise<ServerPathMethods> {
  const response = await fetch(`${serverUrl}/openapi.json`)
  if (!response.ok) throw new Error(`openapi probe ${response.status}`)
  const spec = await response.json()
  // Keep only names needed for lookup, leaving schema payloads eligible for GC.
  return Object.fromEntries(Object.entries(spec?.paths ?? {}).map(([path, item]) => [
    path,
    item && typeof item === "object" && !Array.isArray(item)
      ? Object.keys(item).map(key => key.toLowerCase()).filter(key => httpMethods.has(key))
      : []
  ]))
}

export async function getServerPathMethods(serverUrl: string): Promise<ServerPathMethods | null> {
  const baseUrl = serverUrl.replace(/\/+$/, "")
  const cached = specCache.get(baseUrl)
  if (cached) return cached
  const failedAt = failures.get(baseUrl)
  if (failedAt !== undefined && Date.now() - failedAt < FAILURE_RETRY_MS) return null

  const request = fetchServerPathMethods(baseUrl).catch(() => {
    specCache.delete(baseUrl)
    failures.set(baseUrl, Date.now())
    return null
  })
  specCache.set(baseUrl, request)
  return request
}

// Tri-state answer: true = spec advertises the path; false = spec was fetched
// and definitively lacks the path; null = the probe itself failed (network
// error / non-ok response), so support is UNKNOWN - callers must not present
// null as "not available on this server".
export async function serverSupportsPath(serverUrl: string, path: string): Promise<boolean | null> {
  const paths = await getServerPathMethods(serverUrl)
  return paths === null ? null : Object.hasOwn(paths, path)
}
export function clearCapabilityProbeCacheForTests(): void { specCache.clear(); failures.clear() }
