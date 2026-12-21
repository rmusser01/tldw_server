import { resolveRecipePersistenceOwnerView } from "@/services/recipe-persistence-uncertainty"
import { getWatchlistsAccountGeneration } from "@/services/watchlists-account-boundary"

// Only unacknowledged intents survive a reload. Never store input text or a response.
const lifetimeMs = 24 * 60 * 60 * 1000
const unresolved = new Map<string, string>()
const validId = /^(?:[a-f0-9]{32}|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})$/

function newKey() {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID()
  // randomUUID is restricted to secure contexts. Self-hosted HTTP still has getRandomValues.
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), n => n.toString(16).padStart(2, "0")).join("")
}

const refusedStages = new Set([
  "stage_already_ready", "unknown_delivery_confirmation_required", "audio_retry_run_in_progress",
  "audio_retry_not_queued"
])

function definitelyRefused(error: unknown, replay: boolean) {
  const response = error as { status?: number; code?: string; details?: { detail?: unknown } } | null
  if (response?.status !== 409) return !replay && [400, 401, 403, 404, 422, 429].includes(response?.status ?? 0)
  const detail = response.details?.detail ?? response.details
  const code = typeof detail === "string" ? detail : (detail as { code?: string } | null)?.code
  return refusedStages.has(code ?? response.code ?? "")
}

function readIntent(key: string, persist: boolean) {
  let record = unresolved.get(key)
  if (persist && !record) {
    try {
      record = sessionStorage.getItem(key) ?? undefined
    } catch {
      // Storage may be blocked. The in-memory key still covers reconnects.
    }
  }
  if (record) {
    const [stamp, id] = record.split(":")
    const age = Date.now() - Number(stamp)
    if (age >= 0 && age < lifetimeMs && validId.test(id)) return record
  }
  return undefined
}

function hasScopedIntent(action: string) {
  const keys = new Set(unresolved.keys())
  try {
    for (const key of Object.keys(sessionStorage)) keys.add(key)
  } catch {
    // Still check in-memory intents when tab storage is unavailable.
  }
  for (const key of keys) {
    if (key.startsWith("watchlists:pending:") && key.endsWith(":" + action) && readIntent(key, true)) return true
  }
  return false
}

export async function submitWatchlistOperation<T>(
  action: string,
  submit: (headers: Record<string, string>) => Promise<T>
): Promise<T> {
  const generation = getWatchlistsAccountGeneration()
  const owner = await resolveRecipePersistenceOwnerView().catch(() => null)
  if (generation !== getWatchlistsAccountGeneration()) {
    throw new DOMException("Watchlists account changed", "AbortError")
  }
  const persist = !!owner?.ownerId
  const memoryKey = "unscoped:" + generation + ":" + action
  if (!persist && hasScopedIntent(action)) {
    throw new Error("Could not verify your account for this retry. Reconnect and try again.")
  }
  const key = persist ? "watchlists:pending:" + owner?.ownerId + ":" + action : memoryKey
  const previous = readIntent(key, persist) ?? readIntent(memoryKey, false)
  const record = previous ?? Date.now() + ":" + newKey()
  if (persist) unresolved.delete(memoryKey)
  unresolved.set(key, record)
  if (persist) {
    try {
      sessionStorage.setItem(key, record)
    } catch {
      // Private browsing and quota errors must not prevent a user-requested run.
    }
  }

  let acknowledged = false
  try {
    const result = await submit({ "Idempotency-Key": record.split(":")[1] })
    acknowledged = true
    return result
  } catch (error) {
    // A timeout, pending receipt or server error may follow a committed write.
    acknowledged = definitelyRefused(error, previous != null)
    throw error
  } finally {
    if (acknowledged && unresolved.get(key) === record) {
      unresolved.delete(key)
      if (persist) {
        try {
          if (sessionStorage.getItem(key) === record) sessionStorage.removeItem(key)
        } catch {
          // A stale receipt can only replay the same action until expiry.
        }
      }
    }
  }
}
