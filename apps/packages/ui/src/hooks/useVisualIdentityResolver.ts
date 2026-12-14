import React from "react"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type {
  VisualIdentityActorKind,
  VisualIdentityResolveRequest,
  VisualIdentityResolveResponse
} from "@/types/visual-identities"

export type VisualIdentityResolverClient = {
  resolveVisualIdentityBinding: (
    request: VisualIdentityResolveRequest
  ) => Promise<VisualIdentityResolveResponse>
}

export type UseVisualIdentityResolverOptions = {
  actorKind?: VisualIdentityActorKind | null
  actorId?: number | string | null
  expressionKey?: string | null
  manualOverrideExpressionKey?: string | null
  moodExpressionKey?: string | null
  roleId?: string | null
  roleLabel?: string | null
  overridePackId?: number | null
  overridePackVersionId?: number | null
  allowOverrideFallback?: boolean | null
  enabled?: boolean
  client?: VisualIdentityResolverClient
}

export type UseVisualIdentityResolverResult = {
  resolution: VisualIdentityResolveResponse | null
  isLoading: boolean
  error: unknown
  refresh: () => void
}

export type UseVisualIdentityExpressionAvailabilityOptions = {
  actorKind?: VisualIdentityActorKind | null
  actorId?: number | string | null
  expressions?: readonly string[]
  enabled?: boolean
  client?: VisualIdentityResolverClient
}

export type UseVisualIdentityExpressionAvailabilityResult = {
  availability: Record<string, boolean>
  isLoading: boolean
  error: unknown
  refresh: () => void
}

const resolutionCache = new Map<string, VisualIdentityResolveResponse | null>()
const availabilityCache = new Map<string, Record<string, boolean>>()
const resolutionInFlight = new Map<
  string,
  Promise<VisualIdentityResolveResponse | null>
>()
const availabilityInFlight = new Map<
  string,
  Promise<{ availability: Record<string, boolean>; error: unknown }>
>()
const cacheInvalidationListeners = new Set<() => void>()
let cacheGeneration = 0

export const clearVisualIdentityResolverCaches = () => {
  cacheGeneration += 1
  resolutionCache.clear()
  availabilityCache.clear()
  resolutionInFlight.clear()
  availabilityInFlight.clear()
  cacheInvalidationListeners.forEach((listener) => listener())
}

// Actor IDs are local to an account and server. Retire both completed and
// in-flight lookups even if no chat surface is mounted during the switch.
const stopWatchingAccount = watchChatAccountChanges((invalidated) => {
  if (invalidated) clearVisualIdentityResolverCaches()
})
const hot = (import.meta as { hot?: { dispose: (callback: () => void) => void } }).hot
hot?.dispose(stopWatchingAccount)

const subscribe = (listener: () => void) => {
  cacheInvalidationListeners.add(listener)
  return () => { cacheInvalidationListeners.delete(listener) }
}
const getGeneration = () => cacheGeneration
const useGeneration = () => React.useSyncExternalStore(subscribe, getGeneration, getGeneration)

const buildResolverCacheKey = ({
  actorKind,
  actorId,
  expressionKey,
  manualOverrideExpressionKey,
  moodExpressionKey,
  roleId,
  roleLabel,
  overridePackId,
  overridePackVersionId,
  allowOverrideFallback
}: Required<
  Pick<
    UseVisualIdentityResolverOptions,
    | "actorKind"
    | "actorId"
    | "expressionKey"
    | "manualOverrideExpressionKey"
    | "moodExpressionKey"
    | "roleId"
    | "roleLabel"
    | "overridePackId"
    | "overridePackVersionId"
    | "allowOverrideFallback"
  >
>) =>
  JSON.stringify([
    actorKind,
    String(actorId),
    expressionKey || "neutral",
    manualOverrideExpressionKey || "",
    moodExpressionKey || "",
    roleId || "",
    roleLabel || "",
    overridePackId ?? "",
    overridePackVersionId ?? "",
    allowOverrideFallback ?? ""
  ])

export const resolveVisualIdentityBindingWithCache = (
  client: VisualIdentityResolverClient,
  request: VisualIdentityResolveRequest
): Promise<VisualIdentityResolveResponse | null> => {
  const cacheKey = buildResolverCacheKey({
    actorKind: request.actor_kind,
    actorId: request.actor_id,
    expressionKey: request.expression_key || "neutral",
    manualOverrideExpressionKey: request.manual_override_expression_key || null,
    moodExpressionKey: request.mood_expression_key || null,
    roleId: request.role_id || null,
    roleLabel: request.role_label || null,
    overridePackId: request.override_pack_id ?? null,
    overridePackVersionId: request.override_pack_version_id ?? null,
    allowOverrideFallback: request.allow_override_fallback ?? null
  })
  if (resolutionCache.has(cacheKey)) {
    return Promise.resolve(resolutionCache.get(cacheKey) ?? null)
  }
  let inFlight = resolutionInFlight.get(cacheKey)
  if (!inFlight) {
    const generation = cacheGeneration
    inFlight = client
      .resolveVisualIdentityBinding(request)
      .then((nextResolution) => {
        if (cacheGeneration !== generation) return null
        resolutionCache.set(cacheKey, nextResolution)
        return nextResolution
      })
      .finally(() => {
        if (resolutionInFlight.get(cacheKey) === inFlight) {
          resolutionInFlight.delete(cacheKey)
        }
      })
    resolutionInFlight.set(cacheKey, inFlight)
  }
  return inFlight
}

export const useVisualIdentityResolver = ({
  actorKind,
  actorId,
  expressionKey = "neutral",
  manualOverrideExpressionKey = null,
  moodExpressionKey = null,
  roleId = null,
  roleLabel = null,
  overridePackId = null,
  overridePackVersionId = null,
  allowOverrideFallback = null,
  enabled = true,
  client = tldwClient
}: UseVisualIdentityResolverOptions): UseVisualIdentityResolverResult => {
  const normalizedActorId =
    actorId === null || actorId === undefined || String(actorId).trim() === ""
      ? null
      : actorId
  const canResolve = Boolean(enabled && actorKind && normalizedActorId != null)
  const [revision, setRevision] = React.useState(0)
  const [resolved, setResolved] = React.useState<{
    key: string
    generation: number
    value: VisualIdentityResolveResponse | null
  } | null>(null)
  const [isLoading, setIsLoading] = React.useState(false)
  const [error, setError] = React.useState<unknown>(null)

  const generation = useGeneration()

  const cacheKey = React.useMemo(() => {
    if (!canResolve || !actorKind || normalizedActorId == null) return null
    return buildResolverCacheKey({
      actorKind,
      actorId: normalizedActorId,
      expressionKey,
      manualOverrideExpressionKey,
      moodExpressionKey,
      roleId,
      roleLabel,
      overridePackId,
      overridePackVersionId,
      allowOverrideFallback
    })
  }, [
    allowOverrideFallback,
    actorKind,
    canResolve,
    expressionKey,
    manualOverrideExpressionKey,
    moodExpressionKey,
    normalizedActorId,
    overridePackId,
    overridePackVersionId,
    roleId,
    roleLabel
  ])

  React.useEffect(() => {
    if (!canResolve || !actorKind || normalizedActorId == null || !cacheKey) {
      setResolved(null)
      setIsLoading(false)
      setError(null)
      return
    }

    if (resolutionCache.has(cacheKey)) {
      const value = resolutionCache.get(cacheKey) ?? null
      setResolved((previous) =>
        previous?.key === cacheKey && previous.generation === generation && previous.value === value
          ? previous
          : { key: cacheKey, generation, value }
      )
      setIsLoading(false)
      setError(null)
      return
    }

    let cancelled = false
    setIsLoading(true)
    setError(null)

    resolveVisualIdentityBindingWithCache(client, {
      actor_kind: actorKind,
      actor_id: normalizedActorId,
      expression_key: expressionKey || "neutral",
      manual_override_expression_key: manualOverrideExpressionKey || null,
      mood_expression_key: moodExpressionKey || null,
      role_id: roleId || null,
      role_label: roleLabel || null,
      override_pack_id: overridePackId ?? null,
      override_pack_version_id: overridePackVersionId ?? null,
      allow_override_fallback: allowOverrideFallback ?? null
    })
      .then((nextResolution) => {
        if (cancelled) return
        setResolved({ key: cacheKey, generation, value: nextResolution })
      })
      .catch((nextError) => {
        if (cancelled) return
        setError(nextError)
        setResolved(null)
      })
      .finally(() => {
        if (!cancelled) {
          setIsLoading(false)
        }
      })

    return () => {
      cancelled = true
    }
  }, [
    actorKind,
    allowOverrideFallback,
    cacheKey,
    generation,
    canResolve,
    client,
    expressionKey,
    manualOverrideExpressionKey,
    moodExpressionKey,
    normalizedActorId,
    overridePackId,
    overridePackVersionId,
    revision,
    roleId,
    roleLabel
  ])

  const refresh = React.useCallback(() => {
    if (cacheKey) {
      resolutionCache.delete(cacheKey)
      resolutionInFlight.delete(cacheKey)
    }
    setRevision((value) => value + 1)
  }, [cacheKey])

  const resolution = resolved?.key === cacheKey && resolved.generation === generation
    ? resolved.value
    : null
  return { resolution, isLoading, error, refresh }
}

const buildAvailabilityCacheKey = ({
  actorKind,
  actorId,
  expressionKeySignature
}: {
  actorKind: VisualIdentityActorKind
  actorId: number | string
  expressionKeySignature: string
}) => JSON.stringify([actorKind, String(actorId), expressionKeySignature])

const buildExpressionKeySignature = (expressions: readonly string[]): string =>
  Array.from(
    new Set(
      expressions
        .map((expression) => expression.trim())
        .filter(Boolean)
    )
  )
    .sort()
    .join("\u0001")

export const useVisualIdentityExpressionAvailability = ({
  actorKind,
  actorId,
  expressions = [],
  enabled = true,
  client = tldwClient
}: UseVisualIdentityExpressionAvailabilityOptions): UseVisualIdentityExpressionAvailabilityResult => {
  const normalizedActorId =
    actorId === null || actorId === undefined || String(actorId).trim() === ""
      ? null
      : actorId
  const expressionKeySignature = buildExpressionKeySignature(expressions)
  const expressionKeys = React.useMemo(
    () =>
      expressionKeySignature
        ? expressionKeySignature.split("\u0001").filter(Boolean)
        : [],
    [expressionKeySignature]
  )
  const canResolve = Boolean(
    enabled && actorKind && normalizedActorId != null && expressionKeys.length > 0
  )
  const [revision, setRevision] = React.useState(0)
  const [available, setAvailable] = React.useState<{
    key: string
    generation: number
    value: Record<string, boolean>
  } | null>(null)
  const [isLoading, setIsLoading] = React.useState(false)
  const [error, setError] = React.useState<unknown>(null)

  const generation = useGeneration()

  const cacheKey = React.useMemo(() => {
    if (!canResolve || !actorKind || normalizedActorId == null) return null
    return buildAvailabilityCacheKey({
      actorKind,
      actorId: normalizedActorId,
      expressionKeySignature
    })
  }, [actorKind, canResolve, expressionKeySignature, normalizedActorId])

  React.useEffect(() => {
    if (!canResolve || !actorKind || normalizedActorId == null || !cacheKey) {
      setAvailable(null)
      setIsLoading(false)
      setError(null)
      return
    }

    if (availabilityCache.has(cacheKey)) {
      const value = availabilityCache.get(cacheKey) ?? {}
      setAvailable((previous) =>
        previous?.key === cacheKey && previous.generation === generation && previous.value === value
          ? previous
          : { key: cacheKey, generation, value }
      )
      setIsLoading(false)
      setError(null)
      return
    }

    let cancelled = false
    setIsLoading(true)
    setError(null)

    let request = availabilityInFlight.get(cacheKey)
    if (!request) {
      request = (async () => {
        const entries: Array<readonly [string, boolean, unknown]> = []
        for (const expressionKey of expressionKeys) {
          if (cacheGeneration !== generation) break
          try {
            const resolved = await client.resolveVisualIdentityBinding({
              actor_kind: actorKind,
              actor_id: normalizedActorId,
              expression_key: expressionKey
            })
            entries.push([
              expressionKey,
              Boolean(resolved.asset_id && resolved.expression_key === expressionKey),
              null
            ] as const)
          } catch (nextError) {
            entries.push([expressionKey, false, nextError] as const)
          }
        }
        return entries
      })()
      .then((entries) => {
        const nextAvailability: Record<string, boolean> = {}
        let nextError: unknown = null
        for (const [expressionKey, hasAsset, entryError] of entries) {
          nextAvailability[expressionKey] = hasAsset
          nextError = nextError ?? entryError
        }
        if (cacheGeneration === generation) {
          availabilityCache.set(cacheKey, nextAvailability)
        }
        return { availability: nextAvailability, error: nextError }
      })
      .finally(() => {
        if (availabilityInFlight.get(cacheKey) === request) {
          availabilityInFlight.delete(cacheKey)
        }
      })
      availabilityInFlight.set(cacheKey, request)
    }

    request
      .then((result) => {
        if (cancelled) return
        setAvailable({ key: cacheKey, generation, value: result.availability })
        setError(result.error)
      })
      .catch((nextError) => {
        if (cancelled) return
        setAvailable(null)
        setError(nextError)
      })
      .finally(() => {
        if (!cancelled) {
          setIsLoading(false)
        }
      })

    return () => {
      cancelled = true
    }
  }, [
    actorKind,
    cacheKey,
    generation,
    canResolve,
    client,
    expressionKeySignature,
    expressionKeys,
    normalizedActorId,
    revision
  ])

  const refresh = React.useCallback(() => {
    if (cacheKey) {
      availabilityCache.delete(cacheKey)
      availabilityInFlight.delete(cacheKey)
    }
    setRevision((value) => value + 1)
  }, [cacheKey])

  const availability = available?.key === cacheKey && available.generation === generation
    ? available.value
    : {}
  return { availability, isLoading, error, refresh }
}

export default useVisualIdentityResolver
