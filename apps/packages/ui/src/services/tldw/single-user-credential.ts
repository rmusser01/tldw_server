import type {
  ServicePromptTargetConfig,
  TldwConfig
} from "@/services/tldw/TldwApiClient"
import {
  getQuickstartWebUiServerUrl,
  isExactOriginCookieSessionConfig
} from "@/services/tldw/browser-networking"
import { normalizeHttpBase } from "@/services/tldw/recipe-request-snapshot"
import { servicePromptTargetsMatch } from "@/services/tldw/service-prompt-scope-error"
import { deriveScopedUserId } from "@/utils/media-navigation-scope"
import { sha256 } from "@noble/hashes/sha2.js"
import { bytesToHex, utf8ToBytes } from "@noble/hashes/utils.js"

export type ApiKeyPersistence = "device" | "session"
export type CredentialSource = "manual" | "cookie-session"

export interface ManualCredentialMetadata {
  credentialSource: "manual"
  apiKeyPersistence: ApiKeyPersistence
  apiKeyServerOrigin: string
}

export interface ManualSessionCredential extends ManualCredentialMetadata {
  apiKeyPersistence: "session"
  apiKey: string
}

export interface CredentialStorage {
  get<T>(key: string): Promise<T | undefined | null>
  set<T>(key: string, value: T): Promise<void>
  remove(key: string): Promise<void>
}

/**
 * Optional bulk/notify capabilities the production storage (chrome.storage via
 * @plasmohq/storage) provides. Consumers that only implement
 * {@link CredentialStorage} keep working through the sequential fallbacks.
 */
type BatchedCredentialStorage = CredentialStorage & {
  /** One storage round-trip for several keys (chrome.storage.local.get([...])). */
  getMany?: <T>(keys: string[]) => Promise<Record<string, T | undefined | null>>
  /** storage.onChanged subscription surface; returns false when unsupported. */
  watch?: (callbackMap: Record<string, () => void>) => boolean
  unwatch?: (callbackMap: Record<string, () => void>) => void
}

export const MANUAL_SESSION_KEY = "tldwManualSessionApiKey"
export const REFRESH_ROTATION_KEY = "tldwRefreshRotation"
export const REFRESH_SESSION_INVALIDATION_PREFIX = "tldwInvalidRefreshSession:"

export const getBuildTimeApiKey = (): string | null => {
  try {
    const env = (import.meta.env || {}) as {
      VITE_TLDW_API_KEY?: string
      VITE_TLDW_DEFAULT_API_KEY?: string
    }
    const raw = env.VITE_TLDW_API_KEY ?? env.VITE_TLDW_DEFAULT_API_KEY ??
      (typeof process === "undefined" ? undefined : process.env?.NEXT_PUBLIC_X_API_KEY)
    return typeof raw === "string" ? raw.trim() || null : null
  } catch {
    return null
  }
}

/** Compare decoded session records by the credential and its binding metadata. */
export const manualSessionCredentialsMatch = (
  previous: Partial<TldwConfig> | null | undefined,
  current: Partial<TldwConfig> | null | undefined
): boolean => {
  const key = (value: typeof current) => typeof value?.apiKey === "string" ? value.apiKey.trim() : null
  return key(previous) === key(current) &&
    previous?.credentialSource === current?.credentialSource &&
    previous?.apiKeyPersistence === current?.apiKeyPersistence &&
    previous?.apiKeyServerOrigin === current?.apiKeyServerOrigin
}

/**
 * A possibly-untrusted request-scope target (e.g. parsed from a runtime
 * message). Fields are `unknown` on purpose: the helpers below only ever
 * compare them against the stored config via `servicePromptTargetsMatch`
 * and fail safe on any mismatch, so no field type may be assumed.
 */
type ServicePromptTargetLock = Readonly<{
  serverUrl?: unknown
  authMode?: unknown
  authSource?: unknown
  orgId?: unknown
}>

type RefreshRotationRecord = Readonly<{
  version: 1
  serverUrl?: string
  authMode: "multi-user"
  authSource?: TldwConfig["authSource"]
  orgId?: number
  sourceAccessToken: string
  sourceRefreshToken: string
  accessToken: string
  refreshToken: string
}>

export const normalizeServerOrigin = (value: string): string | null => {
  try {
    const url = new URL(String(value || "").trim())
    return url.protocol === "http:" || url.protocol === "https:"
      ? url.origin
      : null
  } catch {
    return null
  }
}

const nonEmptySecret = (value: unknown): string | null => {
  if (typeof value !== "string") return null
  const normalized = value.trim()
  return normalized || null
}

const asRefreshRotationRecord = (
  value: unknown
): RefreshRotationRecord | null => {
  if (!value || typeof value !== "object" || Array.isArray(value)) return null
  const record = value as Partial<RefreshRotationRecord>
  const sourceAccessToken = nonEmptySecret(record.sourceAccessToken)
  const sourceRefreshToken = nonEmptySecret(record.sourceRefreshToken)
  const accessToken = nonEmptySecret(record.accessToken)
  const refreshToken = nonEmptySecret(record.refreshToken)
  const serverUrl = nonEmptySecret(record.serverUrl)
  if (
    record.version !== 1 ||
    record.authMode !== "multi-user" ||
    (record.serverUrl != null && !serverUrl) ||
    !sourceAccessToken ||
    !sourceRefreshToken ||
    !accessToken ||
    !refreshToken
  ) {
    return null
  }
  return {
    version: 1,
    ...(serverUrl ? { serverUrl } : {}),
    authMode: record.authMode,
    authSource: record.authSource,
    orgId: record.orgId,
    sourceAccessToken,
    sourceRefreshToken,
    accessToken,
    refreshToken
  }
}

const applicableRefreshRotation = (
  stored: TldwConfig,
  value: unknown
): RefreshRotationRecord | null => {
  const record = asRefreshRotationRecord(value)
  if (
    !record ||
    stored.authMode !== "multi-user" ||
    !servicePromptTargetsMatch(stored, record) ||
    nonEmptySecret(stored.accessToken) !== record.sourceAccessToken ||
    nonEmptySecret(stored.refreshToken) !== record.sourceRefreshToken
  ) {
    return null
  }
  return record
}

export const applyRefreshRotation = (
  stored: TldwConfig,
  value: unknown
): TldwConfig => {
  const record = applicableRefreshRotation(stored, value)
  return record
    ? {
        ...stored,
        accessToken: record.accessToken,
        refreshToken: record.refreshToken
      }
    : stored
}

const buildRefreshSessionInvalidationKeys = (
  config: TldwConfig,
  includeLegacy: boolean
): string[] => {
  const { accessToken, refreshToken } = config
  if (config.authMode !== "multi-user" ||
    typeof accessToken !== "string" || !accessToken ||
    typeof refreshToken !== "string" || !refreshToken) return []

  const legacyUrl = String(config.serverUrl || "").trim().replace(/\/+$/, "")
  const normalizedUrl = normalizeHttpBase(legacyUrl)
  const lineage = [
    config.authSource || "manual", config.orgId ?? null, accessToken.trim(), refreshToken.trim()
  ]
  const keyFor = (serverUrl: string) => {
    const identity = JSON.stringify([serverUrl, ...lineage])
    return REFRESH_SESSION_INVALIDATION_PREFIX + bytesToHex(sha256(utf8ToBytes(identity)))
  }
  const canonicalKey = keyFor(normalizedUrl)
  return includeLegacy && legacyUrl !== normalizedUrl
    ? [canonicalKey, keyFor(legacyUrl)]
    : [canonicalKey]
}

export const refreshSessionInvalidationKey = (config: TldwConfig): string | null =>
  buildRefreshSessionInvalidationKeys(config, false)[0] ?? null

/** Accept older markers whose digest was computed from the saved URL spelling. */
export const refreshSessionInvalidationReadKeys = (config: TldwConfig): string[] =>
  buildRefreshSessionInvalidationKeys(config, true)

export const hasInvalidatedRefreshSession = async (
  persistent: CredentialStorage,
  config: TldwConfig
): Promise<boolean> => {
  for (const key of refreshSessionInvalidationReadKeys(config)) {
    if (await persistent.get(key) === true) return true
  }
  return false
}

/**
 * Read the shared connection config and its rotation overlay. When the store
 * supports batched reads both keys are fetched in ONE storage round-trip;
 * otherwise the sequential per-key reads are kept. `swallowReadErrors` keeps
 * the resolveEffective error semantics (an unreadable key reads as null),
 * while callers that propagate read failures leave it off.
 */
const readPersistentConfigScope = async (
  persistent: CredentialStorage,
  swallowReadErrors = false
): Promise<{ stored: TldwConfig | null; rotation: unknown }> => {
  const getMany = (persistent as BatchedCredentialStorage).getMany
  if (typeof getMany === "function") {
    const values = await getMany
      .call(persistent, ["tldwConfig", REFRESH_ROTATION_KEY])
      .catch(() => null)
    if (values && typeof values === "object" && !Array.isArray(values)) {
      return {
        stored: (values["tldwConfig"] as TldwConfig | undefined | null) ?? null,
        rotation: values[REFRESH_ROTATION_KEY] ?? null
      }
    }
    // A failed batched read falls back to the per-key reads below so one
    // unreadable key cannot null out the other.
  }
  const stored = swallowReadErrors
    ? await persistent.get<TldwConfig>("tldwConfig").catch(() => null)
    : await persistent.get<TldwConfig>("tldwConfig")
  const rotation = swallowReadErrors
    ? await persistent.get<unknown>(REFRESH_ROTATION_KEY).catch(() => null)
    : await persistent.get<unknown>(REFRESH_ROTATION_KEY)
  return { stored: stored ?? null, rotation }
}

/** An immutable marker cannot overwrite another tab's login or successful rotation. */
export const invalidateRefreshSessionIfCurrent = async (
  persistent: CredentialStorage,
  checked: TldwConfig,
  assertCurrent?: () => void
): Promise<boolean> => {
  assertCurrent?.()
  const key = refreshSessionInvalidationKey(checked)
  if (!key) return false
  const currentKey = async () => {
    const stored = await persistent.get<TldwConfig>("tldwConfig")
    if (!stored) return null
    return refreshSessionInvalidationKey(applyRefreshRotation(
      stored, await persistent.get(REFRESH_ROTATION_KEY)
    ))
  }
  if (await currentKey() !== key) return false
  assertCurrent?.()
  await persistent.set(key, true)
  const invalidated = await currentKey() === key
  if (invalidated && typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent("tldw:config-updated", {
      // This is a revalidation hint. Storage reads can finish after a newer
      // login, so only a consumer's current authority can decide to sign out.
      detail: { refreshSessionInvalidated: true }
    }))
  }
  return invalidated
}

export const hasNewerCurrentRefreshRotation = async (
  persistent: CredentialStorage,
  checked: ServicePromptTargetConfig,
  capturedAccessToken: string
): Promise<boolean> => {
  const captured = nonEmptySecret(capturedAccessToken)
  if (!captured) return false
  const { stored, rotation } = await readPersistentConfigScope(persistent)
  if (
    !stored ||
    typeof stored !== "object" ||
    !servicePromptTargetsMatch(stored, checked)
  ) {
    return false
  }
  const record = applicableRefreshRotation(stored, rotation)
  return Boolean(record && record.accessToken !== captured)
}

/** Decoded principal of a token that carries no recognizable user claim. */
const UNKNOWN_MULTI_USER_PRINCIPAL = deriveScopedUserId({
  userId: null,
  authMode: "multi-user",
  accessToken: null
})

const multiUserPrincipalForToken = (accessToken: string): string =>
  deriveScopedUserId({
    userId: null,
    authMode: "multi-user",
    accessToken
  })

const hasNewerCurrentAccessTokenForPrincipal = async (
  persistent: CredentialStorage,
  checked: ServicePromptTargetLock,
  captured: string,
  capturedPrincipal: string
): Promise<boolean> => {
  const { stored, rotation } = await readPersistentConfigScope(persistent)
  if (
    !stored ||
    typeof stored !== "object" ||
    !servicePromptTargetsMatch(stored, checked)
  ) {
    return false
  }
  const record = applicableRefreshRotation(stored, rotation)
  // An applicable rotation owns the effective credential. Its unchanged source
  // JWT is older, even when it identifies the same account as the captured JWT.
  if (record) return record.accessToken !== captured
  const current = nonEmptySecret(stored.accessToken)
  if (!current || current === captured) return false
  return capturedPrincipal !== UNKNOWN_MULTI_USER_PRINCIPAL &&
    multiUserPrincipalForToken(current) === capturedPrincipal
}

export const hasNewerCurrentAccessToken = async (
  persistent: CredentialStorage,
  checked: ServicePromptTargetLock,
  capturedAccessToken: string
): Promise<boolean> => {
  const captured = nonEmptySecret(capturedAccessToken)
  if (!captured) return false
  return hasNewerCurrentAccessTokenForPrincipal(
    persistent,
    checked,
    captured,
    multiUserPrincipalForToken(captured)
  )
}

export const waitForNewerCurrentAccessToken = async (
  persistent: CredentialStorage,
  checked: ServicePromptTargetLock,
  capturedAccessToken: string,
  options: Readonly<{
    timeoutMs?: number
    pollIntervalMs?: number
  }> = {}
): Promise<boolean> => {
  const timeoutMs = Math.max(0, options.timeoutMs ?? 1_000)
  const captured = nonEmptySecret(capturedAccessToken)
  if (!captured) return false
  // The captured JWT is decoded once per wait and reused by every re-check.
  const capturedPrincipal = multiUserPrincipalForToken(captured)
  const checkOnce = () => hasNewerCurrentAccessTokenForPrincipal(
    persistent,
    checked,
    captured,
    capturedPrincipal
  )

  const watchCapable = persistent as BatchedCredentialStorage
  if (typeof watchCapable.watch === "function") {
    let signalChange: () => void = () => {}
    let changed = new Promise<void>((resolve) => { signalChange = resolve })
    const listenerMap: Record<string, () => void> = {
      tldwConfig: () => signalChange(),
      [REFRESH_ROTATION_KEY]: () => signalChange()
    }
    let watched = false
    try {
      watched = watchCapable.watch(listenerMap) !== false
    } catch {
      watched = false
    }
    if (watched) {
      let timeoutHandle: ReturnType<typeof setTimeout> | undefined
      try {
        if (await checkOnce()) return true
        const deadline = Date.now() + timeoutMs
        while (true) {
          const remaining = deadline - Date.now()
          if (remaining <= 0) return await checkOnce()
          let timedOut = false
          const timeout = new Promise<void>((resolve) => {
            // Clear the superseded timer; otherwise only the last iteration's
            // handle is cleared in finally and earlier timers run to deadline.
            if (timeoutHandle !== undefined) clearTimeout(timeoutHandle)
            timeoutHandle = setTimeout(() => { timedOut = true; resolve() }, remaining)
          })
          await Promise.race([changed, timeout])
          if (timedOut) return await checkOnce()
          // Arm the next signal before re-checking so a change landing during
          // the check still wakes the next iteration.
          changed = new Promise<void>((resolve) => { signalChange = resolve })
          if (await checkOnce()) return true
        }
      } finally {
        if (timeoutHandle !== undefined) clearTimeout(timeoutHandle)
        try {
          watchCapable.unwatch?.(listenerMap)
        } catch {
          // A failed unsubscribe cannot keep the wait alive.
        }
      }
    }
  }

  // Legacy fallback for stores without a change subscription: poll.
  const pollIntervalMs = Math.max(1, options.pollIntervalMs ?? 25)
  const deadline = Date.now() + timeoutMs
  do {
    if (await checkOnce()) {
      return true
    }
    if (Date.now() >= deadline) return false
    await new Promise((resolve) => setTimeout(resolve, pollIntervalMs))
  } while (Date.now() <= deadline)
  return false
}

/**
 * Store rotated tokens without rewriting the shared connection config.
 *
 * The record remains effective only while the raw target and its original
 * refresh token still match. A target/account change racing the final write
 * therefore makes the record inert instead of being overwritten.
 */
export const storeRefreshRotationIfCurrent = async (
  persistent: CredentialStorage,
  checked: ServicePromptTargetLock & Readonly<{ accessToken?: unknown }>,
  expectedRefreshToken: string,
  tokens: Readonly<{ accessToken: string; refreshToken: string }>,
  assertCurrent?: () => void
): Promise<boolean> => {
  assertCurrent?.()
  const expected = nonEmptySecret(expectedRefreshToken)
  const accessToken = nonEmptySecret(tokens.accessToken)
  const refreshToken = nonEmptySecret(tokens.refreshToken)
  if (!expected || !accessToken || !refreshToken) return false

  const stored = await persistent.get<TldwConfig>("tldwConfig")
  if (
    !stored ||
    typeof stored !== "object" ||
    stored.authMode !== "multi-user" ||
    !servicePromptTargetsMatch(stored, checked)
  ) {
    return false
  }

  const previousValue = await persistent.get<unknown>(REFRESH_ROTATION_KEY)
  const previous = applicableRefreshRotation(stored, previousValue)
  const expectedAccessToken = nonEmptySecret(checked.accessToken)
  const effectiveAccessToken = previous?.accessToken ??
    nonEmptySecret(stored.accessToken)
  const effectiveRefreshToken = previous?.refreshToken ??
    nonEmptySecret(stored.refreshToken)
  const sourceAccessToken = previous?.sourceAccessToken ??
    nonEmptySecret(stored.accessToken)
  const sourceRefreshToken = previous?.sourceRefreshToken ??
    nonEmptySecret(stored.refreshToken)
  if (
    (expectedAccessToken && effectiveAccessToken !== expectedAccessToken) ||
    effectiveRefreshToken !== expected ||
    !sourceAccessToken ||
    !sourceRefreshToken
  ) return false

  assertCurrent?.()
  await persistent.set<RefreshRotationRecord>(REFRESH_ROTATION_KEY, {
    version: 1,
    ...(nonEmptySecret(stored.serverUrl)
      ? { serverUrl: nonEmptySecret(stored.serverUrl)! }
      : {}),
    authMode: stored.authMode,
    authSource: stored.authSource,
    orgId: stored.orgId,
    sourceAccessToken,
    sourceRefreshToken,
    accessToken,
    refreshToken
  })
  assertCurrent?.()
  return true
}

export const isCompleteDeviceCredential = (
  config: TldwConfig | null | undefined
): config is TldwConfig &
  ManualCredentialMetadata & { apiKeyPersistence: "device"; apiKey: string } => {
  if (
    config?.authMode !== "single-user" ||
    config.credentialSource !== "manual" ||
    config.apiKeyPersistence !== "device" ||
    !nonEmptySecret(config.apiKey)
  ) {
    return false
  }
  const origin = normalizeServerOrigin(config.serverUrl)
  return Boolean(origin && origin === config.apiKeyServerOrigin)
}

/** A server and key the user saved, while quickstart serves this WebUI from another origin. */
export const isForeignQuickstartCredential = (
  config: TldwConfig | null | undefined
): boolean => {
  if (config?.authMode !== "single-user" || config.credentialSource !== "manual") return false
  const origin = normalizeServerOrigin(config.serverUrl)
  const webUiUrl = getQuickstartWebUiServerUrl()
  return Boolean(
    webUiUrl &&
      origin &&
      origin === config.apiKeyServerOrigin &&
      origin !== normalizeServerOrigin(webUiUrl)
  )
}

/**
 * Quickstart sends every request to the WebUI origin whatever server is saved, so a key
 * saved for another server must not reach request code. It stays in storage.
 */
export const withholdForeignQuickstartKey = <T extends TldwConfig | null>(config: T): T => {
  if (!config || !isForeignQuickstartCredential(config)) return config
  const { apiKey: _apiKey, ...withheld } = config
  return withheld as T
}

const isCompleteSessionRecord = (
  value: unknown,
  expectedOrigin: string
): value is ManualSessionCredential => {
  if (!value || typeof value !== "object") return false
  const record = value as Partial<ManualSessionCredential>
  return (
    record.credentialSource === "manual" &&
    record.apiKeyPersistence === "session" &&
    record.apiKeyServerOrigin === expectedOrigin &&
    Boolean(nonEmptySecret(record.apiKey))
  )
}

export const resolveManualSessionCredential = (
  config: TldwConfig | null | undefined,
  record: unknown
): string | null => {
  if (
    config?.authMode !== "single-user" ||
    config.credentialSource !== "manual" ||
    config.apiKeyPersistence !== "session"
  ) return null
  const origin = normalizeServerOrigin(config.serverUrl)
  if (!origin || origin !== config.apiKeyServerOrigin) return null
  return isCompleteSessionRecord(record, origin) ? nonEmptySecret(record.apiKey) : null
}

export const resolveManualCredential = async (
  config: TldwConfig | null | undefined,
  stores: { session: CredentialStorage }
): Promise<string | null> => {
  if (isCompleteDeviceCredential(config)) {
    return nonEmptySecret(config.apiKey)
  }
  if (
    config?.authMode !== "single-user" ||
    config.credentialSource !== "manual" ||
    config.apiKeyPersistence !== "session"
  ) {
    return null
  }
  const origin = normalizeServerOrigin(config.serverUrl)
  if (!origin || origin !== config.apiKeyServerOrigin) return null

  const record = await stores.session
    .get<ManualSessionCredential>(MANUAL_SESSION_KEY)
    .catch(() => null)
  return resolveManualSessionCredential(config, record)
}

export const resolveEffectiveTldwConfig = async (
  stores: {
    persistent: CredentialStorage
    session: CredentialStorage
  },
  cookie?: {
    cookieSession?: TldwConfig | null
    expectedCookieOrigin?: string | null
  }
): Promise<TldwConfig | null> => {
  // The config and its rotation overlay come from ONE batched storage read
  // when the store supports it (chrome.storage.local.get([k1, k2])); the
  // per-key fallback keeps the original sequential, error-swallowing reads.
  const { stored, rotation } = await readPersistentConfigScope(
    stores.persistent,
    true
  )
  const cookieSession = cookie?.cookieSession

  if (
    isExactOriginCookieSessionConfig(
      cookieSession,
      cookie?.expectedCookieOrigin
    ) &&
    cookieSession
  ) {
    const {
      apiKey: _apiKey,
      apiBearer: _apiBearer,
      accessToken: _accessToken,
      refreshToken: _refreshToken,
      credentialSource: _credentialSource,
      apiKeyPersistence: _apiKeyPersistence,
      apiKeyServerOrigin: _apiKeyServerOrigin,
      ...safe
    } = cookieSession
    const timeoutKeys = [
      "requestTimeoutMs",
      "streamIdleTimeoutMs",
      "chatRequestTimeoutMs",
      "chatStartupTimeoutMs",
      "chatStreamIdleTimeoutMs",
      "ragRequestTimeoutMs",
      "mediaRequestTimeoutMs",
      "uploadRequestTimeoutMs"
    ] as const
    const savedTimeouts: Partial<Record<typeof timeoutKeys[number], number>> = {}
    if (
      stored &&
      isExactOriginCookieSessionConfig(stored, cookie?.expectedCookieOrigin)
    ) {
      const preferences = stored as TldwConfig & Partial<Record<typeof timeoutKeys[number], unknown>>
      for (const key of timeoutKeys) {
        const value = preferences[key]
        if (
          (typeof value === "number" || typeof value === "string") &&
          Number.isFinite(Number(value)) &&
          Number(value) > 0
        ) {
          savedTimeouts[key] = Math.min(2_147_483_000, Number(value))
        }
      }
    }
    return { ...safe, ...savedTimeouts }
  }

  if (!stored || typeof stored !== "object") return null

  const effective = { ...applyRefreshRotation(stored, rotation) }
  if (await hasInvalidatedRefreshSession(stores.persistent, effective)) {
    delete effective.accessToken
    delete effective.refreshToken
  }
  const apiKey = await resolveManualCredential(effective, {
    session: stores.session
  })
  if (apiKey) {
    effective.apiKey = apiKey
  } else if (!isCompleteDeviceCredential(effective)) {
    delete effective.apiKey
  }
  return effective
}

export const toPersistedTldwConfig = (config: TldwConfig): TldwConfig => {
  if (isCompleteDeviceCredential(config)) return { ...config }
  const { apiKey: _apiKey, ...safe } = config
  return safe
}

export const clearManualCredentials = async (
  persistent: CredentialStorage,
  session: CredentialStorage
): Promise<void> => {
  let stored: TldwConfig | null | undefined
  const failures: unknown[] = []
  try {
    stored = await persistent.get<TldwConfig>("tldwConfig")
  } catch (error) {
    failures.push(error)
  }
  try {
    await session.remove(MANUAL_SESSION_KEY)
  } catch (error) {
    failures.push(error)
  }
  try {
    await persistent.remove(REFRESH_ROTATION_KEY)
  } catch (error) {
    failures.push(error)
  }

  if (stored) {
    const {
      apiKey: _apiKey,
      credentialSource: _credentialSource,
      apiKeyPersistence: _apiKeyPersistence,
      apiKeyServerOrigin: _apiKeyServerOrigin,
      ...connection
    } = stored
    try {
      await persistent.set("tldwConfig", connection as TldwConfig)
    } catch (error) {
      failures.push(error)
    }
  }
  if (failures.length) throw failures[0]
}
