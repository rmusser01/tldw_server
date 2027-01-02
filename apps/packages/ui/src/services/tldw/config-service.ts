// ADR-308: the tldw connection-config lifecycle, as one narrow module below the API client.
// It owns the config cache, its storage handles and the initialization ordering, and it must
// never import TldwApiClient or a domain mixin at runtime: modules that load with the shared
// bundle depend on this service for connection config precisely so they do not load the client.
// scripts/check-ui-import-cycles.mjs enforces that as an import boundary.
import { Storage } from "@plasmohq/storage"
import type { InitialChatSetupAttempt } from "@/utils/settings-return"
import { createSafeStorage, safeStorageSerde } from "@/utils/safe-storage"
import { isPlaceholderApiKey } from "@/utils/api-key"
import { connectionAuthoritiesMatch } from "@/services/chat-surface-scope"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import { clearFlashcardsGenerateHandoffs } from "@/services/tldw/flashcards-generate-handoff"
import { isHostedTldwDeployment } from "@/services/tldw/deployment-mode"
import { cancelRuntimeAuthBootstrapRecovery, recoverRuntimeAuthBootstrap } from "./runtime-bootstrap-recovery"
import {
  COOKIE_SESSION_CONFIG_KEY,
  getCurrentBrowserSurface,
  getQuickstartWebUiServerUrl,
  isActiveCookieSessionConfig
} from "@/services/tldw/browser-networking"
import {
  getRuntimeSingleUserApiKeyOverride,
  invalidateCookieSessionConfig,
  isCookieSessionConfigInvalidated
} from "@/services/tldw/runtime-auth-override"
import type {
  ApiKeyPersistence,
  CredentialSource,
  ManualSessionCredential
} from "@/services/tldw/single-user-credential"
import {
  clearManualCredentials,
  getBuildTimeApiKey,
  hasNewerCurrentAccessToken,
  hasInvalidatedRefreshSession,
  invalidateRefreshSessionIfCurrent,
  isCompleteDeviceCredential,
  MANUAL_SESSION_KEY,
  REFRESH_ROTATION_KEY,
  normalizeServerOrigin,
  resolveEffectiveTldwConfig,
  resolveManualCredential,
  storeRefreshRotationIfCurrent,
  toPersistedTldwConfig
} from "@/services/tldw/single-user-credential"
import {
  createServicePromptScopeChangedError,
  isRequestConfigScopeChangedError,
  servicePromptTargetsMatch
} from "@/services/tldw/service-prompt-scope-error"

export interface TldwConfig {
  serverUrl: string
  apiKey?: string
  apiBearer?: string
  accessToken?: string
  refreshToken?: string
  orgId?: number
  authMode: 'single-user' | 'multi-user'
  authSource?: "manual" | "cookie-session"
  credentialSource?: CredentialSource
  apiKeyPersistence?: ApiKeyPersistence
  apiKeyServerOrigin?: string
}

export interface SaveManualSingleUserCredentialInput {
  serverUrl: string
  apiKey: string
  persistence: ApiKeyPersistence
  assertCurrent?: (current: TldwConfig | null) => void
  initialSetup?: InitialChatSetupAttempt
}

/**
 * The public lifecycle methods a host re-exposes. When the service serves a client, the
 * lifecycle's own initialize / getConfig / credential steps go through the host's methods,
 * so the host's public methods stay the seam that overrides and tests observe.
 */
export interface TldwConfigLifecycleHost {
  initialize(): Promise<void>
  getConfig(): Promise<TldwConfig | null>
  saveManualSingleUserCredential(input: SaveManualSingleUserCredentialInput): Promise<"device" | "session" | "memory">
  clearManualSingleUserCredentials(): Promise<void>
  hasNoWebUiConnectionConfiguration(): Promise<boolean>
}

const DEFAULT_SERVER_URL = "http://127.0.0.1:8000"
const MANUAL_SESSION_CREDENTIAL_LOCK = "tldw:manual-session-credential"

const hasManualSessionCredentialLock = (): boolean =>
  typeof navigator !== "undefined" && Boolean(navigator.locks?.request)

const withManualSessionCredentialLock = async <T>(
  operation: () => Promise<T>
): Promise<T> => {
  if (!hasManualSessionCredentialLock()) return await operation()
  return await navigator.locks.request(MANUAL_SESSION_CREDENTIAL_LOCK, operation)
}

/** A build-time key, a runtime key or a legacy stored credential is an account the config does not show. */
const hasCredentialOutsideConfig = (): boolean => {
  const env = (import.meta as unknown as { env?: Record<string, unknown> }).env || {}
  const processEnv: Record<string, string | undefined> = typeof process === "undefined" ? {} : process.env
  if ([env.VITE_TLDW_API_KEY, env.VITE_TLDW_DEFAULT_API_KEY,
    processEnv.VITE_TLDW_API_KEY, processEnv.VITE_TLDW_DEFAULT_API_KEY,
    processEnv.NEXT_PUBLIC_X_API_KEY, processEnv.NEXT_PUBLIC_API_BEARER]
    .some(value => value !== undefined && value !== "")) return true
  if (typeof window === "undefined") return false
  if ((window as Window & { __tldwRuntimeApiKey?: unknown }).__tldwRuntimeApiKey != null) return true
  try {
    return [COOKIE_SESSION_CONFIG_KEY, "apiKey", "accessToken", "access_token", "tldwRuntimeSessionSingleUserApiKey"]
      .some(key => window.localStorage.getItem(key) !== null)
  } catch {
    // Unreadable storage cannot prove that no credential is there.
    return true
  }
}

/**
 * Whether a boundary leaves a browser that held no account: never connected, or signed out.
 * `stored` is the raw stored config, which keeps the tokens of a session that was only invalidated.
 */
const hadNoAccount = (previous: Partial<TldwConfig>, stored: Partial<TldwConfig> | null): boolean =>
  !isHostedTldwDeployment() &&
  !getRuntimeSingleUserApiKeyOverride() &&
  previous.authSource !== "cookie-session" &&
  stored?.authSource !== "cookie-session" &&
  stored?.credentialSource !== "manual" &&
  ![previous.accessToken, previous.refreshToken, previous.apiKey, previous.apiBearer,
    stored?.accessToken, stored?.refreshToken, stored?.apiKey, stored?.apiBearer].some(Boolean) &&
  !hasCredentialOutsideConfig()

export class TldwConfigService {
  private storage: Storage
  private sessionStorage: Storage
  private config: TldwConfig | null = null
  private configInitialization = 0
  private completedConfigInitialization = 0
  private baseUrl = ""
  private host: TldwConfigLifecycleHost | null = null
  private baseUrlChangeListeners = new Set<() => void>()

  constructor() {
    this.storage = createSafeStorage({
      area: "local",
      serde: safeStorageSerde
    })
    this.sessionStorage = createSafeStorage({
      area: "session",
      serde: safeStorageSerde
    })
  }

  /** The hydrated config, without triggering initialization. */
  get current(): TldwConfig | null {
    return this.config
  }

  /** Routes the lifecycle's own entry-point calls through `host` from now on. */
  attachHost(host: TldwConfigLifecycleHost): void {
    this.host = host
  }

  /** Calls `listener` whenever an applied config changes the effective server URL. */
  onBaseUrlChange(listener: () => void): () => void {
    this.baseUrlChangeListeners.add(listener)
    return () => this.baseUrlChangeListeners.delete(listener)
  }

  private get entry(): TldwConfigLifecycleHost {
    return this.host ?? this
  }

  private applyConfigState(): void {
    const config = this.config
    const quickstartWebUiServerUrl = getQuickstartWebUiServerUrl()
    const hostedMode = isHostedTldwDeployment()
    const nextBaseUrl = hostedMode
      ? String(config?.serverUrl || "").replace(/\/$/, "")
      : (isActiveCookieSessionConfig(config, quickstartWebUiServerUrl)
          ? quickstartWebUiServerUrl
          : config?.serverUrl || DEFAULT_SERVER_URL
        ).replace(/\/$/, "")
    // The first applied URL is not a change. A later, different one retires the host's
    // cached path resolution; readers already in flight finish against their original cache.
    if (this.baseUrl && this.baseUrl !== nextBaseUrl) {
      for (const listener of this.baseUrlChangeListeners) listener()
    }
    this.baseUrl = nextBaseUrl
  }

  private publishConfigUpdated(
    previousConfig: TldwConfig | null,
    onlyIfAuthorityChanged = false,
    initialSetupToken?: object,
    firstConnection = false
  ): void {
    const authorityChanged = !connectionAuthoritiesMatch(this.config, previousConfig)
    if (onlyIfAuthorityChanged && !authorityChanged) return
    if (authorityChanged) {
      if (typeof window !== "undefined") {
        try {
          window.sessionStorage.removeItem("tldw-h1-playground-reference")
        } catch {
          // Owner validation still fences old references when storage is blocked.
          console.warn("Could not retire the automatic Chat handoff after the account or server changed.")
        }
      }
      void clearFlashcardsGenerateHandoffs().catch(() => console.warn("Could not clear private Flashcards transfers after the account or server changed."))
    }
    if (typeof window !== "undefined") {
      window.dispatchEvent(new CustomEvent("tldw:config-updated", {
        detail: {
          authorityChanged,
          ...(initialSetupToken ? { initialSetupToken } : {}),
          ...(firstConnection ? { firstConnection } : {})
        }
      }))
    }
  }

  private getMissingApiKeyMessage(): string {
    return "tldw server API key is missing. Open Settings → tldw server and configure an API key before continuing."
  }

  private async syncConnectionServerUrl(serverUrl: unknown): Promise<void> {
    const normalized =
      typeof serverUrl === "string" ? serverUrl.trim().replace(/\/$/, "") : ""
    if (!normalized) {
      await this.storage.remove("tldwServerUrl").catch(() => undefined)
      if (typeof window === "undefined") return
      try {
        window.localStorage?.removeItem("tldw-api-host")
      } catch {
        // Best-effort compatibility mirror for the WebUI bootstrap.
      }
      return
    }

    await this.storage.set("tldwServerUrl", normalized).catch(() => undefined)

    if (typeof window === "undefined") return
    try {
      window.localStorage?.setItem("tldw-api-host", normalized)
    } catch {
      // Best-effort compatibility mirror for the WebUI bootstrap.
    }
  }

  private getPlaceholderApiKeyMessage(): string {
    return "tldw server API key is still set to a placeholder value. Replace it with your real API key in Settings → tldw server before continuing."
  }

  async ensureConfigForRequest(
    requireAuth: boolean,
    resolvedConfig?: TldwConfig | null
  ): Promise<TldwConfig> {
    const cfg = (resolvedConfig === undefined ? await this.entry.getConfig() : resolvedConfig) || null
    const hostedMode = isHostedTldwDeployment()
    const runtimeApiKey = !hostedMode
      ? getRuntimeSingleUserApiKeyOverride()
      : null
    const cookieSession = isActiveCookieSessionConfig(cfg)
    if ((!cfg || !cfg.serverUrl) && !hostedMode && !runtimeApiKey) {
      const location = getCurrentBrowserSurface() === "extension"
        ? "Settings → tldw server in the extension"
        : "Settings → tldw server"
      const msg = `tldw server is not configured. Open ${location} and set the server URL and API key.`
      // eslint-disable-next-line no-console
      console.warn(msg)
      throw new Error(msg)
    }

    if (hostedMode) {
      return {
        serverUrl: String(cfg?.serverUrl || ""),
        apiKey: cfg?.apiKey,
        accessToken: cfg?.accessToken,
        refreshToken: cfg?.refreshToken,
        orgId: cfg?.orgId,
        authMode: cfg?.authMode || "multi-user",
        authSource: cfg?.authSource
      }
    }

    if (!requireAuth) {
      return cfg
    }

    if (cookieSession) {
      return cfg
    }

    if (runtimeApiKey) {
      return {
        ...(cfg || {}),
        serverUrl: String(
          cfg?.serverUrl || getQuickstartWebUiServerUrl() || DEFAULT_SERVER_URL
        ),
        authMode: "single-user",
        apiKey: runtimeApiKey
      }
    }

    if (cfg.authMode === "multi-user") {
      const token = (cfg.accessToken || "").trim()
      if (!token) {
        const msg =
          "Not authenticated. Please log in under Settings → tldw server before continuing."
        // eslint-disable-next-line no-console
        console.warn(msg)
        throw new Error(msg)
      }
      return cfg
    }

    // single-user auth
    const key = (cfg.apiKey || "").trim()
    if (!key) {
      const msg = this.getMissingApiKeyMessage()
      // eslint-disable-next-line no-console
      console.warn(msg)
      throw new Error(msg)
    }
    if (isPlaceholderApiKey(key)) {
      const msg = this.getPlaceholderApiKeyMessage()
      // eslint-disable-next-line no-console
      console.warn(msg)
      throw new Error(msg)
    }
    return cfg
  }

  async initialize(): Promise<void> {
    await recoverRuntimeAuthBootstrap()
    const initialization = ++this.configInitialization
    let storedManual = await this.storage.get<TldwConfig>("tldwConfig")
    if (!storedManual) {
      try {
        const legacySyncStore = createSafeStorage({
          area: "sync",
          serde: safeStorageSerde
        })
        const legacySyncConfig = await legacySyncStore.get<TldwConfig>("tldwConfig")
        if (legacySyncConfig) {
          storedManual = legacySyncConfig
          await this.storage.set("tldwConfig", legacySyncConfig)
          await legacySyncStore.remove("tldwConfig").catch(() => undefined)
        }
      } catch {
        // ignore migration failures
      }
    }
    const quickstartWebUiServerUrl = getQuickstartWebUiServerUrl()
    const envApiKey = quickstartWebUiServerUrl ? null : getBuildTimeApiKey()
    const storedCookieSession =
      quickstartWebUiServerUrl && !isCookieSessionConfigInvalidated()
        ? await this.storage
            .get<TldwConfig>(COOKIE_SESSION_CONFIG_KEY)
            .catch(() => null)
        : null
    const activeCookieSession = isActiveCookieSessionConfig(
      storedCookieSession,
      quickstartWebUiServerUrl
    )
      ? storedCookieSession
      : null
    if (storedManual) {
      const origin = normalizeServerOrigin(storedManual.serverUrl)
      const hasOwn = (key: keyof TldwConfig) =>
        Object.prototype.hasOwnProperty.call(storedManual, key)
      const hasNoCredentialMetadata =
        !hasOwn("credentialSource") &&
        !hasOwn("apiKeyPersistence") &&
        !hasOwn("apiKeyServerOrigin")
      const hasLegacyAuthSource =
        !hasOwn("authSource") || storedManual.authSource === "manual"
      const hasLegacyManualKey =
        !isHostedTldwDeployment() &&
        !quickstartWebUiServerUrl &&
        storedManual.authMode === "single-user" &&
        hasLegacyAuthSource &&
        typeof storedManual.apiKey === "string" &&
        Boolean(storedManual.apiKey.trim()) &&
        !isPlaceholderApiKey(storedManual.apiKey) &&
        hasNoCredentialMetadata &&
        Boolean(origin) &&
        !activeCookieSession &&
        !envApiKey &&
        !getRuntimeSingleUserApiKeyOverride()

      let persistedManual = storedManual
      if (hasLegacyManualKey && origin) {
        persistedManual = {
          ...storedManual,
          authSource: "manual",
          credentialSource: "manual",
          apiKeyPersistence: "device",
          apiKeyServerOrigin: origin
        }
      } else if (
        storedManual.apiKey &&
        !isCompleteDeviceCredential(storedManual)
      ) {
        persistedManual = toPersistedTldwConfig(storedManual)
      }

      if (persistedManual !== storedManual) {
        await this.storage
          .set("tldwConfig", persistedManual)
          .catch(() => undefined)
      }
      storedManual = persistedManual
    }
    if (storedManual?.apiKeyPersistence === "session") {
      const manualApiKey = await resolveManualCredential(storedManual, {
        session: this.sessionStorage
      })
      if (!manualApiKey && hasManualSessionCredentialLock()) {
        await withManualSessionCredentialLock(async () => {
          const currentConfig = await this.storage
            .get<TldwConfig>("tldwConfig")
            .catch(() => null)
          const currentManualApiKey = currentConfig
            ? await resolveManualCredential(currentConfig, {
                session: this.sessionStorage
              })
            : null
          if (!currentManualApiKey) {
            await this.sessionStorage
              .remove(MANUAL_SESSION_KEY)
              .catch(() => undefined)
          }
        })
      }
    }
    const stored = await resolveEffectiveTldwConfig(
      {
        persistent: {
          get: async <T>(key: string) =>
            key === "tldwConfig"
              ? (storedManual as T | null | undefined)
              : await this.storage.get<T>(key),
          set: <T>(key: string, value: T) => this.storage.set(key, value),
          remove: (key: string) => this.storage.remove(key)
        },
        session: this.sessionStorage
      },
      activeCookieSession
        ? {
            cookieSession: activeCookieSession,
            expectedCookieOrigin: quickstartWebUiServerUrl
          }
        : undefined
    )
    let config: TldwConfig | null
    if (!stored) {
      // True first-run without quickstart auth material: leave config null so
      // callers can distinguish unconfigured from misconfigured/unreachable.
      config = null
    } else {
      const hydrated: TldwConfig = {
        ...stored,
        // Default authMode but do not silently inject a server URL if none
        // has been configured yet.
        authMode: stored.authMode || "single-user",
        serverUrl: activeCookieSession
          ? quickstartWebUiServerUrl || ""
          : stored.serverUrl || ""
      }
      if (activeCookieSession) {
        delete hydrated.apiKey
      } else if (!hydrated.apiKey && envApiKey) {
        hydrated.apiKey = envApiKey
      }
      config = hydrated
    }
    // An older storage read must not overwrite a newer owner's config or token.
    if (initialization < this.completedConfigInitialization) {
      if (!connectionAuthoritiesMatch(config, this.config)) {
        throw createServicePromptScopeChangedError()
      }
      return
    }
    this.completedConfigInitialization = initialization
    this.config = config
    this.applyConfigState()
  }

  private async activateManualConfig(
    config: TldwConfig,
    previousConfig: TldwConfig | null,
    firstConnection: boolean,
    initialSetup?: InitialChatSetupAttempt
  ): Promise<void> {
    this.config = config
    this.applyConfigState()
    this.publishConfigUpdated(previousConfig, true, initialSetup?.token, firstConnection)
    initialSetup?.afterBoundary(config)
    await this.syncConnectionServerUrl(config.serverUrl)
    this.publishConfigUpdated(config, false, initialSetup?.token)
  }

  private async writeSessionOrMemoryUnlocked(
    input: { serverUrl: string; apiKey: string },
    serverOrigin: string,
    assertCurrent?: () => void
  ): Promise<{ persistence: "session" | "memory"; config: TldwConfig }> {
    const persisted: TldwConfig = {
      authMode: "single-user",
      authSource: "manual",
      serverUrl: input.serverUrl,
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: serverOrigin
    }
    const record: ManualSessionCredential = {
      credentialSource: "manual",
      apiKeyPersistence: "session",
      apiKeyServerOrigin: serverOrigin,
      apiKey: input.apiKey
    }
    const hydrated = { ...persisted, apiKey: input.apiKey }

    try {
      assertCurrent?.()
      await this.storage.set("tldwConfig", persisted)
      assertCurrent?.()
      await this.sessionStorage.set(MANUAL_SESSION_KEY, record)
      assertCurrent?.()
      return { persistence: "session", config: hydrated }
    } catch (error) {
      if (isRequestConfigScopeChangedError(error)) throw error
      await clearManualCredentials(this.storage, this.sessionStorage).catch(
        async () => {
          await this.sessionStorage
            .remove(MANUAL_SESSION_KEY)
            .catch(() => undefined)
        }
      )
      return { persistence: "memory", config: hydrated }
    }
  }

  private async clearManualSingleUserCredentialsUnlocked(): Promise<TldwConfig | null> {
    await clearManualCredentials(this.storage, this.sessionStorage)
    return (
      (await this.storage.get<TldwConfig>("tldwConfig").catch(() => null)) ||
      null
    )
  }

  async saveManualSingleUserCredential(
    input: SaveManualSingleUserCredentialInput
  ): Promise<"device" | "session" | "memory"> {
    const serverUrl = String(input.serverUrl || "").trim()
    const apiKey = String(input.apiKey || "").trim()
    const serverOrigin = normalizeServerOrigin(serverUrl)
    if (!serverOrigin) throw new Error("Invalid server URL")
    if (!apiKey) throw new Error("API key is required")

    cancelRuntimeAuthBootstrapRecovery()
    const initialSetup = input.initialSetup
    if (initialSetup) {
      initialSetup.assertCurrent()
      if (!hasManualSessionCredentialLock() || !(await this.entry.hasNoWebUiConnectionConfiguration())) throw createServicePromptScopeChangedError()
      initialSetup.assertCurrent()
    }
    const previousConfig = await this.entry.getConfig()
    input.assertCurrent?.(previousConfig)
    let qualifiedInitialSetup = initialSetup
    let firstConnection = false
    const saved = await withManualSessionCredentialLock(async () => {
      if (initialSetup) {
        initialSetup.assertCurrent()
        if (!(await this.entry.hasNoWebUiConnectionConfiguration())) throw createServicePromptScopeChangedError()
        initialSetup.assertCurrent()
      }
      firstConnection = previousConfig === null &&
        (Boolean(initialSetup) || await this.entry.hasNoWebUiConnectionConfiguration())
      if (input.assertCurrent) {
        // Initialization can acquire this same credential lock for session cleanup.
        const current = await resolveEffectiveTldwConfig({ persistent: this.storage, session: this.sessionStorage },
          this.config?.authSource === "cookie-session"
            ? { cookieSession: this.config, expectedCookieOrigin: getQuickstartWebUiServerUrl() }
            : undefined)
        input.assertCurrent(current)
      }
      // Strict first configuration has no previous credentials to clear.
      if (!initialSetup) await this.clearManualSingleUserCredentialsUnlocked()
      let saved: { persistence: ApiKeyPersistence | "memory"; config: TldwConfig }
      if (input.persistence !== "device") {
        saved = await this.writeSessionOrMemoryUnlocked(
          { serverUrl, apiKey }, serverOrigin, initialSetup?.assertCurrent
        )
      } else {
        const deviceConfig: TldwConfig = {
          authMode: "single-user",
          authSource: "manual",
          serverUrl,
          apiKey,
          credentialSource: "manual",
          apiKeyPersistence: "device",
          apiKeyServerOrigin: serverOrigin
        }
        try {
          initialSetup?.assertCurrent()
          await this.storage.set("tldwConfig", deviceConfig)
          initialSetup?.assertCurrent()
          await this.sessionStorage
            .remove(MANUAL_SESSION_KEY)
            .catch(() => undefined)
          initialSetup?.assertCurrent()
          saved = { persistence: "device", config: deviceConfig }
        } catch (error) {
          if (isRequestConfigScopeChangedError(error)) throw error
          qualifiedInitialSetup?.cancel()
          qualifiedInitialSetup = undefined
          saved = await this.writeSessionOrMemoryUnlocked({ serverUrl, apiKey }, serverOrigin)
        }
      }
      if (qualifiedInitialSetup) {
        if (saved.persistence === "memory") {
          qualifiedInitialSetup.cancel()
          qualifiedInitialSetup = undefined
        } else {
          qualifiedInitialSetup.assertCurrent()
          if (!(await this.verifyInitialWebUiConfiguration(saved.config))) throw createServicePromptScopeChangedError()
          qualifiedInitialSetup.assertCurrent()
          await this.activateManualConfig(saved.config, previousConfig, firstConnection, qualifiedInitialSetup)
        }
      }
      return saved
    })
    if (!qualifiedInitialSetup) await this.activateManualConfig(saved.config, previousConfig, firstConnection)
    return saved.persistence
  }

  async hydrateManualSingleUserCredential(): Promise<TldwConfig | null> {
    await this.entry.initialize()
    return this.config?.credentialSource === "manual" ? this.config : null
  }

  async clearManualSingleUserCredentials(): Promise<void> {
    cancelRuntimeAuthBootstrapRecovery()
    const stored = await withManualSessionCredentialLock(async () =>
      await this.clearManualSingleUserCredentialsUnlocked()
    )
    if (this.config?.authSource !== "cookie-session") {
      this.config = stored
      this.applyConfigState()
    }
  }

  async clearCookieSingleUserSession(): Promise<void> {
    cancelRuntimeAuthBootstrapRecovery()
    invalidateCookieSessionConfig()
    const previousConfig = this.config
    let failure: unknown
    try {
      await this.storage.remove(COOKIE_SESSION_CONFIG_KEY)
    } catch (error) {
      failure = error
    }
    this.config = null
    this.applyConfigState()
    this.publishConfigUpdated(previousConfig, true)
    try {
      await this.entry.initialize()
    } catch (error) {
      failure ??= error
    }
    this.publishConfigUpdated(null)
    if (failure) throw failure
  }

  /** Strict admission for an explicit initial WebUI Save; never initializes or migrates. */
  async hasNoWebUiConnectionConfiguration(): Promise<boolean> {
    return this.verifyInitialWebUiConfiguration()
  }

  private async verifyInitialWebUiConfiguration(expected?: TldwConfig): Promise<boolean> {
    try {
      const persisted = expected ? toPersistedTldwConfig(expected) : undefined
      const session = expected?.apiKeyPersistence === "session" ? {
        credentialSource: "manual", apiKeyPersistence: "session", apiKeyServerOrigin: expected.apiKeyServerOrigin, apiKey: expected.apiKey
      } : undefined
      const sync = createSafeStorage({ area: "sync", serde: safeStorageSerde })
      const rawAbsent = () => {
        if (getCurrentBrowserSurface() !== "webui-page" ||
          (this.config !== null && (!expected || !connectionAuthoritiesMatch(this.config, expected))) ||
          isHostedTldwDeployment() || getRuntimeSingleUserApiKeyOverride() ||
          getQuickstartWebUiServerUrl() ||
          hasCredentialOutsideConfig()) return false
        // The WebUI shim may fall back to memory; that cannot prove disk absence.
        if ((this.storage as Storage & { hasPersistentBackend?: boolean }).hasPersistentBackend === false ||
          (sync as Storage & { hasPersistentBackend?: boolean }).hasPersistentBackend === false) return false
        return window.localStorage.getItem("tldwConfig") === (persisted ? JSON.stringify(persisted) : null) &&
          [COOKIE_SESSION_CONFIG_KEY, REFRESH_ROTATION_KEY,
          "plasmo-sync:tldwConfig", "apiKey", "accessToken", "access_token",
          "tldwRuntimeSessionSingleUserApiKey", "tldwRuntimeAuthMetadata"]
          .every(key => window.localStorage.getItem(key) === null) &&
          window.sessionStorage.getItem(MANUAL_SESSION_KEY) === (session ? JSON.stringify(session) : null)
      }
      if (!rawAbsent()) return false
      const values = await Promise.all([
        this.storage.get("tldwConfig"), sync.get("tldwConfig"),
        this.storage.get(COOKIE_SESSION_CONFIG_KEY), this.storage.get(REFRESH_ROTATION_KEY),
        this.sessionStorage.get(MANUAL_SESSION_KEY)
      ])
      return JSON.stringify(values[0]) === JSON.stringify(persisted) &&
        values.slice(1, 4).every(value => value === undefined) &&
        JSON.stringify(values[4]) === JSON.stringify(session) && rawAbsent()
    } catch {
      // Failure or malformed authority retires only the initial-input exception.
      return false
    }
  }

  async getConfig(): Promise<TldwConfig | null> {
    if (
      isCookieSessionConfigInvalidated() &&
      this.config?.authSource === "cookie-session"
    ) {
      this.config = null
    }
    const cachedConfig = this.config
    const hasNewerAccessToken = Boolean(
      cachedConfig?.authMode === "multi-user" &&
      cachedConfig.accessToken &&
      await hasNewerCurrentAccessToken(
        this.storage,
        cachedConfig,
        cachedConfig.accessToken
      ).catch(() => false)
    )
    const sessionInvalidated = Boolean(cachedConfig &&
      await hasInvalidatedRefreshSession(this.storage, cachedConfig).catch(() => false))
    if (this.config === null || hasNewerAccessToken || sessionInvalidated) {
      await this.entry.initialize().catch(() => null)
    }
    return this.config
  }

  async invalidateRefreshSession(checked: TldwConfig): Promise<boolean> {
    const invalidated = await invalidateRefreshSessionIfCurrent(this.storage, checked)
    await this.entry.getConfig()
    return invalidated
  }

  async commitTokenRefresh(
    checked: TldwConfig,
    expectedRefreshToken: string,
    tokens: Readonly<{ accessToken: string; refreshToken: string }>
  ): Promise<boolean> {
    const stored = await storeRefreshRotationIfCurrent(
      this.storage,
      checked,
      expectedRefreshToken,
      tokens
    )
    this.config = null
    await this.entry.initialize().catch(() => null)
    const current = this.config
    return Boolean(
      stored &&
      current &&
      current.authMode === "multi-user" &&
      servicePromptTargetsMatch(current, checked) &&
      String(current.accessToken || "").trim() === tokens.accessToken &&
      String(current.refreshToken || "").trim() === tokens.refreshToken
    )
  }

  async updateConfig(
    config: Partial<TldwConfig>,
    assertCurrent?: (current: Partial<TldwConfig>) => void,
    assertCommitted?: (current: Partial<TldwConfig>) => void,
    initialSetupToken?: object
  ): Promise<void> {
    cancelRuntimeAuthBootstrapRecovery()
    await this.entry.initialize()
    let currentConfig = (await this.entry.getConfig()) || ({} as TldwConfig)
    assertCurrent?.(currentConfig)
    const previousConfig = currentConfig
    const targetAuthMode = config.authMode || currentConfig.authMode
    const submittedApiKey = Object.prototype.hasOwnProperty.call(config, "apiKey")
      ? String(config.apiKey || "").trim()
      : null
    if (
      submittedApiKey &&
      targetAuthMode === "single-user" &&
      (config.serverUrl || currentConfig.serverUrl)
    ) {
      await this.entry.saveManualSingleUserCredential({
        serverUrl: config.serverUrl || currentConfig.serverUrl,
        apiKey: submittedApiKey,
        persistence: config.apiKeyPersistence || "device",
        ...(assertCurrent ? { assertCurrent: (current: TldwConfig | null) => assertCurrent(current || {}) } : {})
      })
      assertCommitted?.((await this.entry.getConfig()) || {})
      return
    }
    const firstConnection = hadNoAccount(
      previousConfig,
      // An unreadable stored config cannot prove there is no account, so it counts as one.
      await this.storage.get<TldwConfig>("tldwConfig").catch(() => ({ refreshToken: "unreadable" }))
    )

    const authModeChanged = Boolean(
      config.authMode && config.authMode !== currentConfig.authMode
    )
    const originChanged = Object.prototype.hasOwnProperty.call(
      config,
      "serverUrl"
    )
      ? normalizeServerOrigin(config.serverUrl || "") !==
        normalizeServerOrigin(currentConfig.serverUrl || "")
      : false
    if (authModeChanged || originChanged || submittedApiKey === "") {
      await this.entry.clearManualSingleUserCredentials()
      currentConfig =
        (await this.storage.get<TldwConfig>("tldwConfig").catch(() => null)) ||
        ({} as TldwConfig)
    }

    // The auth attempt may have expired while configuration reads were pending.
    assertCurrent?.(currentConfig)
    const newConfig = { ...currentConfig }
    if (originChanged || authModeChanged) {
      // Only an explicit login for the destination can supply its session.
      delete newConfig.accessToken
      delete newConfig.refreshToken
      delete newConfig.apiBearer
      delete newConfig.authSource
      delete newConfig.orgId
    }
    Object.assign(newConfig, config)
    const persisted = toPersistedTldwConfig(newConfig)
    if (assertCurrent) {
      // Observe the write as well as its verification: either await can cross
      // an account boundary, including a switch away and back to this account.
      let invalidated = false
      let revision = 0
      const unwatch = watchChatAccountChanges((changed, current) => {
        if (current) {
          revision += 1
          if (!connectionAuthoritiesMatch(current, persisted)) invalidated = true
        } else if (changed) invalidated = true
      })
      let committed: TldwConfig | null | undefined
      try {
        await this.storage.set("tldwConfig", persisted)
        let readRevision: number
        do {
          readRevision = revision
          committed = await this.storage.get<TldwConfig>("tldwConfig")
          if (invalidated) throw createServicePromptScopeChangedError()
          if (!committed || !connectionAuthoritiesMatch(committed, persisted)) {
            this.config = committed || null
            this.applyConfigState()
            throw createServicePromptScopeChangedError()
          }
          // A delayed own notification may be older or newer than this read.
          // Read again instead of treating the notification as authoritative.
        } while (readRevision !== revision)
        const hydrated = committed.apiKeyPersistence === "session" && committed.credentialSource === "manual"
          ? { ...committed, apiKey: await resolveManualCredential(committed, { session: this.sessionStorage }) || undefined }
          : committed
        if (invalidated || !connectionAuthoritiesMatch(hydrated, newConfig)) throw createServicePromptScopeChangedError()
        try {
          assertCommitted?.(hydrated)
        } catch (error) {
          this.config = null
          throw error
        }
        this.config = hydrated
        this.applyConfigState()
      } finally {
        unwatch()
      }
      this.publishConfigUpdated(previousConfig, true, initialSetupToken, firstConnection)
      this.publishConfigUpdated(this.config, false, initialSetupToken)
      return
    }
    await this.storage.set("tldwConfig", persisted)
    this.config = newConfig
    this.applyConfigState()
    this.publishConfigUpdated(previousConfig, true, undefined, firstConnection)
    if (Object.prototype.hasOwnProperty.call(config, "serverUrl")) {
      await this.syncConnectionServerUrl(config.serverUrl)
    }
    await this.entry.initialize().catch(() => null)
    this.publishConfigUpdated(newConfig)
  }
}

/** The one config state that the exported client and its non-client consumers share. */
export const tldwConfigService = new TldwConfigService()
