import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import "../styles/globals.css"
// react-pdf layer CSS must stay app-wide: the Next.js pages router forbids
// importing first-party global CSS outside _app, so the earlier attempt to
// co-locate it with the document-workspace chunk broke the prod build.
import "@/assets/react-pdf.css"
import { runtimeBootstrapReady } from "@web/extension/shims/runtime-bootstrap"
// Use web-specific i18n that works with SSR/static generation
import "@web/lib/i18n-web"
import type { AppProps } from "next/app"
import dynamic from "next/dynamic"
import Head from "next/head"
import { useRouter } from "next/router"
import React from "react"
import { BackendRecoveryUiProvider } from "@/components/Common/BackendRecoveryUiContext"
import { PageAssistLoader } from "@/components/Common/PageAssistLoader"
import { isAdminRoute } from "@/components/Option/Admin/admin-modules"
import { FirstRunGate } from "@/components/PersonaGarden/FirstRunGate"
import { AppProviders } from "@web/components/AppProviders"
import ErrorBoundary from "@web/components/ErrorBoundary"
import { ConfigurationGuard } from "@web/components/networking/ConfigurationGuard"
import { resolveSettingsNavigationUrl, SETTINGS_NAVIGATION_REQUEST_EVENT, type SettingsNavigationRequestDetail } from "@/utils/settings-return"
import {
  ServerReadinessGate,
  warmServerReadinessHealth
} from "@web/components/networking/ServerReadinessGate"
import {
  getRuntimeApiBearer,
  getRuntimeApiKey,
  hasActiveCookieSessionAuth,
  hasEnvApiAuth
} from "@web/lib/authStorage"
import {
  loadTldwAuth,
  loadConfiguredAuthConfig
} from "@web/lib/configured-auth-state"
import { isHostedTldwDeployment } from "@/services/tldw/deployment-mode"
import {
  REFRESH_ROTATION_KEY,
  REFRESH_SESSION_INVALIDATION_PREFIX
} from "@/services/tldw/single-user-credential"
import { COOKIE_SESSION_CONFIG_KEY } from "@/services/tldw/browser-networking"
import { createSafeStorage } from "@/utils/safe-storage"
import {
  buildFirstRunOnboardingRoute,
  CHARACTER_CHAT_ONBOARDING_INTENT,
  getOnboardingReturnToFromSearch,
  resolveOnboardingEntryIntent
} from "@/utils/onboarding-route-intent"

const OptionLayout = dynamic(
  () => import("@web/components/layout/WebLayout"),
  { ssr: false }
)

const ChatServerSetupDialog = dynamic(
  () => import("@/components/Chat/composer/ChatServerSetupDialog").then(module => module.ChatServerSetupDialog),
  { ssr: false }
)

// Buddy interaction state belongs to the authenticated app, outside route
// layouts and readiness/first-run transitions that can replace their children.
const IndependentBuddyHost = dynamic(
  () =>
    import("@/components/Common/PersonaBuddy/IndependentBuddyHost").then(
      (module) => module.IndependentBuddyHost
    ),
  { ssr: false }
)

const BrowserExecutionHost = dynamic(
  () =>
    import("@/components/Common/BrowserExecutionHost").then(
      (module) => module.BrowserExecutionHost
    ),
  { ssr: false }
)

// Ordered to match high-traffic navigation:
// - Route-registry eager imports (chat/media/media-multi/research)
// - Default sidebar shortcut selections (prompts/characters/dictionaries/world-books/knowledge)
const PRIMARY_WARM_PREFETCH_ROUTES = [
  "/chat",
  "/media",
  "/media-multi",
  "/research",
  "/knowledge",
  "/prompts",
  "/characters",
  "/dictionaries",
  "/world-books",
  "/settings",
  "/settings/tldw"
] as const

// Secondary warmups for power-user paths; skipped on data saver / very slow networks.
const SECONDARY_WARM_PREFETCH_ROUTES = [
  "/document-workspace"
] as const

const DEGRADED_READINESS_ROUTES = new Set(["/chat", "/research-workspace"])
// Signed-out pages: no login redirect, no layout, no first-run gate.
const PUBLIC_AUTH_ROUTES = new Set(["/login", "/auth/magic-link", "/auth/reset-password"])
const PUBLIC_AUDIENCE_ROUTES = new Set(["/for/journalists", "/for/researchers", "/for/osint"])

const PREFETCH_STEP_DELAY_MS = 250
const PREFETCH_IDLE_TIMEOUT_MS = 2000
const PREFETCH_FALLBACK_DELAY_MS = 1200
const SLOW_EFFECTIVE_TYPES = new Set(["slow-2g", "2g"])

type ConfiguredAuthState = {
  hasConfig: boolean
  authMode?: "single-user" | "multi-user"
  isAuthenticated: boolean
  serverUrl?: string | null
}

const getErrorStatus = (error: unknown): number | null => {
  const candidate = error as
    | {
        status?: unknown
        statusCode?: unknown
        response?: { status?: unknown }
      }
    | null
  const rawStatus =
    candidate?.status ?? candidate?.statusCode ?? candidate?.response?.status
  return typeof rawStatus === "number" && Number.isFinite(rawStatus)
    ? rawStatus
    : null
}

const isAuthValidationFailure = (error: unknown): boolean => {
  const status = getErrorStatus(error)
  if (status === 401 || status === 403) return true
  const candidate = error as { message?: unknown } | null
  const message =
    error instanceof Error
      ? error.message
      : typeof candidate?.message === "string"
        ? candidate.message
        : ""
  return message.trim() === "Not authenticated"
}

const splitRouteAsPath = (asPath: string) => {
  const fallback = asPath || "/"
  const hashIndex = fallback.indexOf("#")
  const withoutHash = hashIndex >= 0 ? fallback.slice(0, hashIndex) : fallback
  const hash = hashIndex >= 0 ? fallback.slice(hashIndex) : ""
  const searchIndex = withoutHash.indexOf("?")
  const pathname =
    searchIndex >= 0 ? withoutHash.slice(0, searchIndex) || "/" : withoutHash || "/"
  const search = searchIndex >= 0 ? withoutHash.slice(searchIndex) : ""

  return {
    pathname,
    search,
    hash
  }
}

const buildFirstRunSetupRoute = (asPath: string): string => {
  const routeParts = splitRouteAsPath(asPath)
  const entryIntent = resolveOnboardingEntryIntent(routeParts)

  if (entryIntent !== CHARACTER_CHAT_ONBOARDING_INTENT) {
    return "/"
  }

  if (routeParts.pathname === "/") {
    const returnTo = getOnboardingReturnToFromSearch(routeParts.search)
    if (returnTo) {
      const params = new URLSearchParams({
        intent: CHARACTER_CHAT_ONBOARDING_INTENT
      })
      params.set("returnTo", returnTo)
      return `/?${params.toString()}`
    }
  }

  return buildFirstRunOnboardingRoute(routeParts)
}

const getConfiguredAuthState = async (
  isCurrent: () => boolean
): Promise<ConfiguredAuthState | null> => {
  try {
    const config = await loadConfiguredAuthConfig()
    if (!isCurrent()) return null
    if (!config) {
      return {
        hasConfig: false,
        isAuthenticated: false
      }
    }
    const serverUrl =
      typeof config.serverUrl === "string" ? config.serverUrl : null
    const hostedMode = isHostedTldwDeployment()

    // Warm the readiness /health probe in parallel with the remaining auth
    // resolution (the multi-user auth/me validation round trip) so the
    // readiness gate overlaps the auth bootstrap instead of waiting for it
    // serially (perf remediation W1). Only warm for established sessions;
    // cold starts without stored auth keep the fully blocking gate UX.
    if (
      config.authMode === "multi-user"
        ? hostedMode ||
          (typeof config.accessToken === "string" &&
            config.accessToken.trim().length > 0)
        : hasActiveCookieSessionAuth(config) ||
          (typeof config.apiKey === "string" &&
            config.apiKey.trim().length > 0)
    ) {
      warmServerReadinessHealth(serverUrl)
    }

    if (config.authMode === "multi-user") {
      const hasAccessToken =
        typeof config.accessToken === "string" &&
        config.accessToken.trim().length > 0
      if (!hasAccessToken && !hostedMode) {
        return {
          hasConfig: true,
          authMode: "multi-user",
          isAuthenticated: false,
          serverUrl
        }
      }

      const tldwAuth = await loadTldwAuth()
      if (!isCurrent()) return null
      try {
        await tldwAuth.getCurrentUser()
        return {
          hasConfig: true,
          authMode: "multi-user",
          isAuthenticated: true,
          serverUrl
        }
      } catch (error) {
        if (!isCurrent()) return null
        if (!isAuthValidationFailure(error)) {
          return {
            hasConfig: true,
            authMode: "multi-user",
            isAuthenticated: true,
            serverUrl
          }
        }
        try {
          await tldwAuth.logout?.()
        } catch (logoutError) {
          console.warn("Failed to clear stale tldw auth session:", logoutError)
        }
        return {
          hasConfig: true,
          authMode: "multi-user",
          isAuthenticated: false,
          serverUrl
        }
      }
    }

    return {
      hasConfig: true,
      authMode: "single-user",
      serverUrl,
      isAuthenticated:
        hasActiveCookieSessionAuth(config) ||
        (typeof config.apiKey === "string" && config.apiKey.trim().length > 0)
    }
  } catch {
    return {
      hasConfig: false,
      isAuthenticated: false
    }
  }
}

export default function App(props: AppProps) {
  const { pathname } = useRouter()
  if (PUBLIC_AUDIENCE_ROUTES.has(pathname)) {
    const { Component, pageProps } = props
    return <Component {...pageProps} />
  }
  return <ApplicationShell {...props} />
}

function ApplicationShell({ Component, pageProps }: AppProps) {
  const router = useRouter()
  const pathname = router.pathname || ""
  const routePath =
    pathname.length > 1 && pathname.endsWith("/")
      ? pathname.slice(0, -1)
      : pathname
  const isPublicAuthRoute = PUBLIC_AUTH_ROUTES.has(routePath)
  const isSetupRoute = routePath === "/setup"
  const isDebugRoute =
    routePath === "/__debug__" || routePath.startsWith("/__debug__/")
  const isSidepanelDebugRoute = routePath === "/__debug__/sidepanel-chat"
  const isSettingsRoute =
    routePath === "/settings" || routePath.startsWith("/settings/")
  const shouldBypassGates =
    isPublicAuthRoute || isSettingsRoute || isSetupRoute || isDebugRoute
  const [isAuthenticated, setIsAuthenticated] = React.useState(false)
  const [configuredServerUrl, setConfiguredServerUrl] =
    React.useState<string | null>(null)
  const [authResolved, setAuthResolved] = React.useState(false)
  const [requiresLogin, setRequiresLogin] = React.useState(false)
  const [chatServerSetupOpen, setChatServerSetupOpen] = React.useState(false)
  const [beginChatInitialSetup, setBeginChatInitialSetup] = React.useState<SettingsNavigationRequestDetail["beginInitialSetup"]>()
  const setupRequestRevision = React.useRef(0)
  const bootstrapSucceeded = React.useRef(false)
  const closeChatServerSetup = React.useCallback(() => {
    setupRequestRevision.current++
    setChatServerSetupOpen(false)
    setBeginChatInitialSetup(undefined)
  }, [])
  const assertInitialSetupAuthority = React.useCallback(() => {
    if (routePath !== "/chat" || !authResolved || requiresLogin || !bootstrapSucceeded.current ||
      getRuntimeApiKey() || getRuntimeApiBearer()) throw createServicePromptScopeChangedError()
  }, [routePath, authResolved, requiresLogin])
  React.useEffect(() => {
    if (routePath !== "/chat" || requiresLogin) closeChatServerSetup()
  }, [routePath, requiresLogin, closeChatServerSetup])
  React.useEffect(() => {
    if (routePath !== "/chat" || !authResolved || requiresLogin) return
    let mounted = true
    const openSetup = (event: Event) => {
      if (event.defaultPrevented) return
      const detail = (event as CustomEvent<SettingsNavigationRequestDetail>).detail
      const destination = detail?.destination
      if (destination === "/settings/tldw") {
        event.preventDefault()
        setChatServerSetupOpen(true)
        const revision = ++setupRequestRevision.current
        queueMicrotask(() => {
          if (mounted && revision === setupRequestRevision.current) setBeginChatInitialSetup(() => detail.beginInitialSetup)
        })
      } else if (destination === "/settings/health") {
        const url = resolveSettingsNavigationUrl(destination, window.location.href)
        if (url) {
          event.preventDefault()
          window.open(url, "_blank", "noopener")
        }
      }
    }
    window.addEventListener(SETTINGS_NAVIGATION_REQUEST_EVENT, openSetup)
    return () => { mounted = false; window.removeEventListener(SETTINGS_NAVIGATION_REQUEST_EVENT, openSetup) }
  }, [routePath, authResolved, requiresLogin])
  const didWarmRoutePrefetch = React.useRef(false)

  React.useEffect(() => {
    if (typeof window === "undefined") return

    let cancelled = false
    let refreshGeneration = 0
    const refreshAuthState = async () => {
      const generation = ++refreshGeneration
      const isCurrent = () => !cancelled && generation === refreshGeneration
      const bootstrapped = await runtimeBootstrapReady.then(() => true, () => false)
      if (!isCurrent()) return
      bootstrapSucceeded.current = bootstrapped

      const envAuthed =
        hasEnvApiAuth() ||
        Boolean(getRuntimeApiKey()) ||
        Boolean(getRuntimeApiBearer())
      const configuredAuth = await getConfiguredAuthState(isCurrent)
      if (!configuredAuth || !isCurrent()) return
      const authed = configuredAuth.hasConfig
        ? configuredAuth.authMode === "multi-user"
          ? configuredAuth.isAuthenticated
          : configuredAuth.isAuthenticated || envAuthed
        : envAuthed

      if (isCurrent()) {
        setIsAuthenticated(authed)
        setConfiguredServerUrl(configuredAuth.serverUrl ?? null)
        setAuthResolved(true)
        const needsLogin =
          !authed &&
          configuredAuth.hasConfig &&
          configuredAuth.authMode === "multi-user"
        setRequiresLogin(needsLogin)
        // Next can fall back to a full-page navigation when its route manifest
        // is unavailable. Keep the loaded signed-out screen while offline.
        if (needsLogin && !shouldBypassGates && navigator.onLine !== false) {
          void router.push("/login")
        }
      }
    }

    void refreshAuthState()

    const onConfigUpdated = () => {
      void refreshAuthState()
    }
    const onStorage = (event: StorageEvent) => {
      if (
        !event.key ||
        event.key === "tldwConfig" ||
        event.key === REFRESH_ROTATION_KEY ||
        event.key === COOKIE_SESSION_CONFIG_KEY ||
        event.key.startsWith(REFRESH_SESSION_INVALIDATION_PREFIX)
      ) {
        void refreshAuthState()
      }
    }

    const storage = createSafeStorage({ area: "local" })
    const watchers = {
      tldwConfig: onConfigUpdated,
      [REFRESH_ROTATION_KEY]: onConfigUpdated,
      [COOKIE_SESSION_CONFIG_KEY]: onConfigUpdated
    }
    storage.watch(watchers)
    window.addEventListener("tldw:config-updated", onConfigUpdated)
    window.addEventListener("focus", onConfigUpdated)
    window.addEventListener("online", onConfigUpdated)
    window.addEventListener("storage", onStorage)

    return () => {
      cancelled = true
      storage.unwatch(watchers)
      window.removeEventListener("tldw:config-updated", onConfigUpdated)
      window.removeEventListener("focus", onConfigUpdated)
      window.removeEventListener("online", onConfigUpdated)
      window.removeEventListener("storage", onStorage)
    }
  }, [router, router.asPath, shouldBypassGates])

  React.useEffect(() => {
    if (typeof window === "undefined") return
    if (!authResolved || !isAuthenticated || isPublicAuthRoute) return
    if (didWarmRoutePrefetch.current) return

    const prefetchRoute = router.prefetch?.bind(router)
    if (typeof prefetchRoute !== "function") return

    const connection = (navigator as Navigator & {
      connection?: {
        saveData?: boolean
        effectiveType?: string
      }
    }).connection

    const shouldReducePrefetch =
      connection?.saveData === true ||
      (typeof connection?.effectiveType === "string" &&
        SLOW_EFFECTIVE_TYPES.has(connection.effectiveType))

    const warmPrefetchRoutes = shouldReducePrefetch
      ? PRIMARY_WARM_PREFETCH_ROUTES
      : [...PRIMARY_WARM_PREFETCH_ROUTES, ...SECONDARY_WARM_PREFETCH_ROUTES]

    const routesToPrefetch = warmPrefetchRoutes.filter(
      (targetRoute, index, allRoutes) =>
        targetRoute !== routePath && allRoutes.indexOf(targetRoute) === index
    )
    if (routesToPrefetch.length === 0) return

    didWarmRoutePrefetch.current = true
    let cancelled = false
    // In this mixed DOM + Node type environment, using an explicit numeric
    // handle avoids NodeJS.Timeout incompatibilities with window.setTimeout.
    let prefetchTimeout: number | undefined
    const windowWithIdle = window as Window & {
      requestIdleCallback?: (
        callback: () => void,
        options?: { timeout: number }
      ) => number
      cancelIdleCallback?: (handle: number) => void
    }

    const prefetchRouteAtIndex = (index: number) => {
      if (cancelled || index >= routesToPrefetch.length) return
      void prefetchRoute(routesToPrefetch[index])
        .catch(() => undefined)
        .finally(() => {
          if (cancelled) return
          prefetchTimeout = window.setTimeout(() => {
            prefetchRouteAtIndex(index + 1)
          }, PREFETCH_STEP_DELAY_MS)
        })
    }

    const startPrefetch = () => {
      prefetchRouteAtIndex(0)
    }

    let idleHandle: number | undefined
    if (typeof windowWithIdle.requestIdleCallback === "function") {
      idleHandle = windowWithIdle.requestIdleCallback(startPrefetch, {
        timeout: PREFETCH_IDLE_TIMEOUT_MS
      })
    } else {
      prefetchTimeout = window.setTimeout(
        startPrefetch,
        PREFETCH_FALLBACK_DELAY_MS
      )
    }

    return () => {
      cancelled = true
      if (prefetchTimeout) {
        window.clearTimeout(prefetchTimeout)
      }
      if (
        idleHandle !== undefined &&
        typeof windowWithIdle.cancelIdleCallback === "function"
      ) {
        windowWithIdle.cancelIdleCallback(idleHandle)
      }
    }
  }, [authResolved, isAuthenticated, isPublicAuthRoute, routePath, router])

  const isHostedMode = isHostedTldwDeployment()
  const allowUnauthenticatedSelfHostedChatShell =
    routePath === "/chat" &&
    authResolved &&
    !requiresLogin &&
    !isHostedMode
  const hideShellNav =
    !authResolved ||
    (!isAuthenticated && !allowUnauthenticatedSelfHostedChatShell)
  const shouldAllowDegradedReadiness = DEGRADED_READINESS_ROUTES.has(routePath)
  const firstRunRouteParts = React.useMemo(
    () => splitRouteAsPath(router.asPath || routePath || "/"),
    [routePath, router.asPath]
  )
  const firstRunEntryIntent = React.useMemo(
    () => resolveOnboardingEntryIntent(firstRunRouteParts),
    [firstRunRouteParts]
  )
  const firstRunSetupRoute = React.useMemo(
    () => buildFirstRunSetupRoute(router.asPath || routePath || "/"),
    [routePath, router.asPath]
  )
  const isAdminRoutePath = isAdminRoute(routePath)
  const shouldBypassFirstRunOverlay =
    !shouldBypassGates &&
    (routePath === "/" ||
      routePath === "/research-workspace" ||
      // Admin routes are operator surfaces: never hijack them with the
      // assistant-onboarding interstitial (2026-09 UX audit finding S8).
      isAdminRoutePath ||
      firstRunEntryIntent === CHARACTER_CHAT_ONBOARDING_INTENT)

  const handleStartSetup = React.useCallback(() => {
    void router.push(firstRunSetupRoute)
  }, [firstRunSetupRoute, router])

  const layoutProps = React.useMemo(
    () => ({
      hideHeader: hideShellNav || isSetupRoute || isSidepanelDebugRoute,
      hideSidebar:
        hideShellNav || isSettingsRoute || isSetupRoute || isSidepanelDebugRoute,
      allowNestedHideHeader: !isSettingsRoute
    }),
    [hideShellNav, isSettingsRoute, isSetupRoute, isSidepanelDebugRoute]
  )
  const enableIndependentBuddy =
    authResolved &&
    isAuthenticated &&
    !isPublicAuthRoute &&
    !isSetupRoute &&
    !isSidepanelDebugRoute

  if (!authResolved) {
    return <PageAssistLoader label="Loading..." autoFocus={false} />
  }

  // Unmount private route content without needing a new page chunk or network
  // readiness check. Account-scoped offline draft storage remains untouched.
  if (requiresLogin && !shouldBypassGates) {
    return (
      <main className="mx-auto max-w-lg px-6 py-16" aria-live="polite">
        <Head><title>Signed out | tldw</title></Head>
        <h1 className="text-2xl font-semibold">Signed out</h1>
        <p className="mt-3">
          {navigator.onLine === false
            ? "Reconnect to sign in."
            : "Opening sign-in…"}
        </p>
      </main>
    )
  }

  const layoutContent = (
    <OptionLayout {...layoutProps}>
      <Component {...pageProps} />
    </OptionLayout>
  )

  const isChatRedirectRoute =
    routePath === "/chat/agent" || routePath === "/chat-workspace"

  const gatedContent = isPublicAuthRoute || isChatRedirectRoute ? (
    <Component {...pageProps} />
  ) : shouldBypassGates ? (
    layoutContent
  ) : (
    <FirstRunGate
      onStartSetup={handleStartSetup}
      allowCompletedSetup={routePath === "/knowledge" || routePath === "/chat"}
      bypass={!isAuthenticated || shouldBypassFirstRunOverlay}>
      {layoutContent}
    </FirstRunGate>
  )

  return (
    <AppProviders>
      <ConfigurationGuard>
        <BackendRecoveryUiProvider routeRecoveryEnabled>
          {enableIndependentBuddy ? (
            <ErrorBoundary>
              <IndependentBuddyHost />
            </ErrorBoundary>
          ) : null}
          {!isPublicAuthRoute ? (
            <ErrorBoundary>
              <BrowserExecutionHost />
            </ErrorBoundary>
          ) : null}
          <ErrorBoundary>
            <ServerReadinessGate
              bypass={shouldBypassGates || isChatRedirectRoute}
              blocking={routePath !== "/chat" && !isChatRedirectRoute}
              allowDegraded={shouldAllowDegradedReadiness}
              configuredServerUrl={configuredServerUrl}
              nonBlocking={isAuthenticated}>
              {gatedContent}
            </ServerReadinessGate>
            {routePath === "/chat" && (
              <ChatServerSetupDialog open={chatServerSetupOpen} onClose={closeChatServerSetup}
                beginInitialSetup={beginChatInitialSetup} assertInitialSetupAuthority={assertInitialSetupAuthority} />
            )}
          </ErrorBoundary>
        </BackendRecoveryUiProvider>
      </ConfigurationGuard>
    </AppProviders>
  )
}
