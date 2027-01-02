import { createSafeStorage } from "@/utils/safe-storage"
import {
  COOKIE_SESSION_CONFIG_KEY,
  getQuickstartWebUiServerUrl
} from "@/services/tldw/browser-networking"
import { isCookieSessionConfigInvalidated } from "@/services/tldw/runtime-auth-override"
import {
  getBuildTimeApiKey,
  resolveEffectiveTldwConfig
} from "@/services/tldw/single-user-credential"
import type { CredentialStorage } from "@/services/tldw/single-user-credential"
import type { TldwConfig } from "@/services/tldw/TldwApiClient"

export type DirectRuntimeStorage = CredentialStorage

const getQuickstartWebUiCookie = async (
  storage: DirectRuntimeStorage
): Promise<
  | { cookieSession: TldwConfig | null; expectedCookieOrigin: string }
  | undefined
> => {
  if (isCookieSessionConfigInvalidated() || typeof window === "undefined") {
    return undefined
  }
  const protocol = String(window.location?.protocol || "").toLowerCase()
  if (protocol !== "http:" && protocol !== "https:") return undefined
  const deploymentMode = String(
    typeof process !== "undefined"
      ? process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE || ""
      : ""
  ).trim()
  if (deploymentMode !== "quickstart") return undefined
  const expectedCookieOrigin = String(window.location?.origin || "").trim()
  if (!expectedCookieOrigin) return undefined
  const cookieSession = await storage
    .get<TldwConfig>(COOKIE_SESSION_CONFIG_KEY)
    .catch(() => null)
  return { cookieSession, expectedCookieOrigin }
}

/**
 * Adds the build-time API key to a keyless config, as `TldwConfigService.initialize`
 * and the extension worker do; never under quickstart or a cookie session.
 */
export const withBuildTimeApiKey = <
  T extends { authSource?: unknown; apiKey?: unknown }
>(
  config: T | null
): T | null => {
  if (
    !config ||
    config.authSource === "cookie-session" ||
    (typeof config.apiKey === "string" && config.apiKey.trim().length > 0) ||
    getQuickstartWebUiServerUrl()
  ) {
    return config
  }
  const apiKey = getBuildTimeApiKey()
  return apiKey ? { ...config, apiKey } : config
}

export const resolveDirectBrowserConfig = async (
  storage: DirectRuntimeStorage
): Promise<TldwConfig | null> =>
  withBuildTimeApiKey(
    await resolveEffectiveTldwConfig(
      {
        persistent: storage,
        session: createSafeStorage({ area: "session" })
      },
      await getQuickstartWebUiCookie(storage)
    )
  )
