import type { AuthConnectionAttempt } from "@/services/tldw/auth-connection-target"
import { resolveWebUiQuickstartServerUrl } from "@/services/tldw/browser-networking"

// This deployment's own server, never the link or the query: the app's origin
// (its API proxy) in quickstart mode, otherwise the URL hint the start-up
// seeding stores (the server this browser last saved, else the address the
// app was built or started with).
const deploymentServerUrl = async (): Promise<string | null> => {
  try {
    const quickstart = resolveWebUiQuickstartServerUrl({
      surface: "webui-page",
      deploymentMode: process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE,
      pageOrigin: window.location.origin,
      apiOrigin: process.env.NEXT_PUBLIC_API_URL
    })
    if (quickstart) return quickstart
  } catch {
    // Advanced mode without a valid build-time URL: the hint below still applies.
  }
  const { getStoredTldwServerURL } = await import("@/services/tldw-server-url")
  return getStoredTldwServerURL()
}

/**
 * The connection target for a mailed link's request. A browser with a stored
 * connection keeps it (undefined). A browser with none is first connected to
 * this deployment's server in multi-user mode, as Settings saves it before its
 * own sign-in; with no address it stays unconnected and the request refuses
 * as before.
 */
export const linkConnection = async (): Promise<AuthConnectionAttempt | undefined> => {
  const { tldwClient } = await import("@/services/tldw/TldwApiClient")
  if (await tldwClient.getConfig()) return undefined
  const serverUrl = await deploymentServerUrl()
  if (!serverUrl) return undefined
  const target = { serverUrl, authMode: "multi-user" as const }
  // Two tabs can open mailed links at once: the other one may have connected while the address was resolved.
  if (await tldwClient.getConfig()) return undefined
  await tldwClient.updateConfig(target)
  return { target }
}
