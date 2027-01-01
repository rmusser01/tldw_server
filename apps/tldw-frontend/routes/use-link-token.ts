import React from "react"
import { type NextRouter, useRouter } from "next/router"

type LinkToken = { ready: boolean; token: string | null }
type LinkState = LinkToken & { revision: number }
type QueryToken = NextRouter["query"]["token"]

export type LinkFlow = LinkToken & {
  replacementPending: boolean
  setRequestPending: (pending: boolean) => void
}

const withoutToken = (address: URL): string => {
  address.searchParams.delete("token")
  return `${address.pathname}${address.search}${address.hash}`
}

const clearAddressToken = async (
  router: NextRouter,
  path: string,
  raw: QueryToken,
  isCurrent: () => boolean
): Promise<void> => {
  const href = window.location.href
  try {
    if (await router.replace(path, undefined, { shallow: true })) return
  } catch {
    // Use browser history if the client transition failed.
  }
  if (!isCurrent() || window.location.href !== href) return
  try {
    const address = new URL(href)
    const tokensInAddress = address.searchParams.getAll("token")
    const tokensInQuery = Array.isArray(raw) ? raw : [raw]
    if (tokensInAddress.length !== tokensInQuery.length ||
        tokensInAddress.some((token, index) => token !== tokensInQuery[index])) return
    const cleanAddress = withoutToken(address)
    const state = window.history.state
    // The Pages Router uses both fields when restoring a history entry.
    const cleanState = state?.__N === true && typeof state.url === "string"
      ? { ...state, url: withoutToken(new URL(state.url, href)), as: cleanAddress }
      : state
    window.history.replaceState(cleanState, "", cleanAddress)
  } catch {
    // The captured link remains usable if browser history cannot be changed.
  }
}

/**
 * Read and remove the emailed link token once the router is ready.
 * A new token on the same path starts a new form.
 */
export function useLinkToken(path: string): LinkState {
  const router = useRouter()
  const { isReady, query } = router
  const raw = query.token
  const hasToken = "token" in query
  const previousQuery = React.useRef<{ hasToken: boolean; raw: typeof raw } | null>(null)
  const [state, setState] = React.useState<LinkState>({ ready: false, token: null, revision: 0 })

  React.useEffect(() => {
    if (!isReady) return
    const previous = previousQuery.current
    if (previous && previous.hasToken === hasToken && previous.raw === raw) return
    const observed = { hasToken, raw }
    previousQuery.current = observed
    // Repeated token parameters arrive as an array and still need to be removed from the URL.
    const token = typeof raw === "string" && raw ? raw : null
    setState((current) => {
      // A shallow replace removes the query while the form still uses the captured token.
      const nextToken = hasToken ? token : current.token
      if (nextToken === current.token) return current.ready ? current : { ...current, ready: true }
      return { ready: true, token: nextToken, revision: current.revision + 1 }
    })
    if (hasToken) void clearAddressToken(router, path, raw, () => previousQuery.current === observed)
  }, [hasToken, isReady, path, raw, router])

  return state
}

/** Keep an in-flight credential change and its replacement link in order. */
export function useEmailLinkFlow(path: string): LinkFlow & { revision: number } {
  const incomingLink = useLinkToken(path)
  const [submittedLink, setSubmittedLink] = React.useState<LinkState | null>(null)
  const currentLink = submittedLink ?? incomingLink

  return {
    ...currentLink,
    replacementPending: currentLink.revision !== incomingLink.revision,
    setRequestPending: (pending) => setSubmittedLink(pending ? currentLink : null)
  }
}
