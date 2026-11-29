import React from "react"
import { useRouter } from "next/router"

type LinkToken = { ready: boolean; token: string | null }

/**
 * The `?token=` of a mailed link, read once the router is ready, then
 * dropped from the address bar so it does not stay in the URL. `path` is the
 * page's own path without the query.
 */
export function useLinkToken(path: string): LinkToken {
  const router = useRouter()
  const read = React.useRef(false)
  const [state, setState] = React.useState<LinkToken>({ ready: false, token: null })

  React.useEffect(() => {
    if (!router.isReady || read.current) return
    read.current = true
    const raw = router.query.token
    const token = typeof raw === "string" && raw ? raw : null
    setState({ ready: true, token })
    if (token) void router.replace(path, undefined, { shallow: true })
  }, [path, router, router.isReady, router.query.token])

  return state
}
