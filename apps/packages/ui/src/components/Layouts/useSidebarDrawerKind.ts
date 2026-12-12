import { useEffect, useRef } from "react"
import { normalizeRoutePath } from "@/routes/route-path-normalization"

type SidebarDrawerKind = "navigation" | "legacy-chat" | null

export function useSidebarDrawerKind(
  pathname: string,
  persistentSidebarEnabled: boolean,
  isMobile: boolean,
  setSidebarOpen: (open: boolean) => void
): SidebarDrawerKind {
  const showNavigation = persistentSidebarEnabled
    ? isMobile
    : normalizeRoutePath(pathname) === "/notes"
  const kind = showNavigation ? "navigation" : persistentSidebarEnabled ? null : "legacy-chat"
  const previous = useRef({ pathname, kind })

  useEffect(() => {
    const last = previous.current
    previous.current = { pathname, kind }
    if (last.pathname !== pathname && (last.kind === "navigation" || kind === "navigation")) {
      setSidebarOpen(false)
    }
  }, [kind, pathname, setSidebarOpen])

  return kind
}
