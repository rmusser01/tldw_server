import { useEffect, useRef } from "react"
import { normalizeRoutePath } from "@/routes/route-path-normalization"

type SidebarDrawerKind = "navigation" | "legacy-chat" | null

export function useSidebarDrawerKind(
  pathname: string,
  persistentSidebarEnabled: boolean,
  isMobile: boolean,
  setSidebarOpen: (open: boolean) => void
) {
  const showNavigation = persistentSidebarEnabled
    ? isMobile
    : normalizeRoutePath(pathname) === "/notes"
  const kind: SidebarDrawerKind = showNavigation ? "navigation" : persistentSidebarEnabled ? null : "legacy-chat"
  const pendingNote = useRef<(() => void) | null>(null)
  const previous = useRef({ pathname, kind })

  useEffect(() => {
    const last = previous.current
    if (last.pathname !== pathname || last.kind !== kind) pendingNote.current = null
    previous.current = { pathname, kind }
    if (last.pathname !== pathname && (last.kind === "navigation" || kind === "navigation")) {
      setSidebarOpen(false)
    }
  }, [kind, pathname, setSidebarOpen])

  // Let the drawer return focus before Notes opens its save prompt or focuses a draft.
  const requestNewNote = (start: () => void) => {
    pendingNote.current = start
    setSidebarOpen(false)
  }
  const afterOpenChange = (open: boolean) => {
    const start = pendingNote.current
    pendingNote.current = null
    if (!open) start?.()
  }
  return { drawerKind: kind, requestNewNote, afterOpenChange }
}
