import React, { useEffect } from "react"
import { useLocation, useNavigate } from "react-router-dom"

/**
 * WebUI & Extension Options `/chat-workspace` consolidates into `/chat` (ADR-097 / Horizon 3.7),
 * preserving `workspace`, `chat`, `session`, and any other query parameters.
 */
export function buildChatWorkspaceRedirectTarget(search: string): string {
  const params = new URLSearchParams(search.startsWith("?") ? search.slice(1) : search)
  if (!params.get("workspace") && !params.get("mode")) {
    params.set("mode", "agent")
  }
  const query = params.toString()
  return query ? `/chat?${query}` : "/chat?mode=agent"
}

const OptionChatWorkspace: React.FC = () => {
  const navigate = useNavigate()
  const location = useLocation()

  useEffect(() => {
    const rawSearch =
      location.search || (typeof window !== "undefined" ? window.location.search : "")
    const target = buildChatWorkspaceRedirectTarget(rawSearch)
    navigate(target, { replace: true })
  }, [location.search, navigate])

  return (
    <main className="mx-auto max-w-md px-6 py-16 text-center text-sm text-text-muted">
      <h1 className="text-base font-semibold text-text">Opening Chat Workspace…</h1>
      <p className="mt-2">Redirecting into unified /chat workbench</p>
    </main>
  )
}

export default OptionChatWorkspace
