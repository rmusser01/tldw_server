import React, { useEffect } from "react"
import { useLocation, useNavigate } from "react-router-dom"
import { CHAT_PATH, CHAT_WORKSPACE_MODE } from "./route-paths"

/**
 * WebUI & Extension Options `/chat-workspace` consolidates into `/chat` (ADR-151 / Horizon 3.7),
 * preserving query parameters other than the mode for an explicit workspace.
 */
export function buildChatWorkspaceRedirectTarget(search: string): string {
  const params = new URLSearchParams(search)
  if (params.has("workspace")) {
    params.set("mode", CHAT_WORKSPACE_MODE)
  } else if (!params.get("mode")) {
    params.set("mode", "agent")
  }
  return `${CHAT_PATH}?${params.toString()}`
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
