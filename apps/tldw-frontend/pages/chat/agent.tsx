import React, { useEffect } from "react"
import { useRouter } from "next/router"

/**
 * WebUI `/chat/agent` consolidates into `/chat?mode=agent` (ADR-151 / Horizon 3.7).
 * Extension Sidepanel `/agent` (`sidepanel-agent.tsx`) remains independent.
 */
export function buildChatAgentRedirectTarget(search: string): string {
  const params = new URLSearchParams(search.startsWith("?") ? search.slice(1) : search)
  if (!params.get("mode")) {
    params.set("mode", "agent")
  }
  const query = params.toString()
  return query ? `/chat?${query}` : "/chat?mode=agent"
}

const ChatAgentRedirectPage: React.FC = () => {
  const router = useRouter()

  useEffect(() => {
    if (!router.isReady) return
    const rawSearch =
      typeof window !== "undefined" ? window.location.search : ""
    const target = buildChatAgentRedirectTarget(rawSearch)
    void router.replace(target)
  }, [router])

  return (
    <main className="mx-auto max-w-md px-6 py-16 text-center text-sm text-text-muted">
      <h1 className="text-base font-semibold text-text">Opening Agent Chat…</h1>
      <p className="mt-2">Redirecting to /chat?mode=agent</p>
    </main>
  )
}

export default ChatAgentRedirectPage
