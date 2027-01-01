/**
 * useACPAgents - React Query hook for fetching available ACP agents
 * using the canonical connection configuration (H3.5 fix).
 */

import { useMemo } from "react"
import { useQuery } from "@tanstack/react-query"
import { useCanonicalConnectionConfig } from "@/hooks/useCanonicalConnectionConfig"
import { ACPRestClient } from "@/services/acp/client"
import { buildACPClientConfig } from "@/services/acp/connection"
import type { ACPAgentListResponse } from "@/services/acp/types"

export interface UseACPAgentsOptions {
  enabled?: boolean
}

export interface UseACPAgentsReturn {
  agents: ACPAgentListResponse["agents"]
  defaultAgent: ACPAgentListResponse["default_agent"]
  isLoading: boolean
  isError: boolean
  error: Error | null
  refetch: () => void
}

const deriveNonSecretPrincipalKey = (
  config: ReturnType<typeof useCanonicalConnectionConfig>["config"]
): string => {
  if (!config) return "anon"
  const org = typeof config.orgId === "number" ? `org:${config.orgId}` : "org:none"
  const rawToken = String(config.accessToken || "").trim()
  if (rawToken) {
    const parts = rawToken.split(".")
    if (parts.length === 3 && parts[1]) {
      try {
        const padded = parts[1].replace(/-/g, "+").replace(/_/g, "/")
        const decoded = JSON.parse(atob(padded)) as Record<string, unknown>
        const sub = decoded.sub ?? decoded.user_id ?? decoded.id
        if (sub !== undefined && sub !== null && String(sub).trim()) {
          return `${org}:sub:${String(sub).trim()}`
        }
      } catch {
        // Fall through to non-reversible fingerprint
      }
    }
    let h = 0x811c9dc5
    for (let i = 0; i < rawToken.length; i += 1) {
      h ^= rawToken.charCodeAt(i)
      h = Math.imul(h, 0x01000193)
    }
    return `${org}:tok:${(h >>> 0).toString(16)}`
  }
  const rawKey = String(config.apiKey || "").trim()
  if (rawKey) {
    let h = 0x811c9dc5
    for (let i = 0; i < rawKey.length; i += 1) {
      h ^= rawKey.charCodeAt(i)
      h = Math.imul(h, 0x01000193)
    }
    return `${org}:key:${(h >>> 0).toString(16)}`
  }
  return `${org}:cookie`
}

export function useACPAgents(options: UseACPAgentsOptions = {}): UseACPAgentsReturn {
  const { enabled = true } = options
  const { config: connectionConfig } = useCanonicalConnectionConfig()
  const principalCacheKey = useMemo(
    () => deriveNonSecretPrincipalKey(connectionConfig),
    [connectionConfig]
  )

  const restClient = useMemo(
    () => (connectionConfig ? new ACPRestClient(buildACPClientConfig(connectionConfig)) : null),
    [connectionConfig]
  )

  const query = useQuery({
    queryKey: [
      "acp",
      "agents",
      connectionConfig?.serverUrl ?? "",
      connectionConfig?.authMode ?? "",
      connectionConfig?.authSource ?? "",
      principalCacheKey,
    ],
    queryFn: () => {
      if (!restClient) {
        throw new Error("Connection config unavailable")
      }
      return restClient.getAvailableAgents()
    },
    enabled: enabled && Boolean(restClient),
    staleTime: 5 * 60 * 1000,
    retry: 2,
  })

  return {
    agents: query.data?.agents ?? [],
    defaultAgent: query.data?.default_agent ?? "claude_code",
    isLoading: query.isLoading,
    isError: query.isError,
    error: query.error,
    refetch: query.refetch,
  }
}

export default useACPAgents
