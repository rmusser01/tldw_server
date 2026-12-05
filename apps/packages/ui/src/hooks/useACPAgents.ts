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

export function useACPAgents(options: UseACPAgentsOptions = {}): UseACPAgentsReturn {
  const { enabled = true } = options
  const { config: connectionConfig } = useCanonicalConnectionConfig()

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
