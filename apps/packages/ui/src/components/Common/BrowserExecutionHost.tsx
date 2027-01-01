/**
 * Headless BrowserExecutionHost component (D3).
 *
 * Mounted in `_app.tsx` (beside IndependentBuddyHost) and `options-app.tsx`
 * (`AppShell` extras) so ACP streams and persistent PTY sessions survive `/chat`
 * unmounts and route transitions.
 */

import React, { useEffect } from "react"
import { useCanonicalConnectionConfig } from "@/hooks/useCanonicalConnectionConfig"
import { buildACPClientConfig } from "@/services/acp/connection"
import { browserExecutionHost } from "@/services/execution-host/BrowserExecutionHostClient"
import { useAgentWorkbenchStore } from "@/store/agent-workbench"

export const BrowserExecutionHost: React.FC = () => {
  const { config: connectionConfig } = useCanonicalConnectionConfig()

  useEffect(() => {
    const mode = browserExecutionHost.init()
    useAgentWorkbenchStore.getState().setCapabilityMode(mode)

    const unsubSession = browserExecutionHost.subscribeAllSessions((envelope) => {
      useAgentWorkbenchStore.getState().ingestExecutionHostEvent(envelope)
    })
    const unsubTerminal = browserExecutionHost.subscribeAllTerminals((event) => {
      useAgentWorkbenchStore.getState().ingestTerminalEvent(event)
    })

    return () => {
      unsubSession()
      unsubTerminal()
    }
  }, [])

  useEffect(() => {
    if (connectionConfig) {
      browserExecutionHost.configure(buildACPClientConfig(connectionConfig))
    } else {
      browserExecutionHost.configure(null)
    }
  }, [connectionConfig])

  return null
}

export default BrowserExecutionHost
