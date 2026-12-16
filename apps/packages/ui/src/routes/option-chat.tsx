import { lazy, Suspense } from "react"
import { Link, useLocation } from "react-router-dom"
import { Playground } from "~/components/Option/Playground/Playground"
import { RouteErrorBoundary } from "@/components/Common/RouteErrorBoundary"
import { normalizeWorkspaceId } from "@/components/Option/ChatWorkspace/workspaceIdentity"
import { isChatWorkspaceMode } from "./route-paths"

const ChatWorkspacePage = lazy(() =>
  import("@/components/Option/ChatWorkspace/ChatWorkspacePage").then(({ ChatWorkspacePage }) => ({
    default: ChatWorkspacePage
  }))
)

const OptionChat = () => {
  const params = new URLSearchParams(useLocation().search)
  if (isChatWorkspaceMode(params)) {
    const targets = params.getAll("workspace")
    const target = targets.length === 1 ? normalizeWorkspaceId(targets[0]) : null
    return (
      <RouteErrorBoundary routeId="chat" routeLabel="Chat Workspace">
        {target && !target.includes("/") && target !== "." && target !== ".." ? (
          <Suspense fallback={<div role="status">Loading workspace</div>}>
            <ChatWorkspacePage key={target} targetWorkspaceId={target} />
          </Suspense>
        ) : (
          <div role="alert" className="p-6 text-sm text-text-muted">
            <h1 className="sr-only">Chat Workspace</h1>
            This workspace isn't available. <Link to="/workspaces">Open workspaces</Link>
          </div>
        )}
      </RouteErrorBoundary>
    )
  }

  return (
    <RouteErrorBoundary routeId="chat" routeLabel="Chat">
      <h1 className="sr-only">Chat</h1>
      <Playground />
    </RouteErrorBoundary>
  )
}

export default OptionChat
