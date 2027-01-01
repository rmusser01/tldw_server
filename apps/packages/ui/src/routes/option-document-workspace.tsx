import React, { useEffect } from "react"
import OptionLayout from "~/components/Layouts/Layout"
import { DocumentWorkspacePage } from "@/components/DocumentWorkspace"
import { RouteErrorBoundary } from "@/components/Common/RouteErrorBoundary"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import { useLayoutUiStore } from "@/store/layout-ui"

const OptionDocumentWorkspace = () => {
  const zenMode = useDocumentWorkspaceStore((s) => s.zenMode)

  // Decision 4B (ADR-146): Auto-collapse global ChatSidebar to its 48px icon rail on entry.
  useEffect(() => {
    useLayoutUiStore.getState().setChatSidebarCollapsed(true)
  }, [])

  return (
    <RouteErrorBoundary routeId="document-workspace" routeLabel="Document Workspace">
      <OptionLayout hideHeader={zenMode} hideSidebar={zenMode}>
        <div className="h-full min-h-0 w-full overflow-hidden">
          <DocumentWorkspacePage />
        </div>
      </OptionLayout>
    </RouteErrorBoundary>
  )
}

export default OptionDocumentWorkspace
