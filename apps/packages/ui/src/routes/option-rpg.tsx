import React from "react"
import { RouteErrorBoundary } from "@/components/Common/RouteErrorBoundary"
import WorkspaceConnectionGate from "@/components/Common/WorkspaceConnectionGate"
import OptionLayout from "@/components/Layouts/Layout"
import { RpgWorkspace } from "@/components/RPG/RpgWorkspace"

export default function OptionRpgRoute() {
  return (
    <RouteErrorBoundary routeId="rpg" routeLabel="RPG">
      <OptionLayout>
        <WorkspaceConnectionGate featureName="RPG">
          <RpgWorkspace />
        </WorkspaceConnectionGate>
      </OptionLayout>
    </RouteErrorBoundary>
  )
}
