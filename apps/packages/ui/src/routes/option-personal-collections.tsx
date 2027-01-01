import { RouteErrorBoundary } from "@/components/Common/RouteErrorBoundary"
import WorkspaceConnectionGate from "@/components/Common/WorkspaceConnectionGate"
import OptionLayout from "@/components/Layouts/Layout"
import { PersonalCollections } from "@/components/Option/Collections/PersonalCollections"

export default function OptionPersonalCollections() {
  return (
    <RouteErrorBoundary routeId="personal-collections" routeLabel="Personal collections">
      <OptionLayout>
        <WorkspaceConnectionGate featureName="Personal collections">
          <PersonalCollections />
        </WorkspaceConnectionGate>
      </OptionLayout>
    </RouteErrorBoundary>
  )
}
