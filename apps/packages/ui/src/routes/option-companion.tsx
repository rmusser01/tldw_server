import { RouteErrorBoundary } from "@/components/Common/RouteErrorBoundary"
import OptionLayout from "@/components/Layouts/Layout"
import { CompanionPage } from "@/components/Option/Companion/CompanionPage"

export default function OptionCompanion() {
  return (
    <RouteErrorBoundary
      routeId="companion"
      routeLabel="Companion Memory & Goals"
    >
      <OptionLayout>
        <CompanionPage surface="options" />
      </OptionLayout>
    </RouteErrorBoundary>
  )
}
