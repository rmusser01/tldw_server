import OptionLayout from "~/components/Layouts/Layout"
import { RouteErrorBoundary } from "@/components/Common/RouteErrorBoundary"
import WatchlistsOversightPage from "@/components/Option/Admin/WatchlistsOversightPage"
import { AdminRouteShell } from "@/components/Option/Admin/AdminRouteShell"

/**
 * Fleet oversight route for /admin/watchlists-runs: renders the user-scoped
 * WatchlistsOversightPage focused on recent runs.
 */
const OptionAdminWatchlistsRuns = () => {
  return (
    <RouteErrorBoundary
      routeId="admin-watchlists-runs"
      routeLabel="Watchlist Runs Oversight"
    >
      <OptionLayout>
        <AdminRouteShell path="/admin/watchlists-runs">
          <WatchlistsOversightPage initialView="runs" />
        </AdminRouteShell>
      </OptionLayout>
    </RouteErrorBoundary>
  )
}

export default OptionAdminWatchlistsRuns
