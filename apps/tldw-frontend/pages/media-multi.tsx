import dynamic from "next/dynamic"
import { withPageTitle } from "@web/components/navigation/withPageTitle"

const RouteRedirect = dynamic(
  () =>
    import("@web/components/navigation/RouteRedirect").then(
      (mod) => mod.RouteRedirect
    ),
  { ssr: false }
)

function MediaMultiRedirectPage() {
  return <RouteRedirect to="/media?view=compare" />
}

export default withPageTitle("Media", MediaMultiRedirectPage)
