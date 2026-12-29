import dynamic from "next/dynamic"
import { getRouteMetadata } from "@/routes/route-metadata"
import { withPageTitle } from "@web/components/navigation/withPageTitle"

const RouteRedirect = dynamic(
  () =>
    import("@web/components/navigation/RouteRedirect").then(
      (mod) => mod.RouteRedirect
    ),
  { ssr: false }
)

const MEDIA_COMPARE_LABEL =
  getRouteMetadata("/media-multi")?.label ?? "Compare & Batch Review"

function MediaMultiRedirectPage() {
  return (
    <RouteRedirect
      to="/media?view=compare"
      documentTitle={`${MEDIA_COMPARE_LABEL} | tldw`}
    />
  )
}

export default withPageTitle(MEDIA_COMPARE_LABEL, MediaMultiRedirectPage)
